"""Combine a StarStax stack with other *finished* stacks (e.g. the Seestar's own).

This is for nights whose raw frames were not saved: the Seestar still wrote its
in-camera stack (``Stacked_<N>_<target>...fit``), and that light can be added to
a stack made from raw frames.

It is NOT the same as stacking raw frames. The Seestar's stacks were debayered,
aligned and averaged inside the telescope, so StarStax cannot grade, weight or
reject their individual frames, remove satellites or hot pixels from them, or
drizzle them. They add signal (lower noise, fainter detail), not sharpness.

Steps
-----
1. Read each candidate's header: frame count, filter, target and the time span
   it covers. Skip stacks from the same session as the raw frames (that light
   is already in the stack and would be counted twice), stacks contained in a
   larger one (the Seestar saves running totals), and other filters/targets.
2. Register each stack to the primary with star-triangle matching (handles the
   field rotation between nights; mirrored files are detected too).
3. Match brightness and colour per channel against the primary.
4. Weight each stack by its measured noise (at a coarse scale, so interpolated
   or drizzled images are compared fairly) and combine with feathered edges.
"""
from __future__ import annotations

import datetime as dt
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import align as al
from .fitsio import read_header
from .stacker import Cancelled, StackResult, load_stack
from .stars import detect_stars, robust_sigma

CAVEAT = (
    "Combining finished stacks is not the same as stacking raw frames. The Seestar's "
    "stacks were debayered, aligned and averaged inside the telescope, so StarStax "
    "cannot grade, weight or reject their individual frames, remove satellites or hot "
    "pixels from them, or drizzle them. They add signal (less noise, fainter detail) "
    "but not sharpness."
)

SESSION_GAP = dt.timedelta(minutes=10)


@dataclass
class StackSource:
    path: str
    name: str
    kind: str                     # "seestar", "starstax" or "image"
    frames: int = 0
    exposure: float = 0.0         # total integration, seconds
    filter: str = ""
    object: str = ""
    sessions: list = field(default_factory=list)   # [(start, end)] UTC datetimes
    use: bool = True
    note: str = ""
    # filled in by combine()
    weight_share: float = 0.0
    status: str = ""


# ---------------------------------------------------------------------------
# time spans
# ---------------------------------------------------------------------------

def _parse_time(s) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(str(s).strip())
    except (TypeError, ValueError):
        return None
    return t.replace(tzinfo=None)


def sessions_from_times(times) -> list[tuple[dt.datetime, dt.datetime]]:
    """Group frame timestamps into observing sessions (gaps > 10 min split them)."""
    ts = sorted(t for t in (_parse_time(x) if not isinstance(x, dt.datetime) else x
                            for x in times) if t is not None)
    out: list[list[dt.datetime]] = []
    for t in ts:
        if out and t - out[-1][1] <= SESSION_GAP:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b) for a, b in out]


_RAW_CACHE: dict = {}


def raw_folder_sessions(folder: str) -> list:
    """Sessions of all raw Light frames in a folder (fallback for stacks that don't
    record their nights: assume they contain every night in that folder)."""
    from .stacker import scan_folder
    try:
        key = (os.path.normcase(os.path.abspath(folder)), os.stat(folder).st_mtime_ns)
        if key not in _RAW_CACHE:
            _RAW_CACHE[key] = sessions_from_times([f.date for f in scan_folder(folder)])
        return list(_RAW_CACHE[key])
    except OSError:
        return []


def infer_raw_sessions(sources, extra_folders=()) -> tuple[list | None, list[str]]:
    """Nights a stack probably contains when its header doesn't say (older StarStax).

    The Seestar saves its stacks in ``X`` and the raw frames in ``X_sub``, so the raw
    folders are ``extra_folders`` (e.g. the folder that is open) plus the ``_sub``
    sibling of every Seestar stack's folder. Every night in them is assumed to be in
    the stack: that may skip a stack that would have been new, but never counts light
    twice. Returns (sessions, raw folders used); sessions is None if none were found.
    """
    dirs: list[str] = []
    for d in extra_folders:
        if d:
            dirs.append(d)
    for s in sources:
        if s.kind != "seestar":
            continue
        d = os.path.dirname(os.path.abspath(s.path)).rstrip("/\\")
        dirs.append(d if d.lower().endswith("_sub") else d + "_sub")
    seen, used, out = set(), [], []
    for d in dirs:
        k = os.path.normcase(os.path.abspath(d))
        if k in seen or not os.path.isdir(d):
            continue
        seen.add(k)
        sess = raw_folder_sessions(d)
        if sess:
            used.append(d)
            out += sess
    return (sorted(out) if used else None), used


def sessions_to_meta(sessions) -> dict:
    meta = {"NSESS": len(sessions)}
    for i, (a, b) in enumerate(sessions[:99], 1):
        meta[f"SESS{i}"] = f"{a:%Y-%m-%dT%H:%M:%S}/{b:%Y-%m-%dT%H:%M:%S}"
    return meta


def sessions_from_meta(meta: dict) -> list | None:
    """Sessions recorded in a StarStax header, or None if it has none."""
    if not meta or "NSESS" not in meta:
        return None
    out = []
    for i in range(1, int(meta.get("NSESS") or 0) + 1):
        v = str(meta.get(f"SESS{i}", ""))
        a, _, b = v.partition("/")
        ta, tb = _parse_time(a), _parse_time(b)
        if ta and tb:
            out.append((ta, tb))
    return out


def _overlaps(a, b, pad=dt.timedelta(minutes=2)) -> bool:
    return a[0] - pad <= b[1] and b[0] - pad <= a[1]


def _norm_obj(s: str) -> str:
    return "".join(str(s or "").upper().split())


def same_object(a, b) -> bool:
    """Target names match ("M 81" == "M81"); unknown names count as matching."""
    a, b = _norm_obj(a), _norm_obj(b)
    return not a or not b or a == b


def logged_source(stack_path: str) -> str:
    """Raw folder named in the .log StarStax saves next to a stack ("" if none)."""
    log = os.path.splitext(stack_path)[0] + ".log"
    try:
        with open(log, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("Source:"):
                    d = line[7:].strip()
                    return d if d and os.path.isdir(d) else ""
    except OSError:
        pass
    return ""


# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------

def describe(path: str) -> StackSource:
    """Read what a stack file covers (header only, fast)."""
    name = os.path.basename(path)
    if not path.lower().endswith((".fit", ".fits", ".fts")):
        return StackSource(path, name, "image", note="no header: frame count/date unknown")
    h, _ = read_header(path)
    creator = str(h.get("CREATOR", "")).lower()
    frames = int(h.get("STACKCNT", 0) or 0)
    sub_exp = float(h.get("EXPTIME", h.get("EXPOSURE", 0)) or 0)
    src = StackSource(path, name, "image", frames=frames,
                      filter=str(h.get("FILTER", "") or "").strip(),
                      object=str(h.get("OBJECT", "") or "").strip())
    if "starstax" in creator:
        src.kind = "starstax"
        src.exposure = sub_exp                 # StarStax stores total integration
        src.sessions = sessions_from_meta(h) or []
    else:
        src.kind = "seestar" if ("seestar" in creator or name.lower().startswith("stacked")) \
            else "image"
        src.exposure = float(h.get("TOTALEXP", 0) or 0) or frames * sub_exp
        # The Seestar's DATE-OBS is the time of the LAST frame of the stack; a frame
        # takes ~1.13x its exposure, plus pauses: estimate generously backwards.
        end = _parse_time(h.get("DATE-OBS"))
        if end is not None and frames:
            span = dt.timedelta(seconds=frames * max(sub_exp, 1.0) * 1.3 + 120)
            src.sessions = [(end - span, end + dt.timedelta(seconds=30))]
    return src


def find_candidates(folder: str) -> list[StackSource]:
    """Seestar stacks next to a raw-frame folder: ``M 81_sub`` -> ``M 81``."""
    cands = []
    dirs = [folder]
    base = folder.rstrip("/\\")
    if base.lower().endswith("_sub"):
        dirs.insert(0, base[:-4])
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for n in sorted(os.listdir(d)):
            if n.lower().startswith("stacked") and n.lower().endswith((".fit", ".fits")):
                try:
                    cands.append(describe(os.path.join(d, n)))
                except Exception:  # noqa: BLE001 - unreadable file: skip it
                    pass
    return cands


def plan(primary_meta: dict, primary_sessions: list | None, sources: list[StackSource]) -> None:
    """Decide which sources to use (sets ``use`` and ``note``)."""
    pf = str(primary_meta.get("FILTER") or "").strip().upper()
    po = _norm_obj(primary_meta.get("OBJECT"))
    for s in sources:
        s.use, s.note = True, ""
        if s.kind == "image":
            s.note = "no header: frame count/date unknown"
        if pf and s.filter and s.filter.upper() != pf:
            s.use, s.note = False, f"different filter ({s.filter} vs {pf})"
        elif po and s.object and _norm_obj(s.object) != po:
            s.use, s.note = False, f"different target ({s.object})"
        elif s.frames and s.frames < 10:
            s.use, s.note = False, "fewer than 10 frames"
        elif primary_sessions and any(_overlaps(a, b) for a in s.sessions
                                      for b in primary_sessions):
            s.use, s.note = False, ("same session as your raw frames "
                                    "(already in the stack: would count that light twice)")
    # the Seestar saves running totals: keep the largest of overlapping stacks
    kept: list[StackSource] = []
    for s in sorted([s for s in sources if s.use], key=lambda s: -s.frames):
        big = next((k for k in kept if any(_overlaps(a, b) for a in s.sessions
                                           for b in k.sessions)), None)
        if big is not None:
            s.use, s.note = False, f"contained in {big.name} (the Seestar saves running totals)"
        else:
            kept.append(s)


# ---------------------------------------------------------------------------
# combining
# ---------------------------------------------------------------------------

def _lum(img):
    return img.mean(axis=2)


def _to_native(img, res):
    if res <= 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (max(8, round(w / res)), max(8, round(h / res))),
                      interpolation=cv2.INTER_AREA)


def _scale_aff(f: float) -> np.ndarray:
    """3x3 matrix mapping pixel coords to a grid ``f`` times finer (centre aligned)."""
    return np.array([[f, 0, (f - 1) / 2], [0, f, (f - 1) / 2], [0, 0, 1]], np.float64)


def _stars(img_native):
    L = _lum(img_native).astype(np.float32)
    return detect_stars(L, threshold=6.0, max_stars=400, saturation=float(L.max()) * 0.95)


def _coarse_noise(img, valid, res):
    """Sky noise per pixel at 4x the native pixel size (fair across resolutions)."""
    f = 4.0 * res
    h, w = img.shape[:2]
    size = (max(16, round(w / f)), max(16, round(h / f)))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    vs = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.99
    L = _lum(small)
    hp = L - cv2.GaussianBlur(L, (0, 0), 3)
    sm = cv2.GaussianBlur(L, (0, 0), 2)
    if vs.sum() < 200:
        return None
    sky = vs & (sm <= np.percentile(sm[vs], 30))
    return float(robust_sigma(hp[sky])) if sky.sum() > 100 else None


def _poly_terms(x, y, deg=2):
    t = [np.ones_like(x), x, y]
    if deg >= 2:
        t += [x * x, x * y, y * y]
    return np.stack(t, axis=-1)


def _match_gradient(diff: np.ndarray, sky: np.ndarray, step: int) -> np.ndarray | None:
    """Robust 2nd-order surface through ``diff`` (H, W, 3) on ``sky`` pixels.

    Evaluated with coordinates clamped to the fitted area, so it is held flat
    (not extrapolated) where the other stack reaches beyond the current one.
    """
    H, W = sky.shape
    ys, xs = np.nonzero(sky[::step, ::step])
    if len(xs) < 300:
        return None
    ys, xs = ys * step, xs * step
    sx, sy = W / 2.0, H / 2.0
    xn, yn = (xs - sx) / sx, (ys - sy) / sy
    A = _poly_terms(xn, yn)
    coefs = []
    for c in range(diff.shape[2]):
        d = diff[ys, xs, c]
        keep = np.ones(len(d), bool)
        for _ in range(4):
            cf, *_ = np.linalg.lstsq(A[keep], d[keep], rcond=None)
            r = d - A @ cf
            s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-12
            keep = np.abs(r) < 3 * s
        coefs.append(cf)
    gy, gx = np.mgrid[0:H:8, 0:W:8].astype(np.float64)
    gx = (np.clip(gx, xs.min(), xs.max()) - sx) / sx
    gy = (np.clip(gy, ys.min(), ys.max()) - sy) / sy
    T = _poly_terms(gx, gy)
    small = np.stack([T @ cf for cf in coefs], axis=-1).astype(np.float32)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)


def combine(primary: np.ndarray, coverage: np.ndarray | None, meta: dict,
            sources: list[StackSource], primary_sessions: list | None = None,
            threads: int = 4, progress=None, cancel: threading.Event | None = None,
            log=None) -> StackResult:
    progress = progress or (lambda *a: None)
    log = log or (lambda m: None)
    cancel = cancel or threading.Event()
    use = [s for s in sources if s.use]
    if not use:
        raise RuntimeError("No stacks selected to combine.")
    from .processing import fit_background
    H, W = primary.shape[:2]
    res = float(meta.get("DRIZZLE") or 1.0)
    # flatten every input's own sky glow first (moon, light pollution, altitude
    # differ per night), so no night's gradient is carried into the others
    primary = (primary - fit_background(primary.astype(np.float32), 2)[0]).astype(np.float32)
    cov0 = coverage if coverage is not None else np.ones((H, W), np.float32)
    c0max = float(cov0.max()) or 1.0
    full0 = cov0 >= 0.9 * c0max
    # primary stars at native scale
    Pn = _to_native(primary, res)
    pst = _stars(Pn)
    if len(pst) < 10:
        raise RuntimeError("Too few stars in the current stack to register other stacks.")
    rtri = al.make_reference(pst.xy())
    Pb = cv2.GaussianBlur(primary, (0, 0), 2.0 * res)
    s0 = _coarse_noise(primary, full0, res)
    if not s0:
        raise RuntimeError("Could not measure the noise of the current stack.")
    w0 = 1.0 / s0 ** 2
    log(f"Combining with {len(use)} stack(s). {CAVEAT}")

    def one(s: StackSource):
        if cancel.is_set():
            return None
        img, cov, hdr = load_stack(s.path)
        res_s = float(hdr.get("DRIZZLE") or 1.0) if s.kind == "starstax" else 1.0
        # clipped star cores (16-bit in-camera stacks) have wrong colours: drop them
        mx = img.reshape(-1, 3).max(axis=0)
        clip = np.any(img >= 0.995 * mx, axis=2).astype(np.uint8)
        img = (img - fit_background(img.astype(np.float32), 2)[0]).astype(np.float32)
        clip = cv2.dilate(clip, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        Sn = _to_native(img, res_s)
        st = _stars(Sn)
        r = al.align(rtri, pst.flux, st.xy(), st.flux)
        flipped = False
        if not r.ok:   # some files are stored bottom-up: try the mirror image
            Sf = Sn[::-1]
            stf = _stars(Sf)
            rf = al.align(rtri, pst.flux, stf.xy(), stf.flux)
            if rf.ok:
                r, flipped = rf, True
                img = np.ascontiguousarray(img[::-1])
                cov = None if cov is None else np.ascontiguousarray(cov[::-1])
        if not r.ok:
            s.status = f"not combined: registration failed ({r.message})"
            return None
        M3 = _scale_aff(res) @ np.vstack([r.matrix, [0, 0, 1]]) @ _scale_aff(1.0 / res_s)
        M = M3[:2]
        warped = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        ones = np.ones(img.shape[:2], np.uint8) if cov is None else \
            (cov > 0.5 * cov.max()).astype(np.uint8)
        clip_w = cv2.warpAffine(clip, M, (W, H), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        v = cv2.warpAffine(ones, M, (W, H), flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        k = int(round(7 * res)) | 1
        v = cv2.erode(v, np.ones((k, k), np.uint8))
        # feather the edge over ~12 native px so no seam shows
        feather = np.clip(cv2.distanceTransform(v, cv2.DIST_L2, 5) / (12.0 * res), 0, 1)
        feather = feather.astype(np.float32)
        if cov is not None:
            cw = cv2.warpAffine(cov / max(float(cov.max()), 1e-9), M, (W, H),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            feather *= np.clip(cw, 0, 1).astype(np.float32)
        # brightness / colour matching against the primary (blurred: seeing differs)
        Sb = cv2.GaussianBlur(warped, (0, 0), 2.0 * res)
        both = (feather > 0.99) & full0
        if both.sum() < 5000:
            s.status = "not combined: too little overlap with the current stack"
            return None
        Lp = _lum(Pb)
        lp = Lp[both]
        sky = both & (Lp <= np.percentile(lp, 25))
        hi_lo, hi_hi = np.percentile(lp, [97.0, 99.95])
        sig = both & (Lp >= hi_lo) & (Lp <= hi_hi)
        a = np.ones(3, np.float32)
        bP = np.zeros(3, np.float32)
        bS = np.zeros(3, np.float32)
        for c in range(3):
            bP[c] = np.median(Pb[..., c][sky])
            bS[c] = np.median(Sb[..., c][sky])
            num = Pb[..., c][sig] - bP[c]
            den = Sb[..., c][sig] - bS[c]
            ok = den > 1e-6
            if ok.sum() < 100:
                s.status = "not combined: could not match brightness"
                return None
            a[c] = float(np.median(num[ok] / den[ok]))
        if not np.all(np.isfinite(a)) or np.any(a <= 0):
            s.status = "not combined: could not match brightness"
            return None
        norm = (warped - bS) * a + bP
        # each night has its own sky glow: match the background *shape* too
        Lb = _lum(Pb)
        thr = np.percentile(Lb[both], 60)
        sky_fit = both & (Lb <= thr) & (clip_w == 0)
        grad = _match_gradient(Pb - cv2.GaussianBlur(norm, (0, 0), 2.0 * res), sky_fit,
                               max(2, int(4 * res)))
        if grad is not None:
            norm += grad
        feather *= (1 - clip_w).astype(np.float32)
        sn = _coarse_noise(norm, feather > 0.99, res)
        if not sn:
            s.status = "not combined: could not measure noise"
            return None
        w = 1.0 / sn ** 2
        rot = float(np.degrees(np.arctan2(r.matrix[1, 0], r.matrix[0, 0])))
        s.status = (f"combined: rotated {rot:+.1f}°{', mirrored' if flipped else ''}, "
                    f"brightness x{float(np.mean(a)):.2f}, "
                    f"worth ~{w / w0 * float(meta.get('STACKCNT') or 0):.0f} of your frames")
        return w, norm.astype(np.float32), feather

    num = primary.astype(np.float32) * np.float32(w0) * (cov0 / c0max)[..., None]
    den = (np.float32(w0) * (cov0 / c0max)).astype(np.float32)
    cov_out = cov0.astype(np.float32).copy()
    weights = {}
    done = 0
    lock = threading.Lock()

    def run(s):
        nonlocal done, num, den
        out = one(s)
        with lock:
            if out is not None:
                w, norm, feather = out
                fw = (feather * np.float32(w)).astype(np.float32)
                num += norm * fw[..., None]
                den += fw
                cov_out[:] += feather * np.float32(s.frames or 0)
                weights[s.path] = w
            done += 1
            progress("Combining stacks", done, len(use))
        if cancel.is_set():
            raise Cancelled()

    with ThreadPoolExecutor(max_workers=max(1, min(threads, 3))) as ex:
        for fu in [ex.submit(run, s) for s in use]:
            fu.result()
    if cancel.is_set():
        raise Cancelled()
    with np.errstate(invalid="ignore", divide="ignore"):
        img = np.where(den[..., None] > 0, num / np.maximum(den, 1e-30)[..., None], 0)
    img = img.astype(np.float32)
    tot = w0 + sum(weights.values())
    for s in use:
        s.weight_share = weights.get(s.path, 0.0) / tot
    added = [s for s in use if s.path in weights]
    out_meta = dict(meta)
    out_meta["STACKCNT"] = int(meta.get("STACKCNT") or 0) + sum(s.frames for s in added)
    out_meta["EXPTIME"] = float(meta.get("EXPTIME") or 0) + sum(s.exposure for s in added)
    out_meta["COMBINED"] = len(added)
    out_meta["CMBNOTE"] = "incl. finished in-camera stacks (not raw frames)"
    for i, s in enumerate(added[:20], 1):
        out_meta[f"CMB{i}"] = s.name[:60]
    sess = list(primary_sessions or [])
    for s in added:
        sess += s.sessions
    if sess:
        for k in [k for k in out_meta if k.startswith("SESS") or k == "NSESS"]:
            del out_meta[k]
        out_meta.update(sessions_to_meta(sorted(sess)))
    log(f"Current stack keeps {w0 / tot * 100:.0f}% of the weight; "
        f"{len(added)}/{len(use)} stack(s) added")
    # Coverage drives the automatic crop: keep the current stack's framing. The
    # other stacks are rotated against each other, so areas only they cover have
    # uneven depth and their own sky gradients (still there with Crop off).
    k = float(cov_out.max()) / c0max
    cov_out = np.where(cov0 >= 0.6 * c0max, np.maximum(cov0 * np.float32(k), cov_out),
                       np.minimum(cov_out, cov0 * np.float32(k)))
    return StackResult(img, cov_out.astype(np.float32), [], out_meta)
