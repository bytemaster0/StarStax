"""Seestar raw-frame stacking engine.

Pipeline
--------
1. Scan the folder for ``Light_*.fit`` frames and group them by filter/exposure.
2. Analyse every frame (multithreaded): 2x2 binned luminance, star detection,
   background, noise, FWHM, roundness.
3. Pick the sharpest, richest frame as the reference and register every frame to
   it with star triangle matching (handles alt-az field rotation and different
   nights).
4. Grade frames, reject clouds / trailing / bad seeing, compute weights.
5. Build a synthetic "dark" from the median of unregistered lights (stars move,
   the sensor's hot pixels and fixed pattern do not) and subtract it.
6. Debayer, normalise and warp every frame, and combine them with a two-pass,
   weighted, sigma-clipped mean (memory use is independent of frame count).
7. Optional Bayer drizzle: instead of debayering, every raw sensor pixel is
   dropped onto a finer output grid in its own colour channel, using the
   sub-pixel registration. Rejection uses the pass-1 statistics, so satellites
   are removed exactly as in the normal stack.
"""
from __future__ import annotations

import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import align as al
from .fitsio import read_fits, read_header, write_fits
from .stars import StarList, detect_stars, mad_std

FIT_EXT = (".fit", ".fits", ".fts")

# OpenCV names Bayer codes by the 2nd row / 2nd column, so the FITS pattern
# (top-down) maps to the "shifted" OpenCV code.
_BAYER_CODES = {
    "RGGB": cv2.COLOR_BayerBG2RGB_EA,
    "BGGR": cv2.COLOR_BayerRG2RGB_EA,
    "GRBG": cv2.COLOR_BayerGB2RGB_EA,
    "GBRG": cv2.COLOR_BayerGR2RGB_EA,
}


class Cancelled(Exception):
    pass


@dataclass
class FrameInfo:
    path: str
    name: str
    filter: str = ""
    exposure: float = 0.0
    date: str = ""
    object: str = ""
    bayer: str = ""
    width: int = 0
    height: int = 0
    gain: float = 0.0
    temp: float = 0.0
    # analysis
    n_stars: int = 0
    fwhm: float = 0.0
    ellip: float = 0.0
    background: float = 0.0
    noise: float = 0.0
    stars: StarList | None = None
    # registration / grading
    matrix: np.ndarray | None = None
    aligned: bool = False
    align_msg: str = ""
    flux_ratio: float = 1.0
    weight: float = 0.0
    accepted: bool = False
    reject_reason: str = ""

    @property
    def group_key(self) -> str:
        return f"{self.filter or 'NOFILTER'} | {self.exposure:g}s | {self.width}x{self.height}"


@dataclass
class StackConfig:
    threads: int = max(1, (os.cpu_count() or 4))
    auto_reject: bool = True
    keep_percent: float = 100.0
    kappa: float = 2.8
    weighting: bool = True
    fixed_pattern: bool = True     # synthetic dark from unregistered lights
    hot_pixels: bool = True        # per-frame cosmetic correction
    group: str | None = None       # which filter/exposure group to stack
    drizzle: float = 0.0           # 0 = off, else output scale (1 = Bayer drizzle, 2 = 2x)
    pixfrac: float = 0.75          # drizzle drop size relative to a sensor pixel


@dataclass
class StackResult:
    image: np.ndarray              # (H, W, 3) float32, linear, background ~0
    coverage: np.ndarray           # (H, W) float32, number of frames
    frames: list[FrameInfo]
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def scan_folder(folder: str, threads: int = 8) -> list[FrameInfo]:
    names = sorted(n for n in os.listdir(folder)
                   if n.lower().endswith(FIT_EXT) and not n.lower().startswith("stacked"))

    def one(name: str) -> FrameInfo | None:
        path = os.path.join(folder, name)
        try:
            h, _ = read_header(path)
        except Exception:
            return None
        if int(h.get("NAXIS", 0)) != 2:
            return None
        typ = str(h.get("IMAGETYP", "Light")).lower()
        if "light" not in typ:
            return None
        return FrameInfo(
            path=path, name=name,
            filter=str(h.get("FILTER", "") or "").strip(),
            exposure=float(h.get("EXPTIME", h.get("EXPOSURE", 0)) or 0),
            date=str(h.get("DATE-OBS", "") or ""),
            object=str(h.get("OBJECT", "") or "").strip(),
            bayer=str(h.get("BAYERPAT", "") or "").strip().upper(),
            width=int(h.get("NAXIS1", 0)), height=int(h.get("NAXIS2", 0)),
            gain=float(h.get("GAIN", 0) or 0), temp=float(h.get("CCD-TEMP", 0) or 0),
        )

    with ThreadPoolExecutor(max_workers=threads) as ex:
        out = [f for f in ex.map(one, names) if f is not None]
    out.sort(key=lambda f: (f.date, f.name))
    return out


def group_frames(frames: list[FrameInfo]) -> dict[str, list[FrameInfo]]:
    groups: dict[str, list[FrameInfo]] = {}
    for f in frames:
        groups.setdefault(f.group_key, []).append(f)
    return dict(sorted(groups.items(), key=lambda kv: -len(kv[1])))


def load_cfa(path: str) -> np.ndarray:
    data, _ = read_fits(path)
    return data.astype(np.float32)


def bin2(cfa: np.ndarray) -> np.ndarray:
    h, w = cfa.shape
    c = cfa[: h // 2 * 2, : w // 2 * 2]
    return (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2]) * 0.25


def cosmetic_correct(cfa: np.ndarray, k: float = 7.0) -> np.ndarray:
    """Remove isolated hot pixels / cosmic hits from a CFA frame (in place)."""
    nb = (cv2.boxFilter(cfa, -1, (3, 3), normalize=False, borderType=cv2.BORDER_REFLECT) - cfa) / 8.0
    for i in (0, 1):
        for j in (0, 1):
            p = np.ascontiguousarray(cfa[i::2, j::2])
            med = cv2.medianBlur(p, 3)
            diff = p - med
            s = mad_std(diff[::4, ::4]) or 1.0
            nbp = nb[i::2, j::2]
            hot = (diff > k * s) & ((nbp - med) < 0.12 * diff)
            cold = diff < -k * 2 * s
            bad = hot | cold
            if bad.any():
                p[bad] = med[bad]
                cfa[i::2, j::2] = p
    return cfa


def debayer(cfa: np.ndarray, pattern: str) -> np.ndarray:
    code = _BAYER_CODES.get(pattern or "GRBG", cv2.COLOR_BayerGB2RGB_EA)
    u16 = np.clip(cfa, 0, 65535).astype(np.uint16)
    return cv2.cvtColor(u16, code).astype(np.float32) * np.float32(1.0 / 65535.0)


def cfa_sites(pattern: str) -> list[tuple[int, int, int]]:
    """(row offset, column offset, RGB channel) for the four Bayer sites."""
    pat = pattern if pattern in _BAYER_CODES else "GRBG"
    ch = {"R": 0, "G": 1, "B": 2}
    return [(i, j, ch[pat[2 * i + j]]) for i in (0, 1) for j in (0, 1)]


class Drizzle:
    """Bayer drizzle accumulator (square drops, axis-aligned overlap).

    Every CFA pixel is shrunk to ``pixfrac`` of its size, mapped onto the
    output grid (reference frame x ``scale``) and its overlap with each output
    pixel becomes its weight in that pixel's colour channel. The four Bayer
    sites form regular lattices of pitch 2, so for each output pixel at most one
    drop per site can overlap it: the gather is a nearest-neighbour remap plus
    an analytic overlap weight. Work is done in row tiles (cache friendly) with
    a lock per tile, so many frames accumulate in parallel.
    """

    def __init__(self, H: int, W: int, scale: float, pixfrac: float, tile: int = 96):
        self.H, self.W = H, W
        self.scale = float(scale)
        self.pixfrac = float(np.clip(pixfrac, 0.2, 1.0))
        self.Ho, self.Wo = int(round(H * self.scale)), int(round(W * self.scale))
        self.sw = np.zeros((3, self.Ho, self.Wo), np.float32)
        self.swv = np.zeros((3, self.Ho, self.Wo), np.float32)
        self.tiles = [(r, min(r + tile, self.Ho)) for r in range(0, self.Ho, tile)]
        self.locks = [threading.Lock() for _ in self.tiles]
        h = 0.5 / self.scale            # half an output pixel, in sensor pixels
        d = 0.5 * self.pixfrac          # half a drop
        # overlap per axis, in units of the site lattice (pitch = 2 sensor px)
        self.D = np.float32((d + h) / 2)
        self.C = np.float32(min(d, h))
        k, o = 1.0 / self.scale, 0.5 / self.scale - 0.5
        self.xr = np.arange(self.Wo) * k + o   # output pixel centres in reference coords
        self.yr = np.arange(self.Ho) * k + o
        self._n = 0
        self._nlock = threading.Lock()

    def add(self, planes, wplanes, sites, M: np.ndarray) -> None:
        """planes/wplanes: per-site value and weight images; M: frame -> reference."""
        Mi = cv2.invertAffineTransform(np.asarray(M, np.float64))
        # sensor coords in half units (= site lattice units), split into row/col terms
        rx = (0.5 * Mi[0, 0] * self.xr).astype(np.float32)
        cx = (0.5 * (Mi[0, 1] * self.yr + Mi[0, 2])).astype(np.float32)
        ry = (0.5 * Mi[1, 0] * self.xr).astype(np.float32)
        cy = (0.5 * (Mi[1, 1] * self.yr + Mi[1, 2])).astype(np.float32)
        D, C, Dh = self.D, self.C, np.float32(self.D - 0.5)
        with self._nlock:
            start = self._n
            self._n += 7
        nt = len(self.tiles)
        for t in range(nt):
            ti = (start + t) % nt
            r0, r1 = self.tiles[ti]
            axes = []
            for rt, ct in ((rx, cx), (ry, cy)):
                q = rt[None, :] + ct[r0:r1, None]
                m0 = np.rint(q)
                a = np.abs(q - m0)
                m1 = np.floor(q)
                g0 = np.clip(D - a, 0, C)
                g1 = np.clip(a + Dh, 0, C)
                axes.append(((m0, g0), (m1, g1)))
            (X, Y) = axes
            acc_w = [None, None, None]
            acc_v = [None, None, None]
            for (i, j, c), pl, wp in zip(sites, planes, wplanes):
                mx, gx = X[j]
                my, gy = Y[i]
                v = cv2.remap(pl, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0)
                w = cv2.remap(wp, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0)
                w *= gx
                w *= gy
                v *= w
                if acc_w[c] is None:
                    acc_w[c], acc_v[c] = w, v
                else:
                    acc_w[c] += w
                    acc_v[c] += v
            with self.locks[ti]:
                for c in range(3):
                    if acc_w[c] is not None:
                        self.sw[c, r0:r1] += acc_w[c]
                        self.swv[c, r0:r1] += acc_v[c]

    def result(self, fallback: np.ndarray) -> np.ndarray:
        """Final image (Ho, Wo, 3); pixels with too little drizzle weight blend
        towards ``fallback`` (the normal stack, upsampled)."""
        out = np.empty((self.Ho, self.Wo, 3), np.float32)
        fb = cv2.resize(fallback, (self.Wo, self.Ho), interpolation=cv2.INTER_LINEAR)
        for c in range(3):
            sw = self.sw[c]
            pos = sw[::4, ::4]
            ref = float(np.median(pos[pos > 0])) if (pos > 0).any() else 1.0
            with np.errstate(invalid="ignore", divide="ignore"):
                dz = np.where(sw > 0, self.swv[c] / np.maximum(sw, 1e-30), 0)
            alpha = np.clip(sw / (0.12 * ref), 0, 1)
            out[..., c] = dz * alpha + fb[..., c] * (1 - alpha)
        return out


# ---------------------------------------------------------------------------
# Stacker
# ---------------------------------------------------------------------------

class Stacker:
    def __init__(self, folder: str, log=None):
        self.folder = folder
        self.log = log or (lambda msg: None)
        self.frames: list[FrameInfo] = []
        self.groups: dict[str, list[FrameInfo]] = {}
        self._analysed_key: str | None = None
        self._ref_index: int | None = None

    # -- scanning ----------------------------------------------------------
    def scan(self, threads: int = 8) -> dict[str, list[FrameInfo]]:
        self.frames = scan_folder(self.folder, threads)
        self.groups = group_frames(self.frames)
        self._analysed_key = None
        return self.groups

    # -- analysis ----------------------------------------------------------
    def _analyse_one(self, f: FrameInfo) -> None:
        cfa = load_cfa(f.path) * np.float32(1 / 65535.0)
        lum = bin2(cfa)
        st = detect_stars(lum, threshold=6.0, max_stars=400, saturation=0.92)
        f.stars = st
        f.n_stars = len(st)
        f.fwhm = st.median_fwhm() * 2.0  # in full-res pixels
        f.ellip = st.median_ellip()
        f.background = st.background
        f.noise = st.noise

    def analyse(self, frames: list[FrameInfo], cfg: StackConfig, progress, cancel) -> None:
        key = "|".join(f.path for f in frames)
        if self._analysed_key == key:
            return
        n = len(frames)
        done = 0
        with ThreadPoolExecutor(max_workers=cfg.threads) as ex:
            futs = [ex.submit(self._analyse_one, f) for f in frames]
            for fu in as_completed(futs):
                if cancel.is_set():
                    ex.shutdown(cancel_futures=True)
                    raise Cancelled()
                fu.result()
                done += 1
                progress("Analysing frames", done, n)
        self._register(frames, cfg, progress, cancel)
        self._analysed_key = key

    def _register(self, frames, cfg, progress, cancel) -> None:
        cand = [f for f in frames if f.n_stars >= 10]
        if not cand:
            raise RuntimeError("No frames with enough stars were found.")
        med_n = np.median([f.n_stars for f in cand])
        pool = [f for f in cand if f.n_stars >= med_n] or cand
        score = lambda f: (min(f.n_stars, 2 * med_n) / max(f.fwhm, 0.5) ** 2) * (1 - f.ellip)
        ref = max(pool, key=score)
        self._ref = ref
        self.log(f"Reference frame: {ref.name}  ({ref.n_stars} stars, FWHM {ref.fwhm:.2f}px)")
        rst = ref.stars
        rtri = al.make_reference(rst.xy())
        n = len(frames)
        done = 0

        def reg(f: FrameInfo):
            if f is ref:
                f.matrix, f.aligned, f.flux_ratio, f.align_msg = np.eye(2, 3), True, 1.0, "reference"
                return
            if f.stars is None or len(f.stars) < 8:
                f.aligned, f.align_msg = False, "too few stars"
                return
            try:
                r = al.align(rtri, rst.flux, f.stars.xy(), f.stars.flux)
            except Exception as e:  # noqa: BLE001 - one odd frame must not stop the stack
                f.aligned, f.align_msg, f.matrix = False, f"alignment error ({e.__class__.__name__})", None
                return
            f.aligned, f.align_msg, f.flux_ratio = r.ok, r.message, r.flux_ratio
            f.matrix = al.scale_matrix(r.matrix, 2.0) if r.ok else None

        with ThreadPoolExecutor(max_workers=cfg.threads) as ex:
            futs = [ex.submit(reg, f) for f in frames]
            for fu in as_completed(futs):
                if cancel.is_set():
                    ex.shutdown(cancel_futures=True)
                    raise Cancelled()
                fu.result()
                done += 1
                progress("Registering frames", done, n)
        ok = sum(f.aligned for f in frames)
        self.log(f"Registered {ok}/{n} frames")

    # -- grading -----------------------------------------------------------
    def grade(self, frames: list[FrameInfo], cfg: StackConfig) -> list[FrameInfo]:
        for f in frames:
            f.accepted = f.aligned
            f.reject_reason = "" if f.aligned else f"registration: {f.align_msg}"
        al_frames = [f for f in frames if f.aligned]
        if not al_frames:
            raise RuntimeError("No frames could be registered.")
        fw = np.array([f.fwhm for f in al_frames])
        ns = np.array([f.n_stars for f in al_frames])
        el = np.array([f.ellip for f in al_frames])
        tr = np.array([f.flux_ratio for f in al_frames])
        fw_med, fw_mad = np.median(fw), mad_std(fw)
        el_med, el_mad = np.median(el), mad_std(el)
        ns_med = np.median(ns)
        tr_med = np.median(tr)
        if cfg.auto_reject:
            for f in al_frames:
                if f.n_stars < 0.4 * ns_med:
                    f.accepted, f.reject_reason = False, "few stars (clouds?)"
                elif f.flux_ratio < 0.45 * tr_med:
                    f.accepted, f.reject_reason = False, "low transparency"
                elif f.fwhm > fw_med + max(3 * fw_mad, 0.3 * fw_med):
                    f.accepted, f.reject_reason = False, "bloated stars"
                elif f.ellip > max(0.35, el_med + 4 * el_mad):
                    f.accepted, f.reject_reason = False, "trailed stars"
        acc = [f for f in al_frames if f.accepted]
        # weights: inverse variance of the photometrically normalised frame,
        # favouring sharp frames
        for f in acc:
            t = float(np.clip(f.flux_ratio, 0.2, 3.0))
            if cfg.weighting:
                f.weight = (t / max(f.noise, 1e-9)) ** 2 * (fw_med / max(f.fwhm, 0.5)) ** 2
            else:
                f.weight = 1.0
        if cfg.keep_percent < 100 and acc:
            k = max(1, int(round(len(acc) * cfg.keep_percent / 100)))
            acc_sorted = sorted(acc, key=lambda f: -f.weight if cfg.weighting else
                                -(f.flux_ratio / max(f.noise, 1e-9) / max(f.fwhm, .5) ** 2))
            for f in acc_sorted[k:]:
                f.accepted, f.reject_reason = False, "below keep-best cutoff"
            acc = acc_sorted[:k]
        if acc:
            mw = np.mean([f.weight for f in acc])
            for f in acc:
                f.weight /= mw
        for f in frames:
            if not f.accepted:
                f.weight = 0.0
        return acc

    # -- synthetic dark ----------------------------------------------------
    def fixed_pattern(self, frames: list[FrameInfo], cfg: StackConfig, progress, cancel) -> np.ndarray | None:
        if len(frames) < 12:
            self.log("Fixed-pattern removal skipped (need at least 12 frames)")
            return None
        sel = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(41, len(frames)))]
        H, W = sel[0].height, sel[0].width
        gx, gy = np.meshgrid(np.linspace(0.1, 0.9, 5) * W, np.linspace(0.1, 0.9, 5) * H)
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        pos = []
        for f in sel:
            A, t = f.matrix[:, :2], f.matrix[:, 2]
            pos.append((grid - t) @ np.linalg.inv(A).T)  # reference sky point -> sensor
        pos = np.array(pos)  # (F, 25, 2)
        med = np.median(pos, axis=0)
        disp = np.median(np.linalg.norm(pos - med, axis=2), axis=0)  # per grid point
        drift = float(np.percentile(disp, 25))
        if drift < 5.0:
            self.log(f"Fixed-pattern removal skipped: stars barely move on the sensor ({drift:.1f}px)")
            return None
        self.log(f"Building synthetic dark from {len(sel)} frames (median sky drift {drift:.0f}px)")
        stack = np.empty((len(sel), H, W), np.uint16)

        def ld(i_f):
            i, f = i_f
            stack[i] = read_fits(f.path)[0]
        done = 0
        with ThreadPoolExecutor(max_workers=cfg.threads) as ex:
            for _ in ex.map(ld, enumerate(sel)):
                if cancel.is_set():
                    raise Cancelled()
                done += 1
                progress("Building synthetic dark", done, len(sel))
        medimg = np.empty((H, W), np.float32)
        rows = 128
        def md(r0):
            medimg[r0:r0 + rows] = np.median(stack[:, r0:r0 + rows], axis=0)
        with ThreadPoolExecutor(max_workers=cfg.threads) as ex:
            list(ex.map(md, range(0, H, rows)))
        del stack
        fpn = np.zeros_like(medimg)
        for i in (0, 1):
            for j in (0, 1):
                p = np.ascontiguousarray(medimg[i::2, j::2])
                fpn[i::2, j::2] = p - cv2.medianBlur(p, 5)
        # keep only significant pattern to avoid adding noise
        s = mad_std(fpn[::3, ::3])
        fpn = np.where(np.abs(fpn) > 2.5 * s, fpn, 0).astype(np.float32)
        nhot = int((fpn > 10 * s).sum())
        self.log(f"Synthetic dark: {nhot} hot pixels mapped")
        return fpn

    # -- stacking ----------------------------------------------------------
    def _prepare(self, f: FrameInfo, fpn, cfg: StackConfig, H: int, W: int, sites=None):
        cfa = load_cfa(f.path)
        if fpn is not None:
            cfa -= fpn
        if cfg.hot_pixels:
            cosmetic_correct(cfa)
        rgb = debayer(cfa, f.bayer)
        sub = rgb[::4, ::4].reshape(-1, 3)
        bg = np.median(sub, axis=0).astype(np.float32)
        t = np.float32(np.clip(f.flux_ratio, 0.2, 3.0))
        rgb -= bg
        rgb *= np.float32(1.0) / t
        planes = None
        if sites is not None:   # normalised raw CFA sites for drizzle
            planes = []
            for i, j, _c in sites:
                p = cfa[i::2, j::2] * np.float32(1 / 65535.0)
                p -= np.float32(np.median(p[::2, ::2]))
                p *= np.float32(1.0) / t
                planes.append(np.ascontiguousarray(p))
        warped = cv2.warpAffine(rgb, f.matrix.astype(np.float64), (W, H), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        valid = cv2.warpAffine(np.ones(rgb.shape[:2], np.uint8), f.matrix.astype(np.float64), (W, H),
                               flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.erode(valid, np.ones((7, 7), np.uint8))
        if sites is not None:
            return warped, valid.astype(np.float32), planes
        return warped, valid.astype(np.float32)

    def stack(self, cfg: StackConfig, progress=None, cancel: threading.Event | None = None) -> StackResult:
        progress = progress or (lambda *a: None)
        cancel = cancel or threading.Event()
        t0 = time.time()
        if not self.groups:
            self.scan(cfg.threads)
        if not self.groups:
            raise RuntimeError("No light frames (.fit) found in this folder.")
        key = cfg.group if cfg.group in self.groups else next(iter(self.groups))
        frames = self.groups[key]
        self.log(f"Stacking group [{key}] - {len(frames)} frames")
        self.analyse(frames, cfg, progress, cancel)
        acc = self.grade(frames, cfg)
        self.log(f"Accepted {len(acc)}/{len(frames)} frames")
        if not acc:
            raise RuntimeError("All frames were rejected.")
        ref = self._ref
        H, W = ref.height, ref.width
        fpn = self.fixed_pattern(acc, cfg, progress, cancel) if cfg.fixed_pattern else None

        n_acc = max(1, min(cfg.threads, 4))
        # ---------------- pass 1: weighted mean & variance ----------------
        pool: queue.Queue = queue.Queue()
        for _ in range(n_acc):
            pool.put({"sw": np.zeros((H, W), np.float64), "swx": np.zeros((H, W, 3), np.float64),
                      "swx2": np.zeros((H, W, 3), np.float64)})

        def p1(f: FrameInfo):
            if cancel.is_set():
                return
            x, v = self._prepare(f, fpn, cfg, H, W)
            wv = v * np.float32(f.weight)
            xw = x * wv[..., None]
            a = pool.get()
            try:
                a["sw"] += wv
                a["swx"] += xw
                a["swx2"] += xw * x
            finally:
                pool.put(a)

        self._run(acc, p1, cfg, progress, cancel, "Stacking pass 1/2")
        parts = [pool.get() for _ in range(n_acc)]
        sw = sum(p["sw"] for p in parts)
        swx = sum(p["swx"] for p in parts)
        swx2 = sum(p["swx2"] for p in parts)
        del parts
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.where(sw[..., None] > 0, swx / sw[..., None], 0)
            var = np.where(sw[..., None] > 0, swx2 / sw[..., None] - mu * mu, 0)
        sig = np.sqrt(np.maximum(var, 0)).astype(np.float32)
        mu = mu.astype(np.float32)
        del swx, swx2, var
        # a floor so that pixels covered by few frames are not over-clipped
        sig = np.maximum(sig, np.float32(1e-5))
        kappa = np.float32(cfg.kappa)

        # ---------------- pass 2: sigma-clipped weighted mean ----------------
        pool = queue.Queue()
        for _ in range(n_acc):
            pool.put({"sw": np.zeros((H, W, 3), np.float64), "swx": np.zeros((H, W, 3), np.float64),
                      "n": np.zeros((H, W), np.float32)})
        dz = None
        if cfg.drizzle and cfg.drizzle > 0:
            dz = Drizzle(H, W, cfg.drizzle, cfg.pixfrac)
            sites = cfa_sites(ref.bayer)
            self.log(f"Drizzle {cfg.drizzle:g}x (drop size {dz.pixfrac:.2f}): "
                     f"output {dz.Wo}x{dz.Ho}")

        def p2(f: FrameInfo):
            if cancel.is_set():
                return
            if dz is not None:
                x, v, planes = self._prepare(f, fpn, cfg, H, W, sites)
            else:
                x, v = self._prepare(f, fpn, cfg, H, W)
            keep = (np.abs(x - mu) <= kappa * sig).astype(np.float32)
            keep *= v[..., None]
            wk = keep * np.float32(f.weight)
            xw = x * wk
            a = pool.get()
            try:
                a["sw"] += wk
                a["swx"] += xw
                a["n"] += v
            finally:
                pool.put(a)
            if dz is not None:
                # rejection mask back on the sensor -> per-site drop weights
                kf = cv2.warpAffine(keep, f.matrix.astype(np.float64), (f.width, f.height),
                                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                wpl = [np.ascontiguousarray(kf[i::2, j::2, c]) * np.float32(f.weight)
                       for i, j, c in sites]
                dz.add(planes, wpl, sites, f.matrix)

        self._run(acc, p2, cfg, progress, cancel,
                  "Drizzle pass 2/2" if dz is not None else "Stacking pass 2/2")
        parts = [pool.get() for _ in range(n_acc)]
        sw2 = sum(p["sw"] for p in parts)
        swx = sum(p["swx"] for p in parts)
        cov = sum(p["n"] for p in parts).astype(np.float32)
        del parts
        with np.errstate(invalid="ignore", divide="ignore"):
            img = np.where(sw2 > 0, swx / sw2, mu).astype(np.float32)
        img[cov == 0] = 0
        rej = 1.0 - float((sw2.sum(axis=2) / 3).sum() / max(sw.sum(), 1e-9))
        del sw2, swx, mu, sig
        if dz is not None:
            img = dz.result(img)
            cov = cv2.resize(cov, (dz.Wo, dz.Ho), interpolation=cv2.INTER_LINEAR)
            img[cov < 0.5] = 0
        total_exp = sum(f.exposure for f in acc)
        dt = time.time() - t0
        self.log(f"Stack complete: {len(acc)} frames, {total_exp/60:.1f} min integration, "
                 f"{rej*100:.2f}% pixels rejected, {dt:.0f}s")
        meta = {
            "OBJECT": ref.object, "FILTER": ref.filter, "INSTRUME": "Seestar S50",
            "STACKCNT": len(acc), "EXPTIME": total_exp, "EXPOSURE": ref.exposure,
            "DATE-OBS": acc[0].date, "REFFRAME": ref.name[:60],
        }
        # which nights went in (lets "combine stacks" skip duplicate sessions)
        from .combine import sessions_from_times, sessions_to_meta
        meta.update(sessions_to_meta(sessions_from_times([f.date for f in acc])))
        if dz is not None:
            meta["DRIZZLE"] = float(dz.scale)
            meta["PIXFRAC"] = float(dz.pixfrac)
        return StackResult(img, cov, frames, meta)

    def _run(self, frames, fn, cfg, progress, cancel, label):
        n, done = len(frames), 0
        with ThreadPoolExecutor(max_workers=cfg.threads) as ex:
            futs = [ex.submit(fn, f) for f in frames]
            for fu in as_completed(futs):
                if cancel.is_set():
                    ex.shutdown(cancel_futures=True)
                    raise Cancelled()
                fu.result()
                done += 1
                progress(label, done, n)


def save_stack(result: StackResult, path: str) -> None:
    write_fits(path, result.image, result.meta)
    root, ext = os.path.splitext(path)
    write_fits(root + "_coverage" + ext, result.coverage, {"OBJECT": result.meta.get("OBJECT")})


def load_stack(path: str) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Load a linear stack (StarStax or Seestar ``Stacked_*.fit``) as float32 RGB."""
    if path.lower().endswith(FIT_EXT):
        data, hdr = read_fits(path)
        if data.dtype == np.uint16:
            data = data.astype(np.float32) / 65535.0
        elif data.dtype == np.uint8:
            data = data.astype(np.float32) / 255.0
        data = data.astype(np.float32)
        if data.ndim == 2:
            bp = str(hdr.get("BAYERPAT", "") or "").strip().upper()
            if bp in _BAYER_CODES:
                data = debayer(data * 65535.0, bp)
            else:
                data = np.repeat(data[..., None], 3, axis=2)
        cov = None
        root, ext = os.path.splitext(path)
        cpath = root + "_coverage" + ext
        if os.path.exists(cpath):
            cov = read_fits(cpath)[0].astype(np.float32)
            if cov.shape != data.shape[:2]:
                cov = None
        # Seestar stacks keep the sky pedestal; remove per-channel background
        if "STARSTAX" not in str(hdr.get("CREATOR", "")).upper():
            bg = np.median(data[::4, ::4].reshape(-1, 3), axis=0)
            data = data - bg
        return data, cov, hdr
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read {path}")
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    data = img.astype(np.float32) / scale
    bg = np.median(data[::4, ::4].reshape(-1, 3), axis=0)
    return data - bg, None, {}
