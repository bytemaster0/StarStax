"""Post-processing: turn a linear stack into a finished picture.

Stages (each cached so slider changes only recompute what they need)
-------------------------------------------------------------------
1. ``prepare_linear``  crop stacking edges, model and remove light-pollution
   gradients, neutralise the background, calibrate colour on the stars.
2. ``separate_stars``  find stars, build a soft star mask, and synthesise a
   starless image by filling the stars from their surroundings.
3. ``render``          denoise (linear), colour-preserving stretch, local
   contrast, sharpening, saturation on the *starless* layer; stars are stretched
   separately, shrunk/dimmed to taste and screened back on top.
"""
from __future__ import annotations

import dataclasses
import threading
from dataclasses import dataclass, asdict, fields

import cv2
import numpy as np

from .stars import StarList, detect_stars, robust_sigma

# ---------------------------------------------------------------------------
# Parameters ("levers")
# ---------------------------------------------------------------------------


@dataclass
class Params:
    # background
    gradient: float = 1.0          # 0..1 amount of gradient removal
    gradient_degree: int = 2       # polynomial order 1..4
    crop: bool = True
    # colour
    temperature: float = 0.0       # -1 (cooler/blue) .. +1 (warmer)
    tint: float = 0.0              # -1 (green) .. +1 (magenta)
    saturation: float = 1.8        # 0..3
    scnr: float = 0.6              # green-cast removal 0..1
    # tone
    stretch: float = 0.5           # 0..1 how far faint signal is lifted
    highlights: float = 0.6        # 0..1 protection of bright cores
    black: float = 0.45            # 0..1 sky darkness
    # detail
    denoise: float = 0.6           # 0..1
    detail: float = 0.45           # 0..1 local contrast
    sharpen: float = 0.25          # 0..1
    # stars
    star_mask: float = 1.0         # 0.5..2 mask size multiplier
    star_intensity: float = 0.85   # 0..1.5
    star_reduction: float = 0.4    # 0..1
    star_saturation: float = 1.3   # 0..3
    halo_fix: float = 0.8          # 0..1 removes blue/violet halos around bright stars

    def copy(self, **kw) -> "Params":
        d = asdict(self)
        d.update(kw)
        return Params(**d)

    @classmethod
    def from_dict(cls, d: dict) -> "Params":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def lum(img: np.ndarray) -> np.ndarray:
    return (img[..., 0] + img[..., 1] + img[..., 2]) * np.float32(1 / 3)


def smoothstep(x, e0, e1):
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def gblur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return img
    return cv2.GaussianBlur(img, (0, 0), float(sigma), borderType=cv2.BORDER_REFLECT)


def gblur_fast(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur; large sigmas are done on a downsampled copy (for smooth maps)."""
    f = int(sigma // 4)
    if f < 2:
        return gblur(img, sigma)
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    return cv2.resize(gblur(small, sigma / f), (w, h), interpolation=cv2.INTER_LINEAR)


def crop_box(coverage: np.ndarray | None, shape, frac: float = 0.6, margin: int = 6):
    """Largest-ish axis aligned rectangle where coverage >= frac * max."""
    H, W = shape[:2]
    if coverage is None:
        return (margin, H - margin, margin, W - margin)
    ok = coverage >= frac * coverage.max()
    y0, y1, x0, x1 = 0, H, 0, W
    rows = ok.mean(axis=1)
    cols = ok.mean(axis=0)
    # greedy shrink: remove the worst border line until the rectangle is clean
    for _ in range(H + W):
        sub = ok[y0:y1, x0:x1]
        if sub.size == 0:
            break
        bad = [1 - sub[0].mean(), 1 - sub[-1].mean(), 1 - sub[:, 0].mean(), 1 - sub[:, -1].mean()]
        i = int(np.argmax(bad))
        if bad[i] <= 0.002:
            break
        if i == 0:
            y0 += 1
        elif i == 1:
            y1 -= 1
        elif i == 2:
            x0 += 1
        else:
            x1 -= 1
    y0, y1, x0, x1 = y0 + margin, y1 - margin, x0 + margin, x1 - margin
    if y1 - y0 < H * 0.3 or x1 - x0 < W * 0.3:
        return (margin, H - margin, margin, W - margin)
    return (y0, y1, x0, x1)


# ---------------------------------------------------------------------------
# Stage 1: linear preparation
# ---------------------------------------------------------------------------

@dataclass
class Linear:
    img: np.ndarray            # (H, W, 3) linear, bg ~0, colour calibrated
    background: np.ndarray     # (H, W, 3) removed model (for display)
    noise: float               # luminance noise sigma
    wb: np.ndarray             # applied colour factors
    box: tuple
    noise_c: np.ndarray | None = None   # per-channel noise sigma
    # per-channel noise at native (non-drizzled) resolution: drives the stretch so a
    # drizzled stack gets the same tonal treatment as a normal one
    noise_ref: np.ndarray | None = None


def _poly_terms(x, y, deg):
    t = []
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            t.append((x ** i) * (y ** j))
    return np.stack(t, axis=-1)


def fit_background(img: np.ndarray, degree: int = 2, grid: int = 24):
    """Robust polynomial sky model from a grid of sample boxes."""
    H, W = img.shape[:2]
    small = cv2.resize(img, (max(32, W // 4), max(32, H // 4)), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    ny = grid if H >= W else max(6, int(grid * H / W))
    nx = grid if W > H else max(6, int(grid * W / H))
    ys = np.linspace(0, h, ny + 1).astype(int)
    xs = np.linspace(0, w, nx + 1).astype(int)
    L = lum(small)
    meds, lmeds, cx, cy = [], [], [], []
    for i in range(ny):
        for j in range(nx):
            blk = small[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].reshape(-1, 3)
            lb = L[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].ravel()
            # lower part of the distribution => ignore stars inside the box
            q = np.percentile(lb, 45)
            sel = lb <= q
            meds.append(np.median(blk[sel], axis=0))
            lmeds.append(np.median(lb[sel]))
            cy.append((ys[i] + ys[i + 1]) / 2 / h * 2 - 1)
            cx.append((xs[j] + xs[j + 1]) / 2 / w * 2 - 1)
    meds, lmeds = np.array(meds), np.array(lmeds)
    cx, cy = np.array(cx), np.array(cy)
    A = _poly_terms(cx, cy, degree)
    keep = np.ones(len(lmeds), bool)
    # start by dropping the brightest boxes (the target itself)
    keep &= lmeds <= np.percentile(lmeds, 80)
    for _ in range(8):
        coef, *_ = np.linalg.lstsq(A[keep], lmeds[keep], rcond=None)
        res = lmeds - A @ coef
        s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-12
        new = (res < 2.0 * s) & (res > -4.0 * s)
        if new.sum() < A.shape[1] * 2:
            break
        if np.array_equal(new, keep):
            break
        keep = new
    coefs = [np.linalg.lstsq(A[keep], meds[keep, c], rcond=None)[0] for c in range(3)]
    gy, gx = np.mgrid[0:h, 0:w]
    T = _poly_terms(gx / (w - 1) * 2 - 1, gy / (h - 1) * 2 - 1, degree)
    model = np.stack([T @ c for c in coefs], axis=-1).astype(np.float32)
    model = cv2.resize(model, (W, H), interpolation=cv2.INTER_CUBIC)
    samples = np.column_stack([(cx + 1) / 2 * W, (cy + 1) / 2 * H, keep])
    return model, samples


def sky_mask(L: np.ndarray, step: int = 2) -> np.ndarray:
    """Boolean mask (on L[::step, ::step]) of the darkest, plain-sky pixels.

    Uses the darkest quarter of the (smoothed) frame: for a galaxy that is
    ordinary sky, for a frame-filling nebula it is the dark gaps - never the
    nebula itself.
    """
    sub = L[::step, ::step]
    bl = gblur(sub, 6)
    lo, hi = np.percentile(bl, [1, 25])
    return (bl <= hi) & (bl >= lo)


def sky_level(Y: np.ndarray) -> float:
    """Brightness of the dark sky in an image (robust to big nebulae)."""
    m = sky_mask(Y)
    return float(np.median(Y[::2, ::2][m])) if m.sum() > 100 else float(np.median(Y))


def sky_noise(L: np.ndarray) -> float:
    """Per-pixel noise of the sky background (ignores extended signal)."""
    m = sky_mask(L)
    sub = L[::2, ::2]
    return robust_sigma(sub[m]) if m.sum() > 1000 else robust_sigma(sub)


def star_color_factors(img: np.ndarray, noise: float) -> np.ndarray:
    """White balance so that the average star is white (G2V-ish)."""
    L = lum(img)
    st = detect_stars(L, threshold=8, max_stars=600, saturation=float(np.percentile(L, 99.995)) * 0.95)
    g = st.good()
    if len(g) < 8:
        return np.ones(3, np.float32)
    r = int(np.clip(round(2.0 * g.median_fwhm()), 4, 12))
    H, W = L.shape
    sel = (g.x > r + 2) & (g.x < W - r - 3) & (g.y > r + 2) & (g.y < H - r - 3) & (g.flux > 30 * noise)
    xs = np.round(g.x[sel]).astype(int)
    ys = np.round(g.y[sel]).astype(int)
    if xs.size < 8:
        return np.ones(3, np.float32)
    offs = np.arange(-r - 2, r + 3)
    win = img[ys[:, None, None] + offs[None, :, None], xs[:, None, None] + offs[None, None, :]]  # N,k,k,3
    yy, xx = np.meshgrid(offs, offs, indexing="ij")
    rr = np.sqrt(xx ** 2 + yy ** 2)
    ap = rr <= r
    ann = rr > r + 0.5
    bgv = np.median(win[:, ann], axis=1)          # N,3
    flux = (win[:, ap] - bgv[:, None, :]).sum(axis=1)
    ok = (flux > 0).all(axis=1)
    if ok.sum() < 8:
        return np.ones(3, np.float32)
    f = flux[ok]
    rg = np.median(f[:, 0] / f[:, 1])
    bg = np.median(f[:, 2] / f[:, 1])
    fac = np.array([1 / rg, 1.0, 1 / bg], np.float32)
    fac = np.clip(fac, 0.25, 4.0)
    return fac / fac.mean()


def prepare_linear(stack: np.ndarray, coverage: np.ndarray | None, p: Params,
                   res: float = 1.0) -> Linear:
    box = crop_box(coverage, stack.shape) if p.crop else (0, stack.shape[0], 0, stack.shape[1])
    y0, y1, x0, x1 = box
    img = np.ascontiguousarray(stack[y0:y1, x0:x1], dtype=np.float32)
    model, _ = fit_background(img, int(p.gradient_degree))
    flat = np.median(model.reshape(-1, 3), axis=0).astype(np.float32)
    bgm = p.gradient * model + (1 - p.gradient) * flat
    img = img - bgm
    # refine: make the sky exactly zero in every channel
    m = sky_mask(lum(img))
    sub = img[::2, ::2]
    img -= np.median(sub[m], axis=0).astype(np.float32)
    noise = sky_noise(lum(img))
    wb = star_color_factors(img, noise)
    img *= wb
    noise = sky_noise(lum(img))
    m = sky_mask(lum(img))
    sub = img[::2, ::2]
    noise_c = np.array([robust_sigma(sub[..., c][m]) for c in range(3)], np.float32)
    noise_ref = noise_c
    if res > 1.01:
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(8, round(w / res)), max(8, round(h / res))),
                           interpolation=cv2.INTER_AREA)
        # a normal (debayered + interpolated) stack has its per-pixel noise softened
        # by interpolation; match that so the auto-stretch treats both alike
        small = gblur(small, 0.55)
        ms = sky_mask(lum(small))
        ss = small[::2, ::2]
        noise_ref = np.array([robust_sigma(ss[..., c][ms]) for c in range(3)], np.float32)
    return Linear(img.astype(np.float32), bgm.astype(np.float32), noise, wb, box, noise_c,
                  noise_ref)


# ---------------------------------------------------------------------------
# Stage 2: stars
# ---------------------------------------------------------------------------

@dataclass
class Stars:
    mask: np.ndarray        # (H, W) 0..1 soft mask
    starless: np.ndarray    # (H, W, 3) linear starless
    stars: StarList
    radii: np.ndarray
    smooth: np.ndarray | None = None   # starless without synthetic noise
    halo: np.ndarray | None = None     # (H, W) 0..1 zone around bright stars


def _fill_holes(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Fill masked pixels from their surroundings (multi-scale normalized convolution)."""
    known = (~hole).astype(np.float32)
    out = img.copy()
    acc = np.zeros_like(img)
    have = np.zeros(hole.shape, bool)
    work = img * known[..., None]
    for s in (1.5, 3, 6, 12, 24, 48, 96):
        num = gblur(work, s)
        den = gblur(known, s)
        ok = (den > 0.15) & hole & ~have
        if ok.any():
            acc[ok] = num[ok] / den[ok][:, None]
            have |= ok
        if have[hole].all():
            break
    rest = hole & ~have
    if rest.any():
        acc[rest] = np.median(img[~hole], axis=0)
    out[hole] = acc[hole]
    # smooth the filled area slightly so seams vanish
    sm = gblur(out, 1.0)
    out[hole] = sm[hole]
    return out


HALO_K = 0.6   # halo edge on the ray-averaged profile, in units of top-hat noise


def separate_stars(lin: Linear, p: Params) -> Stars:
    img = lin.img
    L = lum(img)
    H, W = L.shape
    noise = max(lin.noise, 1e-9)
    st = detect_stars(L, threshold=4.0, max_stars=6000, saturation=float(L.max()) * 0.9,
                      bg=np.zeros_like(L))
    fwhm = max(st.median_fwhm(), 1.5)
    # local background that follows nebulae / galaxies but not stars: opening
    Ls = gblur(L, 1.0)
    r_open = int(np.clip(round(2.5 * fwhm), 4, 15))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1))
    local = gblur(cv2.morphologyEx(Ls, cv2.MORPH_OPEN, ker), r_open / 2)
    tophat = Ls - local
    noise_s = max(robust_sigma(tophat[::2, ::2]), 1e-9)
    # keep point sources: they must stand out from the opened background
    xi = np.clip(np.round(st.x).astype(int), 0, W - 1)
    yi = np.clip(np.round(st.y).astype(int), 0, H - 1)
    th_peak = tophat[yi, xi]
    is_star = (th_peak > 5 * noise_s) & ((st.fwhm < 2.5 * fwhm) | st.saturated)
    # galaxy nuclei look star-like but belong to the galaxy: a point peak sitting
    # at the summit of a bright extended glow that carries a good part of its light
    big = gblur(local, 3 * fwhm)
    k = int(6 * fwhm) | 1
    summit = big >= cv2.dilate(big, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                              (2 * k + 1, 2 * k + 1))) - 1e-12
    summit = cv2.dilate(summit.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    glow_frac = local[yi, xi] / np.maximum(Ls[yi, xi], 1e-12)
    nucleus = (summit[yi, xi] & (glow_frac > 0.08) & (big[yi, xi] > 50 * noise_s)
               & ~st.saturated)
    is_star &= ~nucleus
    st = st.subset(np.nonzero(is_star)[0])
    th_peak = th_peak[is_star]
    n = len(st)
    if n:
        # Measure extents on the brightest channel so coloured halos (the
        # Seestar's blue fringe) end up inside the mask.
        Lm = gblur(img.max(axis=2), 1.0)
        tophat = Lm - gblur(cv2.morphologyEx(Lm, cv2.MORPH_OPEN, ker), r_open / 2)
        noise_s = max(robust_sigma(tophat[::2, ::2]), 1e-9)
        # big bright stars have halos wider than the small opening: use a
        # large-scale opening (computed at 1/4 resolution) for them
        big = st.saturated | (th_peak > 0.2 * float(th_peak.max()))
        tophat_big = tophat
        if big.any():
            f = 4 * max(1, int(round(fwhm / 4)))
            sm = cv2.resize(Lm, (W // f, H // f), interpolation=cv2.INTER_AREA)
            rb = int(np.clip(round(10 * fwhm / f), 4, 12))
            kb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rb + 1, 2 * rb + 1))
            lb = cv2.resize(gblur(cv2.morphologyEx(sm, cv2.MORPH_OPEN, kb), rb / 2), (W, H),
                            interpolation=cv2.INTER_LINEAR)
            tophat_big = Lm - lb
        # radius: walk outward along 16 rays until the star fades away
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        rmax = int(np.clip(20 * fwhm, 64, 160))
        rr = np.arange(1, rmax + 1, dtype=np.float32)
        px = st.x[:, None, None] + np.cos(ang)[None, :, None] * rr[None, None, :]
        py = st.y[:, None, None] + np.sin(ang)[None, :, None] * rr[None, None, :]
        px = np.clip(np.round(px).astype(int), 0, W - 1)
        py = np.clip(np.round(py).astype(int), 0, H - 1)
        prof = np.where(big[:, None, None], tophat_big[py, px], tophat[py, px])  # n,16,rmax
        below = prof < 2.0 * noise_s
        first = np.where(below.any(axis=2), below.argmax(axis=2), rmax)
        radius = np.median(first, axis=1).astype(np.float32) + 1.0
        # faint wide halos drown in per-pixel noise (especially when drizzled):
        # the mean over the 16 rays is 4x less noisy and shows where they end
        pm = prof.mean(axis=1)
        bm = pm < HALO_K * noise_s
        first_m = np.where(bm.any(axis=1), bm.argmax(axis=1), rmax).astype(np.float32) + 1.0
        halo_star = big | (th_peak > 300 * noise_s)      # only bright stars have such halos
        radius = np.where(halo_star, np.maximum(radius, first_m), radius)
        # cap with a PSF model (Moffat-ish wings) so nebulosity can't inflate it
        sig_psf = fwhm / 2.355
        cap = 2.5 * sig_psf * np.sqrt(2 * np.log(np.maximum(th_peak / (2 * noise_s), 1.5))) + 0.7 * fwhm
        cap = np.where(st.saturated, np.maximum(cap, 12 * fwhm), cap)
        # bright stars carry the S50's wide blue halo far beyond the PSF core:
        # let the measured extent (on the brightest channel) decide for them
        cap = np.where(halo_star & ~st.saturated, np.maximum(cap, 8 * fwhm), cap)
        radius = np.clip(radius, 0.8 * fwhm, cap)
        radius = radius * 1.15 * float(p.star_mask) + 0.5
    else:
        radius = np.zeros(0, np.float32)
        halo_star = np.zeros(0, bool)
    # zone around bright stars: whatever colour is left there in the starless
    # image is halo residue (the S50's blue fringe), not nebula or galaxy
    zone = np.zeros((H, W), np.uint8)
    for x, y, r in zip(st.x[halo_star], st.y[halo_star], radius[halo_star]):
        cv2.circle(zone, (int(round(x * 4)), int(round(y * 4))), int(round(r * 1.3 * 4)), 1, -1,
                   lineType=cv2.LINE_8, shift=2)
    halo = gblur(zone.astype(np.float32), max(1.0, fwhm))
    hard = np.zeros((H, W), np.uint8)
    for x, y, r in zip(st.x, st.y, radius):
        cv2.circle(hard, (int(round(x * 4)), int(round(y * 4))), int(round(r * 4)), 1, -1,
                   lineType=cv2.LINE_8, shift=2)
    hole = hard.astype(bool)
    mask = gblur(hard.astype(np.float32), max(0.8, fwhm * 0.35))
    mask = np.clip(np.maximum(mask, hard * 0.0) * 1.3, 0, 1)
    starless = _fill_holes(img, cv2.dilate(hard, np.ones((3, 3), np.uint8)).astype(bool))
    # matched noise in the filled holes so they don't look plastic
    smooth = img * (1 - mask[..., None]) + starless * mask[..., None]
    rng = np.random.default_rng(1)
    nc = lin.noise_c if lin.noise_c is not None else np.full(3, noise, np.float32)
    starless += (rng.standard_normal(img.shape).astype(np.float32) * nc.astype(np.float32)
                 * mask[..., None])
    starless = img * (1 - mask[..., None]) + starless * mask[..., None]
    return Stars(mask.astype(np.float32), starless.astype(np.float32), st, radius,
                 smooth.astype(np.float32), halo.astype(np.float32))


# ---------------------------------------------------------------------------
# Stage 3: render
# ---------------------------------------------------------------------------

def wb_factors(p: Params) -> np.ndarray:
    t, g = float(p.temperature), float(p.tint)
    f = np.array([1 + 0.25 * t, 1 - 0.25 * g, 1 - 0.25 * t], np.float32)
    f *= np.array([1 + 0.08 * g, 1, 1 + 0.08 * g], np.float32)
    return f / f.mean()


@dataclass
class StretchCurve:
    black: float
    white: float
    beta: float
    m: float

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.clip((x - self.black) / (self.white - self.black), 0, None)
        if self.beta > 1e-3:
            y = np.arcsinh(self.beta * x) / np.arcsinh(self.beta)
        else:
            y = x
        y = np.clip(y, 0, 1)
        m = self.m
        return ((m - 1) * y) / ((2 * m - 1) * y - m)


def make_curve(L: np.ndarray, noise: float, p: Params, scale: float = 1.0) -> StretchCurve:
    black = -2.5 * noise
    white = float(max(gblur(L, 2 * scale).max() * 1.02, noise * 50))
    # target brightness of the sky background (before final black point)
    target = 0.10 + 0.18 * float(p.stretch)
    x_bg = (0 - black) / (white - black)
    # full asinh stretch that would reach target on its own
    lo, hi = 1.0, 1e7
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if np.arcsinh(mid * x_bg) / np.arcsinh(mid) < target:
            lo = mid
        else:
            hi = mid
    beta_full = mid
    beta = float(beta_full ** (0.35 + 0.6 * float(p.highlights)))
    y = np.arcsinh(beta * x_bg) / np.arcsinh(beta)
    # midtones transfer to finish the job: MTF(y) = target
    y = float(np.clip(y, 1e-6, 0.999))
    m = y * (1 - target) / (y + target - 2 * y * target)
    return StretchCurve(black, white, beta, float(np.clip(m, 1e-5, 0.999)))


def stretch_rgb(img: np.ndarray, curve: StretchCurve) -> np.ndarray:
    """Colour preserving stretch: stretch luminance, keep RGB ratios."""
    Lx = lum(img)
    Ly = curve(Lx)
    xn = np.clip((img - curve.black) / (curve.white - curve.black), 0, None)
    Ln = np.maximum(lum(xn), 1e-7)
    out = xn * (Ly / Ln)[..., None]
    mx = out.max(axis=2)
    over = mx > 1
    if over.any():
        out[over] /= mx[over][:, None]
    # clipped star cores have no reliable colour: fade them to white
    hw = smoothstep(xn.max(axis=2), 0.6, 1.3)[..., None]
    out = out * (1 - hw) + Ly[..., None] * hw
    return np.clip(out, 0, 1).astype(np.float32)


def _denoise_lum(Y: np.ndarray, amount: float, sky: float, scale: float):
    sigY = robust_sigma((Y - gblur(Y, 6 * scale))[::2, ::2])
    h = float((0.8 + 2.2 * amount) * sigY * 65535)
    Y16 = (np.clip(Y, 0, 1) * 65535).astype(np.uint16)
    Yd = cv2.fastNlMeansDenoising(Y16, h=[max(h, 1.0)], templateWindowSize=7,
                                  searchWindowSize=21, normType=cv2.NORM_L1)
    Yd = Yd.astype(np.float32) / 65535
    # second, coarser pass for the faint sky blotches
    Ys = gblur(Yd, (1.0 + 2.0 * amount) * scale)
    sig = smoothstep(gblur(Y, 3 * scale), sky + 2 * sigY, sky + 0.25)
    m_fine = min(1.0, 0.4 + amount) * (1 - 0.45 * sig)
    m_coarse = amount * (1 - sig) ** 2 * 0.8
    Yo = Y + (Yd - Y) * m_fine
    Yo = Yo + (Ys - Yo) * m_coarse
    return Yo, sigY


def chroma_denoise(C: np.ndarray, snr: np.ndarray, amount: float, scale: float) -> np.ndarray:
    """SNR-adaptive colour smoothing.

    Colour can only be measured as well as the signal allows: the colour error of
    a pixel is ~1/SNR, and blurring by sigma reduces it by ~sigma. So each pixel
    gets the blur that brings its colour error down to a fixed level: faint
    galaxy arms and sky get heavy smoothing (no colour mottle), bright cores keep
    fine colour detail. ``snr`` is the per-native-pixel luminance SNR; sigmas
    are in native pixels times ``scale``.
    """
    # blur ~0.28/sigma noise reduction, saturation boost on top: aim for ~1 %
    # colour error at the default amount
    k = 8.0 + 70.0 * amount                        # native px of blur at SNR 1
    sig_t = k / np.maximum(snr, 1e-3)
    base = 0.6
    levels = [base * 2 ** i for i in range(7)]     # 0.6 .. 38 native px
    idx = np.clip(np.log2(np.maximum(sig_t, base) / base), 0, len(levels) - 1).astype(np.float32)
    out = np.zeros_like(C)
    for i, sg in enumerate(levels):
        w = np.clip(1 - np.abs(idx - i), 0, 1)
        if not w.any():
            continue
        out += gblur_fast(C, sg * scale) * w[..., None]
    return out


def denoise(img: np.ndarray, amount: float, sky: float, scale: float = 1.0,
            snr: np.ndarray | None = None) -> np.ndarray:
    """Non-local-means luminance + chroma smoothing, strongest in the dark sky."""
    if amount <= 0:
        return img
    Y = lum(img)
    C = img - Y[..., None]
    if scale > 1.3:
        # Drizzled image: denoise at native sensor scale (where the stack has the
        # same per-pixel SNR as a normal one), then add back only the finer
        # detail that clearly rises above the noise.
        h0, w0 = Y.shape
        Yn = cv2.resize(Y, (max(16, round(w0 / scale)), max(16, round(h0 / scale))),
                        interpolation=cv2.INTER_AREA)
        Yon, sigY = _denoise_lum(Yn, amount, sky, 1.0)
        up = lambda a: cv2.resize(a, (w0, h0), interpolation=cv2.INTER_CUBIC)
        # real fine structure spans several pixels; lone noise spikes do not
        R = cv2.medianBlur((Y - up(Yn)).astype(np.float32), 3)
        k = (2.0 + amount) * robust_sigma(R[::3, ::3])
        Yo = up(Yon) + np.sign(R) * np.maximum(np.abs(R) - k, 0)
    else:
        Yo, sigY = _denoise_lum(Y, amount, sky, scale)
    sig = smoothstep(gblur(Y, 3 * scale), sky + 2 * sigY, sky + 0.25)
    # chroma: colour noise is low-frequency-tolerant -> blur, heavier where faint
    if snr is not None:
        return np.clip(Yo[..., None] + chroma_denoise(C, snr, amount, scale), 0, 1).astype(np.float32)
    C1 = gblur(C, (1.0 + 2.5 * amount) * scale)
    C2 = gblur(C, (2.0 + 8.0 * amount) * scale)
    Co = C1 + (C2 - C1) * ((1 - sig) * amount)[..., None]
    return np.clip(Yo[..., None] + Co, 0, 1).astype(np.float32)


def neutralize_sky(img: np.ndarray) -> np.ndarray:
    """Shift channels so the sky background is exactly grey."""
    Y = lum(img)
    m = sky_mask(Y)
    if m.sum() < 500:
        return img
    med = np.median(img[::2, ::2][m], axis=0)
    return np.clip(img - (med - med.mean()), 0, 1).astype(np.float32)


def fix_halos(t: np.ndarray, amount: float, scale: float = 1.0) -> np.ndarray:
    """Neutralise the coloured fringe around stars in the star layer.

    Halos are the parts of a star that are faint relative to its own core:
    there blue (and violet) is pulled down towards green and the colour is
    muted.  Star cores keep their natural colour.
    """
    if amount <= 0:
        return t
    Lc = lum(t)
    k = max(3, int(round(9 * scale)) | 1)
    k2 = max(3, int(round(25 * scale)) | 1)
    core = np.maximum(cv2.dilate(Lc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))),
                      cv2.dilate(Lc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))) * 0.85)
    ratio = Lc / np.maximum(core, 1e-4)
    w = 1 - smoothstep(ratio, 0.45, 1.0)          # 1 in the halo, 0 in the core
    out = t.copy()
    g = t[..., 1]
    # in the halo neither blue nor red may exceed green (no violet/magenta fringe)
    capb = g * (1.0 + 0.6 * (1 - w))
    out[..., 2] = t[..., 2] - (t[..., 2] - np.minimum(t[..., 2], capb)) * amount
    capr = g * (1.0 + 0.8 * (1 - w))
    out[..., 0] = t[..., 0] - (t[..., 0] - np.minimum(t[..., 0], capr)) * amount
    # the excess was halo light, not star light: let it go, and mute what's left
    L1 = lum(out)[..., None]
    out = L1 + (out - L1) * (1 - 0.6 * amount * w)[..., None]
    return np.clip(out, 0, 1).astype(np.float32)


def integrate_star_colour(t: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Give each star one colour: its integrated colour, spread over its profile.

    The S50's optics focus green tighter than red/blue, so the colour of a star
    changes across its profile (magenta rings around white cores). Replacing the
    per-pixel colour ratio by the locally integrated one keeps true star colours
    and removes those rings.
    """
    L = lum(t)
    sg = 1.6 * scale
    ratio = gblur(t, sg) / np.maximum(gblur(L, sg), 1e-6)[..., None]
    out = L[..., None] * ratio
    m = out.max(axis=2, keepdims=True)
    out = np.where(m > 1, out / np.maximum(m, 1e-6), out)
    return out.astype(np.float32)


def neutralize_stars(t: np.ndarray) -> np.ndarray:
    """Make the intensity-weighted average star white.

    Different PSF widths per colour (common with small refractors) tint every
    star's wings; total-flux calibration can't see that, this does.
    """
    L = lum(t)
    m = L > 0.04
    if m.sum() < 200:
        return t
    w = L[m]
    avg = (t[m] * w[:, None]).sum(axis=0) / w.sum()
    f = np.clip(avg.mean() / np.maximum(avg, 1e-6), 0.5, 2.0).astype(np.float32)
    # leave (white) saturated cores alone
    keep = smoothstep(L, 0.75, 0.97)[..., None]
    out = t * (f + (1 - f) * keep)
    mx = out.max(axis=2)
    over = mx > 1
    if over.any():
        out[over] /= mx[over][:, None]
    return out.astype(np.float32)


def compress_highlights(img: np.ndarray, amount: float, scale: float = 1.0) -> np.ndarray:
    """HDR-style: compress broad bright regions (galaxy cores) but keep their detail."""
    if amount <= 0:
        return img
    Y = lum(img)
    low = gblur(Y, 20 * scale)
    knee = 0.5
    over = np.maximum(low - knee, 0)
    c = 0.6 * amount
    low_c = np.where(low > knee, knee + over * (1 - c) / (1 + c * over / (1 - knee)), low)
    Yn = np.clip(Y + (low_c - low), 0, 1)
    return np.clip(img * ((Yn + 1e-4) / (Y + 1e-4))[..., None], 0, 1).astype(np.float32)


def apply_detail(img: np.ndarray, sky: float, detail: float, sharpen: float, scale: float = 1.0):
    if detail <= 0 and sharpen <= 0:
        return img
    L = lum(img)
    sig = smoothstep(gblur(L, 3 * scale), sky + 0.02, sky + 0.25)
    Ln = L.copy()
    if detail > 0:
        for r, a in ((6, 0.45), (18, 0.40), (48, 0.30)):
            bl = gblur(L, r * scale)
            Ln += detail * a * (L - bl) * sig
    if sharpen > 0:
        bl = gblur(L, 1.2 * scale)
        Ln += sharpen * 1.2 * (L - bl) * sig
    Ln = np.clip(Ln, 0, 1)
    ratio = (Ln + 1e-4) / (L + 1e-4)
    return np.clip(img * ratio[..., None], 0, 1)


def saturate(img: np.ndarray, amount: float, sky: float | None = None) -> np.ndarray:
    L = lum(img)[..., None]
    if sky is not None:
        w = smoothstep(gblur(L[..., 0], 2), sky, sky + 0.2)[..., None]
        a = 1 + (amount - 1) * (0.25 + 0.75 * w)
    else:
        a = amount
    return np.clip(L + (img - L) * a, 0, 1)


def scnr(img: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    g = img[..., 1]
    ng = np.minimum(g, (img[..., 0] + img[..., 2]) / 2)
    out = img.copy()
    out[..., 1] = g * (1 - amount) + ng * amount
    return out


def screen(a, b):
    return 1 - (1 - a) * (1 - b)


def unscreen(full, base):
    return np.clip(1 - (1 - full) / np.maximum(1 - base, 1e-4), 0, 1)


VIEWS = ("Final", "Starless", "Stars only", "Star mask", "Linear (auto-stretch)", "Background model")


def render(lin: Linear, stars: Stars, p: Params, view: str = "Final", scale: float = 1.0) -> np.ndarray:
    """Return an RGB float image in [0, 1]."""
    wb = wb_factors(p)
    full = lin.img * wb
    sl = stars.starless * wb
    noise = lin.noise
    if view == "Star mask":
        return np.repeat(stars.mask[..., None], 3, axis=2)
    if view == "Background model":
        bg = lin.background
        lo, hi = np.percentile(bg, [0.5, 99.5])
        return np.clip((bg - lo) / max(hi - lo, 1e-9), 0, 1)
    nc = lin.noise_c if lin.noise_c is not None else np.full(3, noise, np.float32)
    nref = lin.noise_ref if lin.noise_ref is not None else nc
    curve = make_curve(lum(sl), float(np.mean(nref * wb)), p, scale)
    if view == "Linear (auto-stretch)":
        return stretch_rgb(full, curve)

    s_raw = stretch_rgb(sl, curve)
    f_raw = stretch_rgb(full, curve)
    base = stretch_rgb(stars.smooth * wb, curve) if stars.smooth is not None else s_raw
    star_layer = unscreen(f_raw, base)
    # remove the sky noise that leaks into the star layer inside the mask
    Ls = lum(s_raw)
    tau = 2.0 * robust_sigma((Ls - gblur(Ls, 4 * scale))[::2, ::2])
    Lt = lum(star_layer)
    star_layer = star_layer * (np.maximum(Lt - tau, 0) / np.maximum(Lt, 1e-6))[..., None]
    star_layer *= stars.mask[..., None] ** 0.5

    # --- starless: the nebula / galaxy ---
    s = neutralize_sky(s_raw)
    sky = sky_level(lum(s))
    # luminance SNR per native pixel (linear starless signal / native noise)
    n_lum = float(lin.noise)
    if lin.noise_ref is not None and lin.noise_c is not None:
        n_lum *= float(np.mean(lin.noise_ref) / max(np.mean(lin.noise_c), 1e-12))
    snr = gblur(lum(sl), 1.0 * scale) / max(n_lum * float(np.mean(wb)), 1e-12)
    s = denoise(s, float(p.denoise), sky, scale, snr)
    s = compress_highlights(s, float(p.highlights), scale)
    s = apply_detail(s, sky, float(p.detail), float(p.sharpen), scale)
    s = scnr(s, float(p.scnr))
    s = saturate(s, float(p.saturation), sky)
    if stars.halo is not None and float(p.halo_fix) > 0:
        # blue halo residue around bright stars: pull blue down to the other
        # channels there (red nebulae and yellow galaxy light are untouched)
        # Compare with the local background colour around the zone, so a blue
        # sky or blue galaxy arm is left alone: only *excess* blue is removed.
        z = np.clip(stars.halo * float(p.halo_fix) * 1.2, 0, 1)
        if z.max() > 0.01:
            out_w = (1 - np.clip(stars.halo * 2, 0, 1)).astype(np.float32)
            sg = 25 * scale
            bg = gblur_fast(s * out_w[..., None], sg) / np.maximum(gblur_fast(out_w, sg), 1e-3)[..., None]
            d = s - bg
            excess = d[..., 2] - np.maximum(np.maximum(d[..., 0], d[..., 1]), 0)
            s = s.copy()
            s[..., 2] -= z * np.maximum(excess, 0)
    # black point: darken the sky while keeping faint signal
    bp = float(p.black) * 0.85 * sky
    s = np.clip((s - bp) / (1 - bp), 0, 1)
    # gentle shoulder to keep cores from clipping hard
    s = 1 - (1 - s) ** 1.0
    if view == "Starless":
        return s.astype(np.float32)

    # --- stars ---
    t = neutralize_stars(fix_halos(integrate_star_colour(star_layer, scale), float(p.halo_fix), scale))
    red = float(p.star_reduction)
    if red > 0:
        k = max(3, int(round(3 * scale)) | 1)
        er = cv2.erode(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        t = t * (1 - 0.5 * red) + er * (0.5 * red)
        t = np.power(t, 1 + 1.2 * red)
    t = saturate(t, float(p.star_saturation))
    t = np.clip(t * float(p.star_intensity), 0, 1)
    if view == "Stars only":
        return t.astype(np.float32)
    return np.clip(screen(s, t), 0, 1).astype(np.float32)


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def to_uint16(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 65535 + 0.5).astype(np.uint16)


def save_image(path: str, img: np.ndarray) -> None:
    ext = path.lower().rsplit(".", 1)[-1]
    bgr = cv2.cvtColor(np.ascontiguousarray(img, dtype=np.float32), cv2.COLOR_RGB2BGR)
    if ext in ("tif", "tiff", "png"):
        data = to_uint16(bgr)
        ok, buf = cv2.imencode("." + ext, data)
    else:
        ok, buf = cv2.imencode(".jpg", to_uint8(bgr), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise IOError(f"Could not encode {path}")
    with open(path, "wb") as fh:   # handles non-ASCII paths on Windows
        fh.write(buf.tobytes())


class Processor:
    """Caches pipeline stages so interactive changes are fast."""

    def __init__(self, stack: np.ndarray, coverage: np.ndarray | None = None, meta: dict | None = None):
        self.stack = stack
        self.coverage = coverage
        self.meta = meta or {}
        # spatial scale relative to a native Seestar stack (drizzled stacks are larger),
        # so blur radii etc. give the same look at any resolution
        try:
            self.res = float(np.clip(float(self.meta.get("DRIZZLE") or 1.0), 1.0, 4.0))
        except (TypeError, ValueError):
            self.res = 1.0
        self._lin_key = None
        self._lin: Linear | None = None
        self._stars_key = None
        self._stars: Stars | None = None
        self._lock = threading.RLock()   # preview and export may run concurrently

    def linear(self, p: Params) -> Linear:
        with self._lock:
            key = (p.gradient, p.gradient_degree, p.crop)
            if key != self._lin_key:
                self._lin = prepare_linear(self.stack, self.coverage, p, self.res)
                self._lin_key = key
                self._stars_key = None
            return self._lin

    def stars(self, p: Params) -> Stars:
        with self._lock:
            lin = self.linear(p)
            key = (self._lin_key, p.star_mask)
            if key != self._stars_key:
                self._stars = separate_stars(lin, p)
                self._stars_key = key
            return self._stars

    def needs_heavy(self, p: Params) -> bool:
        key = (p.gradient, p.gradient_degree, p.crop)
        return key != self._lin_key or (key, p.star_mask) != self._stars_key

    def preview_scales(self) -> list[float]:
        h, w = self.stack.shape[:2]
        s = 1.0
        while h * w * s * s > 1.6e6:
            s *= 0.5
        return [s, 1.0] if s < 1.0 else [1.0]

    def _scaled(self, p: Params, scale: float):
        with self._lock:
            return self._scaled_locked(p, scale)

    def _scaled_locked(self, p: Params, scale: float):
        lin, st = self.linear(p), self.stars(p)
        if scale >= 1.0:
            return lin, st
        key = (self._stars_key, scale)
        if getattr(self, "_small_key", None) != key:
            h, w = lin.img.shape[:2]
            size = (max(1, int(w * scale)), max(1, int(h * scale)))
            rs = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_AREA)
            self._small = (dataclasses.replace(lin, img=rs(lin.img), background=rs(lin.background)),
                           dataclasses.replace(
                               st, mask=rs(st.mask), starless=rs(st.starless),
                               smooth=rs(st.smooth) if st.smooth is not None else None,
                               halo=rs(st.halo) if st.halo is not None else None))
            self._small_key = key
        return self._small

    def render(self, p: Params, view: str = "Final", scale: float = 1.0) -> np.ndarray:
        lin, st = self._scaled(p, scale)
        return render(lin, st, p, view, scale * self.res)

    def auto_params(self) -> Params:
        """Sensible defaults adapted to the image (galaxy vs. large nebula)."""
        p = Params()
        lin = self.linear(p)
        L = lum(lin.img)
        # fraction of the frame that carries extended signal (nebulosity)
        sm = gblur(L, 4 * self.res)
        if lin.noise_ref is not None and lin.noise_c is not None:
            thr = lin.noise * float(np.mean(lin.noise_ref) / max(np.mean(lin.noise_c), 1e-12))
        else:
            thr = lin.noise
        frac = float((sm > thr).mean())
        self.field_type = "nebula" if frac > 0.45 else "galaxy / sparse field"
        if frac > 0.45:
            # frame-filling nebula: richer colour and structure, gentler gradients
            p.gradient = 0.85
            p.saturation = 2.1
            p.detail = 0.6
            p.stretch = 0.55
            p.star_intensity = 0.75
            p.star_reduction = 0.5
        else:
            # galaxy: keep the bulge brighter than the disk (natural fall-off) and
            # don't drag the faint outer disk up to the level of the arms
            p.highlights = 0.3
            p.stretch = 0.35
            # the star field is part of a galaxy picture: shrink stars less
            p.star_intensity = 1.0
            p.star_reduction = 0.2
        return p
