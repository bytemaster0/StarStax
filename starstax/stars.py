"""Star detection and measurement.

All functions work on 2-D float32 images.  Heavy lifting is done with OpenCV
(which releases the GIL) so these functions scale well across threads.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree


def mad_std(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 0.0
    med = np.median(a)
    return float(1.4826 * np.median(np.abs(a - med)))


def robust_sigma(a: np.ndarray, iters: int = 5, k: float = 3.0) -> float:
    """Sigma-clipped MAD standard deviation (background-dominated data)."""
    a = np.asarray(a, dtype=np.float32).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 0.0
    med = float(np.median(a))
    s = float(1.4826 * np.median(np.abs(a - med)))
    for _ in range(iters):
        sel = a[np.abs(a - med) < k * max(s, 1e-12)]
        if sel.size < 50:
            break
        med = float(np.median(sel))
        s_new = float(1.4826 * np.median(np.abs(sel - med)))
        if abs(s_new - s) < 1e-3 * s:
            s = s_new
            break
        s = s_new
    return s


def background_mesh(img: np.ndarray, tile: int = 32) -> np.ndarray:
    """Smooth background estimate from a mesh of tile medians."""
    h, w = img.shape
    th, tw = max(1, h // tile), max(1, w // tile)
    crop = img[:th * tile, :tw * tile]
    tiles = crop.reshape(th, tile, tw, tile).transpose(0, 2, 1, 3).reshape(th, tw, -1)
    # Lower-half median is robust against stars and small objects in a tile.
    med = np.percentile(tiles[..., ::3], 40, axis=2).astype(np.float32)
    if th >= 3 and tw >= 3:
        med = cv2.medianBlur(med, 3)
    bg = cv2.resize(med, (tw * tile, th * tile), interpolation=cv2.INTER_LINEAR)
    if bg.shape != img.shape:
        bg = cv2.copyMakeBorder(bg, 0, h - bg.shape[0], 0, w - bg.shape[1], cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(bg, (0, 0), tile / 2)


def noise_sigma(img: np.ndarray) -> float:
    """Gaussian noise estimate from the first B3-spline wavelet layer (Starck)."""
    k = np.array([1, 4, 6, 4, 1], np.float32) / 16
    sm = cv2.sepFilter2D(img, -1, k, k, borderType=cv2.BORDER_REFLECT)
    w1 = (img - sm)[::2, ::2]
    return float(np.median(np.abs(w1)) / 0.6745 / 0.8908)


@dataclass
class StarList:
    x: np.ndarray
    y: np.ndarray
    flux: np.ndarray
    peak: np.ndarray       # background-subtracted peak
    fwhm: np.ndarray
    ellip: np.ndarray
    saturated: np.ndarray  # bool
    noise: float = 0.0
    background: float = 0.0

    def __len__(self) -> int:
        return int(self.x.size)

    def xy(self) -> np.ndarray:
        return np.column_stack([self.x, self.y]).astype(np.float64)

    def subset(self, idx) -> "StarList":
        return StarList(self.x[idx], self.y[idx], self.flux[idx], self.peak[idx],
                        self.fwhm[idx], self.ellip[idx], self.saturated[idx],
                        self.noise, self.background)

    def good(self) -> "StarList":
        """Unsaturated, round, point-like stars."""
        if len(self) == 0:
            return self
        med = np.median(self.fwhm)
        m = (~self.saturated) & (self.ellip < 0.5) & (self.fwhm < 2.5 * med) & (self.fwhm > 0.6)
        return self.subset(np.nonzero(m)[0])

    def median_fwhm(self) -> float:
        g = self.good()
        src = g if len(g) >= 5 else self
        return float(np.median(src.fwhm[:100])) if len(src) else 0.0

    def median_ellip(self) -> float:
        g = self.good()
        return float(np.median(g.ellip[:100])) if len(g) else 1.0


def detect_stars(img: np.ndarray, threshold: float = 5.0, max_stars: int = 800,
                 saturation: float | None = None, radius: int = 4,
                 bg: np.ndarray | None = None) -> StarList:
    """Find stars in a 2-D image.

    threshold: detection level in units of (smoothed) background noise.
    saturation: absolute level above which a pixel is considered clipped.
    """
    img = np.ascontiguousarray(img, dtype=np.float32)
    h, w = img.shape
    if bg is None:
        bg = background_mesh(img)
    sub = img - bg
    noise = noise_sigma(sub)
    sm = cv2.GaussianBlur(sub, (0, 0), 1.0)
    noise_sm = max(mad_std(sm[::3, ::3]), noise * 0.2, 1e-12)
    dil = cv2.dilate(sm, np.ones((5, 5), np.uint8))
    r = radius
    peaks = (sm >= dil) & (sm > threshold * noise_sm)
    peaks[:r + 1, :] = False
    peaks[-r - 1:, :] = False
    peaks[:, :r + 1] = False
    peaks[:, -r - 1:] = False
    ys, xs = np.nonzero(peaks)
    empty = StarList(*(np.zeros(0, np.float32) for _ in range(6)),
                     np.zeros(0, bool), noise, float(np.median(bg)))
    if ys.size == 0:
        return empty
    # keep brightest candidates only (plateaus on saturated stars produce many)
    order = np.argsort(-sm[ys, xs])[: max_stars * 4]
    ys, xs = ys[order], xs[order]
    # de-duplicate peaks closer than r pixels (keep the brighter = earlier)
    if ys.size > 1:
        tree = cKDTree(np.column_stack([xs, ys]))
        pairs = tree.query_pairs(r + 0.5, output_type="ndarray")
        if pairs.size:
            drop = np.zeros(ys.size, bool)
            drop[np.maximum(pairs[:, 0], pairs[:, 1])] = True
            ys, xs = ys[~drop], xs[~drop]

    offs = np.arange(-r, r + 1)
    win = sub[ys[:, None, None] + offs[None, :, None], xs[:, None, None] + offs[None, None, :]]
    raw_win = img[ys[:, None, None] + offs[None, :, None], xs[:, None, None] + offs[None, None, :]]
    ring = np.concatenate([win[:, 0, :], win[:, -1, :], win[:, 1:-1, 0], win[:, 1:-1, -1]], axis=1)
    lb = np.median(ring, axis=1)
    wv = win - lb[:, None, None]
    wv = np.where(wv > 1.5 * noise, wv, 0.0).astype(np.float32)
    flux = wv.sum(axis=(1, 2))
    ok = flux > 0
    flux_s = np.where(ok, flux, 1.0)
    dx = offs[None, None, :].astype(np.float32)
    dy = offs[None, :, None].astype(np.float32)
    cx = (wv * dx).sum(axis=(1, 2)) / flux_s
    cy = (wv * dy).sum(axis=(1, 2)) / flux_s
    ddx = dx - cx[:, None, None]
    ddy = dy - cy[:, None, None]
    mxx = (wv * ddx * ddx).sum(axis=(1, 2)) / flux_s
    myy = (wv * ddy * ddy).sum(axis=(1, 2)) / flux_s
    mxy = (wv * ddx * ddy).sum(axis=(1, 2)) / flux_s
    tr = mxx + myy
    det_term = np.sqrt(np.maximum(((mxx - myy) / 2) ** 2 + mxy ** 2, 0))
    l1 = tr / 2 + det_term
    l2 = np.maximum(tr / 2 - det_term, 1e-6)
    ellip = 1 - np.sqrt(l2 / np.maximum(l1, 1e-6))
    fwhm = 2.3548 * np.sqrt(np.maximum(tr / 2, 0))
    peak = wv[:, r, r]
    # hot-pixel / cosmic rejection: the centre pixel carries most of the flux
    centre_frac = peak / flux_s
    if saturation is not None:
        sat = raw_win.max(axis=(1, 2)) >= saturation
    else:
        sat = np.zeros(ys.size, bool)
    keep = ok & (fwhm > 0.7) & ((centre_frac < 0.6) | sat) & (np.abs(cx) < r) & (np.abs(cy) < r)
    idx = np.nonzero(keep)[0]
    if idx.size == 0:
        return empty
    order = idx[np.argsort(-flux[idx])][:max_stars]
    return StarList(
        x=(xs[order] + cx[order]).astype(np.float32),
        y=(ys[order] + cy[order]).astype(np.float32),
        flux=flux[order].astype(np.float32),
        peak=peak[order].astype(np.float32),
        fwhm=fwhm[order].astype(np.float32),
        ellip=ellip[order].astype(np.float32),
        saturated=sat[order],
        noise=noise,
        background=float(np.median(bg)),
    )
