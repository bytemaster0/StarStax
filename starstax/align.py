"""Star-pattern registration (rotation + translation + scale).

The Seestar is an alt-az mount, so frames rotate over a session and between
nights.  We match rotation/scale invariant star triangles between a frame and
the reference, then fit a similarity transform with RANSAC and refine it using
every star that lines up.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Triangles:
    pts: np.ndarray        # (N, 2)
    inv: np.ndarray        # (T, 2) invariants
    verts: np.ndarray      # (T, 3) vertex indices in canonical order
    tree: cKDTree | None


def build_triangles(pts: np.ndarray, n_bright: int = 40, k: int = 6) -> Triangles:
    pts = np.asarray(pts, np.float64)[:n_bright]
    n = len(pts)
    if n < 4:
        return Triangles(pts, np.zeros((0, 2)), np.zeros((0, 3), int), None)
    kk = min(k + 1, n)
    _, idx = cKDTree(pts).query(pts, kk)
    tris = set()
    for row in idx:
        for c in combinations(sorted(row), 3):
            tris.add(c)
    tris = np.array(sorted(tris), dtype=int)
    p = pts[tris]
    d12 = np.linalg.norm(p[:, 1] - p[:, 2], axis=1)
    d02 = np.linalg.norm(p[:, 0] - p[:, 2], axis=1)
    d01 = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    sides = np.column_stack([d12, d02, d01])           # side opposite vertex i
    order = np.argsort(-sides, axis=1)
    s = np.take_along_axis(sides, order, axis=1)
    verts = np.take_along_axis(tris, order, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.column_stack([s[:, 1] / s[:, 0], s[:, 2] / s[:, 1]])
        # reject degenerate / ambiguous triangles
        good = (s[:, 2] > 8) & (s[:, 0] - s[:, 1] > 0.02 * s[:, 0]) & (s[:, 1] - s[:, 2] > 0.02 * s[:, 1])
    inv, verts = inv[good], verts[good]
    return Triangles(pts, inv, verts, cKDTree(inv) if len(inv) else None)


@dataclass
class AlignResult:
    ok: bool
    matrix: np.ndarray          # 2x3, maps frame coords -> reference coords
    n_matches: int = 0
    rms: float = 0.0
    flux_ratio: float = 1.0     # frame star flux / reference star flux
    message: str = ""


def _similarity_lsq(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    return M


def align(ref: Triangles, ref_flux: np.ndarray, frame_pts: np.ndarray, frame_flux: np.ndarray,
          tol: float = 1.5) -> AlignResult:
    ident = np.eye(2, 3)
    tri = build_triangles(frame_pts)
    if ref.tree is None or tri.tree is None or len(tri.inv) == 0:
        return AlignResult(False, ident, message="too few stars")
    d, j = ref.tree.query(tri.inv, k=1, distance_upper_bound=0.01)
    hit = np.isfinite(d)
    if hit.sum() < 3:
        return AlignResult(False, ident, message="no pattern match")
    src = tri.pts[tri.verts[hit]].reshape(-1, 2).astype(np.float32)
    dst = ref.pts[ref.verts[j[hit]]].reshape(-1, 2).astype(np.float32)
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                                         maxIters=4000, confidence=0.999, refineIters=10)
    if M is None or inl is None or inl.sum() < 6:
        return AlignResult(False, ident, message="RANSAC failed")

    # Refine with all stars (not just the bright pattern stars)
    fp = np.asarray(frame_pts, np.float64)
    ref_all = ref.all_pts if hasattr(ref, "all_pts") else ref.pts
    tree = cKDTree(ref_all)
    pairs_f = pairs_r = None
    for t in (3.0, tol, tol):
        proj = fp @ M[:, :2].T + M[:, 2]
        dist, jj = tree.query(proj, k=1, distance_upper_bound=t)
        m = np.isfinite(dist)
        if m.sum() < 6:
            break
        # enforce one-to-one
        _, first = np.unique(jj[m], return_index=True)
        sel = np.nonzero(m)[0][first]
        pairs_f, pairs_r = sel, jj[sel]
        M2 = _similarity_lsq(fp[pairs_f].astype(np.float32), ref_all[pairs_r].astype(np.float32))
        if M2 is None:
            break
        M = M2
    if pairs_f is None or len(pairs_f) < 6:
        return AlignResult(False, ident, message="refinement failed")
    proj = fp[pairs_f] @ M[:, :2].T + M[:, 2]
    res = np.linalg.norm(proj - ref_all[pairs_r], axis=1)
    rms = float(np.sqrt(np.mean(res ** 2)))
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    if not (0.97 < scale < 1.03):
        return AlignResult(False, ident, message=f"bad scale {scale:.3f}")
    ff = np.asarray(frame_flux)[pairs_f]
    rf = np.asarray(ref_flux)[pairs_r]
    good = (ff > 0) & (rf > 0)
    ratio = float(np.median(ff[good] / rf[good])) if good.sum() >= 3 else 1.0
    return AlignResult(True, M.astype(np.float64), int(len(pairs_f)), rms, ratio, "ok")


def make_reference(pts: np.ndarray) -> Triangles:
    t = build_triangles(pts)
    t.all_pts = np.asarray(pts, np.float64)  # type: ignore[attr-defined]
    return t


def scale_matrix(M: np.ndarray, factor: float) -> np.ndarray:
    """Convert a transform measured on a binned image to full resolution.

    Binned pixel b covers full-res pixels ``factor*b .. factor*b + factor-1``;
    centres relate as ``full = factor*b + (factor-1)/2``.
    """
    A = M[:, :2]
    t = M[:, 2]
    c = (factor - 1) / 2.0
    out = np.zeros((2, 3))
    out[:, :2] = A
    out[:, 2] = factor * t + c * (1 - A.sum(axis=1))
    return out
