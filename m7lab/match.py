"""Star matching between a frame and the reference frame.

1. Coarse translation: FFT cross-correlation of rendered star-point images (brightest stars,
   Gaussian-blurred, binned).
2. Nearest-neighbour matching after applying the coarse shift (mutual nearest, radius r).
3. RANSAC outlier rejection with a similarity transform (2-point hypotheses, vectorised),
   then least-squares similarity and affine fits on the inliers.

Transforms map reference coordinates to current-frame coordinates and are expressed about the
image centre, so (tx, ty) is the displacement of the image centre.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


@dataclass
class MatchResult:
    ref_idx: np.ndarray       # indices into the reference star list
    cur_idx: np.ndarray       # indices into the current star list
    inlier: np.ndarray        # bool per pair
    coarse: tuple[float, float]
    corr_ratio: float         # correlation peak / next-highest peak (confidence)
    sim: dict                 # tx, ty, rot_deg, scale, rms_px
    affine: dict              # a, b, c, d, tx, ty, rms_px


def _render(xy: np.ndarray, w: np.ndarray, shape: tuple[int, int], b: int) -> np.ndarray:
    hb, wb = shape[0] // b + 1, shape[1] // b + 1
    img = np.zeros((hb, wb), np.float32)
    ix = np.clip((xy[:, 0] / b).astype(int), 0, wb - 1)
    iy = np.clip((xy[:, 1] / b).astype(int), 0, hb - 1)
    np.add.at(img, (iy, ix), w.astype(np.float32))
    return ndimage.gaussian_filter(img, 1.0)


def coarse_shift(ref_xy, ref_flux, cur_xy, cur_flux, shape, b: int = 2, nmax: int = 300):
    """Integer-bin translation d such that cur ~ ref + d, and a peak-confidence ratio."""
    ri = np.argsort(-ref_flux)[:nmax]
    ci = np.argsort(-cur_flux)[:nmax]
    a = _render(ref_xy[ri], np.log1p(np.clip(ref_flux[ri], 0, None)), shape, b)
    c = _render(cur_xy[ci], np.log1p(np.clip(cur_flux[ci], 0, None)), shape, b)
    # zero-pad to avoid wrap-around ambiguity for large shifts
    ph, pw = 2 * a.shape[0], 2 * a.shape[1]
    fa = np.fft.rfft2(a, s=(ph, pw))
    fc = np.fft.rfft2(c, s=(ph, pw))
    cc = np.fft.irfft2(fc * np.conj(fa), s=(ph, pw))
    k = np.unravel_index(np.argmax(cc), cc.shape)
    peak = cc[k]
    dy = k[0] if k[0] < ph // 2 else k[0] - ph
    dx = k[1] if k[1] < pw // 2 else k[1] - pw
    cc2 = cc.copy()
    y0, x0 = k
    cc2[max(0, y0 - 3):y0 + 4, max(0, x0 - 3):x0 + 4] = -np.inf
    second = np.max(cc2)
    ratio = float(peak / second) if second > 0 else float("inf")
    return float(dx * b), float(dy * b), ratio


def mutual_nn(pred: np.ndarray, cur: np.ndarray, radius: float):
    if len(pred) == 0 or len(cur) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    t_cur = cKDTree(cur)
    d1, j = t_cur.query(pred, distance_upper_bound=radius)
    t_pred = cKDTree(pred)
    _, i_back = t_pred.query(cur, distance_upper_bound=radius)
    i = np.arange(len(pred))
    ok = np.isfinite(d1)
    i, j = i[ok], j[ok]
    mutual = i_back[j] == i
    return i[mutual], j[mutual]


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[complex, complex]:
    """Least-squares dst = a*src + b in complex form (a = s*exp(i*theta))."""
    zs = src[:, 0] + 1j * src[:, 1]
    zd = dst[:, 0] + 1j * dst[:, 1]
    ms, md = zs.mean(), zd.mean()
    a = np.sum(np.conj(zs - ms) * (zd - md)) / np.sum(np.abs(zs - ms) ** 2)
    return a, md - a * ms


def ransac_similarity(src, dst, thr: float, trials: int, rng: np.random.Generator):
    n = len(src)
    if n < 3:
        return np.ones(n, bool)
    zs = src[:, 0] + 1j * src[:, 1]
    zd = dst[:, 0] + 1j * dst[:, 1]
    i = rng.integers(0, n, trials)
    j = rng.integers(0, n, trials)
    good = i != j
    i, j = i[good], j[good]
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (zd[j] - zd[i]) / (zs[j] - zs[i])
    b = zd[i] - a * zs[i]
    res = np.abs(a[:, None] * zs[None, :] + b[:, None] - zd[None, :])   # (trials, n)
    cnt = np.sum(res < thr, axis=1)
    best = int(np.nanargmax(cnt))
    inl = res[best] < thr
    for _ in range(3):   # refine on inliers
        if inl.sum() < 3:
            break
        aa, bb = fit_similarity(src[inl], dst[inl])
        inl = np.abs(aa * zs + bb - zd) < thr
    return inl


def fit_affine(src, dst):
    A = np.c_[src, np.ones(len(src))]
    coef, *_ = np.linalg.lstsq(A, dst, rcond=None)     # (3, 2)
    pred = A @ coef
    rms = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
    return {"a": coef[0, 0], "b": coef[1, 0], "tx": coef[2, 0], "c": coef[0, 1], "d": coef[1, 1],
            "ty": coef[2, 1], "rms_px": rms}


def match(ref: dict, cur: dict, shape: tuple[int, int], radius: float, ransac_px: float,
          corr_bin: int, nmax: int, trials: int, rng: np.random.Generator) -> MatchResult:
    ref_xy = np.c_[ref["x"], ref["y"]]
    cur_xy = np.c_[cur["x"], cur["y"]]
    dx, dy, ratio = coarse_shift(ref_xy, ref["flux"], cur_xy, cur["flux"], shape, corr_bin, nmax)
    # refine the coarse shift with a first matching pass, then match again
    i, j = mutual_nn(ref_xy + [dx, dy], cur_xy, radius + corr_bin)
    if i.size >= 3:
        d = np.median(cur_xy[j] - ref_xy[i], axis=0)
        dx, dy = float(d[0]), float(d[1])
    i, j = mutual_nn(ref_xy + [dx, dy], cur_xy, radius)
    centre = np.array([shape[1] / 2.0, shape[0] / 2.0])
    src, dst = ref_xy[i] - centre, cur_xy[j] - centre
    inl = ransac_similarity(src, dst, ransac_px, trials, rng) if i.size >= 3 else np.zeros(i.size, bool)
    # second pass: predict with the RANSAC similarity (captures field rotation) and match again
    if inl.sum() >= 3:
        a, b = fit_similarity(src[inl], dst[inl])
        z = a * ((ref_xy[:, 0] - centre[0]) + 1j * (ref_xy[:, 1] - centre[1])) + b
        i, j = mutual_nn(np.c_[z.real, z.imag] + centre, cur_xy, radius)
        src, dst = ref_xy[i] - centre, cur_xy[j] - centre
        inl = ransac_similarity(src, dst, ransac_px, trials, rng) if i.size >= 3 else np.zeros(i.size, bool)
    sim = {k: np.nan for k in ("tx", "ty", "rot_deg", "scale", "rms_px")}
    aff = {k: np.nan for k in ("a", "b", "c", "d", "tx", "ty", "rms_px")}
    if inl.sum() >= 3:
        a, b = fit_similarity(src[inl], dst[inl])
        r = np.abs(a * (src[inl, 0] + 1j * src[inl, 1]) + b - (dst[inl, 0] + 1j * dst[inl, 1]))
        sim = {"tx": float(b.real), "ty": float(b.imag), "rot_deg": float(np.degrees(np.angle(a))),
               "scale": float(np.abs(a)), "rms_px": float(np.sqrt(np.mean(r ** 2)))}
        aff = fit_affine(src[inl], dst[inl])
    return MatchResult(i, j, inl, (dx, dy), ratio, sim, aff)
