"""Star detection: I > B + k * sigma_B, connected components, filters, CoG refinement.

Filters: minimum/maximum component area, hot-pixel mask (masked pixels are set to B), saturated
stars (raw peak at or above the saturation level) and an edge margin. Each surviving component
is refined with the thresholded CoG of centroid.py; detections that converge onto the same star
are merged (brightest kept).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from m7lab.centroid import CentroidParams, centroid

EIGHT = np.ones((3, 3), dtype=bool)


@dataclass
class DetectParams:
    k: float = 5.0
    min_area: int = 3
    max_area: int = 2000
    edge: int = 16
    smooth_sigma: float = 0.0     # optional Gaussian pre-filter before thresholding (0 = off)
    reject_saturated: bool = True

    @classmethod
    def from_config(cls, c: dict) -> "DetectParams":
        return cls(**{k: c[k] for k in ("k", "min_area", "max_area", "edge", "smooth_sigma",
                                        "reject_saturated")})


def _threshold_mask(res: np.ndarray, sig: np.ndarray, p: DetectParams, k: float) -> np.ndarray:
    if p.smooth_sigma > 0:
        sm = ndimage.gaussian_filter(res, p.smooth_sigma)
        # white-noise sigma after a unit-sum Gaussian filter: sigma / (2 sqrt(pi) s)
        return sm > k * sig / (2.0 * np.sqrt(np.pi) * p.smooth_sigma)
    return res > k * sig


def components(res: np.ndarray, sig: np.ndarray, p: DetectParams, k: float | None = None):
    """Label above-threshold pixels; return (labels, index array, areas)."""
    m = _threshold_mask(res, sig, p, p.k if k is None else k)
    lab, n = ndimage.label(m, structure=EIGHT)
    if n == 0:
        return lab, np.zeros(0, int), np.zeros(0, int)
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    idx = np.arange(1, n + 1)
    keep = (area >= p.min_area) & (area <= p.max_area)
    return lab, idx[keep], area[keep]


def count_for_k(res: np.ndarray, sig: np.ndarray, p: DetectParams, k: float) -> int:
    """Number of components passing the area filter at threshold k (no refinement)."""
    return int(components(res, sig, p, k)[1].size)


def detect(img: np.ndarray, bg: np.ndarray, sig: np.ndarray, p: DetectParams, cp: CentroidParams,
           hot_mask: np.ndarray | None = None, saturation: float | None = None,
           res: np.ndarray | None = None) -> dict:
    """Detect and centroid stars. Returns a dict of equal-length arrays (one row per star)."""
    if res is None:
        res = img - bg
        if hot_mask is not None:
            res[hot_mask] = 0.0
    lab, idx, area = components(res, sig, p)
    h, w = img.shape
    empty = {k: np.zeros(0) for k in ("x", "y", "flux", "peak", "snr", "fwhm", "fwhm_major", "fwhm_minor",
                                      "ellipticity", "eccentricity", "theta_deg", "area", "background",
                                      "sigma_bg")}
    if idx.size == 0:
        return empty
    pos = np.asarray(ndimage.maximum_position(res, lab, idx), dtype=float)      # (n, 2) row, col
    peak_raw = np.asarray(ndimage.maximum(img, lab, idx), dtype=float)
    py, px = pos[:, 0], pos[:, 1]
    keep = (px >= p.edge) & (px < w - p.edge) & (py >= p.edge) & (py < h - p.edge)
    if p.reject_saturated and saturation is not None:
        keep &= peak_raw < saturation
    px, py, area = px[keep], py[keep], area[keep]
    if px.size == 0:
        return empty
    clean = img if hot_mask is None else np.where(hot_mask, bg, img)
    r = centroid(clean, px, py, cp, background=bg, sigma_bg=sig)
    ok = r.ok & (r.flux > 0)
    order = np.argsort(-r.flux[ok])
    xs, ys = r.x[ok][order], r.y[ok][order]
    # merge detections that converged onto the same star (keep the brighter)
    taken = np.zeros(xs.size, bool)
    if xs.size > 1:
        from scipy.spatial import cKDTree
        tree = cKDTree(np.c_[xs, ys])
        for i, j in sorted(tree.query_pairs(1.5)):
            if not taken[i]:
                taken[j] = True
    sel = np.flatnonzero(ok)[order][~taken]
    out = {
        "x": r.x[sel], "y": r.y[sel], "flux": r.flux[sel], "peak": r.peak[sel], "snr": r.snr[sel],
        "fwhm": r.fwhm[sel], "fwhm_major": r.fwhm_major[sel], "fwhm_minor": r.fwhm_minor[sel],
        "ellipticity": r.ellipticity[sel], "eccentricity": r.eccentricity[sel],
        "theta_deg": r.theta_deg[sel], "area": area[sel].astype(float),
        "background": r.background[sel], "sigma_bg": r.sigma_bg[sel],
    }
    return out
