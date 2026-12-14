"""Mesh-based background B(x, y) and noise sigma_B(x, y).

The image is divided into boxes; in each box a sigma-clipped median and a MAD-based sigma are
computed (stars and hot pixels are clipped). The mesh is median-filtered (3x3) to suppress boxes
dominated by bright stars, then bilinearly interpolated to full resolution. This removes the
city-light gradient. Vectorised over all boxes.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _clipped_stats(blocks: np.ndarray, nsigma: float, iters: int):
    """blocks: (nby, nbx, n). Returns median and sigma (1.4826*MAD) after sigma clipping."""
    data = blocks.astype(np.float32, copy=True)
    for _ in range(iters):
        med = np.nanmedian(data, axis=2)
        sig = 1.4826 * np.nanmedian(np.abs(data - med[..., None]), axis=2)
        bad = np.abs(data - med[..., None]) > nsigma * np.maximum(sig, 1e-6)[..., None]
        if not bad.any():
            break
        data[bad] = np.nan
    med = np.nanmedian(data, axis=2)
    sig = 1.4826 * np.nanmedian(np.abs(data - med[..., None]), axis=2)
    return med, sig


def estimate(img: np.ndarray, box: int = 64, nsigma: float = 3.0, iters: int = 3,
             filter_size: int = 3, mask: np.ndarray | None = None):
    """Return (background, sigma) maps (float32, image shape) and the coarse mesh values."""
    h, w = img.shape
    nby, nbx = max(1, h // box), max(1, w // box)
    bh, bw = h // nby, w // nbx                       # boxes tile the image exactly (edges merged)
    work = img.astype(np.float32, copy=True)
    if mask is not None:
        work[mask] = np.nan
    crop = work[: nby * bh, : nbx * bw]
    blocks = crop.reshape(nby, bh, nbx, bw).transpose(0, 2, 1, 3).reshape(nby, nbx, bh * bw)
    med, sig = _clipped_stats(blocks, nsigma, iters)
    med = np.where(np.isfinite(med), med, np.nanmedian(med))
    sig = np.where(np.isfinite(sig), sig, np.nanmedian(sig))
    if filter_size > 1 and min(nby, nbx) >= filter_size:
        # replace only boxes that deviate from their neighbourhood (e.g. dominated by a bright star);
        # filtering every box would bias the edge boxes on a sky gradient
        med_f = ndimage.median_filter(med, size=filter_size, mode="nearest")
        sig_f = ndimage.median_filter(sig, size=filter_size, mode="nearest")
        bad = (np.abs(med - med_f) > 0.5 * sig_f) | (sig > 1.5 * sig_f)
        med = np.where(bad, med_f, med)
        sig = np.where(bad, sig_f, sig)
    # box centres -> pixel grid: separable bilinear interpolation, clamped at the edges
    wy = _interp_matrix(h, nby, bh)
    wx = _interp_matrix(w, nbx, bw)
    bg = (wy @ med.astype(np.float32) @ wx.T).astype(np.float32)
    sg = (wy @ sig.astype(np.float32) @ wx.T).astype(np.float32)
    return bg, sg, {"mesh_bg": med, "mesh_sigma": sig, "box": (bh, bw)}


def _interp_matrix(n: int, nb: int, b: int) -> np.ndarray:
    """(n, nb) linear-interpolation weights from box centres to pixel positions."""
    pos = np.clip((np.arange(n) + 0.5) / b - 0.5, 0, nb - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, nb - 1)
    f = (pos - i0).astype(np.float32)
    m = np.zeros((n, nb), dtype=np.float32)
    m[np.arange(n), i0] += 1 - f
    m[np.arange(n), i1] += f
    return m
