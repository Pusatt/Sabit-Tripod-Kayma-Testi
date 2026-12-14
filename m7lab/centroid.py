"""Background-subtracted centre-of-gravity (CoG) centroiding, written for M7.

Plain CoG inside a square window of (2*half+1)^2 pixels:

    x_c = sum(x_i * (I_i - B)) / sum(I_i - B)

Optional thresholded CoG (TCoG): the weights become max(I_i - B - t*sigma_B, 0), which removes
most of the noise-only pixels from the sum. t = None gives the plain formula above.

Coordinates: x = column index, y = row index, pixel centres at integer values, origin 0
(numpy convention). FITS/ASTAP pixel coordinates are these + 1.

All stars are processed together (vectorised over N windows); the window is re-centred on
the latest estimate until its integer centre stops moving or `iterations` is reached.
Shape statistics come from weighted second moments (weights clipped at 0); they include the
pixel-integration term (+1/12 px^2 per axis), i.e. they describe the star as sampled.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))  # 2.3548

# bit flags
EDGE = 1          # window falls outside the image
NO_FLUX = 2       # sum of weights <= 0
SATURATED = 4     # peak at or above the saturation level
DIVERGED = 8      # estimate left the window
NOT_CONVERGED = 16  # window still moving after the last iteration


@dataclass
class CentroidParams:
    half: int = 5
    iterations: int = 4
    threshold_sigma: float | None = 1.0
    saturation: float | None = None

    @classmethod
    def from_config(cls, c: dict) -> "CentroidParams":
        return cls(half=int(c["half"]), iterations=int(c["iterations"]),
                   threshold_sigma=None if c["threshold_sigma"] is None else float(c["threshold_sigma"]),
                   saturation=None if c["saturation"] is None else float(c["saturation"]))


@dataclass
class CentroidResult:
    x: np.ndarray
    y: np.ndarray
    flux: np.ndarray          # sum(I - B) over the window
    peak: np.ndarray          # max raw value in the window
    background: np.ndarray    # B used per star
    sigma_bg: np.ndarray      # sigma_B used per star
    snr: np.ndarray           # flux / (sigma_B * sqrt(n_pix)), background-limited estimate
    fwhm: np.ndarray          # 2.3548 * sqrt((l1 + l2) / 2)
    fwhm_major: np.ndarray
    fwhm_minor: np.ndarray
    ellipticity: np.ndarray   # 1 - b/a
    eccentricity: np.ndarray  # sqrt(1 - b^2/a^2)
    theta_deg: np.ndarray     # major-axis angle from +x towards +y
    iterations: np.ndarray
    flags: np.ndarray
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> np.ndarray:
        return self.flags == 0

    def __len__(self) -> int:
        return len(self.x)


def _cutouts(img: np.ndarray, xi: np.ndarray, yi: np.ndarray, half: int):
    """(N, w, w) float64 windows centred on integer pixels; `inside` marks full windows."""
    h, w = img.shape
    off = np.arange(-half, half + 1)
    ys = np.clip(yi[:, None] + off[None, :], 0, h - 1)
    xs = np.clip(xi[:, None] + off[None, :], 0, w - 1)
    cut = img[ys[:, :, None], xs[:, None, :]].astype(np.float64)
    inside = (yi - half >= 0) & (yi + half < h) & (xi - half >= 0) & (xi + half < w)
    return cut, inside


def _ring_mask(half: int) -> np.ndarray:
    width = 1 if half < 4 else 2
    off = np.arange(-half, half + 1)
    cheb = np.maximum(np.abs(off)[:, None], np.abs(off)[None, :])
    return cheb > half - width


def _per_star(value, img_shape, xi, yi) -> np.ndarray | None:
    """Scalar, per-star array or full 2-D map -> per-star array (sampled at the window centre)."""
    if value is None:
        return None
    v = np.asarray(value, dtype=np.float64)
    if v.ndim == 0:
        return np.full(xi.shape, float(v))
    if v.shape == img_shape:
        return v[np.clip(yi, 0, img_shape[0] - 1), np.clip(xi, 0, img_shape[1] - 1)]
    if v.shape == xi.shape:
        return v
    raise ValueError(f"background/sigma shape {v.shape} matches neither the image nor the star list")


def centroid(img: np.ndarray, x0, y0, params: CentroidParams | None = None,
             background=None, sigma_bg=None) -> CentroidResult:
    """Centroid stars near the initial positions (x0, y0).

    background / sigma_bg: None (estimate from the window border ring: median and 1.4826*MAD),
    a scalar, a per-star array, or a 2-D map with the image's shape (e.g. from background.py).
    """
    p = params or CentroidParams()
    img = np.asarray(img)
    xe = np.atleast_1d(np.asarray(x0, dtype=np.float64)).copy()
    ye = np.atleast_1d(np.asarray(y0, dtype=np.float64)).copy()
    n = xe.size
    half = int(p.half)
    off = np.arange(-half, half + 1, dtype=np.float64)
    ring = _ring_mask(half)
    flags = np.zeros(n, dtype=np.int32)
    iters = np.zeros(n, dtype=np.int32)
    active = np.ones(n, dtype=bool)

    for it in range(max(1, int(p.iterations))):
        xi = np.rint(xe).astype(np.int64)
        yi = np.rint(ye).astype(np.int64)
        cut, inside = _cutouts(img, xi, yi, half)
        ring_px = cut[:, ring]
        b = _per_star(background, img.shape, xi, yi)
        if b is None:
            b = np.median(ring_px, axis=1)
        s = _per_star(sigma_bg, img.shape, xi, yi)
        if s is None:
            s = 1.4826 * np.median(np.abs(ring_px - np.median(ring_px, axis=1)[:, None]), axis=1)
        d = cut - b[:, None, None]
        if p.threshold_sigma is None:
            wgt = d
        else:
            wgt = np.clip(d - p.threshold_sigma * s[:, None, None], 0.0, None)
        sw = wgt.sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            dx = (wgt.sum(axis=1) @ off) / sw
            dy = (wgt.sum(axis=2) @ off) / sw
        good = np.isfinite(dx) & np.isfinite(dy) & (sw > 0) & (np.abs(dx) <= half) & (np.abs(dy) <= half)
        upd = active & good
        xe[upd] = xi[upd] + dx[upd]
        ye[upd] = yi[upd] + dy[upd]
        iters[upd] = it + 1
        moved = upd & ((np.rint(xe) != xi) | (np.rint(ye) != yi))
        active = moved
        last = dict(cut=cut, inside=inside, b=b, s=s, d=d, wgt=wgt, sw=sw, dx=dx, dy=dy, good=good,
                    xi=xi, yi=yi)
        if not active.any():
            break

    cut, d, b, s = last["cut"], last["d"], last["b"], last["s"]
    flags[~last["inside"]] |= EDGE
    flags[last["sw"] <= 0] |= NO_FLUX
    flags[~last["good"] & (last["sw"] > 0)] |= DIVERGED
    flags[active] |= NOT_CONVERGED
    peak = cut.max(axis=(1, 2))
    if p.saturation is not None:
        flags[peak >= p.saturation] |= SATURATED

    # shape from second moments about the centroid, weights clipped at 0
    wp = np.clip(last["wgt"], 0.0, None) if p.threshold_sigma is None else last["wgt"]
    swp = wp.sum(axis=(1, 2))
    ux = off[None, :] - np.nan_to_num(last["dx"])[:, None]   # (N, w) along x
    uy = off[None, :] - np.nan_to_num(last["dy"])[:, None]   # (N, w) along y
    with np.errstate(invalid="ignore", divide="ignore"):
        mxx = np.einsum("nyx,nx->n", wp, ux ** 2) / swp
        myy = np.einsum("nyx,ny->n", wp, uy ** 2) / swp
        mxy = np.einsum("nyx,ny,nx->n", wp, uy, ux) / swp
    tr = 0.5 * (mxx + myy)
    disc = np.sqrt((0.5 * (mxx - myy)) ** 2 + mxy ** 2)
    l1 = tr + disc
    l2 = np.clip(tr - disc, 1e-12, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.clip(l2 / l1, 0.0, 1.0)
    flux = d.sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = flux / (s * np.sqrt(d.shape[1] * d.shape[2]))
    return CentroidResult(
        x=xe, y=ye, flux=flux, peak=peak, background=b, sigma_bg=s, snr=snr,
        fwhm=FWHM_PER_SIGMA * np.sqrt(np.clip(tr, 0, None)),
        fwhm_major=FWHM_PER_SIGMA * np.sqrt(np.clip(l1, 0, None)),
        fwhm_minor=FWHM_PER_SIGMA * np.sqrt(l2),
        ellipticity=1.0 - np.sqrt(ratio), eccentricity=np.sqrt(1.0 - ratio),
        theta_deg=np.degrees(0.5 * np.arctan2(2 * mxy, mxx - myy)),
        iterations=iters, flags=flags)
