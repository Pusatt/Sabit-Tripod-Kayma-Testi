"""Synthetic star fields with known truth, for unit tests and the DDR simulation section.

PSF: circular (or axis-aligned elliptical) 2-D Gaussian with total flux I0,

    I(r) = I0 / (2 pi sigma^2) * exp(-r^2 / (2 sigma^2)),

integrated exactly over each pixel (erf differences), so the rendered flux and centre are exact.
Trailed stars (as on a fixed tripod) are rendered as a uniform line of sub-exposures; their CoG
lies at the trail midpoint. Noise: Poisson on (background + stars) in electrons plus Gaussian
read noise; gain 1 e-/ADU.

SNR definition used throughout: SNR = F / sqrt(F + N_eff (B + RN^2)), with N_eff = 4 pi sigma^2
(the noise-equivalent area of a Gaussian PSF). For a background-limited Gaussian star the
Cramer-Rao bound per axis is then sigma_x = sqrt(2) * sigma / SNR (PSF-fit limit).
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import erf

from m7lab.centroid import CentroidParams, centroid

SQRT2 = np.sqrt(2.0)


def _pixel_profile(centres: np.ndarray, start: int, n: int, sigma: float) -> np.ndarray:
    """Fraction of a 1-D Gaussian's flux in pixels start..start+n-1, for each centre. -> (k, n)"""
    edges = np.arange(start, start + n + 1, dtype=np.float64) - 0.5
    c = erf((edges[None, :] - centres[:, None]) / (SQRT2 * sigma))
    return 0.5 * (c[:, 1:] - c[:, :-1])


def render_stars(shape: tuple[int, int], x, y, flux, sigma: float, sigma_y: float | None = None,
                 trail=(0.0, 0.0), out: np.ndarray | None = None) -> np.ndarray:
    """Add noiseless stars (electrons) to `out` (or zeros). trail = (dx, dy) over the exposure."""
    img = np.zeros(shape, dtype=np.float64) if out is None else out
    sy = sigma if sigma_y is None else sigma_y
    tdx, tdy = float(trail[0]), float(trail[1])
    tlen = float(np.hypot(tdx, tdy))
    nsub = max(1, int(np.ceil(tlen * 4)))
    frac = (np.arange(nsub) + 0.5) / nsub - 0.5 if nsub > 1 else np.zeros(1)
    r = int(np.ceil(5.0 * max(sigma, sy) + tlen / 2)) + 1
    for xs, ys, f in zip(np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(flux)):
        x0, y0 = int(np.floor(xs)) - r, int(np.floor(ys)) - r
        n = 2 * r + 2
        xa, xb = max(x0, 0), min(x0 + n, shape[1])
        ya, yb = max(y0, 0), min(y0 + n, shape[0])
        if xa >= xb or ya >= yb:
            continue
        px = _pixel_profile(xs + frac * tdx, xa, xb - xa, sigma)   # (nsub, nx)
        py = _pixel_profile(ys + frac * tdy, ya, yb - ya, sy)      # (nsub, ny)
        img[ya:yb, xa:xb] += (f / nsub) * (py.T @ px)
    return img


def add_noise(img_e: np.ndarray, read_noise_e: float, rng: np.random.Generator) -> np.ndarray:
    noisy = rng.poisson(np.clip(img_e, 0, None)).astype(np.float64)
    if read_noise_e > 0:
        noisy += rng.normal(0.0, read_noise_e, img_e.shape)
    return noisy


def flux_for_snr(snr: float, sigma: float, background_e: float, read_noise_e: float) -> float:
    """Total star flux (e-) giving the requested SNR (see module docstring)."""
    var_bg = 4.0 * np.pi * sigma ** 2 * (background_e + read_noise_e ** 2)
    s2 = float(snr) ** 2
    return 0.5 * (s2 + np.sqrt(s2 * s2 + 4.0 * s2 * var_bg))


def grid_truth(size: int, spacing: int, rng: np.random.Generator):
    """Star positions on a regular grid with random sub-pixel offsets in [-0.5, 0.5)."""
    g = np.arange(spacing, size - spacing + 1, spacing, dtype=np.float64)
    gx, gy = np.meshgrid(g, g)
    x = gx.ravel() + rng.uniform(-0.5, 0.5, gx.size)
    y = gy.ravel() + rng.uniform(-0.5, 0.5, gy.size)
    return x, y


def make_field(rng, size, spacing, sigma, snr, background_e, read_noise_e, trail=(0.0, 0.0),
               shift=(0.0, 0.0), truth=None):
    """One noisy frame; returns (image, x_true, y_true). Positions are the exposure midpoints."""
    x, y = truth if truth is not None else grid_truth(size, spacing, rng)
    x, y = x + shift[0], y + shift[1]
    f = flux_for_snr(snr, sigma, background_e, read_noise_e)
    img = render_stars((size, size), x, y, np.full(x.size, f), sigma, trail=trail,
                       out=np.full((size, size), float(background_e)))
    return add_noise(img, read_noise_e, rng), x, y


def window_half(sigma: float, trail_len: float = 0.0) -> int:
    return int(np.ceil(3.0 * sigma + trail_len / 2.0)) + 1


# ------------------------------------------------------------------ sweep
def centroid_sweep(scfg: dict, iterations: int = 4) -> list[dict]:
    rng = np.random.default_rng(scfg["seed"])
    rows = []
    for sigma in scfg["sigmas"]:
        half = window_half(sigma)
        if 2 * half + 1 >= scfg["spacing"]:
            raise ValueError(f"spacing {scfg['spacing']} too small for sigma {sigma}")
        for snr in scfg["snrs"]:
            frames = [make_field(rng, scfg["image_size"], scfg["spacing"], sigma, snr,
                                 scfg["background_e"], scfg["read_noise_e"])
                      for _ in range(scfg["frames_per_cell"])]
            for t in scfg["threshold_variants"]:
                p = CentroidParams(half=half, iterations=iterations, threshold_sigma=t)
                ex, ey, okn, n, fw = [], [], 0, 0, []
                for img, xt, yt in frames:
                    # start from a detection-like guess: up to 1 px off, then rounded inside
                    gx = xt + rng.uniform(-1, 1, xt.size)
                    gy = yt + rng.uniform(-1, 1, yt.size)
                    r = centroid(img, gx, gy, p, background=scfg["background_e"])
                    ok = r.ok
                    n += xt.size
                    okn += int(ok.sum())
                    ex.append(r.x[ok] - xt[ok])
                    ey.append(r.y[ok] - yt[ok])
                    fw.append(r.fwhm[ok])
                ex, ey, fw = np.concatenate(ex), np.concatenate(ey), np.concatenate(fw)
                rms_axis = float(np.sqrt(0.5 * (np.mean(ex ** 2) + np.mean(ey ** 2)))) if ex.size else np.nan
                rows.append({
                    "sigma_px": sigma, "fwhm_true_px": round(sigma * 2.3548, 3), "snr": snr,
                    "method": "plain" if t is None else f"tcog_t{t:g}",
                    "threshold_sigma": "" if t is None else t,
                    "window_half": half, "n_stars": n, "n_ok": okn,
                    "bias_x_px": float(np.mean(ex)) if ex.size else np.nan,
                    "bias_y_px": float(np.mean(ey)) if ey.size else np.nan,
                    "rms_axis_px": rms_axis,
                    "p95_radial_px": float(np.percentile(np.hypot(ex, ey), 95)) if ex.size else np.nan,
                    "crlb_axis_px": float(SQRT2 * sigma / snr),
                    "fwhm_meas_median_px": float(np.median(fw)) if fw.size else np.nan,
                })
    return rows


def shift_scenario(scfg: dict, cparams: CentroidParams) -> dict:
    """Frame pairs with trailed stars and a known shift, as in the half_size real data."""
    sc = scfg["scenario"]
    rng = np.random.default_rng(scfg["seed"] + 1)
    trail = tuple(sc["trail_px"])
    half = max(cparams.half, window_half(sc["sigma"], float(np.hypot(*trail))))
    p = CentroidParams(half=half, iterations=cparams.iterations, threshold_sigma=cparams.threshold_sigma)
    errs, per_star = [], []
    for _ in range(sc["n_pairs"]):
        truth = grid_truth(scfg["image_size"], scfg["spacing"], rng)
        a, xa, ya = make_field(rng, scfg["image_size"], scfg["spacing"], sc["sigma"], sc["snr"],
                               scfg["background_e"], scfg["read_noise_e"], trail=trail, truth=truth)
        b, xb, yb = make_field(rng, scfg["image_size"], scfg["spacing"], sc["sigma"], sc["snr"],
                               scfg["background_e"], scfg["read_noise_e"], trail=trail,
                               shift=tuple(sc["shift_px"]), truth=truth)
        ra = centroid(a, np.rint(xa), np.rint(ya), p)
        rb = centroid(b, np.rint(xb), np.rint(yb), p)
        ok = ra.ok & rb.ok
        dx, dy = rb.x[ok] - ra.x[ok], rb.y[ok] - ra.y[ok]
        errs.append((np.median(dx) - sc["shift_px"][0], np.median(dy) - sc["shift_px"][1]))
        per_star.append(np.hypot(dx - sc["shift_px"][0], dy - sc["shift_px"][1]))
        mid_err = np.hypot(ra.x[ok] - xa[ok], ra.y[ok] - ya[ok])
    e = np.array(errs)
    ps = np.concatenate(per_star)
    return {
        "sigma_px": sc["sigma"], "snr": sc["snr"], "trail_px": list(trail), "true_shift_px": sc["shift_px"],
        "window_half": half, "threshold_sigma": p.threshold_sigma, "n_pairs": sc["n_pairs"],
        "stars_per_frame": int(truth[0].size),
        "median_shift_error_mean_px": [float(e[:, 0].mean()), float(e[:, 1].mean())],
        "median_shift_error_rms_px": [float(np.sqrt((e[:, 0] ** 2).mean())), float(np.sqrt((e[:, 1] ** 2).mean()))],
        "single_star_shift_error_rms_px": float(np.sqrt((ps ** 2).mean())),
        "trail_midpoint_error_median_px_last_pair": float(np.median(mid_err)),
    }


# ------------------------------------------------------------------ outputs
def plot_sweep(rows: list[dict], default_method: str, focus_sigma: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sigmas = sorted({r["sigma_px"] for r in rows})
    methods = list(dict.fromkeys(r["method"] for r in rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    for i, s in enumerate(sigmas):
        rr = [r for r in rows if r["sigma_px"] == s and r["method"] == default_method]
        c = cmap(i / max(1, len(sigmas) - 1))
        a1.plot([r["snr"] for r in rr], [r["rms_axis_px"] for r in rr], "o-", color=c, ms=4,
                label=f"σ = {s:g} px (FWHM {s * 2.3548:.1f})")
        a1.plot([r["snr"] for r in rr], [r["crlb_axis_px"] for r in rr], ":", color=c, lw=1)
    a1.set_title(f"CoG error vs SNR ({default_method}); dotted: Cramér–Rao bound", fontsize=10)
    styles = ["o-", "s--", "^-.", "d:"]
    for j, m in enumerate(methods):
        rr = [r for r in rows if r["sigma_px"] == focus_sigma and r["method"] == m]
        a2.plot([r["snr"] for r in rr], [r["rms_axis_px"] for r in rr], styles[j % 4], ms=4, label=m)
    rr = [r for r in rows if r["sigma_px"] == focus_sigma and r["method"] == methods[0]]
    a2.plot([r["snr"] for r in rr], [r["crlb_axis_px"] for r in rr], "k:", lw=1, label="Cramér–Rao bound")
    a2.set_title(f"Weighting variants at σ = {focus_sigma:g} px", fontsize=10)
    for a in (a1, a2):
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("SNR"); a.grid(True, which="both", alpha=0.3)
        a.legend(fontsize=8)
    a1.set_ylabel("RMS centroid error per axis [px]")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(cfg: dict, out_dir: Path, quick: bool = False) -> dict:
    scfg = dict(cfg["synth"])
    if quick:
        scfg.update(sigmas=[1.2, 2.4], snrs=[10, 30, 100], frames_per_cell=1)
    cp = CentroidParams.from_config(cfg["centroid"])
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows = centroid_sweep(scfg, iterations=cp.iterations)
    t_sweep = time.perf_counter() - t0
    with open(out_dir / "centroid_sweep.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    default_method = "plain" if cp.threshold_sigma is None else f"tcog_t{cp.threshold_sigma:g}"
    if default_method not in {r["method"] for r in rows}:
        default_method = rows[0]["method"]
    focus = min(scfg["sigmas"], key=lambda s: abs(s - scfg["scenario"]["sigma"]))
    plot_sweep(rows, default_method, focus, out_dir / "centroid_error_vs_snr.png")
    t1 = time.perf_counter()
    scen = shift_scenario(scfg, cp)
    t_scen = time.perf_counter() - t1
    summary = {"timing_s_laptop_windows11": {"sweep": round(t_sweep, 2), "shift_scenario": round(t_scen, 2)},
               "default_method": default_method, "shift_scenario": scen,
               "quick": quick, "seed": scfg["seed"]}
    (out_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"rows": rows, "summary": summary}
