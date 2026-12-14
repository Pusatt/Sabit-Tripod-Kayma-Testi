"""Annotated plate-solved frame: the real photo with an RA/Dec grid from the ASTAP solution,
named bright stars (SIMBAD coordinates, configs/bright_stars.json), the stars matched by M7,
north/east arrows, a 1-degree scale bar and the measured drift direction.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from m7lab import io, skymodel, solve
from m7lab.config import ROOT


def _display_image(path: Path, source: str, factor: int) -> np.ndarray:
    """Background-flattened, asinh-stretched RGB (jpg) or grey (raw) image, downscaled by `factor`."""
    from PIL import Image, ImageFilter
    if source == "jpg":
        with Image.open(path) as im:
            im = im.convert("RGB").reduce(factor)
            chans = []
            for ch in im.split():
                bg = ch.reduce(16).filter(ImageFilter.MedianFilter(7)).resize(ch.size, Image.BILINEAR)
                chans.append(np.asarray(ch, np.float32) - np.asarray(bg, np.float32))
        a = np.stack(chans, axis=-1)
    else:
        g, _ = io.read_raw_green(path)
        im = Image.fromarray(g)
        if factor > 1:
            im = im.reduce(factor)
        bg = im.reduce(16).filter(ImageFilter.MedianFilter(7)).resize(im.size, Image.BILINEAR)
        a = (np.asarray(im, np.float32) - np.asarray(bg, np.float32))[..., None].repeat(3, axis=-1)
    from scipy import ndimage
    a = ndimage.gaussian_filter(a, sigma=(0.8, 0.8, 0))          # display only: soften pixel noise
    lum = a.mean(axis=-1)
    noise = 1.4826 * np.median(np.abs(lum - np.median(lum)))
    lo, hi = np.median(lum) + 1.0 * noise, np.percentile(lum, 99.98)
    ls = np.clip((lum - lo) / max(hi - lo, 1e-6), 0, 1)
    soft = 0.08
    ls = np.arcsinh(ls / soft) / np.arcsinh(1 / soft)
    # keep a little star colour, scaled by brightness so the noise stays neutral
    chroma = a / np.maximum(lum[..., None], 1e-6) if a.shape[-1] == 3 else 1.0
    chroma = np.clip(1 + 0.5 * (np.nan_to_num(chroma, nan=1.0) - 1), 0.4, 1.6)
    rgb = ls[..., None] * np.where(ls[..., None] > 0.25, chroma, 1.0)
    return np.clip(rgb * np.array([0.92, 0.95, 1.0]) + np.array([0.02, 0.03, 0.06]), 0, 1)


def annotate(cfg: dict, source: str = "jpg", frame: int | None = None, out: Path | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe

    from m7lab import pipeline
    files = pipeline.data_files(cfg, source)
    d = pipeline.out_dir(cfg, source)
    i = len(files) // 2 if frame is None else int(frame)
    rows = {}
    sp = d / "solve" / "solve.csv"
    if not sp.is_file():
        raise FileNotFoundError(f"no plate solutions for {source}: run 'solve --source {source}' first")
    with open(sp, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["mode"] == "hinted" and r["solved"] == "True":
                rows[int(r["index"])] = r
    if i not in rows:
        raise FileNotFoundError(f"frame {i} has no successful hinted solution")
    r = rows[i]
    W = solve.wcs_from_ini({k.upper(): float(v) for k, v in r.items() if k.startswith(("cd", "crpix", "crval"))})
    if source == "jpg":
        from PIL import Image
        with Image.open(files[i]) as im:
            w, h = im.size
    else:
        w, h = 2601, 1732
    f = 2 if source == "jpg" else 1
    img = _display_image(files[i], source, f)
    dh, dw = img.shape[:2]

    def w2p(ra, dec):
        fx, fy = W.wcs_world2pix(np.atleast_1d(ra), np.atleast_1d(dec), 1)
        x, y = skymodel.from_fits(fx, fy, source, h)
        return x / f, y / f

    def p2w(x, y):
        fx, fy = skymodel.to_fits(np.atleast_1d(x) * f, np.atleast_1d(y) * f, source, h)
        return W.wcs_pix2world(fx, fy, 1)

    top = 0.55                                                   # inches reserved for the title
    fig = plt.figure(figsize=(14, 14 * dh / dw + top), dpi=150)
    ax = fig.add_axes([0.0, 0.0, 1.0, (14 * dh / dw) / (14 * dh / dw + top)])
    ax.imshow(img, origin="upper", interpolation="antialiased")
    ax.set_xlim(-0.5, dw - 0.5); ax.set_ylim(dh - 0.5, -0.5); ax.axis("off")
    halo = [pe.withStroke(linewidth=2.2, foreground="black")]

    # RA/Dec grid
    cx, cy = dw / 2, dh / 2
    corners_ra, corners_dec = p2w([0, dw, 0, dw, cx], [0, 0, dh, dh, cy])
    ra_c = float(corners_ra[-1])
    ra_span = np.unwrap(np.radians(corners_ra[:4] - ra_c))
    ra_min, ra_max = ra_c + np.degrees(ra_span.min()) - 2, ra_c + np.degrees(ra_span.max()) + 2
    dec_min, dec_max = corners_dec.min() - 2, corners_dec.max() + 2
    grid_col = "#9fd3ff"
    for ra_g in np.arange(np.floor(ra_min / 3.75) * 3.75, ra_max + 3.75, 3.75):          # every 15 min of RA
        decs = np.linspace(dec_min, dec_max, 400)
        x, y = w2p(np.full(decs.size, ra_g % 360), decs)
        ok = (x > 0) & (x < dw) & (y > 0) & (y < dh)
        if ok.sum() < 2:
            continue
        ax.plot(x, y, "-", color=grid_col, lw=0.6, alpha=0.55)
        k = np.flatnonzero(ok)[int(0.08 * ok.sum())]
        hh = (ra_g % 360) / 15.0
        ax.text(x[k], y[k], f"{int(hh)}h{int(round((hh % 1) * 60)):02d}m", color=grid_col, fontsize=8,
                path_effects=halo, ha="center", va="center")
    for dec_g in np.arange(np.floor(dec_min / 2) * 2, dec_max + 2, 2.0):                 # every 2 deg of Dec
        ras = np.linspace(ra_min, ra_max, 400)
        x, y = w2p(ras % 360, np.full(ras.size, dec_g))
        ok = (x > 0) & (x < dw) & (y > 0) & (y < dh)
        if ok.sum() < 2:
            continue
        ax.plot(x, y, "-", color=grid_col, lw=0.6, alpha=0.55)
        k = np.flatnonzero(ok)[int(0.9 * ok.sum())]
        ax.text(x[k], y[k], f"{dec_g:+.0f}°", color=grid_col, fontsize=8, path_effects=halo, ha="center", va="center")

    # stars matched by M7: RANSAC inliers in this frame whose reference star is matched in at least
    # half of all frames (persistent, i.e. real stars rather than noise blobs)
    pp = d / "pairs.npz"
    n_inl = 0
    if pp.is_file():
        P = np.load(pp)["pairs"]
        inl = P[P[:, 6] == 1]
        ids, cnt = np.unique(inl[:, 1], return_counts=True)
        persistent = ids[cnt >= 0.5 * len(files)]
        q = inl[(inl[:, 0] == i) & np.isin(inl[:, 1], persistent)]
        n_inl = len(q)
        ax.scatter(q[:, 4] / f, q[:, 5] / f, s=55, facecolors="none", edgecolors="#7CFC9A", linewidths=0.7)

    # named stars (SIMBAD)
    cat = json.loads((ROOT / "configs" / "bright_stars.json").read_text(encoding="utf-8"))
    n_named = 0
    for s in cat["stars"]:
        x, y = w2p(s["ra_deg"], s["dec_deg"])
        x, y = float(x[0]), float(y[0])
        if 15 < x < dw - 15 and 15 < y < dh - 15:
            n_named += 1
            ax.scatter([x], [y], s=420, facecolors="none", edgecolors="#ffd166", linewidths=1.3)
            ax.text(x + 14, y - 14, s["name"], color="#ffd166", fontsize=11, fontweight="bold", path_effects=halo)

    # north / east arrows, scale bar, drift arrow
    scale = float(r["scale_arcsec_px"]) * f            # arcsec per display pixel
    ox, oy = 0.08 * dw, 0.86 * dh
    ra0, dec0 = p2w(ox, oy)
    L = 0.06 * dw
    for lab, (dra, ddec) in (("N", (0.0, 0.5)), ("E", (0.5 / np.cos(np.radians(dec0[0])), 0.0))):
        x1, y1 = w2p(ra0[0] + dra, dec0[0] + ddec)
        v = np.array([x1[0] - ox, y1[0] - oy]); v = v / np.hypot(*v) * L
        ax.annotate("", xy=(ox + v[0], oy + v[1]), xytext=(ox, oy),
                    arrowprops=dict(arrowstyle="-|>", color="white", lw=1.6))
        ax.text(ox + 1.18 * v[0], oy + 1.18 * v[1], lab, color="white", fontsize=12, fontweight="bold",
                ha="center", va="center", path_effects=halo)
    bar = 3600.0 / scale
    bx, by = 0.70 * dw, 0.94 * dh
    ax.plot([bx, bx + bar], [by, by], "-", color="white", lw=2.5, path_effects=halo)
    ax.text(bx + bar / 2, by - 0.015 * dh, "1°", color="white", fontsize=11, ha="center", path_effects=halo)
    dj = d / "drift.json"
    if dj.is_file():
        djs = json.loads(dj.read_text())
        fit = djs["fits"].get("central_similarity|t_exif_mid_s")
        if fit:
            span = djs["timestamps"]["exif_span_s"]                      # whole series, to scale
            vx, vy = fit["vx_px_s"] / f * span, fit["vy_px_s"] / f * span
            ax.annotate("", xy=(cx + vx, cy + vy), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="-|>", color="#ff6b6b", lw=2.0))
            ax.plot([cx], [cy], "+", color="#ff6b6b", ms=14, mew=1.5)
            ax.text(cx + vx + 0.01 * dw, cy + vy + 0.025 * dh,
                    f"star drift over the series ({span / 60:.1f} min, {fit['speed_px_s'] * span:.0f} px)",
                    color="#ff6b6b", fontsize=10, path_effects=halo)

    ra_cd, dec_cd = float(r["ra_center_deg"]), float(r["dec_center_deg"])
    hh = ra_cd / 15
    title = (f"{files[i].name} ({'JPEG' if source == 'jpg' else 'CR2 half_size'}), {r['t_start_local'].replace('T', ' ')} UTC+3, "
             f"plate-solved by ASTAP: centre RA {int(hh)}h{int((hh % 1) * 60):02d}m{((hh * 60) % 1) * 60:04.1f}s "
             f"Dec {dec_cd:+.3f}°, {float(r['scale_arcsec_px']):.3f}″/px, rotation {float(r['rotation_deg']):.1f}°\n"
             f"yellow: named stars at their SIMBAD positions ({n_named}); green: {n_inl} stars matched by M7 in ≥ 50 % of the frames; "
             "blue: RA (15 min) / Dec (2°) grid")
    fig.text(0.01, 0.995, title, va="top", ha="left", fontsize=10)
    out = out or (d / "solved_frame.png")
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out
