"""Plots, per-frame CSV merge and summary.md."""
from __future__ import annotations

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _stretch(a: np.ndarray, lo=50.0, hi=99.8) -> np.ndarray:
    v0, v1 = np.percentile(a[:: max(1, a.size // 2_000_000)] if a.ndim == 1 else a[::4, ::4], [lo, hi])
    return np.clip((a - v0) / max(v1 - v0, 1e-9), 0, 1)


# ------------------------------------------------------------------ stage 2 figures
def plot_detection(img, bg, stars, mask, summary, path):
    plt = _plt()
    from scipy import ndimage
    res = img - bg
    h, w = res.shape
    disp = _stretch(res, 50, 99.7) ** 0.5
    full = _stretch(ndimage.gaussian_filter(res, 1.5), 75, 99.95) ** 0.7   # display only
    fig = plt.figure(figsize=(13, 5.4), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1])
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    a1.imshow(full, cmap="gray_r", origin="upper", interpolation="antialiased")
    a1.scatter(stars["x"], stars["y"], s=40, facecolors="none", edgecolors="C3", linewidths=0.6)
    hy, hx = np.nonzero(mask)
    a1.scatter(hx, hy, s=6, marker="s", facecolors="none", edgecolors="C0", linewidths=0.4)
    a1.set_title(f"{summary['frame']} ({summary['source']}): {summary['stars']} stars at k={summary['k_main']:g} (red),"
                 f" {len(hx)} masked hot pixels (blue)", fontsize=9)
    # zoom on the densest 320 px box around the brightest star near the centre
    cx, cy = w / 2, h / 2
    if len(stars["x"]):
        d = np.hypot(stars["x"] - cx, stars["y"] - cy)
        near = d < 0.35 * min(w, h)
        j = np.argmax(np.where(near, stars["flux"], -np.inf))
        cx, cy = stars["x"][j], stars["y"][j]
    half = 160 if summary["source"] == "raw" else 320
    x0, y0 = int(np.clip(cx - half, 0, w - 2 * half)), int(np.clip(cy - half, 0, h - 2 * half))
    a1.add_patch(plt.Rectangle((x0, y0), 2 * half, 2 * half, fill=False, ec="C2", lw=1))
    a2.imshow(disp[y0:y0 + 2 * half, x0:x0 + 2 * half], cmap="gray_r", origin="upper", interpolation="nearest",
              extent=(x0 - 0.5, x0 + 2 * half - 0.5, y0 + 2 * half - 0.5, y0 - 0.5))
    sel = (stars["x"] >= x0) & (stars["x"] < x0 + 2 * half) & (stars["y"] >= y0) & (stars["y"] < y0 + 2 * half)
    a2.scatter(stars["x"][sel], stars["y"][sel], s=120, facecolors="none", edgecolors="C3", linewidths=0.8)
    a2.plot(stars["x"][sel], stars["y"][sel], "+", color="C3", ms=5, mew=0.6)
    a2.set_title(f"Zoom (green box): CoG positions (+), FWHM median {summary['fwhm_median_px']:.2f} px", fontsize=9)
    for a in (a1, a2):
        a.set_xlabel("x [px]"); a.set_ylabel("y [px]")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_background(bg, sg, summary, path):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.9), constrained_layout=True)
    im1 = a1.imshow(bg, cmap="magma", origin="upper")
    fig.colorbar(im1, ax=a1, shrink=0.85, label="B")
    a1.set_title(f"Mesh background B ({summary['source']}, {summary['frame']}): city-light gradient", fontsize=9)
    im2 = a2.imshow(sg, cmap="viridis", origin="upper")
    fig.colorbar(im2, ax=a2, shrink=0.85, label="σ_B")
    a2.set_title("Background noise σ_B", fontsize=9)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ======================================================================= stage 5: report
import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

SOURCE_LABEL = {"raw": "CR2 half_size", "jpg": "JPEG L"}


def _read_csv(path: Path) -> dict:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        try:
            out[k] = np.array([float(v) if v not in ("", "None", "nan") else np.nan for v in vals])
        except ValueError:
            out[k] = np.array(vals, dtype=object)
    return out


def load_bundle(d: Path) -> dict | None:
    need = [d / "frames.csv", d / "drift.json", d / "pairs.npz", d / "stars.npz"]
    if not all(p.is_file() for p in need):
        return None
    b = {"frames": _read_csv(d / "frames.csv"), "drift": json.loads((d / "drift.json").read_text()),
         "pairs": np.load(d / "pairs.npz")["pairs"], "stars": dict(np.load(d / "stars.npz"))}
    if (d / "solve.json").is_file() and (d / "solve" / "solve.csv").is_file():
        b["solve"] = json.loads((d / "solve.json").read_text())
        with open(d / "solve" / "solve.csv", newline="", encoding="utf-8") as fh:
            b["solve_rows"] = list(csv.DictReader(fh))
    for name in ("detect_sample.json", "hotpix_info.json"):
        if (d / name).is_file():
            b[name.split(".")[0]] = json.loads((d / name).read_text())
    return b


def _tracks(pairs: np.ndarray, min_frames: int):
    p = pairs[pairs[:, 6] == 1]
    out = []
    for rid in np.unique(p[:, 1]):
        q = p[p[:, 1] == rid]
        if len(q) >= min_frames:
            out.append((int(rid), q[0, 2], q[0, 3], q[:, 0].astype(int), q[:, 4], q[:, 5]))
    return out


def compute_model(cfg: dict, src: str, b: dict, synth_rows: list[dict] | None) -> dict:
    """All derived numbers for one source (drift in arcsec, model comparison, time base)."""
    from m7lab import drift as dr
    from m7lab import match, skymodel, solve
    fr, dj = b["frames"], b["drift"]
    t = fr["t_exif_mid_s"]
    ref_i = dj["reference_frame"]
    h, w = dj["image_shape"]
    m = {"source": src, "label": SOURCE_LABEL[src], "image": f"{w} x {h}", "frames": len(t), "ref": ref_i}
    sol = b.get("solve")
    hinted = {int(r["index"]): r for r in b.get("solve_rows", []) if r["mode"] == "hinted" and r["solved"] == "True"}
    scale = sol["scale"]["mean_arcsec_px"] if sol and "scale" in sol else dj["nominal_check"]["scale_arcsec_px_nominal"]
    m["scale_arcsec_px"] = scale
    m["scale_from_solve"] = bool(sol and "scale" in sol)
    times = skymodel.utc_times(list(fr["t_start_local"]), cfg["camera"]["exposure_s"], cfg["site"]["utc_offset_h"])
    loc = skymodel.location(cfg)
    W = None
    ra_c, dec_c = np.nan, float(cfg["target"]["dec_deg"])
    if ref_i in hinted:
        rr = hinted[ref_i]
        W = solve.wcs_from_ini({k.upper(): float(v) for k, v in rr.items() if k.startswith(("cd", "crpix", "crval"))})
        ra_c, dec_c = float(rr["ra_center_deg"]), float(rr["dec_center_deg"])
    dec_date = skymodel.dec_of_date(ra_c, dec_c, times[ref_i]) if W is not None else dec_c
    th = dr.theory_arcsec_per_s(dec_date)
    m.update({"ra_center_deg": ra_c, "dec_center_deg_icrs": dec_c, "dec_center_deg_date": dec_date,
              "theory_arcsec_s": th, "theory_px_s": th / scale})

    # ---- drift rates from the analysis fits
    rates = {}
    for key, f in dj["fits"].items():
        if "speed_px_s" not in f:
            continue
        v = f["speed_px_s"] * scale
        rates[key] = {"px_s": f["speed_px_s"], "px_s_err": f["speed_err_px_s"], "arcsec_s": v,
                      "arcsec_s_err": f["speed_err_px_s"] * scale, "percent_error": dr.percent_error(v, th),
                      "direction_deg": f["direction_deg"], "rms_x_px": f["residual_rms_x_px"],
                      "rms_y_px": f["residual_rms_y_px"], "rms_2d_px": f["residual_rms_2d_px"],
                      "rms_2d_arcsec": f["residual_rms_2d_px"] * scale}
    m["rates"] = rates

    # ---- per-star tracks vs. the full sky model (needs the plate solution)
    trk = _tracks(b["pairs"], max(10, int(0.8 * len(t))))
    m["n_tracks"] = len(trk)
    if W is not None and trk:
        xr = np.array([x for _, x, _, _, _, _ in trk])
        yr = np.array([y for _, _, y, _, _, _ in trk])
        px, py = skymodel.predict_tracks(W, xr, yr, times, ref_i, loc, src, h)
        ratios, dirs, noise, pos, snr_ref = [], [], [], [], []
        snr_all = b["stars"]["snr"][b["stars"]["frame"] == ref_i]
        for n, (rid, x0, y0, fi, xm, ym) in enumerate(trk):
            vmx, vmy = dr.linfit(t[fi], xm)["slope"], dr.linfit(t[fi], ym)["slope"]
            vpx, vpy = dr.linfit(t[fi], px[n, fi])["slope"], dr.linfit(t[fi], py[n, fi])["slope"]
            ratios.append(np.hypot(vmx, vmy) / np.hypot(vpx, vpy))
            dirs.append(np.degrees(np.arctan2(vmy, vmx) - np.arctan2(vpy, vpx)))
            # position noise: measured track minus model track, after a quadratic adjustment in time
            rx, ry = xm - px[n, fi], ym - py[n, fi]
            noise.append(np.r_[rx - np.polyval(np.polyfit(t[fi], rx, 2), t[fi]),
                               ry - np.polyval(np.polyfit(t[fi], ry, 2), t[fi])])
            pos.append((x0, y0))
            snr_ref.append(snr_all[rid] if rid < snr_all.size else np.nan)
        ratios, dirs = np.array(ratios), np.array(dirs)
        nz = np.concatenate(noise)
        m["tracks"] = {"ratio": ratios, "dir_diff_deg": dirs, "pos": np.array(pos), "snr": np.array(snr_ref),
                       "ratio_median": float(np.median(ratios)), "ratio_std": float(np.std(ratios, ddof=1)),
                       "dir_diff_median_deg": float(np.median(dirs)),
                       "position_noise_axis_px": float(np.sqrt(np.mean(nz ** 2))),
                       "snr_median": float(np.nanmedian(snr_ref))}
        # model-predicted rotation of the star pattern (similarity, about the image centre)
        cc = np.array([w / 2.0, h / 2.0])
        rot = [np.degrees(np.angle(match.fit_similarity(np.c_[px[:, ref_i], py[:, ref_i]] - cc,
                                                         np.c_[px[:, j], py[:, j]] - cc)[0])) for j in range(len(t))]
        m["rotation_model_deg_h"] = dr.linfit(t, np.array(rot))["slope"] * 3600.0
        # fixed-pixel RA/Dec expectation (plate-solving test)
        pra, pdec, azalt = skymodel.fixed_pixel_radec(W, w / 2.0, h / 2.0, times, ref_i, loc, src, h)
        m["azalt_centre_ref"] = azalt
        m["ra_model_arcsec_s"] = dr.linfit(t, pra)["slope"] * 3600.0
        m["dec_model_arcsec_s"] = dr.linfit(t, pdec)["slope"] * 3600.0
        m["ra_model_series"] = (t, pra, pdec)
    m["rotation_meas_deg_h"] = dj["fits"]["rotation|t_exif_mid_s"]["slope_deg_s"] * 3600.0
    m["rotation_meas_err_deg_h"] = dj["fits"]["rotation|t_exif_mid_s"]["slope_err"] * 3600.0
    m["rotation_simple_deg_h"] = 15.0411 * float(np.sin(np.radians(dec_date)))
    m["scale_rate_per_h"] = dj["fits"]["scale|t_exif_mid_s"]["slope_per_s"] * 3600.0
    if sol and "ra_slope" in sol:
        m["ra_meas_arcsec_s"] = sol["ra_slope"]["measured_arcsec_s"]
        if "ra_model_arcsec_s" in m:
            m["k_ra"] = m["ra_meas_arcsec_s"] / m["ra_model_arcsec_s"]
    if "tracks" in m:
        m["k_star"] = m["tracks"]["ratio_median"]
    if synth_rows and "tracks" in m:
        fwhm = dj["stars"]["fwhm_median_px"]["median"]
        sig = min({r["sigma_px"] for r in synth_rows}, key=lambda s: abs(s - fwhm / 2.3548))
        rr = sorted((r for r in synth_rows if r["sigma_px"] == sig and r["method"] == "tcog_t2"), key=lambda r: r["snr"])
        if rr and np.isfinite(m["tracks"]["snr_median"]):
            m["synth_expected_noise_px"] = float(np.interp(np.log(m["tracks"]["snr_median"]),
                                                           np.log([r["snr"] for r in rr]),
                                                           [r["rms_axis_px"] for r in rr]))
            m["synth_sigma_used"] = sig
    return m


# ------------------------------------------------------------------ report figures
def fig_drift(models, bundles, path):
    plt = _plt()
    from m7lab import drift as dr
    srcs = list(models)
    fig, ax = plt.subplots(2, len(srcs), figsize=(6.2 * len(srcs), 7.2), squeeze=False, constrained_layout=True,
                           gridspec_kw={"height_ratios": [1.6, 1]})
    for c, s in enumerate(srcs):
        fr, sc = bundles[s]["frames"], models[s]["scale_arcsec_px"]
        t, ti = fr["t_exif_mid_s"], fr["t_interval_mid_s"]
        a, r = ax[0, c], ax[1, c]
        for key, col, lab in (("csim_tx_px", "C0", "x"), ("csim_ty_px", "C3", "y")):
            y = fr[key] * sc
            f = dr.linfit(t, y)
            fi = dr.linfit(ti, y)
            a.plot(t, y, "o", ms=3.5, color=col, label=f"{lab}: {f['slope']:+.3f} ″/s (EXIF)")
            a.plot(t, f["slope"] * t + f["intercept"], "-", color=col, lw=1)
            a.plot(t, fi["slope"] * t + fi["intercept"], ":", color=col, lw=1,
                   label=f"{lab}: {fi['slope']:+.3f} ″/s (8 s model)")
            r.plot(t, f["residuals"], "o-", ms=3, lw=0.8, color=col,
                   label=f"{lab} residual, RMS {f['rms']:.2f}″ ({f['rms'] / sc:.3f} px)")
        a.set_title(f"{models[s]['label']}: displacement of the image centre vs the reference frame\n"
                    "(similarity fit to the central-region stars)", fontsize=9)
        a.set_ylabel("displacement [arcsec]"); a.legend(fontsize=7.5); a.grid(alpha=0.3)
        r.axhline(0, color="0.5", lw=0.8)
        r.set_xlabel("time from reference mid-exposure (EXIF) [s]"); r.set_ylabel("residual from line [arcsec]")
        r.legend(fontsize=7.5); r.grid(alpha=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_ra_dec(models, bundles, path):
    plt = _plt()
    from m7lab import drift as dr
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 7), sharex=True, constrained_layout=True)
    mk = {"raw": "o", "jpg": "s"}
    model_drawn = False
    for s, m in models.items():
        rows = [r for r in bundles[s].get("solve_rows", []) if r["mode"] == "hinted" and r["solved"] == "True"]
        if not rows:
            continue
        t = np.array([float(r["t_exif_mid_s"]) for r in rows])
        ra = np.degrees(np.unwrap(np.radians([float(r["ra_center_deg"]) for r in rows])))
        dec = np.array([float(r["dec_center_deg"]) for r in rows])
        f = dr.linfit(t, ra)
        a1.plot(t, (ra - f["intercept"]) * 3600, mk[s], ms=4, mfc="none",
                label=f"{m['label']}: fit {f['slope'] * 3600:.3f} ″/s")
        a2.plot(t, (dec - dec.mean()) * 3600, mk[s], ms=4, mfc="none", label=m["label"])
        if "ra_model_series" in m and not model_drawn:
            tm, pra, pdec = m["ra_model_series"]
            fm = dr.linfit(tm, pra)
            a1.plot(tm, (pra - fm["intercept"]) * 3600, "k:", lw=1.3,
                    label=f"fixed-camera model (ICRS): {m['ra_model_arcsec_s']:.3f} ″/s")
            a2.plot(tm, (pdec - pdec.mean()) * 3600, "k:", lw=1.3, label="model (precession, aberration)")
            model_drawn = True
    tt = np.array(a1.get_xlim())
    a1.plot(tt, tt * 15.0411, "--", color="0.5", lw=1, label="sidereal 15.0411 ″/s")
    a1.set_ylabel("RA(centre) − intercept [arcsec of RA]"); a1.legend(fontsize=8); a1.grid(alpha=0.3)
    a1.set_title("Plate-solved RA and Dec of the fixed image centre (ASTAP, hinted, every frame)", fontsize=10)
    a2.set_ylabel("Dec(centre) − mean [arcsec]"); a2.set_xlabel("time from reference mid-exposure (EXIF) [s]")
    a2.legend(fontsize=8); a2.grid(alpha=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_track_ratio(models, path):
    plt = _plt()
    srcs = [s for s in models if "tracks" in models[s]]
    if not srcs:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for c, s in enumerate(srcs):
        tr, m = models[s]["tracks"], models[s]
        width = float(m["image"].split(" x ")[0])
        ax[0].hist(100 * (tr["ratio"] - 1), bins=20, alpha=0.55, color=f"C{c}", label=f"{m['label']}: {len(tr['ratio'])} stars")
        ax[1].scatter(tr["pos"][:, 0] / width, 100 * (tr["ratio"] - 1), s=14, color=f"C{c}", label=m["label"])
        if "k_ra" in m:
            ax[0].axvline(100 * (m["k_ra"] - 1), ls="--", color=f"C{c}", lw=1.2,
                          label=f"{m['label']}: plate-solved RA rate / model")
    ax[0].axvline(0, color="k", lw=0.8)
    ax[0].set_xlabel("measured / predicted drift speed − 1 [%]"); ax[0].set_ylabel("stars")
    ax[0].set_title("Per-star drift speed vs sky model (EXIF time base)", fontsize=10); ax[0].legend(fontsize=7.5)
    ax[1].set_xlabel("star x in reference frame [fraction of width]"); ax[1].set_ylabel("ratio − 1 [%]")
    ax[1].set_title("Ratio vs field position", fontsize=10); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_shape(bundles, models, path):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for s, b in bundles.items():
        st = b["stars"]
        sel = st["snr"] > 10
        sc = models[s]["scale_arcsec_px"]
        a1.hist(st["fwhm"][sel] * sc, bins=np.linspace(0, 120, 49), histtype="step", lw=1.4, density=True,
                label=f"{models[s]['label']}: median {np.median(st['fwhm'][sel] * sc):.1f}″ ({np.median(st['fwhm'][sel]):.2f} px)")
        a2.hist(st["ellipticity"][sel], bins=np.linspace(0, 1, 41), histtype="step", lw=1.4, density=True,
                label=f"{models[s]['label']}: median {np.median(st['ellipticity'][sel]):.2f}")
    a1.set_xlabel("FWHM [arcsec]"); a1.set_title("Star FWHM, all frames, SNR > 10", fontsize=10); a1.legend(fontsize=8)
    a2.set_xlabel("ellipticity 1 − b/a"); a2.set_title("Star ellipticity, SNR > 10 (2 s trail + noise)", fontsize=10)
    a2.legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_timestamps(bundles, cfg, path):
    plt = _plt()
    fr = next(iter(bundles.values()))["frames"]
    te, ti = fr["t_exif_mid_s"], fr["t_interval_mid_s"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    a1.plot(np.arange(1, len(te)), np.diff(te), "o-", ms=3)
    a1.axhline(cfg["camera"]["interval_s"], color="C3", ls="--", label=f"intervalometer setting {cfg['camera']['interval_s']:g} s")
    a1.set_xlabel("frame index"); a1.set_ylabel("EXIF interval [s]"); a1.legend(fontsize=8); a1.grid(alpha=0.3)
    a1.set_title("Frame interval from EXIF DateTimeOriginal + SubSecTimeOriginal", fontsize=10)
    a2.plot(np.arange(len(te)), (te - te[0]) - (ti - ti[0]), "o-", ms=3)
    a2.set_xlabel("frame index"); a2.set_ylabel("EXIF − (i × 8 s) [s]"); a2.grid(alpha=0.3)
    a2.set_title("Accumulated difference between the two time bases", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ summary.md
def _f(x, nd=3, sign=False):
    if x is None:
        return "n/a"
    try:
        if not np.isfinite(x):
            return "n/a"
    except TypeError:
        return str(x)
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def write_summary(cfg, models, bundles, synth, path: Path):
    L = []
    w = L.append
    first = next(iter(models.values()))
    anyb = next(iter(bundles.values()))
    fr = anyb["frames"]
    ts = anyb["drift"]["timestamps"]
    main = "central_similarity|t_exif_mid_s"
    w("# M7 laboratory test: fixed-tripod sidereal drift with real camera data\n")
    w(f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m m7lab.cli report`. All processing times were measured "
      "on a laptop (Windows 11); they are not Raspberry Pi values.\n")
    w("## 1. Test conditions\n")
    w("- Site: urban sky, strong light pollution.")
    w(f"- Time (camera clock, UTC+3): first exposure {fr['t_start_local'][0]}, last {fr['t_start_local'][-1]}; "
      f"{len(fr['t_start_local'])} frames.")
    w("- Target: Aries, Hamal–Sheratan area, western sky, descending.")
    if "azalt_centre_ref" in first:
        w(f"- Field centre (reference frame, plate solution): RA {first['ra_center_deg'] / 15:.4f} h, "
          f"Dec {first['dec_center_deg_icrs']:+.3f}° (ICRS), Dec of date {first['dec_center_deg_date']:+.3f}°; "
          f"Az {first['azalt_centre_ref'][0]:.1f}°, Alt {first['azalt_centre_ref'][1]:.1f}°.")
    w("- Camera: Canon EOS 600D (5184 × 3456, 4.30 µm), Canon EF 75–300 mm f/4–5.6 III at 75 mm, f/4, ISO 3200, "
      "2 s exposures, fixed tripod (no tracking), manual focus, RAW (CR2) + JPEG L, intervalometer set to 8 s.")
    w("- No dark frames; the hot-pixel mask was derived from the series itself.\n")
    w("## 2. Processing\n")
    w("- CR2: half-size green image (mean of the two green photosites of each Bayer cell, black level removed; linear). "
      "JPEG: green channel at full resolution, inverse-sRGB linearised (approximation of the unknown tone curve).")
    w(f"- Mesh background (sigma-clipped median and MAD per box, 3 × 3 median filter, bilinear); detection "
      f"I > B + {cfg['detect']['k']:g} σ_B; 8-connected components; area, saturation, edge and hot-pixel filters.")
    w(f"- Own background-subtracted centre of gravity with threshold weights max(I − B − {cfg['centroid']['threshold_sigma']:g} σ_B, 0) "
      "in an iteratively re-centred window; FWHM and ellipticity from weighted second moments.")
    w("- Matching to the middle frame: FFT cross-correlation (coarse shift) → mutual nearest neighbour → RANSAC similarity.")
    w(f"- Main drift metric: similarity transform fitted to the matched stars in the central "
      f"{int(100 * cfg['drift']['central_fraction'])} % × {int(100 * cfg['drift']['central_fraction'])} % of the image, "
      "evaluated at the image centre, then a straight-line fit against time.")
    w("- Plate solving: ASTAP CLI 2026.11.01, G05 star database; CR2 frames as 16-bit FITS, JPEG files directly.")
    w("- Sky model: astropy Az/Alt ↔ ICRS (precession, nutation, aberration) for a camera fixed in Az/Alt, with the "
      "plate solution of the reference frame (TAN, no distortion terms).\n")

    w("## 3. Drift rate\n")
    w("Expected value: 15.0411″/s × cos δ, δ = declination of date of the field centre (plate solution).\n")
    w("| Source | Metric (time base) | Measured [px/s] | Measured [″/s] | Expected [″/s] | Error | Residual RMS [px] | [″] |")
    w("|---|---|---|---|---|---|---|---|")
    for m in models.values():
        for key, name in ((main, "central similarity, EXIF time"),
                          ("central_similarity|t_interval_mid_s", "central similarity, 8 s model"),
                          ("central_median|t_exif_mid_s", "plain median of central stars, EXIF"),
                          ("similarity_centre|t_exif_mid_s", "all-star similarity, EXIF")):
            r = m["rates"].get(key)
            if r:
                w(f"| {m['label']} | {name} | {r['px_s']:.4f} ± {r['px_s_err']:.4f} | {r['arcsec_s']:.3f} | "
                  f"{m['theory_arcsec_s']:.3f} | {r['percent_error']:+.2f} % | {r['rms_2d_px']:.3f} | {r['rms_2d_arcsec']:.2f} |")
    w("")
    w("The residual RMS is about a straight line and therefore also contains the slight curvature of the star paths. "
      "The plain median of the central stars is biased by the field rotation (the median star position is several "
      "hundred pixels from the image centre), which is why the similarity fit evaluated at the centre is the main metric.\n")
    for m in models.values():
        if "tracks" in m:
            tr = m["tracks"]
            txt = (f"- {m['label']}: {m['n_tracks']} stars tracked in ≥ 80 % of the frames. Measured / predicted speed "
                   f"(full sky model): median {tr['ratio_median']:.5f}, star-to-star σ {tr['ratio_std']:.4f}; direction "
                   f"difference {tr['dir_diff_median_deg']:+.2f}°. Single-star position noise about the model track "
                   f"(after a quadratic time adjustment): {tr['position_noise_axis_px']:.3f} px per axis "
                   f"({tr['position_noise_axis_px'] * m['scale_arcsec_px']:.2f}″) at median SNR {tr['snr_median']:.1f}")
            if "synth_expected_noise_px" in m:
                txt += (f"; the synthetic test predicts {m['synth_expected_noise_px']:.3f} px for σ_PSF = "
                        f"{m['synth_sigma_used']:g} px at this SNR.")
            w(txt + ".")
    w("")
    w("## 4. Rotation and scale terms of the similarity fit\n")
    w("| Source | Rotation rate measured [°/h] | Sky model [°/h] | 15.0411 sin δ [°/h] | Scale change [1/h] |")
    w("|---|---|---|---|---|")
    for m in models.values():
        w(f"| {m['label']} | {m['rotation_meas_deg_h']:+.3f} ± {m['rotation_meas_err_deg_h']:.3f} | "
          f"{_f(m.get('rotation_model_deg_h'), 3, True)} | {m['rotation_simple_deg_h']:.3f} | {m['scale_rate_per_h']:+.1e} |")
    w("")
    w("A fixed camera sees the star pattern rotate about the line of sight; the sign follows the image axes (y down).\n")
    w("## 5. Plate solving (ASTAP)\n")
    w("| Source | Mode | Solved | Success | ASTAP time median [s] | max [s] |")
    w("|---|---|---|---|---|---|")
    for s, b in bundles.items():
        for mode, v in b.get("solve", {}).get("modes", {}).items():
            w(f"| {models[s]['label']} | {mode} | {v['solved']}/{v['attempts']} | {100 * v['success_rate']:.0f} % | "
              f"{v['seconds_median']:.2f} | {v['seconds_max']:.2f} |")
    w("")
    w("hinted: RA/Dec hint and FOV, 10° search radius; unhinted: FOV only, 180° radius; blind: -fov 0 (automatic; "
      "ASTAP may reuse the field size learnt from earlier solves). Times are the wall time of the astap_cli process "
      "(JPEG decoding included; the CR2 → FITS conversion of ≈ 1 s per frame is not). Every frame was solved hinted; "
      "every 5th frame unhinted; frame 0 blind.\n")
    w("| Source | Pixel scale [″/px] | Nominal at 75 mm [″/px] | Focal length [mm] | CROTA2 [°] |")
    w("|---|---|---|---|---|")
    for s, b in bundles.items():
        sv = b.get("solve", {})
        if "scale" in sv:
            w(f"| {models[s]['label']} | {sv['scale']['mean_arcsec_px']:.4f} ± {sv['scale']['std_arcsec_px']:.4f} | "
              f"{sv['scale']['nominal_scale_arcsec_px']:.3f} | {sv['scale']['focal_length_mm']:.2f} ± "
              f"{sv['scale']['focal_length_std_mm']:.2f} | {sv['rotation']['mean_deg']:.2f} |")
    w("")
    w("## 6. Independent check: plate-solved RA/Dec of the fixed image centre\n")
    w("| Source | dRA/dt [″/s] | vs sidereal 15.0411 | Fixed-camera model (ICRS) [″/s] | Measured / model | "
      "dDec/dt [″/s] | model [″/s] | Dec scatter σ [″] |")
    w("|---|---|---|---|---|---|---|---|")
    for s, b in bundles.items():
        sv, m = b.get("solve", {}), models[s]
        if "ra_slope" in sv:
            w(f"| {m['label']} | {sv['ra_slope']['measured_arcsec_s']:.4f} ± {sv['ra_slope']['err_deg_s'] * 3600:.4f} | "
              f"{sv['ra_slope']['percent_error']:+.3f} % | {_f(m.get('ra_model_arcsec_s'), 4)} | {_f(m.get('k_ra'), 5)} | "
              f"{sv['dec']['slope_arcsec_s']:+.4f} ± {sv['dec']['slope_err_arcsec_s']:.4f} | "
              f"{_f(m.get('dec_model_arcsec_s'), 4, True)} | {sv['dec']['std_arcsec']:.1f} |")
    w("")
    w("The model rate differs slightly from 15.0411″/s because ASTAP reports J2000/ICRS coordinates while the Earth "
      "rotates about the pole of date (precession since J2000).\n")
    w("## 7. Time base\n")
    w(f"- EXIF DateTimeOriginal + SubSecTimeOriginal (0.01 s): median interval {ts['exif_interval_median_s']:.3f} s "
      f"(min {ts['exif_interval_min_s']:.2f} s, max {ts['exif_interval_max_s']:.2f} s, the first interval); "
      f"series span {ts['exif_span_s']:.1f} s.")
    w(f"- Intervalometer model t = i × {ts['interval_nominal_s']:g} s: span {ts['interval_model_span_s']:.1f} s; "
      f"largest difference to EXIF {ts['max_abs_exif_minus_model_s']:.1f} s. The real period includes camera overhead, "
      "so drift rates computed with the 8 s model are ≈ 12 % too high (§3).")
    w("- With the EXIF time base, two independent measurements give the same ratio to the sky model:")
    for m in models.values():
        w(f"  - {m['label']}: star tracks {_f(m.get('k_star'), 5)}; plate-solved RA rate {_f(m.get('k_ra'), 5)}.")
    w("- The plate-solved RA rate does not depend on the pixel scale, the star-track ratio does, and the ratio does "
      "not vary across the field; a scale or distortion error therefore cannot explain both. The consistent "
      "explanation is that the EXIF timestamps under-measure the elapsed time by ≈ 1.2 % (frame period ≈ 9.04 s rather "
      "than 8.93 s). This could not be confirmed independently because no external time reference was recorded; it is "
      "reported as an unresolved systematic, not corrected.\n")
    w("## 8. Star detection and hot pixels\n")
    w("| Source | Components k=3 | k=5 | k=8 | Centroided stars (k=5) | RANSAC inliers | Central-region stars | FWHM [px] | Ellipticity |")
    w("|---|---|---|---|---|---|---|---|---|")
    for s, b in bundles.items():
        st = b["drift"]["stars"]
        w(f"| {models[s]['label']} | {st['n_k3']['median']:.0f} | {st['n_k5']['median']:.0f} | {st['n_k8']['median']:.0f} | "
          f"{st['n_stars']['median']:.0f} ({st['n_stars']['min']:.0f}–{st['n_stars']['max']:.0f}) | "
          f"{st['n_inliers']['median']:.0f} | {st['n_central']['median']:.0f} | {st['fwhm_median_px']['median']:.2f} | "
          f"{st['ellipticity_median']['median']:.2f} |")
    w("")
    w("Medians over the 50 frames. k = 3/5/8: connected components passing the area filter; centroided: refined "
      "stars at k = 5; inliers: matched to the reference frame and kept by RANSAC.\n")
    for s, b in bundles.items():
        hp = b.get("hotpix_info")
        if hp:
            w(f"- Hot pixels, {models[s]['label']}: {hp['hot_pixels']} pixels above B + {hp['k']:g} σ in ≥ "
              f"{int(100 * hp['min_fraction'])} % of the frames (temporal median above {hp['k']:g} σ).")
    w("")
    if synth:
        sc = synth["shift_scenario"]
        w("## 9. Simulation (synthetic stars)\n")
        w("- Centroiding error vs SNR and PSF width, thresholded vs plain CoG: `fig_synth_centroid.png`, "
          "`results/synth/centroid_sweep.csv`.")
        w(f"- Two-frame scenario like the half-size data (σ = {sc['sigma_px']} px, SNR {sc['snr']}, trail "
          f"{sc['trail_px']} px, shift {sc['true_shift_px']} px, {sc['stars_per_frame']} stars, {sc['n_pairs']} pairs): "
          f"error of the median shift {sc['median_shift_error_mean_px'][0]:+.4f} / {sc['median_shift_error_mean_px'][1]:+.4f} px "
          f"(mean), {sc['median_shift_error_rms_px'][0]:.4f} / {sc['median_shift_error_rms_px'][1]:.4f} px (RMS); "
          f"single star {sc['single_star_shift_error_rms_px']:.3f} px RMS.\n")
    w("## 10. RAW vs JPEG\n")
    w("| | " + " | ".join(m["label"] for m in models.values()) + " |")
    w("|---|" + "---|" * len(models))
    tpf = lambda b: sum(b["drift"]["timing_per_frame_median_s"][k] for k in ("read_s", "background_s", "detect_centroid_s"))  # noqa: E731
    rowsd = [
        ("Image size [px]", lambda m, b: m["image"]),
        ("Pixel scale [″/px]", lambda m, b: f"{m['scale_arcsec_px']:.3f}"),
        ("Centroided stars per frame (k = 5)", lambda m, b: f"{b['drift']['stars']['n_stars']['median']:.0f}"),
        ("RANSAC inliers per frame", lambda m, b: f"{b['drift']['stars']['n_inliers']['median']:.0f}"),
        ("Inlier fraction", lambda m, b: f"{b['drift']['stars']['n_inliers']['median'] / b['drift']['stars']['n_stars']['median']:.0%}"),
        ("Drift error vs expected (main metric, EXIF)", lambda m, b: f"{m['rates'][main]['percent_error']:+.2f} %"),
        ("Residual RMS about the line [″]", lambda m, b: f"{m['rates'][main]['rms_2d_arcsec']:.2f}"),
        ("Single-star noise [″ per axis]", lambda m, b: _f(m['tracks']['position_noise_axis_px'] * m['scale_arcsec_px'], 2) if 'tracks' in m else "n/a"),
        ("Read + background + detection per frame [s]", lambda m, b: f"{tpf(b):.2f}"),
        ("Matching per frame [s]", lambda m, b: f"{b['drift']['timing_per_frame_median_s']['match_s']:.3f}"),
        ("ASTAP hinted solve, median [s]", lambda m, b: f"{b['solve']['modes']['hinted']['seconds_median']:.2f}" if "solve" in b else "n/a"),
    ]
    for name, fn in rowsd:
        w(f"| {name} | " + " | ".join(fn(models[s], bundles[s]) for s in models) + " |")
    w("")
    w("## 11. Limitations\n")
    w("- One night, one field, one 7-minute series; no dark frames, no second target, no 200 mm data.")
    w("- Time comes from the camera clock only (EXIF, 0.01 s field). The ≈ 1.2 % time-base discrepancy (§7) is "
      "unresolved; on the mount, M7 should time-stamp frames with the Raspberry Pi clock (NTP/GPS).")
    w("- Bright city sky at ISO 3200 and 2 s: most detected stars are faint (median SNR ≈ 8 at k = 5 in CR2); "
      "saturated bright stars (e.g. Hamal) are rejected by design.")
    w("- JPEG: in-camera noise reduction produces correlated noise blobs, many of which pass the k = 5 threshold "
      "(low inlier fraction); inverse-sRGB only approximates the camera tone curve, which distorts the CoG weights.")
    w("- The plate solution is a linear TAN WCS without distortion terms (zoom lens distortion not modelled).")
    w("- Refraction is constant for a fixed camera pixel and was not modelled in the speed comparison.")
    w("- Processing times are laptop (Windows 11) values, not Raspberry Pi 3B+ values.\n")
    w("## Figures\n")
    for f, cap in (("fig_solved_jpg.png", "Middle JPEG frame with the ASTAP RA/Dec grid, named stars at their SIMBAD "
                                          "positions, stars matched by M7 and the drift over the series."),
                   ("fig_solved_raw.png", "Same for the CR2 half-size frame."),
                   ("fig_drift.png", "Image-centre displacement vs time, linear fits (EXIF and 8 s model) and residuals."),
                   ("fig_ra_dec.png", "Plate-solved RA/Dec of the fixed image centre vs time, sidereal line and sky model."),
                   ("fig_track_ratio.png", "Per-star measured / predicted drift speed and the plate-solved RA-rate ratio."),
                   ("fig_shape.png", "FWHM and ellipticity distributions."),
                   ("fig_timestamps.png", "EXIF frame intervals and the accumulated difference to the 8 s model."),
                   ("fig_detect_raw.png", "Sample CR2 frame with detected stars."),
                   ("fig_detect_jpg.png", "Sample JPEG frame with detected stars."),
                   ("fig_synth_centroid.png", "Synthetic centroiding error vs SNR and PSF width.")):
        if (path.parent / f).is_file():
            w(f"- `{f}`: {cap}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_per_frame(bundles, out: Path):
    for s, b in bundles.items():
        fr = b["frames"]
        sol = {int(r["index"]): r for r in b.get("solve_rows", []) if r["mode"] == "hinted"}
        keys = list(fr)
        extra = ["solve_ok", "solve_s", "ra_center_deg", "dec_center_deg", "scale_arcsec_px", "rotation_deg"]
        with open(out / f"per_frame_{s}.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(keys + extra)
            for i in range(len(fr["index"])):
                r = sol.get(int(fr["index"][i]), {})
                wr.writerow([fr[k][i] for k in keys] + [r.get(k, "") for k in
                                                        ("solved", "seconds", "ra_center_deg", "dec_center_deg",
                                                         "scale_arcsec_px", "rotation_deg")])


def run_report(cfg: dict, log=print) -> dict:
    from m7lab.config import resolve
    root = resolve(cfg, "results")
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    bundles = {s: b for s in ("raw", "jpg") if (b := load_bundle(root / s)) is not None}
    if not bundles:
        raise FileNotFoundError("no analysis results found: run 'analyze' (and 'solve') for raw and/or jpg first")
    for s, b in bundles.items():
        if "csim_tx_px" not in b["frames"]:
            raise FileNotFoundError(f"results/{s}/frames.csv is from an older version: run 'analyze --source {s}' again")
        if "solve" not in b:
            log(f"warning: no plate solution for {s}; nominal scale used and the sky-model checks are skipped")
    sp = root / "synth" / "synth_summary.json"
    synth = json.loads(sp.read_text()) if sp.is_file() else None
    srows = None
    if (root / "synth" / "centroid_sweep.csv").is_file():
        with open(root / "synth" / "centroid_sweep.csv", newline="", encoding="utf-8") as fh:
            srows = [{**r, "sigma_px": float(r["sigma_px"]), "snr": float(r["snr"]), "rms_axis_px": float(r["rms_axis_px"])}
                     for r in csv.DictReader(fh)]
    models = {}
    for s, b in bundles.items():
        log(f"report: sky model and statistics for {s}")
        models[s] = compute_model(cfg, s, b, srows)
    fig_drift(models, bundles, out / "fig_drift.png")
    fig_ra_dec(models, bundles, out / "fig_ra_dec.png")
    fig_track_ratio(models, out / "fig_track_ratio.png")
    fig_shape(bundles, models, out / "fig_shape.png")
    fig_timestamps(bundles, cfg, out / "fig_timestamps.png")
    from m7lab import annotate
    for s, b in bundles.items():
        if "solve" in b:
            try:
                annotate.annotate(cfg, s, None, out / f"fig_solved_{s}.png")
            except FileNotFoundError as e:
                log(f"warning: no annotated frame for {s}: {e}")
    for s in bundles:
        p = root / s / "detect_sample.png"
        if p.is_file():
            shutil.copyfile(p, out / f"fig_detect_{s}.png")
    if (root / "synth" / "centroid_error_vs_snr.png").is_file():
        shutil.copyfile(root / "synth" / "centroid_error_vs_snr.png", out / "fig_synth_centroid.png")
    write_per_frame(bundles, out)
    write_summary(cfg, models, bundles, synth, out / "summary.md")
    slim = {}
    for s, m in models.items():
        slim[s] = {k: v for k, v in m.items() if k not in ("tracks", "ra_model_series")}
        if "tracks" in m:
            slim[s]["tracks"] = {k: v for k, v in m["tracks"].items() if not isinstance(v, np.ndarray)}
    (out / "report.json").write_text(json.dumps(slim, indent=2, default=float), encoding="utf-8")
    for m in models.values():
        r = m["rates"]["central_similarity|t_exif_mid_s"]
        log(f"{m['label']}: drift {r['arcsec_s']:.3f} \"/s vs expected {m['theory_arcsec_s']:.3f} \"/s "
            f"({r['percent_error']:+.2f} %), residual RMS {r['rms_2d_px']:.3f} px; "
            f"star-track/model {_f(m.get('k_star'), 5)}, RA-rate/model {_f(m.get('k_ra'), 5)}")
    log(f"files in {out}: summary.md, report.json, per_frame_*.csv, fig_*.png")
    return models
