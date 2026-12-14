"""Stage drivers shared by the CLI: hot-pixel mask, detection preview and the drift analysis."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from m7lab import background, detect, drift, hotpix, io, match
from m7lab.centroid import CentroidParams
from m7lab.config import resolve


# ------------------------------------------------------------------ helpers
def src_cfg(cfg: dict, source: str) -> dict:
    return cfg["sources"][source]


def out_dir(cfg: dict, source: str) -> Path:
    d = resolve(cfg, "results") / source
    d.mkdir(parents=True, exist_ok=True)
    return d


def data_files(cfg: dict, source: str) -> list[Path]:
    return io.list_frames(resolve(cfg, "raw_dir" if source == "raw" else "jpg_dir"), source)


def detect_params(cfg: dict, source: str, k: float | None = None) -> detect.DetectParams:
    s, d = src_cfg(cfg, source), cfg["detect"]
    return detect.DetectParams(k=d["k"] if k is None else k, min_area=s["min_area"], max_area=d["max_area"],
                               edge=s["edge"], smooth_sigma=d["smooth_sigma"],
                               reject_saturated=d["reject_saturated"])


def centroid_params(cfg: dict, source: str) -> CentroidParams:
    c = cfg["centroid"]
    return CentroidParams(half=src_cfg(cfg, source)["centroid_half"], iterations=c["iterations"],
                          threshold_sigma=c["threshold_sigma"], saturation=None)


def pixel_um(cfg: dict, source: str) -> float:
    return cfg["camera"]["pixel_um"] * (2 if source == "raw" else 1)


def nominal_scale(cfg: dict, source: str) -> float:
    """arcsec/px from the nominal focal length (used only until a plate solution exists)."""
    return 206264.806 * pixel_um(cfg, source) * 1e-6 / (cfg["camera"]["focal_mm_nominal"] * 1e-3)


def load_mask(cfg: dict, source: str, log=print) -> np.ndarray:
    d = out_dir(cfg, source)
    m = hotpix.load(d)
    if m is None:
        log("hot-pixel mask not found; building it first (same as the 'hotpix' command)")
        m = run_hotpix(cfg, source, log)
    return m


def process_frame(path: Path, source: str, cfg: dict, mask: np.ndarray | None, k_report=()):
    """Read -> background -> detect -> centroid. Returns (stars, counts, timings, info)."""
    s = src_cfg(cfg, source)
    tm = {}
    t0 = time.perf_counter()
    img, meta = io.read_frame(path, source, s.get("linearize", True))
    tm["read_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    bg, sg, _ = background.estimate(img, box=s["background_box"], mask=mask)
    tm["background_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    res = img - bg
    if mask is not None:
        res[mask] = 0.0
    counts = {f"n_k{k:g}": detect.count_for_k(res, sg, detect_params(cfg, source, k), k) for k in k_report}
    sat = cfg["centroid"]["saturation"] if cfg["centroid"]["saturation"] is not None else meta["saturation"]
    stars = detect.detect(img, bg, sg, detect_params(cfg, source), centroid_params(cfg, source),
                          hot_mask=mask, saturation=sat, res=res)
    tm["detect_centroid_s"] = time.perf_counter() - t0
    info = {"shape": img.shape, "bg_median": float(np.median(bg)), "sigma_median": float(np.median(sg)),
            "bg_min": float(bg.min()), "bg_max": float(bg.max()), "saturation": sat}
    return stars, counts, tm, info, (img, bg, sg)


# ------------------------------------------------------------------ stage 2
def run_hotpix(cfg: dict, source: str, log=print) -> np.ndarray:
    files = data_files(cfg, source)
    h, s = cfg["hotpix"], src_cfg(cfg, source)
    log(f"hotpix: {len(files)} {source} frames, k={h['k']}, min_fraction={h['min_fraction']}")
    mask, info = hotpix.build_mask(files, source, h["k"], h["min_fraction"], s["background_box"],
                                   s.get("linearize", True), h["grow"], log)
    hotpix.save(mask, info, out_dir(cfg, source))
    log(f"hot pixels: {info['hot_pixels']} ({100 * info['hot_fraction']:.4f} % of {info['shape'][1]}x{info['shape'][0]}),"
        f" {info['clusters']} clusters, largest {info['largest_cluster_px']} px")
    log(f"pixels high in >=1 frame: {info['pixels_high_in_ge_1_frame']}  (mostly moving stars and noise)")
    return mask


def run_detect_preview(cfg: dict, source: str, log=print) -> dict:
    files = data_files(cfg, source)
    idx = cfg["detect"]["sample_frame"]
    idx = len(files) // 2 if idx is None else int(idx)
    mask = load_mask(cfg, source, log)
    stars, counts, tm, info, (img, bg, sg) = process_frame(files[idx], source, cfg, mask, cfg["detect"]["k_report"])
    d = out_dir(cfg, source)
    # star counts after full refinement for every k (k sweep)
    per_k = {}
    res = img - bg
    res[mask] = 0.0
    for k in cfg["detect"]["k_report"]:
        st = detect.detect(img, bg, sg, detect_params(cfg, source, k), centroid_params(cfg, source),
                           hot_mask=mask, saturation=info["saturation"], res=res)
        per_k[f"k{k:g}"] = {"components": counts[f"n_k{k:g}"], "stars_centroided": int(len(st["x"])),
                            "median_snr": float(np.median(st["snr"])) if len(st["x"]) else None}
    ref = sep_reference(img - bg, stars, sg)
    summary = {"source": source, "frame": files[idx].name, "frame_index": idx, "shape": list(img.shape),
               "background_median": info["bg_median"], "background_range": [info["bg_min"], info["bg_max"]],
               "sigma_median": info["sigma_median"], "saturation_level": info["saturation"],
               "k_main": cfg["detect"]["k"], "per_k": per_k, "stars": int(len(stars["x"])),
               "fwhm_median_px": float(np.median(stars["fwhm"])), "ellipticity_median": float(np.median(stars["ellipticity"])),
               "sep_comparison": ref, "timing_s_laptop_windows11": {k: round(v, 3) for k, v in tm.items()},
               "hot_pixels_masked": int(mask.sum())}
    (d / "detect_sample.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    from m7lab import report
    report.plot_detection(img, bg, stars, mask, summary, d / "detect_sample.png")
    report.plot_background(bg, sg, summary, d / "background_sample.png")
    log(f"frame {files[idx].name} ({source}, {img.shape[1]}x{img.shape[0]}): B median {info['bg_median']:.2f}"
        f" [{info['bg_min']:.2f}..{info['bg_max']:.2f}], sigma_B median {info['sigma_median']:.3f}")
    for k, v in per_k.items():
        log(f"  {k}: components {v['components']:5d}  centroided stars {v['stars_centroided']:5d}"
            f"  median SNR {v['median_snr'] if v['median_snr'] is None else round(v['median_snr'], 1)}")
    log(f"  main k={cfg['detect']['k']:g}: FWHM median {summary['fwhm_median_px']:.2f} px,"
        f" ellipticity median {summary['ellipticity_median']:.2f}")
    if ref:
        log(f"  vs sep.winpos: n={ref['n']}, median offset ({ref['median_dx']:+.3f}, {ref['median_dy']:+.3f}) px,"
            f" RMS difference {ref['rms_diff_px']:.3f} px")
    log(f"  timing: " + ", ".join(f"{k} {v:.2f}" for k, v in tm.items()))
    log("files: detect_sample.png, background_sample.png, detect_sample.json")
    return summary


def sep_reference(res: np.ndarray, stars: dict, sg: np.ndarray) -> dict | None:
    """Independent check with sep's windowed positions (validation only, not the main method)."""
    try:
        import sep
    except ImportError:
        return None
    if len(stars["x"]) == 0:
        return None
    data = np.ascontiguousarray(res, dtype=np.float64)
    sig = np.clip(stars["fwhm"] / 2.3548, 0.5, 5.0)
    xw, yw, flag = sep.winpos(data, stars["x"], stars["y"], sig)
    ok = (flag == 0) & np.isfinite(xw) & np.isfinite(yw)
    dx, dy = stars["x"][ok] - xw[ok], stars["y"][ok] - yw[ok]
    return {"n": int(ok.sum()), "median_dx": float(np.median(dx)), "median_dy": float(np.median(dy)),
            "rms_diff_px": float(np.sqrt(np.mean(dx ** 2 + dy ** 2)))}


# ------------------------------------------------------------------ stage 3
FRAME_FIELDS = ["index", "file", "t_start_local", "t_exif_mid_s", "t_interval_mid_s", "n_stars",
                "n_k3", "n_k5", "n_k8", "n_matched", "n_inliers", "n_central", "corr_ratio",
                "csim_tx_px", "csim_ty_px", "csim_rot_deg", "dx_central_px", "dy_central_px", "dx_all_px", "dy_all_px",
                "sim_tx_px", "sim_ty_px", "sim_rot_deg", "sim_scale", "sim_rms_px", "affine_rms_px",
                "fwhm_median_px", "ellipticity_median", "eccentricity_median", "snr_median",
                "bg_median", "sigma_median", "read_s", "background_s", "detect_centroid_s", "match_s"]


def run_analyze(cfg: dict, source: str, log=print) -> dict:
    t_all = time.perf_counter()
    files = data_files(cfg, source)
    infos = io.frame_infos(files)
    mask = load_mask(cfg, source, log)
    s = src_cfg(cfg, source)
    log(f"analyze: {len(files)} {source} frames")
    per = []
    shape = None
    for i, f in enumerate(files):
        stars, counts, tm, info, _ = process_frame(f, source, cfg, mask, cfg["detect"]["k_report"])
        shape = info["shape"]
        per.append((stars, counts, tm, info))
        if (i + 1) % 10 == 0 or i + 1 == len(files):
            log(f"  detected {i + 1}/{len(files)}  ({time.perf_counter() - t_all:.1f} s)")
    ref_sel = cfg["match"]["reference"]
    ref_i = {"first": 0, "middle": len(files) // 2}.get(ref_sel, None)
    ref_i = int(ref_sel) if ref_i is None else ref_i
    ref = per[ref_i][0]
    rng = np.random.default_rng(cfg["match"]["seed"])
    t_ref_mid = infos[ref_i].t_mid_local
    interval = cfg["camera"]["interval_s"]
    h, w = shape
    cf = cfg["drift"]["central_fraction"]
    rows, pairs = [], []
    for i, (stars, counts, tm, info) in enumerate(per):
        t0 = time.perf_counter()
        m = match.match(ref, stars, shape, s["match_radius_px"], s["ransac_px"], s["corr_bin"],
                        cfg["match"]["max_stars_corr"], cfg["match"]["ransac_trials"], rng)
        tm["match_s"] = time.perf_counter() - t0
        xr, yr = ref["x"][m.ref_idx], ref["y"][m.ref_idx]
        xc, yc = stars["x"][m.cur_idx], stars["y"][m.cur_idx]
        inl = m.inlier
        central = inl & (np.abs(xc - w / 2) < cf * w / 2) & (np.abs(yc - h / 2) < cf * h / 2)
        pairs.append(np.c_[np.full(inl.size, i), m.ref_idx, xr, yr, xc, yc, inl, central])
        # main metric: similarity fitted to the central-region stars, evaluated at the image centre.
        # (A plain median of the central stars is biased by the field rotation, because the median
        # star position is not at the centre.)
        csim = {"tx": np.nan, "ty": np.nan, "rot": np.nan}
        if central.sum() >= 3:
            cc = np.array([w / 2.0, h / 2.0])
            a, b = match.fit_similarity(np.c_[xr, yr][central] - cc, np.c_[xc, yc][central] - cc)
            csim = {"tx": float(b.real), "ty": float(b.imag), "rot": float(np.degrees(np.angle(a)))}
        med = lambda a, sel: float(np.median(a[sel])) if sel.any() else np.nan  # noqa: E731
        rows.append({
            "index": i, "file": files[i].name, "t_start_local": infos[i].t_start_local.isoformat(timespec="milliseconds"),
            "t_exif_mid_s": (infos[i].t_mid_local - t_ref_mid).total_seconds(),
            "t_interval_mid_s": (i - ref_i) * interval,
            "n_stars": len(stars["x"]), "n_k3": counts.get("n_k3"), "n_k5": counts.get("n_k5"),
            "n_k8": counts.get("n_k8"), "n_matched": int(inl.size), "n_inliers": int(inl.sum()),
            "n_central": int(central.sum()), "corr_ratio": m.corr_ratio,
            "csim_tx_px": csim["tx"], "csim_ty_px": csim["ty"], "csim_rot_deg": csim["rot"],
            "dx_central_px": med(xc - xr, central), "dy_central_px": med(yc - yr, central),
            "dx_all_px": med(xc - xr, inl), "dy_all_px": med(yc - yr, inl),
            "sim_tx_px": m.sim["tx"], "sim_ty_px": m.sim["ty"], "sim_rot_deg": m.sim["rot_deg"],
            "sim_scale": m.sim["scale"], "sim_rms_px": m.sim["rms_px"], "affine_rms_px": m.affine["rms_px"],
            "fwhm_median_px": float(np.median(stars["fwhm"])) if len(stars["x"]) else np.nan,
            "ellipticity_median": float(np.median(stars["ellipticity"])) if len(stars["x"]) else np.nan,
            "eccentricity_median": float(np.median(stars["eccentricity"])) if len(stars["x"]) else np.nan,
            "snr_median": float(np.median(stars["snr"])) if len(stars["x"]) else np.nan,
            "bg_median": info["bg_median"], "sigma_median": info["sigma_median"],
            **{k: round(v, 4) for k, v in tm.items()},
        })
    d = out_dir(cfg, source)
    with open(d / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FRAME_FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    allst = {k: np.concatenate([p[0][k] for p in per]) for k in per[0][0]}
    allst["frame"] = np.concatenate([np.full(len(p[0]["x"]), i) for i, p in enumerate(per)])
    np.savez_compressed(d / "stars.npz", **allst)
    np.savez_compressed(d / "pairs.npz", pairs=np.concatenate(pairs),
                        columns=np.array(["frame", "ref_idx", "x_ref", "y_ref", "x", "y", "inlier", "central"]))
    result = summarize_drift(cfg, source, rows, ref_i, shape)
    result["timing_total_s_laptop_windows11"] = round(time.perf_counter() - t_all, 1)
    (d / "drift.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print_drift(result, log)
    log("files: frames.csv, stars.npz, pairs.npz, drift.json")
    return result


def summarize_drift(cfg: dict, source: str, rows: list[dict], ref_i: int, shape) -> dict:
    col = lambda k: np.array([r[k] for r in rows], dtype=float)  # noqa: E731
    out = {"source": source, "reference_frame": ref_i, "image_shape": list(shape), "frames": len(rows),
           "central_fraction": cfg["drift"]["central_fraction"], "fits": {}}
    for tname in ("t_exif_mid_s", "t_interval_mid_s"):
        t = col(tname)
        for metric, (kx, ky) in {"central_similarity": ("csim_tx_px", "csim_ty_px"),
                                 "central_median": ("dx_central_px", "dy_central_px"),
                                 "all_median": ("dx_all_px", "dy_all_px"),
                                 "similarity_centre": ("sim_tx_px", "sim_ty_px")}.items():
            r = drift.rate_2d(t, col(kx), col(ky))
            out["fits"][f"{metric}|{tname}"] = {
                "speed_px_s": r["speed_px_s"], "speed_err_px_s": r["speed_err_px_s"],
                "vx_px_s": r["fit_x"]["slope"], "vy_px_s": r["fit_y"]["slope"],
                "vx_err": r["fit_x"]["slope_err"], "vy_err": r["fit_y"]["slope_err"],
                "direction_deg": r["direction_deg"], "residual_rms_x_px": r["residual_rms_x_px"],
                "residual_rms_y_px": r["residual_rms_y_px"], "residual_rms_2d_px": r["residual_rms_2d_px"],
                "n": r["fit_x"]["n"]}
        rot = drift.linfit(t, col("sim_rot_deg"))
        sc = drift.linfit(t, col("sim_scale"))
        out["fits"][f"rotation|{tname}"] = {"slope_deg_s": rot["slope"], "slope_err": rot["slope_err"], "rms_deg": rot["rms"]}
        out["fits"][f"scale|{tname}"] = {"slope_per_s": sc["slope"], "slope_err": sc["slope_err"], "rms": sc["rms"]}
    te, ti = col("t_exif_mid_s"), col("t_interval_mid_s")
    out["timestamps"] = {"interval_nominal_s": cfg["camera"]["interval_s"],
                         "exif_interval_median_s": float(np.median(np.diff(te))),
                         "exif_interval_min_s": float(np.min(np.diff(te))),
                         "exif_interval_max_s": float(np.max(np.diff(te))),
                         "exif_span_s": float(te[-1] - te[0]), "interval_model_span_s": float(ti[-1] - ti[0]),
                         "max_abs_exif_minus_model_s": float(np.max(np.abs((te - te[ref_i]) - (ti - ti[ref_i]))))}
    out["stars"] = {k: {"min": float(np.nanmin(col(k))), "median": float(np.nanmedian(col(k))),
                        "max": float(np.nanmax(col(k)))}
                    for k in ("n_stars", "n_k3", "n_k5", "n_k8", "n_inliers", "n_central",
                              "fwhm_median_px", "ellipticity_median", "snr_median")}
    out["timing_per_frame_median_s"] = {k: float(np.median(col(k))) for k in
                                        ("read_s", "background_s", "detect_centroid_s", "match_s")}
    ns = nominal_scale(cfg, source)
    v = out["fits"]["central_similarity|t_exif_mid_s"]["speed_px_s"]
    th = drift.theory_arcsec_per_s(cfg["target"]["dec_deg"])
    out["nominal_check"] = {"scale_arcsec_px_nominal": ns, "dec_nominal_deg": cfg["target"]["dec_deg"],
                            "measured_arcsec_s_nominal_scale": v * ns, "theory_arcsec_s": th,
                            "percent_error_nominal": drift.percent_error(v * ns, th),
                            "note": "nominal focal length and target Dec; final values use the plate solution (report)"}
    return out


def print_drift(r: dict, log=print) -> None:
    log(f"\nreference frame {r['reference_frame']}; stars per frame (k={5}): "
        f"min {r['stars']['n_stars']['min']:.0f}, median {r['stars']['n_stars']['median']:.0f}, max {r['stars']['n_stars']['max']:.0f};"
        f" RANSAC inliers median {r['stars']['n_inliers']['median']:.0f}, central median {r['stars']['n_central']['median']:.0f}")
    ts = r["timestamps"]
    log(f"timestamps: EXIF interval median {ts['exif_interval_median_s']:.3f} s (min {ts['exif_interval_min_s']:.2f},"
        f" max {ts['exif_interval_max_s']:.2f}) vs nominal {ts['interval_nominal_s']} s;"
        f" span {ts['exif_span_s']:.1f} s vs {ts['interval_model_span_s']:.1f} s")
    for key in ("central_similarity|t_exif_mid_s", "central_similarity|t_interval_mid_s",
                "central_median|t_exif_mid_s", "similarity_centre|t_exif_mid_s"):
        f = r["fits"][key]
        log(f"{key:38s} v =({f['vx_px_s']:+.4f}, {f['vy_px_s']:+.4f}) px/s  |v| = {f['speed_px_s']:.4f} ± {f['speed_err_px_s']:.4f} px/s"
            f"  dir {f['direction_deg']:.1f}°  resid RMS x {f['residual_rms_x_px']:.3f} y {f['residual_rms_y_px']:.3f} px")
    rot = r["fits"]["rotation|t_exif_mid_s"]
    sc = r["fits"]["scale|t_exif_mid_s"]
    log(f"similarity rotation rate {rot['slope_deg_s'] * 3600:+.4f} deg/h (± {rot['slope_err'] * 3600:.4f});"
        f" scale rate {sc['slope_per_s'] * 3600:+.2e} /h")
    n = r["nominal_check"]
    log(f"nominal check (75 mm, Dec {n['dec_nominal_deg']}): {n['measured_arcsec_s_nominal_scale']:.3f} \"/s vs theory"
        f" {n['theory_arcsec_s']:.3f} \"/s ({n['percent_error_nominal']:+.2f} %) - final numbers use the plate solution")
