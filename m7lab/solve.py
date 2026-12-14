"""ASTAP command-line wrapper and the plate-solving series.

Parameters are those printed by `astap_cli -h` (CLI-2026.11.01) and the official manual
(hnsky.org/astap.htm): -f file, -ra hours, -spd (Dec + 90) degrees, -fov field height in degrees
(0 = auto), -r search radius in degrees, -s max stars, -z downsample (0 = auto), -o output base,
-wcs, -log. ASTAP writes <out>.ini (PLTSOLVD, CRPIX1/2, CRVAL1/2, CDELT1/2, CROTA1/2, CD1_1...)
and <out>.wcs. Exit code 0 means solved.

Modes:
  hinted   : RA/Dec hint (target), FOV and a 10 deg search radius
  unhinted : no RA/Dec hint, FOV given, 180 deg search radius
  blind    : no RA/Dec hint, -fov 0 (auto)

CR2 frames are written as 16-bit FITS (half_size green, hot pixels replaced by the background)
because the CLI does not read CR2; JPEG files are passed unchanged.
"""
from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from m7lab import background, drift, io
from m7lab.config import resolve


def parse_ini(path: Path) -> dict:
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            v = v.strip()
            try:
                out[k.strip()] = float(v)
            except ValueError:
                out[k.strip()] = v.strip('"')
    return out


def wcs_from_ini(d: dict):
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [d["CRPIX1"], d["CRPIX2"]]
    w.wcs.crval = [d["CRVAL1"], d["CRVAL2"]]
    w.wcs.cd = [[d["CD1_1"], d["CD1_2"]], [d["CD2_1"], d["CD2_2"]]]
    return w


def write_fits(img: np.ndarray, path: Path, date_obs_utc: str, exptime: float) -> None:
    from astropy.io import fits
    data = np.clip(np.rint(img), 0, 65535).astype(np.uint16)
    hdr = fits.Header()
    hdr["DATE-OBS"] = date_obs_utc
    hdr["EXPTIME"] = exptime
    hdr["COMMENT"] = "M7 lab: CR2 half_size green (2x2 Bayer green average), hot pixels replaced"
    fits.PrimaryHDU(data, hdr).writeto(path, overwrite=True)


def astap_args(exe: str, image: Path, out_base: Path, mode: str, fov: float, scfg: dict, target: dict) -> list[str]:
    args = [exe, "-f", str(image), "-o", str(out_base), "-wcs", "-s", str(scfg["max_stars"]),
            "-z", str(scfg["downsample"])]
    if scfg.get("database_dir"):
        args += ["-d", str(scfg["database_dir"])]
    if mode == "hinted":
        args += ["-ra", f"{target['ra_h']:.4f}", "-spd", f"{target['dec_deg'] + 90.0:.4f}",
                 "-fov", f"{fov:.3f}", "-r", str(scfg["radius_hinted_deg"])]
    elif mode == "unhinted":
        args += ["-fov", f"{fov:.3f}", "-r", str(scfg["radius_unhinted_deg"])]
    elif mode == "blind":
        args += ["-fov", "0", "-r", str(scfg["radius_unhinted_deg"])]
    else:
        raise ValueError(mode)
    return args


def run_astap(args: list[str], out_base: Path, timeout: float, shape: tuple[int, int]) -> dict:
    ini = out_base.with_suffix(".ini")
    for ext in (".ini", ".wcs"):
        out_base.with_suffix(ext).unlink(missing_ok=True)
    t0 = time.perf_counter()
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        code, tail = p.returncode, (p.stdout or p.stderr).strip().splitlines()[-1:]
    except subprocess.TimeoutExpired:
        code, tail = -1, ["timeout"]
    secs = time.perf_counter() - t0
    res = {"exit_code": code, "seconds": secs, "solved": False, "message": tail[0] if tail else ""}
    if ini.is_file():
        d = parse_ini(ini)
        res["solved"] = d.get("PLTSOLVD") == "T" and code == 0
        if res["solved"]:
            w = wcs_from_ini(d)
            h, wd = shape
            ra, dec = w.wcs_pix2world([[(wd + 1) / 2.0, (h + 1) / 2.0]], 1)[0]
            cd = np.array([[d["CD1_1"], d["CD1_2"]], [d["CD2_1"], d["CD2_2"]]])
            res.update({"ra_center_deg": float(ra), "dec_center_deg": float(dec),
                        "scale_arcsec_px": float(np.sqrt(abs(np.linalg.det(cd))) * 3600.0),
                        "rotation_deg": float(d.get("CROTA2", np.nan)),
                        "parity": "det<0" if np.linalg.det(cd) < 0 else "det>0",
                        "crval1": d["CRVAL1"], "crval2": d["CRVAL2"], "crpix1": d["CRPIX1"], "crpix2": d["CRPIX2"],
                        "cd1_1": d["CD1_1"], "cd1_2": d["CD1_2"], "cd2_1": d["CD2_1"], "cd2_2": d["CD2_2"]})
        elif "ERROR" in d:
            res["message"] = str(d["ERROR"])
    return res


FIELDS = ["index", "file", "mode", "solved", "exit_code", "seconds", "t_exif_mid_s", "t_start_local",
          "ra_center_deg", "dec_center_deg", "scale_arcsec_px", "rotation_deg", "parity",
          "crpix1", "crpix2", "crval1", "crval2", "cd1_1", "cd1_2", "cd2_1", "cd2_2", "message"]


def run_solve(cfg: dict, source: str, log=print) -> dict:
    from m7lab import hotpix, pipeline
    scfg, target = cfg["solve"], cfg["target"]
    exe = scfg["astap"]
    if not Path(exe).is_file():
        raise FileNotFoundError(f"ASTAP not found at {exe} (set solve.astap in the configuration)")
    files = pipeline.data_files(cfg, source)
    infos = io.frame_infos(files)
    ref_i = len(files) // 2
    d = pipeline.out_dir(cfg, source) / "solve"
    d.mkdir(parents=True, exist_ok=True)
    mask = hotpix.load(pipeline.out_dir(cfg, source))
    plan = []
    for i in range(len(files)):
        if i % scfg["hinted_every"] == 0:
            plan.append((i, "hinted"))
        if scfg["unhinted_every"] and i % scfg["unhinted_every"] == 0:
            plan.append((i, "unhinted"))
        if i in scfg["blind_frames"]:
            plan.append((i, "blind"))
    log(f"solve: {source}, {len(plan)} ASTAP runs ({sum(m == 'hinted' for _, m in plan)} hinted,"
        f" {sum(m == 'unhinted' for _, m in plan)} unhinted, {sum(m == 'blind' for _, m in plan)} blind)")
    rows = []
    fov_h = None
    t_all = time.perf_counter()
    for n, (i, mode) in enumerate(plan):
        f = files[i]
        prep = 0.0
        if source == "raw":
            fits_path = d / f"{f.stem}.fits"
            if not fits_path.is_file():
                t0 = time.perf_counter()
                img, _ = io.read_raw_green(f)
                if mask is not None and mask.any():
                    bg, _, _ = background.estimate(img, box=cfg["sources"]["raw"]["background_box"])
                    img[mask] = bg[mask]
                utc = io.to_utc(infos[i].t_mid_local, cfg["site"]["utc_offset_h"])
                write_fits(img, fits_path, utc.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3], infos[i].exposure_s)
                prep = time.perf_counter() - t0
            image = fits_path
        else:
            image = f
        if fov_h is None:
            if source == "raw":
                from astropy.io import fits
                shape = fits.getdata(image).shape
            else:
                from PIL import Image
                with Image.open(image) as im:
                    shape = (im.height, im.width)
            fov_h = shape[0] * pipeline.nominal_scale(cfg, source) / 3600.0
            log(f"  image {shape[1]}x{shape[0]}, nominal FOV height {fov_h:.2f} deg (75 mm)")
        out_base = d / f"{f.stem}_{mode}"
        r = run_astap(astap_args(exe, image, out_base, mode, fov_h, scfg, target), out_base,
                      scfg["timeout_s"], shape)
        r.update({"index": i, "file": f.name, "mode": mode, "prep_s": prep,
                  "t_exif_mid_s": (infos[i].t_mid_local - infos[ref_i].t_mid_local).total_seconds(),
                  "t_start_local": infos[i].t_start_local.isoformat(timespec="milliseconds")})
        rows.append(r)
        if (n + 1) % 10 == 0 or n + 1 == len(plan):
            ok = sum(x["solved"] for x in rows)
            log(f"  {n + 1}/{len(plan)} runs, {ok} solved ({time.perf_counter() - t_all:.1f} s)")
    with open(d / "solve.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, cfg, source, shape)
    summary["timing_total_s_laptop_windows11"] = round(time.perf_counter() - t_all, 1)
    (pipeline.out_dir(cfg, source) / "solve.json").write_text(json.dumps(summary, indent=2, default=float),
                                                              encoding="utf-8")
    print_summary(summary, log)
    if source == "raw" and not scfg.get("keep_fits", False):
        for p in d.glob("*.fits"):
            p.unlink()
    return summary


def summarize(rows: list[dict], cfg: dict, source: str, shape) -> dict:
    from m7lab import pipeline
    out = {"source": source, "image_shape": list(shape), "modes": {}}
    for mode in ("hinted", "unhinted", "blind"):
        rr = [r for r in rows if r["mode"] == mode]
        if not rr:
            continue
        ok = [r for r in rr if r["solved"]]
        secs = np.array([r["seconds"] for r in rr])
        out["modes"][mode] = {"attempts": len(rr), "solved": len(ok), "success_rate": len(ok) / len(rr),
                              "seconds_median": float(np.median(secs)), "seconds_max": float(np.max(secs)),
                              "seconds_mean": float(np.mean(secs))}
    ok = [r for r in rows if r["solved"] and r["mode"] == "hinted"]
    if len(ok) >= 3:
        t = np.array([r["t_exif_mid_s"] for r in ok])
        ra = np.degrees(np.unwrap(np.radians([r["ra_center_deg"] for r in ok])))
        dec = np.array([r["dec_center_deg"] for r in ok])
        sc = np.array([r["scale_arcsec_px"] for r in ok])
        rot = np.array([r["rotation_deg"] for r in ok])
        fra, fdec, frot = drift.linfit(t, ra), drift.linfit(t, dec), drift.linfit(t, rot)
        px_um = pipeline.pixel_um(cfg, source)
        focal = px_um * 1e-3 / np.radians(sc.mean() / 3600.0)
        out["ra_slope"] = {"measured_deg_s": fra["slope"], "err_deg_s": fra["slope_err"],
                           "sidereal_deg_s": drift.SIDEREAL_DEG_PER_S,
                           "percent_error": drift.percent_error(fra["slope"], drift.SIDEREAL_DEG_PER_S),
                           "residual_rms_arcsec": fra["rms"] * 3600.0,
                           "measured_arcsec_s": fra["slope"] * 3600.0, "n": fra["n"]}
        out["dec"] = {"mean_deg": float(dec.mean()), "std_arcsec": float(dec.std(ddof=1) * 3600.0),
                      "slope_arcsec_s": fdec["slope"] * 3600.0, "slope_err_arcsec_s": fdec["slope_err"] * 3600.0}
        out["scale"] = {"mean_arcsec_px": float(sc.mean()), "std_arcsec_px": float(sc.std(ddof=1)),
                        "pixel_um": px_um, "focal_length_mm": float(focal),
                        "focal_length_std_mm": float(focal * sc.std(ddof=1) / sc.mean()),
                        "nominal_scale_arcsec_px": pipeline.nominal_scale(cfg, source)}
        out["rotation"] = {"mean_deg": float(rot.mean()), "slope_deg_h": frot["slope"] * 3600.0,
                           "slope_err_deg_h": frot["slope_err"] * 3600.0}
        out["center"] = {"ra_deg_mid": float(np.interp(0.0, t, ra)), "dec_deg_mean": float(dec.mean())}
        out["parity"] = sorted({r["parity"] for r in ok})
    return out


def print_summary(s: dict, log=print) -> None:
    for m, v in s["modes"].items():
        log(f"{m:9s}: {v['solved']}/{v['attempts']} solved ({100 * v['success_rate']:.0f} %),"
            f" ASTAP wall time median {v['seconds_median']:.2f} s, max {v['seconds_max']:.2f} s")
    if "ra_slope" in s:
        r, dd, sc = s["ra_slope"], s["dec"], s["scale"]
        log(f"RA(centre) slope {r['measured_arcsec_s']:.4f} \"/s (± {r['err_deg_s'] * 3600:.4f}) vs sidereal"
            f" {r['sidereal_deg_s'] * 3600:.4f} \"/s -> {r['percent_error']:+.3f} %; residual RMS {r['residual_rms_arcsec']:.2f}\"")
        log(f"Dec(centre) mean {dd['mean_deg']:.4f} deg, std {dd['std_arcsec']:.2f}\", slope {dd['slope_arcsec_s']:+.4f}"
            f" ± {dd['slope_err_arcsec_s']:.4f} \"/s")
        log(f"scale {sc['mean_arcsec_px']:.4f} ± {sc['std_arcsec_px']:.4f} \"/px (nominal {sc['nominal_scale_arcsec_px']:.3f})"
            f" -> focal length {sc['focal_length_mm']:.2f} ± {sc['focal_length_std_mm']:.2f} mm")
        log(f"rotation (CROTA2) mean {s['rotation']['mean_deg']:.3f} deg, rate {s['rotation']['slope_deg_h']:+.3f} deg/h;"
            f" WCS parity {s['parity']}")
