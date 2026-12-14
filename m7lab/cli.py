"""Command-line entry point:  python -m m7lab.cli <command> [options]

Commands: synth, hotpix, analyze, solve, report.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from m7lab import __version__
from m7lab.config import DEFAULT_CONFIG, ConfigError, load_config, resolve

def cmd_synth(cfg: dict, args) -> int:
    from m7lab import synth

    out = Path(args.out) if args.out else resolve(cfg, "results") / "synth"
    print(f"synth: centroid sweep {'(quick) ' if args.quick else ''}-> {out}")
    t0 = time.perf_counter()
    res = synth.run(cfg, out, quick=args.quick)
    rows, s = res["rows"], res["summary"]
    dm = s["default_method"]
    print(f"\nRMS centroid error per axis [px], method {dm} (Cramér–Rao bound in brackets)")
    sigmas = sorted({r["sigma_px"] for r in rows})
    snrs = sorted({r["snr"] for r in rows})
    print("  SNR " + "".join(f"  sigma={sg:<4g}       " for sg in sigmas))
    for snr in snrs:
        cells = []
        for sg in sigmas:
            r = next(r for r in rows if r["sigma_px"] == sg and r["snr"] == snr and r["method"] == dm)
            cells.append(f"{r['rms_axis_px']:7.4f} [{r['crlb_axis_px']:.4f}]")
        print(f"  {snr:>3} " + "  ".join(cells))
    sc = s["shift_scenario"]
    print("\nshift scenario (trailed stars, known shift between two frames)")
    print(f"  sigma={sc['sigma_px']} px  SNR={sc['snr']}  trail={sc['trail_px']} px  "
          f"true shift={sc['true_shift_px']} px  stars/frame={sc['stars_per_frame']}  pairs={sc['n_pairs']}")
    print(f"  median-shift error, mean over pairs [px]: dx={sc['median_shift_error_mean_px'][0]:+.4f}  "
          f"dy={sc['median_shift_error_mean_px'][1]:+.4f}")
    print(f"  median-shift error, RMS over pairs  [px]: dx={sc['median_shift_error_rms_px'][0]:.4f}  "
          f"dy={sc['median_shift_error_rms_px'][1]:.4f}")
    print(f"  single-star shift error RMS (radial) [px]: {sc['single_star_shift_error_rms_px']:.4f}")
    print(f"\nfiles: centroid_sweep.csv, centroid_error_vs_snr.png, synth_summary.json")
    print(f"done in {time.perf_counter() - t0:.1f} s (laptop, Windows 11)")
    return 0


def _timed(fn, *a) -> int:
    t0 = time.perf_counter()
    fn(*a)
    print(f"done in {time.perf_counter() - t0:.1f} s (laptop, Windows 11)")
    return 0


def cmd_hotpix(cfg: dict, args) -> int:
    from m7lab import pipeline
    return _timed(pipeline.run_hotpix, cfg, args.source)


def cmd_detect(cfg: dict, args) -> int:
    from m7lab import pipeline
    if args.frame is not None:
        cfg["detect"]["sample_frame"] = args.frame
    return _timed(pipeline.run_detect_preview, cfg, args.source)


def cmd_analyze(cfg: dict, args) -> int:
    from m7lab import pipeline
    return _timed(pipeline.run_analyze, cfg, args.source)


def cmd_solve(cfg: dict, args) -> int:
    from m7lab import solve
    return _timed(solve.run_solve, cfg, args.source)


def cmd_annotate(cfg: dict, args) -> int:
    from m7lab import annotate
    p = annotate.annotate(cfg, args.source, args.frame)
    print(f"annotated plate-solved frame: {p}")
    return 0


def cmd_report(cfg: dict, args) -> int:
    from m7lab import report
    return _timed(report.run_report, cfg)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="m7lab", description="M7 laboratory validation pipeline")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML or JSON configuration file")
    p.add_argument("--version", action="version", version=f"m7lab {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="command")

    s = sub.add_parser("synth", help="synthetic centroiding accuracy sweep (DDR simulation)")
    s.add_argument("--quick", action="store_true", help="small sweep for a fast check")
    s.add_argument("--out", help="output folder (default: results/synth)")

    for name, helptext in (("hotpix", "hot-pixel mask from the frame series"),
                           ("detect", "background and star detection on one sample frame (with figure)"),
                           ("analyze", "detection, centroiding, matching and drift for all frames"),
                           ("solve", "plate solving with ASTAP")):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("--source", choices=["raw", "jpg"], default="raw",
                        help="raw = CR2 half_size, jpg = camera JPEG (default raw)")
        if name == "detect":
            sp.add_argument("--frame", type=int, help="frame index (default: middle frame)")
    an = sub.add_parser("annotate", help="real frame with the plate-solved RA/Dec grid and named stars")
    an.add_argument("--source", choices=["raw", "jpg"], default="jpg")
    an.add_argument("--frame", type=int, help="frame index (default: middle frame)")
    sub.add_parser("report", help="plots, per-frame CSV, summary.md and the RAW-JPEG comparison")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    handlers = {"synth": cmd_synth, "hotpix": cmd_hotpix, "detect": cmd_detect, "analyze": cmd_analyze,
                "solve": cmd_solve, "annotate": cmd_annotate, "report": cmd_report}
    try:
        return handlers[args.cmd](cfg, args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
