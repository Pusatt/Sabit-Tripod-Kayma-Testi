r"""Stage 0 environment check: package versions, one CR2/JPEG read, EXIF time, ASTAP presence.

Usage:  .\.venv\Scripts\python.exe scripts\check_env.py [--astap PATH] [--db PATH]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def versions() -> None:
    import astropy, cv2, exifread, matplotlib, numpy, PIL, rawpy, scipy, skimage, yaml
    print(f"python   {sys.version.split()[0]}")
    for name, mod in [("numpy", numpy), ("scipy", scipy), ("rawpy", rawpy), ("astropy", astropy),
                      ("matplotlib", matplotlib), ("opencv", cv2), ("skimage", skimage),
                      ("exifread", exifread), ("pillow", PIL), ("pyyaml", yaml)]:
        print(f"{name:9s}{mod.__version__}")
    print(f"libraw   {'.'.join(map(str, rawpy.libraw_version))}")


def read_one(raw_dir: Path, jpg_dir: Path) -> None:
    import exifread
    import numpy as np
    import rawpy
    from PIL import Image

    cr2 = sorted(raw_dir.glob("*.CR2"))
    jpg = sorted(jpg_dir.glob("*.JPG"))
    print(f"\nfiles    CR2={len(cr2)}  JPG={len(jpg)}")
    if not cr2 or not jpg:
        raise SystemExit("ERROR: no CR2/JPG files found")

    t0 = time.perf_counter()
    with rawpy.imread(str(cr2[0])) as raw:
        vis = raw.raw_image_visible
        pattern = raw.raw_pattern.tolist()
        desc = raw.color_desc.decode()
        white = raw.white_level
        black = raw.black_level_per_channel
        rgb = raw.postprocess(half_size=True, use_camera_wb=False, no_auto_bright=True,
                              gamma=(1, 1), output_bps=16, user_flip=0)
    dt = time.perf_counter() - t0
    print(f"CR2      {cr2[0].name}: raw {vis.shape} pattern={pattern} colors={desc} "
          f"white={white} black={black}")
    print(f"         half_size RGB {rgb.shape} {rgb.dtype} G-median={np.median(rgb[..., 1]):.0f} "
          f"G-max={rgb[..., 1].max()}  read {dt:.2f} s")

    with Image.open(jpg[0]) as im:
        print(f"JPG      {jpg[0].name}: {im.size} mode={im.mode}")

    with open(cr2[0], "rb") as fh:
        tags = exifread.process_file(fh, details=False)
    for key in ("EXIF DateTimeOriginal", "EXIF SubSecTimeOriginal", "EXIF ExposureTime",
                "EXIF ISOSpeedRatings", "EXIF FocalLength", "EXIF FNumber"):
        print(f"EXIF     {key:26s} {tags.get(key)}")


def astap(exe: str | None, db: str | None) -> None:
    print()
    cand = [exe] if exe else [r"C:\Program Files\astap\astap_cli.exe",
                              str(ROOT / "tools" / "astap_cli" / "astap_cli.exe"),
                              r"C:\Program Files\astap\astap.exe"]
    found = next((c for c in cand if c and Path(c).is_file()), None) or shutil.which("astap_cli")
    if not found:
        print("ASTAP    NOT FOUND (checked: " + "; ".join(c for c in cand if c) + ")")
        return
    print(f"ASTAP    {found}")
    try:
        out = subprocess.run([found, "-h"], capture_output=True, text=True, timeout=30)
        head = (out.stdout or out.stderr).strip().splitlines()[:3]
        print("         " + "\n         ".join(head) if head else "         (no help text)")
    except Exception as exc:  # noqa: BLE001
        print(f"         could not run: {exc}")
    dbdir = Path(db) if db else Path(found).parent
    files = sorted(p.name for p in dbdir.glob("*.*") if p.suffix[1:].isdigit())
    groups = sorted({f[:3].upper() for f in files})
    print(f"DB dir   {dbdir}: {len(files)} database files, prefixes {groups or 'NONE'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "Fotolar" / "CR2"))
    ap.add_argument("--jpg", default=str(ROOT / "Fotolar" / "JPG"))
    ap.add_argument("--astap", default=None)
    ap.add_argument("--db", default=None)
    a = ap.parse_args()
    versions()
    read_one(Path(a.raw), Path(a.jpg))
    astap(a.astap, a.db)


if __name__ == "__main__":
    main()
