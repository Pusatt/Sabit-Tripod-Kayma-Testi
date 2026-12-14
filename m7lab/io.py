"""Frame input: CR2 (half_size green, linear) and camera JPEG, plus EXIF timing.

CR2: the green photosites of each 2x2 Bayer cell are averaged after black-level subtraction.
This is the "half_size" image (2601 x 1732 for the EOS 600D), linear in photo-electrons, with no
demosaicing, white balance or tone curve.

JPEG: the green channel of the camera JPEG at full resolution (5184 x 3456). The JPEG is
gamma-encoded by the camera; optional inverse-sRGB linearisation approximates linear intensity
(the true Canon tone curve is unknown, so this is an approximation).

Frames are read one at a time (target: Raspberry Pi 3B+ with 1 GB RAM).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SOURCES = ("raw", "jpg")


@dataclass
class FrameInfo:
    index: int
    path: Path
    t_start_local: datetime        # EXIF DateTimeOriginal + SubSecTimeOriginal (camera clock)
    subsec_available: bool
    exposure_s: float

    @property
    def t_mid_local(self) -> datetime:
        return self.t_start_local + timedelta(seconds=self.exposure_s / 2)


def list_frames(folder: Path, source: str) -> list[Path]:
    ext = "CR2" if source == "raw" else "JPG"
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.upper() == f".{ext}")
    if not files:
        raise FileNotFoundError(f"no .{ext} files in {folder}")
    return files


def read_exif(path: Path) -> dict:
    import exifread
    with open(path, "rb") as fh:
        tags = exifread.process_file(fh, details=False, stop_tag="SubSecTimeOriginal")
    dto = tags.get("EXIF DateTimeOriginal")
    if dto is None:
        raise ValueError(f"{path.name}: no EXIF DateTimeOriginal")
    t = datetime.strptime(str(dto), "%Y:%m:%d %H:%M:%S")
    sub = str(tags.get("EXIF SubSecTimeOriginal", "")).strip()
    if sub.isdigit():
        t += timedelta(seconds=int(sub) / 10 ** len(sub))
    exp = tags.get("EXIF ExposureTime")
    exposure = float(exp.values[0]) if exp is not None else float("nan")
    return {"t_start": t, "subsec": sub.isdigit(), "exposure_s": exposure,
            "iso": str(tags.get("EXIF ISOSpeedRatings", "")),
            "focal_mm": str(tags.get("EXIF FocalLength", ""))}


def frame_infos(files: list[Path]) -> list[FrameInfo]:
    out = []
    for i, f in enumerate(files):
        e = read_exif(f)
        out.append(FrameInfo(i, f, e["t_start"], e["subsec"], e["exposure_s"]))
    return out


def to_utc(t_local: datetime, utc_offset_h: float) -> datetime:
    return (t_local - timedelta(hours=utc_offset_h)).replace(tzinfo=timezone.utc)


def read_raw_green(path: Path) -> tuple[np.ndarray, dict]:
    """Half-size linear green image (float32, ADU above black) and metadata."""
    import rawpy
    with rawpy.imread(str(path)) as raw:
        img = raw.raw_image_visible
        pat = raw.raw_pattern            # 2x2 colour indices
        desc = raw.color_desc.decode()
        black = np.asarray(raw.black_level_per_channel, dtype=np.float32)
        white = float(raw.white_level)
        h, w = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
        acc = np.zeros((h // 2, w // 2), dtype=np.float32)
        n = 0
        for r in range(2):
            for c in range(2):
                ci = int(pat[r, c])
                if desc[ci] == "G":
                    acc += img[r:h:2, c:w:2].astype(np.float32) - black[ci]
                    n += 1
        g = acc / n
    meta = {"saturation": float(white - black.max()), "binning": 2, "black": black.tolist(),
            "white": white, "shape_full": [int(img.shape[0]), int(img.shape[1])]}
    return g, meta


def _srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def read_jpg_green(path: Path, linearize: bool = True) -> tuple[np.ndarray, dict]:
    """Full-resolution JPEG green channel (float32). Linearised to 0..255 scale if requested."""
    from PIL import Image
    with Image.open(path) as im:
        g = np.asarray(im.getchannel("G"), dtype=np.float32)
    if linearize:
        g = (_srgb_to_linear(g / 255.0) * 255.0).astype(np.float32)
    return g, {"saturation": 250.0 if not linearize else float(_srgb_to_linear(np.array(250 / 255)) * 255),
               "binning": 1, "linearized": linearize}


def read_frame(path: Path, source: str, jpg_linearize: bool = True) -> tuple[np.ndarray, dict]:
    if source == "raw":
        return read_raw_green(path)
    if source == "jpg":
        return read_jpg_green(path, jpg_linearize)
    raise ValueError(f"unknown source '{source}'")
