"""Configuration loading: built-in defaults deep-merged with a YAML or JSON file."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"

DEFAULTS: dict[str, Any] = {
    "paths": {
        "raw_dir": "Fotolar/CR2",
        "jpg_dir": "Fotolar/JPG",
        "results": "results",
    },
    "site": {"lat_deg": 40.0, "lon_deg": 33.0, "utc_offset_h": 3.0},
    "camera": {
        "model": "Canon EOS 600D",
        "pixel_um": 4.30,
        "focal_mm_nominal": 75.0,
        "exposure_s": 2.0,
        "interval_s": 8.0,
    },
    "target": {"ra_h": 2.1, "dec_deg": 22.0},
    "centroid": {
        "half": 5,
        "iterations": 4,
        "threshold_sigma": 2.0,
        "saturation": None,
    },
    "sources": {
        "raw": {"background_box": 64, "centroid_half": 5, "min_area": 3, "edge": 16,
                "match_radius_px": 3.0, "ransac_px": 1.0, "corr_bin": 2},
        "jpg": {"background_box": 128, "centroid_half": 7, "min_area": 4, "edge": 32,
                "match_radius_px": 6.0, "ransac_px": 2.0, "corr_bin": 4, "linearize": True},
    },
    "hotpix": {"k": 3.0, "min_fraction": 0.5, "grow": 0},
    "detect": {"k": 5.0, "k_report": [3.0, 5.0, 8.0], "max_area": 2000, "smooth_sigma": 0.0,
               "reject_saturated": True, "sample_frame": None},
    "match": {"reference": "middle", "max_stars_corr": 300, "ransac_trials": 400, "seed": 7},
    "drift": {"central_fraction": 0.5},
    "solve": {
        "astap": "C:/Program Files/astap/astap_cli.exe",
        "database_dir": None,
        "radius_hinted_deg": 10.0,
        "radius_unhinted_deg": 180.0,
        "max_stars": 500,
        "downsample": 0,
        "timeout_s": 180,
        "hinted_every": 1,
        "unhinted_every": 5,
        "blind_frames": [0],
    },
    "synth": {
        "seed": 20261214,
        "image_size": 640,
        "spacing": 32,
        "frames_per_cell": 3,
        "background_e": 800.0,
        "read_noise_e": 3.0,
        "sigmas": [0.8, 1.2, 1.6, 2.4, 3.2],
        "snrs": [5, 7, 10, 15, 20, 30, 50, 100, 200],
        "threshold_variants": [None, 0.0, 1.0, 2.0],
        "scenario": {
            "sigma": 1.2,
            "snr": 30,
            "trail_px": [0.0, 1.2],
            "shift_px": [0.3, 4.7],
            "n_pairs": 20,
        },
    },
}


class ConfigError(ValueError):
    """Raised for a missing or malformed configuration file."""


def _merge(base: dict, over: dict, where: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        key = f"{where}{k}"
        if k not in out:
            raise ConfigError(f"unknown configuration key '{key}'")
        if isinstance(out[k], dict):
            if not isinstance(v, dict):
                raise ConfigError(f"'{key}' must be a mapping")
            out[k] = _merge(out[k], v, key + ".")
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load defaults, overridden by `path` (YAML or JSON). Missing default file is allowed."""
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.is_file():
        if path == DEFAULT_CONFIG:
            return copy.deepcopy(DEFAULTS)
        raise ConfigError(f"configuration file not found: {path}")
    text = path.read_text(encoding="utf-8-sig")
    try:
        if path.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            import yaml
            data = yaml.safe_load(text)
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"cannot parse {path.name}: {exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name}: top level must be a mapping")
    return _merge(DEFAULTS, data)


def resolve(cfg: dict, key: str) -> Path:
    """Resolve a path from cfg['paths'] relative to the project root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p
