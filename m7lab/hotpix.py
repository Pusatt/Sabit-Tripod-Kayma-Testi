"""Hot-pixel mask without dark frames.

On a fixed tripod the stars drift across the sensor (~4.7 px per frame in half_size) while hot
pixels stay at the same sensor coordinate. For every frame we mark pixels above B + k*sigma_B;
a pixel that is "high" in at least `min_fraction` of all frames is persistent, i.e. hot (or a
warm cluster). A star overlaps a given pixel for only one or two frames, so it cannot reach the
persistence threshold. Streaming: only a uint8 counter per pixel is kept in memory.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from m7lab import background, io


def build_mask(files: list[Path], source: str, k: float = 5.0, min_fraction: float = 0.5,
               box: int = 64, jpg_linearize: bool = True, grow: int = 0, log=print) -> tuple[np.ndarray, dict]:
    counts = None
    t0 = time.perf_counter()
    for i, f in enumerate(files):
        img, _ = io.read_frame(f, source, jpg_linearize)
        bg, sg, _ = background.estimate(img, box=box)
        high = (img - bg) > k * sg
        if counts is None:
            counts = np.zeros(img.shape, dtype=np.uint8)
        counts += high
        if (i + 1) % 10 == 0 or i + 1 == len(files):
            log(f"  hotpix: {i + 1}/{len(files)} frames ({time.perf_counter() - t0:.1f} s)")
    n = len(files)
    mask = counts >= int(np.ceil(min_fraction * n))
    if grow > 0:
        mask = ndimage.binary_dilation(mask, iterations=grow)
    lab, ncl = ndimage.label(mask, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())[1:] if ncl else np.zeros(0, int)
    hist = np.bincount(counts.ravel(), minlength=n + 1)
    info = {"source": source, "frames": n, "k": k, "min_fraction": min_fraction,
            "shape": list(mask.shape), "hot_pixels": int(mask.sum()),
            "hot_fraction": float(mask.mean()), "clusters": int(ncl),
            "largest_cluster_px": int(sizes.max()) if sizes.size else 0,
            "pixels_high_in_ge_1_frame": int((counts >= 1).sum()),
            "persistence_histogram": hist.tolist(),
            "seconds_laptop_windows11": round(time.perf_counter() - t0, 2)}
    return mask, info


def save(mask: np.ndarray, info: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "hotpix_mask.npy", mask)
    (out_dir / "hotpix_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ys, xs = np.nonzero(mask)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.6, 1]})
    a1.scatter(xs, ys, s=2, c="k")
    a1.set_xlim(0, mask.shape[1]); a1.set_ylim(mask.shape[0], 0); a1.set_aspect("equal")
    a1.set_title(f"Hot-pixel mask ({info['source']}): {info['hot_pixels']} px in {info['clusters']} clusters",
                 fontsize=10)
    hist = np.asarray(info["persistence_histogram"])
    a2.bar(np.arange(1, hist.size), hist[1:], color="0.3")
    a2.axvline(np.ceil(info["min_fraction"] * info["frames"]) - 0.5, color="C3", ls="--", label="hot threshold")
    a2.set_yscale("log"); a2.set_xlabel("frames in which the pixel is above B + kσ")
    a2.set_ylabel("pixels"); a2.legend(fontsize=8)
    a2.set_title("Persistence histogram", fontsize=10)
    fig.savefig(out_dir / "hotpix_mask.png", dpi=130)
    plt.close(fig)


def load(out_dir: Path) -> np.ndarray | None:
    p = out_dir / "hotpix_mask.npy"
    return np.load(p) if p.is_file() else None
