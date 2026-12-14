<p align="center"><img src="m7lab/ui/static/logo.png" width="140" alt="Orion logo"></p>

# Sabit Tripod Kayma Testi (M7 Lab)

Laboratory validation of **M7**, the image-based verification and drift-correction layer of a
low-cost two-axis motorised star tracker / GoTo mount (OpenAstroTracker mechanics, ESP32 +
TMC2209, Raspberry Pi 3B+). Before the mount exists, the M7 image chain is validated with real
camera data from a **fixed (non-tracking) tripod**: stars then drift at the known sidereal rate,
15.0411 · cos δ arcsec/s, which is a test signal with a known true value.

The pipeline:

1. detects stars and centroids them with a background-subtracted (thresholded) centre of gravity,
2. matches stars between frames (FFT cross-correlation, mutual nearest neighbour, RANSAC),
3. measures the frame-to-frame drift and converts it to arcsec/s with the plate-solved pixel scale,
4. plate-solves every frame with ASTAP and checks that the field-centre RA grows at the sidereal rate
   while Dec stays constant.

## Data

`Fotolar/JPG/` holds the 50 camera JPEGs of the test series (Canon EOS 600D, 75–300 mm lens at
75 mm, f/4, ISO 3200, 2 s exposures, ~9 s cadence, a field in Aries). The RAW (CR2) files are not
published. Note: the repository is about 250 MB, so cloning takes a while.

## Install (Windows, PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Plate solving needs [ASTAP](https://www.hnsky.org/astap.htm) and its **G05** star database
(installed in `C:\Program Files\astap`, path configurable in `configs/default.yaml`).

## Run

Web UI (stdlib only, also runs on the Pi):

```powershell
.\.venv\Scripts\python.exe -m m7lab.ui
```

Or the CLI:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m m7lab.cli synth
.\.venv\Scripts\python.exe -m m7lab.cli hotpix  --source jpg
.\.venv\Scripts\python.exe -m m7lab.cli detect  --source jpg
.\.venv\Scripts\python.exe -m m7lab.cli analyze --source jpg
.\.venv\Scripts\python.exe -m m7lab.cli solve   --source jpg
.\.venv\Scripts\python.exe -m m7lab.cli report
```

Outputs go to `results/` (not tracked). With the published data use `--source jpg`; `--source raw`
needs CR2 files in `Fotolar/CR2/`.

## Results (laptop, Windows 11 — not Raspberry Pi timings)

| | CR2 half_size | JPEG |
|---|---|---|
| Stars per frame (k = 5) / RANSAC inliers (median) | 189 / 95 | 1142 / 270 |
| Drift rate, central-region similarity, EXIF time | 0.6052 px/s | 1.2100 px/s |
| Drift fit residual RMS (2-D) | 0.18 px | 0.33 px |
| Plate solving success (hinted / unhinted / blind) | 50/50, 10/10, 1/1 | 50/50, 10/10, 1/1 |
| ASTAP time per frame (median) | 0.13 s (+ FITS preparation) | 1.09 s |
| Pixel scale → focal length | 23.065″/px → 76.91 mm | 11.533″/px → 76.90 mm |
| RA(centre) slope vs sidereal | +1.12 % | +1.12 % |
| Processing per frame (read + background + detect + match) | ~2.5 s | ~7.7 s |

Main findings:

- **Centroiding (simulation):** the plain CoG formula is noise-limited; a 2σ-thresholded CoG is
  3× more accurate at SNR 30 (0.073 px vs 0.24 px per axis) and approaches the Cramér–Rao bound
  at high SNR. A median over ~100 stars gives a frame shift to < 0.01 px.
- **Drift vs plate solving:** the image-based drift rate and the independent ASTAP RA rate agree
  with each other to about 0.02 %, but both are ~1.2 % above the sidereal expectation. The factor
  is the same for every star in the field and at every pixel of the WCS, so it is a common
  time-base factor: the EXIF timestamps appear to understate elapsed time by ~1.24 %. The cause
  could not be resolved with this data set; the Pi will time-tag frames with its own clock.
- **Timestamps:** the real frame period is 8.93 s (EXIF with sub-seconds), not the nominal 8 s;
  using `t = t0 + i·8 s` overestimates the drift rate by ~12 %.
- **Field rotation:** a plain median of central stars is biased by the ~6°/h field rotation; the
  main metric is therefore a similarity fit to central stars evaluated at the image centre.
- **Hot pixels:** with 2 s exposures only 4 (CR2) and 11 (JPEG) persistent pixels were found.
- **RAW vs JPEG:** both solve equally well; CR2 gives cleaner detections (JPEG noise reduction
  produces many false blobs; ~24 % of JPEG detections survive RANSAC) and is ~3× faster to process.

Limitations: one night, one target, one focal length; city sky; no dark frames; lens distortion
is not modelled (pure TAN WCS); the 1.24 % time-base factor is unexplained.

## Layout

```
m7lab/   io, hotpix, background, detect, centroid, match, drift, solve, skymodel, synth, report, cli, ui/
tests/   pytest unit tests (synthetic stars with known truth)
configs/ default.yaml
scripts/ check_env.py
```
