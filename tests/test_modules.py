"""Unit tests for background, detection, hot pixels, matching, drift fitting and the solver wrapper."""
import numpy as np
import pytest

from m7lab import background, detect, drift, match, skymodel, solve
from m7lab.centroid import CentroidParams
from m7lab.synth import add_noise, flux_for_snr, grid_truth, render_stars


def test_background_recovers_gradient():
    rng = np.random.default_rng(0)
    h, w = 512, 768
    yy, xx = np.mgrid[:h, :w]
    truth = 300 + 0.2 * xx + 0.1 * yy
    x, y = grid_truth(512, 48, rng)
    img = add_noise(render_stars((h, w), x, y, np.full(x.size, 8000.0), 1.3, out=truth.copy()), 5.0, rng)
    bg, sg, _ = background.estimate(img, box=64)
    inner = (slice(64, h - 64), slice(64, w - 64))
    assert np.max(np.abs(bg[inner] - truth[inner])) < 3.0
    assert np.median(sg) == pytest.approx(np.sqrt(np.median(truth) + 25), rel=0.08)


def _frame(rng, x, y, size=(400, 600), snr=40, hot=None):
    f = flux_for_snr(snr, 1.2, 800.0, 3.0)
    img = add_noise(render_stars(size, x, y, np.full(x.size, f), 1.2, out=np.full(size, 800.0)), 3.0, rng)
    if hot is not None:
        img[hot] += 400.0
    return img


def test_detection_finds_stars_and_rejects_edges():
    rng = np.random.default_rng(1)
    x, y = grid_truth(400, 40, rng)
    img = _frame(rng, x, y)
    bg, sg, _ = background.estimate(img, box=64)
    p = detect.DetectParams(k=5, min_area=3, edge=16)
    st = detect.detect(img, bg, sg, p, CentroidParams(half=5, threshold_sigma=2.0))
    inside = (x >= 16) & (x < 584) & (y >= 16) & (y < 384)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(np.c_[st["x"], st["y"]]).query(np.c_[x[inside], y[inside]])
    assert np.mean(d < 0.5) > 0.95                      # nearly all stars found, sub-pixel
    assert len(st["x"]) <= inside.sum() + 3             # few false detections at SNR 40
    assert detect.count_for_k(img - bg, sg, p, 3) >= detect.count_for_k(img - bg, sg, p, 8)


def test_hot_pixel_persistence_separates_stars():
    rng = np.random.default_rng(2)
    hot = (np.array([50, 120, 300, 333]), np.array([70, 400, 30, 512]))
    x0, y0 = grid_truth(400, 40, rng)
    frames = []
    for i in range(12):                                  # stars drift 4.7 px per frame
        frames.append(_frame(rng, x0 + 0.3 * i, y0 + 4.7 * i, hot=hot))
    counts = np.zeros(frames[0].shape, np.uint8)
    for img in frames:
        bg, sg, _ = background.estimate(img, box=64)
        counts += (img - bg) > 3 * sg
    mask = counts >= 6
    assert mask[hot].all()
    assert mask.sum() <= len(hot[0]) + 2


def test_match_recovers_similarity_with_outliers():
    rng = np.random.default_rng(3)
    shape = (900, 1300)
    n = 150
    ref = {"x": rng.uniform(20, 1280, n), "y": rng.uniform(20, 880, n), "flux": rng.uniform(100, 5000, n)}
    c = np.array([650.0, 450.0])
    th, s, t = np.radians(0.4), 1.0002, np.array([37.3, -112.6])
    z = (ref["x"] - c[0]) + 1j * (ref["y"] - c[1])
    zc = s * np.exp(1j * th) * z + (t[0] + 1j * t[1])
    cur = {"x": zc.real + c[0] + rng.normal(0, 0.1, n), "y": zc.imag + c[1] + rng.normal(0, 0.1, n),
           "flux": ref["flux"].copy()}
    keep = (cur["x"] > 0) & (cur["x"] < 1300) & (cur["y"] > 0) & (cur["y"] < 900)
    cur = {k: np.r_[v[keep], rng.uniform(0, 1300 if k == "x" else 900, 40) if k != "flux" else rng.uniform(100, 500, 40)]
           for k, v in cur.items()}
    m = match.match(ref, cur, shape, radius=3.0, ransac_px=0.6, corr_bin=2, nmax=300, trials=400, rng=rng)
    assert m.inlier.sum() >= 0.9 * keep.sum()
    assert m.sim["tx"] == pytest.approx(t[0], abs=0.05)
    assert m.sim["ty"] == pytest.approx(t[1], abs=0.05)
    assert m.sim["rot_deg"] == pytest.approx(0.4, abs=0.01)
    assert m.sim["scale"] == pytest.approx(s, abs=2e-4)


def test_linear_drift_fit_and_rate():
    t = np.arange(50) * 8.93
    rng = np.random.default_rng(4)
    dx, dy = 0.34 * t + rng.normal(0, 0.1, t.size), 0.50 * t + rng.normal(0, 0.1, t.size)
    r = drift.rate_2d(t, dx, dy)
    assert r["speed_px_s"] == pytest.approx(np.hypot(0.34, 0.50), abs=2e-4)
    assert r["residual_rms_x_px"] == pytest.approx(0.1, abs=0.03)
    assert drift.theory_arcsec_per_s(0.0) == pytest.approx(15.0411, abs=1e-4)
    assert drift.percent_error(101.0, 100.0) == pytest.approx(1.0)


def test_parse_ini_and_wcs(tmp_path):
    p = tmp_path / "x.ini"
    p.write_text("PLTSOLVD=T\nCRPIX1= 1.3010E+003\nCRPIX2= 8.665E+002\nCRVAL1= 3.2325E+001\nCRVAL2= 2.3527E+001\n"
                 "CD1_1=-3.6223E-003\nCD1_2= 5.2843E-003\nCD2_1= 5.2850E-003\nCD2_2= 3.6222E-003\nCMDLINE=\"x\"\n")
    d = solve.parse_ini(p)
    assert d["PLTSOLVD"] == "T" and d["CRVAL1"] == pytest.approx(32.325)
    w = solve.wcs_from_ini(d)
    ra, dec = w.wcs_pix2world([[1301.0, 866.5]], 1)[0]
    assert ra == pytest.approx(32.325) and dec == pytest.approx(23.527)


def test_astap_arguments_follow_documented_flags():
    cfg = {"max_stars": 500, "downsample": 0, "radius_hinted_deg": 10.0, "radius_unhinted_deg": 180.0,
           "database_dir": None}
    a = solve.astap_args("astap_cli", "f.fits", "out", "hinted", 11.38, cfg, {"ra_h": 2.1, "dec_deg": 22.0})
    assert a[a.index("-ra") + 1] == "2.1000" and a[a.index("-spd") + 1] == "112.0000"
    assert a[a.index("-fov") + 1] == "11.380" and "-wcs" in a
    u = solve.astap_args("astap_cli", "f.fits", "out", "unhinted", 11.38, cfg, {"ra_h": 2.1, "dec_deg": 22.0})
    assert "-ra" not in u and u[u.index("-r") + 1] == "180.0"
    b = solve.astap_args("astap_cli", "f.fits", "out", "blind", 11.38, cfg, {"ra_h": 2.1, "dec_deg": 22.0})
    assert b[b.index("-fov") + 1] == "0"


@pytest.mark.parametrize("src", ["raw", "jpg"])
def test_pixel_convention_roundtrip(src):
    x, y = np.array([0.0, 100.5, 2600.0]), np.array([0.0, 50.25, 1731.0])
    fx, fy = skymodel.to_fits(x, y, src, 1732)
    bx, by = skymodel.from_fits(fx, fy, src, 1732)
    assert np.allclose(bx, x) and np.allclose(by, y)
    if src == "jpg":
        assert fy[0] == 1732.0                       # top JPEG row is the highest FITS row
