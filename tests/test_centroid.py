import numpy as np
import pytest

from m7lab.centroid import EDGE, SATURATED, CentroidParams, centroid
from m7lab.synth import add_noise, flux_for_snr, grid_truth, render_stars

BG = 500.0


def field(x, y, flux=5000.0, sigma=1.5, sigma_y=None, trail=(0.0, 0.0), size=64):
    return render_stars((size, size), x, y, np.full(np.size(x), flux), sigma, sigma_y=sigma_y,
                        trail=trail, out=np.full((size, size), BG))


@pytest.mark.parametrize("t", [None, 0.0, 1.0])
def test_noiseless_subpixel_position_known_background(t):
    img = field([30.3], [27.7])
    r = centroid(img, [29.0], [28.0], CentroidParams(half=7, threshold_sigma=t), background=BG, sigma_bg=1.0)
    assert r.ok.all()
    assert r.x[0] == pytest.approx(30.3, abs=2e-3)
    assert r.y[0] == pytest.approx(27.7, abs=2e-3)


def test_noiseless_border_background_estimate():
    img = field([30.42], [31.86])
    r = centroid(img, [30], [32], CentroidParams(half=7, threshold_sigma=None))
    assert r.background[0] == pytest.approx(BG, abs=0.5)
    assert r.x[0] == pytest.approx(30.42, abs=5e-3)
    assert r.y[0] == pytest.approx(31.86, abs=5e-3)


def test_recentres_from_a_poor_initial_guess():
    img = field([30.4], [30.6])
    r = centroid(img, [28.0], [33.0], CentroidParams(half=6, iterations=6, threshold_sigma=None),
                 background=BG, sigma_bg=1.0)
    assert r.ok.all()
    assert np.hypot(r.x[0] - 30.4, r.y[0] - 30.6) < 5e-3


def test_fwhm_round_star():
    sigma = 2.0
    img = field([32.2], [31.7], sigma=sigma)
    r = centroid(img, [32], [32], CentroidParams(half=10, threshold_sigma=None), background=BG, sigma_bg=1.0)
    expected = 2.3548 * np.sqrt(sigma ** 2 + 1 / 12)   # pixel-integrated Gaussian
    assert r.fwhm[0] == pytest.approx(expected, rel=0.01)
    assert r.ellipticity[0] < 0.01


def test_ellipticity_and_orientation():
    sx, sy = 1.2, 2.4
    img = field([32.0], [32.0], sigma=sx, sigma_y=sy)
    r = centroid(img, [32], [32], CentroidParams(half=12, threshold_sigma=None), background=BG, sigma_bg=1.0)
    a, b = np.sqrt(sy ** 2 + 1 / 12), np.sqrt(sx ** 2 + 1 / 12)
    assert r.ellipticity[0] == pytest.approx(1 - b / a, abs=0.01)
    assert abs(abs(r.theta_deg[0]) - 90.0) < 1.0      # major axis along y


def test_trailed_star_gives_exposure_midpoint():
    img = field([30.0], [30.0], sigma=1.2, trail=(0.3, 2.4))
    r = centroid(img, [30], [30], CentroidParams(half=6, threshold_sigma=None), background=BG, sigma_bg=1.0)
    assert r.x[0] == pytest.approx(30.0, abs=5e-3)
    assert r.y[0] == pytest.approx(30.0, abs=5e-3)
    assert r.fwhm_major[0] > r.fwhm_minor[0]


def test_many_stars_vectorised_equals_single():
    rng = np.random.default_rng(3)
    x, y = grid_truth(256, 32, rng)
    img = render_stars((256, 256), x, y, np.full(x.size, 4000.0), 1.4, out=np.full((256, 256), BG))
    p = CentroidParams(half=6, threshold_sigma=None)
    allr = centroid(img, np.rint(x), np.rint(y), p, background=BG, sigma_bg=1.0)
    one = centroid(img, [np.rint(x[5])], [np.rint(y[5])], p, background=BG, sigma_bg=1.0)
    assert allr.x[5] == one.x[0] and allr.y[5] == one.y[0]
    assert np.max(np.hypot(allr.x - x, allr.y - y)) < 5e-3


def test_noisy_accuracy_snr50():
    rng = np.random.default_rng(7)
    size, sigma, snr = 512, 1.5, 50
    x, y = grid_truth(size, 32, rng)
    f = flux_for_snr(snr, sigma, 800.0, 3.0)
    img = add_noise(render_stars((size, size), x, y, np.full(x.size, f), sigma,
                                 out=np.full((size, size), 800.0)), 3.0, rng)
    r = centroid(img, np.rint(x), np.rint(y), CentroidParams(half=6, threshold_sigma=1.0), background=800.0)
    assert r.ok.all()
    rms = np.sqrt(np.mean(np.r_[r.x - x, r.y - y] ** 2))
    assert rms < 0.1                                     # well below the 0.59 px/s drift per second
    assert abs(np.mean(r.x - x)) < 0.02 and abs(np.mean(r.y - y)) < 0.02


def test_known_shift_recovered_by_median():
    rng = np.random.default_rng(11)
    size, sigma = 400, 1.3
    x, y = grid_truth(size, 32, rng)
    f = flux_for_snr(30, sigma, 800.0, 3.0)
    shift = (0.37, 4.71)
    a = add_noise(render_stars((size, size), x, y, np.full(x.size, f), sigma, trail=(0, 1.2),
                               out=np.full((size, size), 800.0)), 3.0, rng)
    b = add_noise(render_stars((size, size), x + shift[0], y + shift[1], np.full(x.size, f), sigma,
                               trail=(0, 1.2), out=np.full((size, size), 800.0)), 3.0, rng)
    p = CentroidParams(half=6, threshold_sigma=1.0)
    ra = centroid(a, np.rint(x), np.rint(y), p)
    rb = centroid(b, np.rint(x + shift[0]), np.rint(y + shift[1]), p)
    ok = ra.ok & rb.ok
    assert np.median(rb.x[ok] - ra.x[ok]) == pytest.approx(shift[0], abs=0.03)
    assert np.median(rb.y[ok] - ra.y[ok]) == pytest.approx(shift[1], abs=0.03)


def test_edge_and_saturation_flags():
    img = field([2.0, 32.0], [30.0, 32.0], flux=50000.0)  # peak ~ 3500 above background
    img = np.minimum(img, 1200.0)                          # clip the bright cores
    r = centroid(img, [2, 32], [30, 32], CentroidParams(half=5, threshold_sigma=None, saturation=1200.0),
                 background=BG, sigma_bg=1.0)
    assert r.flags[0] & EDGE
    assert r.flags[1] & SATURATED


def test_empty_window_is_flagged_not_crashing():
    img = np.full((40, 40), BG)
    r = centroid(img, [20], [20], CentroidParams(half=5, threshold_sigma=1.0), background=BG, sigma_bg=1.0)
    assert not r.ok[0]
    assert np.isfinite(r.x[0])
