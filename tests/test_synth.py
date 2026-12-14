import numpy as np
import pytest

from m7lab.synth import add_noise, flux_for_snr, grid_truth, render_stars


def test_rendered_flux_is_conserved():
    img = render_stars((64, 64), [31.3], [30.8], [1000.0], sigma=1.5)
    assert img.sum() == pytest.approx(1000.0, rel=1e-6)


def test_rendered_centre_matches_truth():
    img = render_stars((64, 64), [31.37], [29.81], [1.0], sigma=2.0)
    yy, xx = np.mgrid[:64, :64]
    assert (img * xx).sum() / img.sum() == pytest.approx(31.37, abs=1e-6)
    assert (img * yy).sum() / img.sum() == pytest.approx(29.81, abs=1e-6)


def test_trail_flux_and_midpoint():
    img = render_stars((64, 64), [30.0], [28.0], [500.0], sigma=1.2, trail=(0.6, 2.4))
    yy, xx = np.mgrid[:64, :64]
    assert img.sum() == pytest.approx(500.0, rel=1e-6)
    assert (img * xx).sum() / img.sum() == pytest.approx(30.0, abs=1e-6)
    assert (img * yy).sum() / img.sum() == pytest.approx(28.0, abs=1e-6)


def test_star_clipped_at_border_does_not_crash():
    img = render_stars((32, 32), [-1.0, 31.5], [5.0, 40.0], [100.0, 100.0], sigma=1.0)
    assert np.isfinite(img).all()


def test_noise_statistics():
    rng = np.random.default_rng(1)
    flat = np.full((400, 400), 900.0)
    noisy = add_noise(flat, read_noise_e=4.0, rng=rng)
    assert noisy.mean() == pytest.approx(900.0, rel=2e-3)
    assert noisy.std() == pytest.approx(np.sqrt(900 + 16), rel=2e-2)


def test_flux_for_snr_inverts_definition():
    f = flux_for_snr(20.0, 1.5, 800.0, 3.0)
    neff = 4 * np.pi * 1.5 ** 2
    assert f / np.sqrt(f + neff * (800 + 9)) == pytest.approx(20.0, rel=1e-9)


def test_grid_offsets_are_subpixel():
    x, y = grid_truth(200, 40, np.random.default_rng(0))
    assert np.all(np.abs(x - np.rint(x / 40) * 40) <= 0.5)
    assert x.size == y.size == 16
