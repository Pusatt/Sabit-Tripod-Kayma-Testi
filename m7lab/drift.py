"""Drift-rate estimation: linear regression of per-frame displacements against time.

Sidereal rate: 360 deg per sidereal day (86164.0905 s) = 15.0411 arcsec/s in hour angle, so a star
at declination delta moves 15.0411 * cos(delta) arcsec/s on the sky.
"""
from __future__ import annotations

import numpy as np

SIDEREAL_DAY_S = 86164.0905
SIDEREAL_ARCSEC_PER_S = 360.0 * 3600.0 / SIDEREAL_DAY_S      # 15.0411
SIDEREAL_DEG_PER_S = 360.0 / SIDEREAL_DAY_S


def linfit(t: np.ndarray, y: np.ndarray) -> dict:
    """y = slope*t + intercept with 1-sigma standard errors and residual RMS."""
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = np.asarray(t, float)[ok], np.asarray(y, float)[ok]
    n = t.size
    if n < 3:
        return {"n": n, "slope": np.nan, "intercept": np.nan, "slope_err": np.nan, "rms": np.nan,
                "residuals": np.full(n, np.nan)}
    A = np.c_[t, np.ones(n)]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    dof = max(1, n - 2)
    s2 = float(res @ res / dof)
    cov = s2 * np.linalg.inv(A.T @ A)
    return {"n": n, "slope": float(coef[0]), "intercept": float(coef[1]),
            "slope_err": float(np.sqrt(cov[0, 0])), "rms": float(np.sqrt(np.mean(res ** 2))),
            "residuals": res}


def rate_2d(t, dx, dy) -> dict:
    fx, fy = linfit(t, dx), linfit(t, dy)
    v = float(np.hypot(fx["slope"], fy["slope"]))
    # first-order error propagation of |v|
    ev = float(np.sqrt((fx["slope"] * fx["slope_err"]) ** 2 + (fy["slope"] * fy["slope_err"]) ** 2) / v) if v else np.nan
    rms2d = float(np.sqrt(np.mean(fx["residuals"] ** 2 + fy["residuals"] ** 2))) if fx["n"] >= 3 else np.nan
    return {"fit_x": fx, "fit_y": fy, "speed_px_s": v, "speed_err_px_s": ev,
            "direction_deg": float(np.degrees(np.arctan2(fy["slope"], fx["slope"]))),
            "residual_rms_x_px": fx["rms"], "residual_rms_y_px": fy["rms"], "residual_rms_2d_px": rms2d}


def theory_arcsec_per_s(dec_deg: float) -> float:
    return SIDEREAL_ARCSEC_PER_S * float(np.cos(np.radians(dec_deg)))


def percent_error(measured: float, expected: float) -> float:
    return 100.0 * (measured - expected) / expected
