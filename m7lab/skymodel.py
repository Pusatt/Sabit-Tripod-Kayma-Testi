"""Expected star motion for a fixed (non-tracking) camera, from a plate solution.

The camera is fixed in the horizontal (Az/Alt) frame, so each pixel looks at a fixed Az/Alt
direction. A star's predicted pixel position at time t is found by transforming its ICRS position
to Az/Alt at t and mapping that direction back through the reference-frame WCS (Az/Alt -> ICRS at
the reference time -> pixel). astropy applies precession, nutation, aberration and (optionally)
refraction, so the model contains the curvature of the star paths, the cos(dec) speed variation
and the gnomonic projection. Lens distortion is not modelled (the WCS is pure TAN).

Pixel conventions: m7lab uses numpy coordinates (x = column, y = row, origin 0, row 0 at the
top of the image). For the CR2 FITS written by solve.py, FITS (x, y) = (x + 1, y + 1). ASTAP reads
JPEG files bottom-up, so for JPEG solutions FITS (x, y) = (x + 1, H - y).
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np


def to_fits(x, y, source: str, height: int):
    x = np.asarray(x, float) + 1.0
    y = np.asarray(y, float)
    return x, (height - y) if source == "jpg" else (y + 1.0)


def from_fits(fx, fy, source: str, height: int):
    fx = np.asarray(fx, float) - 1.0
    fy = np.asarray(fy, float)
    return fx, (height - fy) if source == "jpg" else (fy - 1.0)


def location(cfg: dict):
    import astropy.units as u
    from astropy.coordinates import EarthLocation
    return EarthLocation(lat=cfg["site"]["lat_deg"] * u.deg, lon=cfg["site"]["lon_deg"] * u.deg,
                         height=cfg["site"].get("height_m", 900.0) * u.m)


def utc_times(local_iso: list[str], exposure_s: float, utc_offset_h: float):
    from astropy.time import Time
    return Time([datetime.fromisoformat(s) + timedelta(seconds=exposure_s / 2 - utc_offset_h * 3600)
                 for s in local_iso], scale="utc")


def predict_tracks(wcs, x_ref, y_ref, times, ref_index: int, loc, source: str, height: int,
                   pressure_hpa: float = 0.0):
    """Predicted (x, y) for every star (rows) at every time (columns), numpy convention."""
    import astropy.units as u
    from astropy.coordinates import ICRS, AltAz, SkyCoord

    fx, fy = to_fits(x_ref, y_ref, source, height)
    ra, dec = wcs.wcs_pix2world(fx, fy, 1)
    n, m = len(ra), len(times)
    star = SkyCoord(np.repeat(ra, m) * u.deg, np.repeat(dec, m) * u.deg)
    tt = times[np.tile(np.arange(m), n)]
    kw = dict(location=loc, pressure=pressure_hpa * u.hPa, temperature=0 * u.deg_C,
              relative_humidity=0.5, obswl=0.55 * u.um)
    aa = star.transform_to(AltAz(obstime=tt, **kw))
    back = SkyCoord(az=aa.az, alt=aa.alt, frame=AltAz(obstime=times[ref_index], **kw)).transform_to(ICRS())
    px, py = wcs.wcs_world2pix(back.ra.deg, back.dec.deg, 1)
    x, y = from_fits(px, py, source, height)
    return x.reshape(n, m), y.reshape(n, m)


def fixed_pixel_radec(wcs, x, y, times, ref_index: int, loc, source: str, height: int):
    """ICRS RA/Dec seen by a fixed pixel over time (the plate-solving expectation)."""
    import astropy.units as u
    from astropy.coordinates import ICRS, AltAz, SkyCoord

    fx, fy = to_fits([x], [y], source, height)
    ra, dec = wcs.wcs_pix2world(fx, fy, 1)
    c = SkyCoord(ra[0] * u.deg, dec[0] * u.deg)
    aa = c.transform_to(AltAz(obstime=times[ref_index], location=loc))
    m = len(times)
    fixed = SkyCoord(az=np.full(m, aa.az.deg) * u.deg, alt=np.full(m, aa.alt.deg) * u.deg,
                     frame=AltAz(obstime=times, location=loc))
    ic = fixed.transform_to(ICRS())
    return np.degrees(np.unwrap(np.radians(ic.ra.deg))), ic.dec.deg, (float(aa.az.deg), float(aa.alt.deg))


def dec_of_date(ra_deg: float, dec_deg: float, time) -> float:
    import astropy.units as u
    from astropy.coordinates import FK5, SkyCoord
    return float(SkyCoord(ra_deg * u.deg, dec_deg * u.deg).transform_to(FK5(equinox=time)).dec.deg)
