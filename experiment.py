from math import fmod, fabs
from datetime import datetime, timedelta
import numpy as np

# Try to import Skyfield; if not available, try Astropy as fallback.
USE_SKYFIELD = False
USE_ASTROPY = False
try:
    from skyfield.api import load, N, wgs84
    from skyfield.api import EarthSatellite  # just to ensure import works
    USE_SKYFIELD = True
except Exception:
    try:
        # Astropy fallback
        from astropy.time import Time
        from astropy.coordinates import get_sun, get_moon, SkyCoord, EarthLocation
        import astropy.units as u
        USE_ASTROPY = True
    except Exception:
        raise RuntimeError(
            "Neither skyfield nor astropy are available. Install skyfield (`pip install skyfield jplephem numpy`) "
            "or astropy (`pip install astropy numpy`) and try again."
        )

# --- Antikythera-like mean-motion model parameters (simple linear motion) ---
# Epoch J2000.0
JD_J2000 = 2451545.0
EPOCH = datetime(2000, 1, 1, 12, 0, 0)  # J2000.0

# Mean longitudes at J2000 (degrees) -- approximate standard values
# These are commonly used baseline constants for simple mean-motion models.
# Sun mean longitude (geocentric mean longitude)
L0_SUN = 280.46061837  # degrees at J2000
# Moon mean longitude
L0_MOON = 218.3164591  # degrees at J2000

# Mean motions (degrees per day)
# Sun: mean motion ~ 360 degrees per sidereal year (~365.25636 d)
MEAN_MOTION_SUN = 360.0 / 365.25636  # deg/day
# Moon sidereal mean motion ~ 360/27.321582 days
MEAN_MOTION_MOON = 360.0 / 27.321582  # deg/day

def jd_from_datetime(dt):
    """Compute Julian Date (UTC) for a given datetime (naive or tz-aware)."""
    # Algorithm from Numerical Recipes / common formula
    year = dt.year
    month = dt.month
    day = dt.day + (dt.hour + (dt.minute + dt.second / 60.0) / 60.0) / 24.0
    if month <= 2:
        year -= 1
        month += 12
    A = int(year / 100)
    B = 2 - A + int(A / 4)
    jd = int(365.25 * (year + 4716)) + int(30.6001 * (month + 1)) + day + B - 1524.5
    return jd

def normalize_angle_deg(angle):
    """Return angle in degrees normalized to [-180, 180)"""
    a = fmod(angle + 180.0, 360.0)
    if a < 0:
        a += 360.0
    return a - 180.0

def small_angular_distance_deg(a_deg, b_deg):
    """Smallest angular distance between two longitudes in degrees (0..180)."""
    diff = normalize_angle_deg(a_deg - b_deg)
    return fabs(diff)  # 0..180

def antikythera_predict_longitude(body, jd):
    """
    Predict ecliptic longitude (degrees) with a simple mean-motion gear model.
    body: 'sun' or 'moon'
    jd: Julian Date
    """
    days = jd - JD_J2000
    if body == 'sun':
        L = L0_SUN + MEAN_MOTION_SUN * days
    elif body == 'moon':
        L = L0_MOON + MEAN_MOTION_MOON * days
    else:
        raise ValueError("Unsupported body")
    # normalize to [0,360)
    L = L % 360.0
    return L

def observed_longitude_skyfield(body, dt_utc):
    """
    Observed ecliptic longitude in degrees using Skyfield.
    dt_utc: datetime (UTC)
    """
    ts = load.timescale()
    t = ts.utc(dt_utc.year, dt_utc.month, dt_utc.day,
               dt_utc.hour, dt_utc.minute, dt_utc.second + dt_utc.microsecond/1e6)
    eph = load('de421.bsp')  # will download if not present
    earth = eph['earth']
    if body == 'sun':
        target = eph['sun']
    elif body == 'moon':
        target = eph['moon']
    else:
        raise ValueError("Unsupported body")
    astrometric = earth.at(t).observe(target)
    # get apparent ecliptic longitude: convert to ecliptic coordinates
    ecl = astrometric.ecliptic_latlon()
    lon = ecl[1].degrees  # ecliptic longitude degrees
    # normalize 0..360
    lon = lon % 360.0
    return lon

def observed_longitude_astropy(body, dt_utc):
    """
    Observed ecliptic longitude in degrees using Astropy (fallback).
    dt_utc: datetime (UTC)
    """
    t = Time(dt_utc, scale='utc')
    if body == 'sun':
        c = get_sun(t)
    elif body == 'moon':
        c = get_moon(t)
    else:
        raise ValueError("Unsupported body")
    # Convert to ecliptic coordinates (mean ecliptic of date)
    # Using astropy's built-in transformation:
    from astropy.coordinates import SkyCoord
    from astropy.coordinates import GeocentricTrueEcliptic
    c_geo = SkyCoord(c).transform_to(GeocentricTrueEcliptic(obstime=t))
    lon = c_geo.lon.to(u.deg).value % 360.0
    return lon

def get_observed_longitude(body, dt_utc):
    if USE_SKYFIELD:
        return observed_longitude_skyfield(body, dt_utc)
    elif USE_ASTROPY:
        return observed_longitude_astropy(body, dt_utc)
    else:
        raise RuntimeError("No ephemeris backend available")

def sample_dates(start_dt, end_dt, step_days=1.0):
    """Yield datetimes from start to end inclusive, step in days (float)."""
    current = start_dt
    delta = timedelta(days=step_days)
    while current <= end_dt:
        yield current
        current += delta

def compare_for_body(body, start_dt, end_dt, step_days=1.0):
    jds = []
    predicted = []
    observed = []
    errors = []
    for dt in sample_dates(start_dt, end_dt, step_days):
        jd = jd_from_datetime(dt)
        pred_lon = antikythera_predict_longitude(body, jd)
        try:
            obs_lon = get_observed_longitude(body, dt)
        except Exception as e:
            raise RuntimeError(f"Failed to fetch observed position for {dt} using backend: {e}")
        err = small_angular_distance_deg(pred_lon, obs_lon)
        jds.append(jd)
        predicted.append(pred_lon)
        observed.append(obs_lon)
        errors.append(err)
    errors = np.array(errors)
    return {
        'jd': np.array(jds),
        'predicted': np.array(predicted),
        'observed': np.array(observed),
        'errors_deg': errors
    }

def summarize_errors(errors_deg):
    return float(np.min(errors_deg)), float(np.max(errors_deg)), float(np.mean(errors_deg))

def main():
    # Default date range: one year sample around recent years.
    # User can change these dates to compare different time ranges.
    # Example default: Jan 1, 2023 -> Dec 31, 2023 (daily samples)
    start_dt = datetime(2000, 1, 1, 0, 0, 0)
    end_dt   = datetime(2024, 12, 31, 0, 0, 0)
    step_days = 1.0  # daily samples

    print("Backend used:", "Skyfield (de421)" if USE_SKYFIELD else ("Astropy" if USE_ASTROPY else "None"))
    print(f"Comparing Antikythera mean-motion model to observed ecliptic longitudes from {start_dt.date()} to {end_dt.date()} (step {step_days} days)\n")

    bodies = ['sun', 'moon']
    results = {}
    for body in bodies:
        print(f"Computing for {body.title()}...")
        res = compare_for_body(body, start_dt, end_dt, step_days)
        min_err, max_err, avg_err = summarize_errors(res['errors_deg'])
        results[body] = res
        print(f"  {body.title()} errors (degrees): min = {min_err:.6f}, max = {max_err:.6f}, avg = {avg_err:.6f}")
        print()

    # Final neatly printed summary
    print("FINAL SUMMARY (absolute angular errors in DEGREES):")
    for body in bodies:
        errs = results[body]['errors_deg']
        mn, mx, av = summarize_errors(errs)
        print(f"  - {body.title():5s} : min {mn:.6f}°, max {mx:.6f}°, avg {av:.6f}°")

    # Optionally: show a quick glance at typical errors in arcminutes
    print("\n(Errors in arcminutes; 1° = 60 arcminutes):")
    for body in bodies:
        errs = results[body]['errors_deg']
        mn, mx, av = np.min(errs)*60.0, np.max(errs)*60.0, np.mean(errs)*60.0
        print(f"  - {body.title():5s} : min {mn:.3f}' , max {mx:.3f}' , avg {av:.3f}'")

if __name__ == "__main__":
    main()
