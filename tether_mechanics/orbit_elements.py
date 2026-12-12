"""
Orbit definition from the run parameters: altitude, inclination and orbit type.

The orbit is circular. orbit_type 'sso' computes the sun-synchronous inclination from the altitude;
'custom' uses inclination_deg as given. Altitude is limited to ALT_MIN_KM..ALT_MAX_KM, the range covered by
the ion composition table (and the plasma models) used by the current model.
"""

import math

from Tether_Data_Sim import Earth_Rad, Earth_Mass, Earth_G

from . import config

MU = Earth_G * Earth_Mass                       # gravitational parameter (m^3/s^2)
J2 = 1.08263e-3                                 # Earth's J2 (zonal harmonic)
R_EQUATOR = 6378137.0                           # equatorial radius the J2 value refers to (m)
SSO_RATE = 2.0 * math.pi / (365.2421897 * 86400.0)   # node precession that follows the Sun (rad/s)
ORBIT_TYPES = ("sso", "custom")


def check_altitude(alt_km):
    if not config.ALT_MIN_KM <= alt_km <= config.ALT_MAX_KM:
        raise ValueError(f"altitude must be between {config.ALT_MIN_KM:g} and {config.ALT_MAX_KM:g} km")


def sso_inclination_deg(alt_km):
    """Inclination (deg) of the circular sun-synchronous orbit at this altitude: the J2 node precession
    dRAAN/dt = -1.5 n J2 (Re/a)^2 cos i is set equal to the Sun's apparent motion, 360 deg per tropical year."""
    a = Earth_Rad + alt_km * 1e3
    n = math.sqrt(MU / a ** 3)
    c = -SSO_RATE / (1.5 * J2 * n * (R_EQUATOR / a) ** 2)
    if abs(c) > 1.0:
        raise ValueError(f"no sun-synchronous orbit at {alt_km:g} km")
    return math.degrees(math.acos(c))


def effective_inclination_deg(p):
    """Inclination actually used for a run: computed from the altitude for 'sso', else inclination_deg."""
    return sso_inclination_deg(p.altitude_km) if p.orbit_type == "sso" else p.inclination_deg


def semi_major_axis_m(p):
    return Earth_Rad + p.altitude_km * 1e3


def orbital_speed_mps(a_m):
    """Circular orbital speed at radius a_m."""
    return math.sqrt(MU / a_m)


def initial_orbit_elements(p):
    """[a (m), e, i (deg), RAAN, argument of perigee, true anomaly] for TetherSim."""
    return [semi_major_axis_m(p), 0, effective_inclination_deg(p), 0, 0, 0]


def orbit_cache_key(p):
    """Everything that decides the orbit and environment, so a cached orbit is reused only when valid."""
    return (p.duration_h, p.step_s, p.prop_s, p.lookup_s, p.altitude_km, round(effective_inclination_deg(p), 6))
