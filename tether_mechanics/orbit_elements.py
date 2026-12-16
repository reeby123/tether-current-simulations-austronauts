"""
Filename: orbit_elements.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0 
Updated Author:
Updated: 

This code defines the key orbit elements from the altitude, inclination and orbit type defined as inputs

Orbit is initially defined as circular, due to strict requirements for space weather monitoring
where capabilities involve determining sun synchronous inclination from the input altitude,
where custom uses inclination that is provided. 

This is a very basic orbital element model, and only used to observe the behaviour of the 
tether throughout an orbit, where true behaviour will also include tether induced deflections
potentially non-idealising that are not included in this model.


A full simulation is to be conducted for this exact behaviour in future developments 
particularly with Basilisk, however was determined to be trivial for tether development purposes
"""

import math

from Tether_Data_Sim import Earth_Rad, Earth_Mass, Earth_G

from . import config

MU = Earth_G * Earth_Mass                            # gravitational parameter (m^3/s^2)
J2 = 1.08263e-3                                      # Earth's J2 (zonal harmonic)
R_EQUATOR = 6378137.0                                # equatorial radius the J2 value refers to (m)
SSO_RATE = 2.0 * math.pi / (365.2421897 * 86400.0)   # node precession that follows the Sun (rad/s)
ORBIT_TYPES = ("sso", "custom")


def check_altitude(alt_km):         # make sure altitude is between config defined altitude range
    if not config.ALT_MIN_KM <= alt_km <= config.ALT_MAX_KM:
        raise ValueError(f"altitude must be between {config.ALT_MIN_KM:g} and {config.ALT_MAX_KM:g} km")


def sso_inclination_deg(alt_km):
    """
    Function solves for the inclination of a circular sun synchronous orbit at this altitude
    The J2 node preceession is given as dRAAN/dt = -1.5 n J2 (Re/a)^2 cos i and is 
    set equal to the Sun's apparent motion, 360 deg per tropical year, solved for 
    i, the inclination 
    """
    a = Earth_Rad + alt_km * 1e3    # calculating orbital radius (R_E + alt)
    n = math.sqrt(MU / a ** 3)      # satellite's mean angular motion assuming circular orbit: sqrt(MU/a^3)
        
    c = -SSO_RATE / (1.5 * J2 * n * (R_EQUATOR / a) ** 2) # equating the nodal precession of the satellite to the 
                                                          # suns apparent angular rate to get the sso orbit inclination
                                                          # The c is the cosine of the angle. (Orbital dynamics)
    
    if abs(c) > 1.0:                                      # if c>1 or c<-1, orbit is not possible for given inclination 
                                                          # at given altitude   
        raise ValueError(f"no sun-synchronous orbit at {alt_km:g} km")
    return math.degrees(math.acos(c))                    


def effective_inclination_deg(p):
    """
    Determines the inclination used for SSO automatically based on type of orbit chosen
    Selects whether to calculate inclination from altitude or custom
    """
    return sso_inclination_deg(p.altitude_km) if p.orbit_type == "sso" else p.inclination_deg


def semi_major_axis_m(p):
    """
    Calculates the semi major axis of the orbit, equivalent to the orbital radius
    a = R_E + h 
    """
    return Earth_Rad + p.altitude_km * 1e3


def orbital_speed_mps(a_m):
    """
    Orbital speed of the satellite at the altitude
    v = sqrt(MU / a)
    """
    return math.sqrt(MU / a_m)


def initial_orbit_elements(p):
    """
    Returns key orbital elements required to construct the initial orbital conditions
    [a (m),                 - semi major axis (orbital radius)
     e,                     - eccentricity (set to 0 due to circular orbit)
     i (deg),               - inclination of orbit
     RAAN,                  - orientation of orbital plane relative to reference (set to 0 for SSO)
     argument of perigee,   - orientation of orbit within its plane (set to 0 so that perigee coincides with crossing of equator)
     true anomaly           - initial position of satellite in orbit (set to 0 means closest to central body in orbit)] 
    """
    return [semi_major_axis_m(p), 0, effective_inclination_deg(p), 0, 0, 0]


def orbit_cache_key(p):
    """
    Caches previous orbital data to be reused. If orbital data unchanged, less computing 
    required to propagate orbit. However, if orbital inputs changes, propagation to be rerun
    """
    return (p.duration_h, p.step_s, p.prop_s, p.lookup_s, p.altitude_km, round(effective_inclination_deg(p), 6))
