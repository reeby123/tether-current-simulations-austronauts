"""
Filename: Orbit_Constructor.py
Author: Areeb Nokhez
Date: 2026-12-21

Version 1.0 
Updated Author:
Updated: 
    
Description:    Constructs an orbit based on orbital elements inputted used by Basilisk for 
                tether simulations
"""

import numpy as np

from Basilisk.utilities import macros, orbitalMotion, simIncludeGravBody

J2_EARTH = 1.08262668e-3                        # J2 Pertubation
SSO_RATE = 2.0 * np.pi / (365.2422 * 86400.0)   # required RAAN drift to sustain SSO [rad/s]

def sso_inclination(a, e, mu, radius, j2):
    """
    Function determines required inclination at certain altitude
    for SSO orbit. Based on setting Earth's J2 Nodal Precession
    equal to the required SSO rate and solving for inclination:
        
        cos(i) = - SSO_RATE / (1.5 * J2 * n * (R_E/a)^2)
        
        where,
            - i is the inclination of orbit
            - SSO_RATE is the Sun-synchronous orbit nodal precession 
            rate (0.9856 degrees per day)
            - J2 refers to the J2 Perturbation Constant
            - n is the angular velocity of satellite in orbit
            - R_E is the radius of the Earth (6,378 km)
            - a is the semi-major axis of orbit (R_E + alt)
    """
    
    n = np.sqrt(mu / a**3)  # orbital angular speed n = sqrt(mu/a^3)
    p = a * (1.0 - e**2)    # distance of focus from edge of ellipse 
    cos_i = -SSO_RATE / (1.5 * n * j2 * (radius / p) ** 2)
    if abs(cos_i) > 1.0:
        raise ValueError("No sun-synchronous orbit exists for this a and e")
    return np.degrees(np.arccos(cos_i))


def create_orbit(orbit_type="sso", altitude_km=628, inclination_deg=None,
                 eccentricity=0.0, raan_deg=0.0, arg_perigee_deg=0.0, true_anomaly_deg=0.0,
                 semi_major_axis_km=None, num_orbits=3,
                 points_per_orbit=1000, include_j2=True,
                 mu=None, radius=None, j2=J2_EARTH, plot=False):
    """
    Constructs an elliptical or circular orbit based on the 
    inputs of key orbital elements. Customised to automatically
    construct SSO orbit too. 
    Inputs referring to key orbital elements
        - orbit_type.       Two options on type of orbit to be simulated
            orbit_type="sso": inclination is calculated; do not pass one.
            orbit_type="custom": inclination_deg is required.
        - altitude_km.      Altitude of orbit
        - inclination_deg.  Orbit inclination rel. to equitorial plane 
            (Note: automatically calculated for SSO orbit_type, no need to be parsed)
        - eccentricity      Orbit eccentricity (0 for perfectly circular)
        - raan_deg          Right Ascension of the Ascending Node (set to 0 but can be any)
        - arg_perigree_deg  Angle measured within the orbital plane from ascending node to 
                            perigree in direction of satellite motion (set to 0 for circular)
        - true_anomaly      angle between direction of periapsis and body's current position 
                            in orbit, measured from focus of orbit (can be set to 0)
        - semi_major_axis   custom semi-major axis (set to None)    

    Other inputs are relatively self explanatory.
    """
    if mu is None or radius is None:
        earth = simIncludeGravBody.gravBodyFactory().createEarth()
        mu = earth.mu if mu is None else mu
        radius = earth.radEquator if radius is None else radius

    if not 0.0 <= eccentricity < 1.0:
        raise ValueError("eccentricity must be in [0, 1)")

    if semi_major_axis_km is None:
        a = radius + altitude_km * 1000.0
    else:
        a = semi_major_axis_km * 1000.0

    if a * (1.0 - eccentricity) <= radius:
        raise ValueError("Perigee is at or below the surface")

    if orbit_type == "sso":
        if inclination_deg is not None:
            raise ValueError('Use orbit_type="custom" to set the inclination')
        if not include_j2:
            print("Note: without J2 the orbit plane will not track the Sun")
        inclination_deg = sso_inclination(a, eccentricity, mu, radius, j2)
    elif orbit_type == "custom":
        if inclination_deg is None:
            raise ValueError("A custom orbit needs inclination_deg")
    else:
        raise ValueError('orbit_type must be "sso" or "custom"')

    oe = orbitalMotion.ClassicElements()
    oe.a = a
    oe.e = eccentricity
    oe.i = inclination_deg * macros.D2R
    oe.Omega = raan_deg * macros.D2R
    oe.omega = arg_perigee_deg * macros.D2R
    oe.f = true_anomaly_deg * macros.D2R

    r0, v0 = orbitalMotion.elem2rv(mu, oe)

    n = np.sqrt(mu / a**3)
    period = 2.0 * np.pi / n

    # Secular J2 drift rates [rad/s]
    raan_rate = argp_rate = m_extra = 0.0
    if include_j2:
        k = 1.5 * n * j2 * (radius / (a * (1.0 - oe.e**2))) ** 2
        s2 = np.sin(oe.i) ** 2
        raan_rate = -k * np.cos(oe.i)
        argp_rate = k * (2.0 - 2.5 * s2)
        m_extra = k * np.sqrt(1.0 - oe.e**2) * (1.0 - 1.5 * s2)

    M0 = orbitalMotion.E2M(orbitalMotion.f2E(oe.f, oe.e), oe.e)
    num_points = int(round(num_orbits * points_per_orbit)) + 1
    times = np.linspace(0.0, num_orbits * period, num_points)

    positions, velocities = [], []
    for t in times:
        point = orbitalMotion.ClassicElements()
        point.a, point.e, point.i = oe.a, oe.e, oe.i
        point.Omega = oe.Omega + raan_rate * t
        point.omega = oe.omega + argp_rate * t
        E = orbitalMotion.M2E(M0 + (n + m_extra) * t, oe.e)
        point.f = orbitalMotion.E2f(E, oe.e)
        r, v = orbitalMotion.elem2rv(mu, point)
        positions.append(np.array(r).flatten())
        velocities.append(np.array(v).flatten())

    orbit = {
        "elements": oe,
        "mu": mu,
        "period": period,
        "r0": np.array(r0).flatten(),
        "v0": np.array(v0).flatten(),
        "times": times,
        "positions": np.array(positions),
        "velocities": np.array(velocities),
        "raan_rate": raan_rate,
    }

    if plot:
        plot_orbit(orbit, radius)

    return orbit


def plot_orbit(orbit, radius):
    import matplotlib.pyplot as plt

    ax = plt.figure().add_subplot(projection="3d")
    u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
    R = radius / 1000.0
    ax.plot_surface(R*np.cos(u)*np.sin(v), R*np.sin(u)*np.sin(v),
                    R*np.cos(v), alpha=0.3)
    ax.plot(*(orbit["positions"].T / 1000.0), color="red")
    ax.set_xlabel("x [km]")
    ax.set_ylabel("y [km]")
    ax.set_zlabel("z [km]")
    ax.set_box_aspect((1, 1, 1))
    ax.set_aspect("equal")
    plt.show()


if __name__ == "__main__":
    result = create_orbit(plot=True)
    print("Period [min]:", result["period"] / 60.0)