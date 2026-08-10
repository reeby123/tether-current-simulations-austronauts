import numpy as np

mu = 3.986004418e14  # Earth's gravitational parameter in m^3/s^2

def keplerian_to_cartesian(keplerian_elements):
    a, e, i, raan, arg_periapsis, true_anomaly = keplerian_elements

    # Calculate the radius for each true anomaly
    r = a * (1 - e**2) / (1 + e * np.cos(np.radians(true_anomaly)))

    # Calculate the position in the orbital plane
    orbital_plane_coords = [
        r * np.cos(np.radians(true_anomaly)),
        r * np.sin(np.radians(true_anomaly)),
        0
    ]

    # Rotation matrices for the inclination, RAAN, and argument of periapsis
    R_i = np.array([
        [1, 0, 0],
        [0, np.cos(np.radians(i)), -np.sin(np.radians(i))],
        [0, np.sin(np.radians(i)), np.cos(np.radians(i))]
    ])

    R_raan = np.array([
        [np.cos(np.radians(raan)), -np.sin(np.radians(raan)), 0],
        [np.sin(np.radians(raan)), np.cos(np.radians(raan)), 0],
        [0, 0, 1]
    ])

    R_arg = np.array([
        [np.cos(np.radians(arg_periapsis)), -np.sin(np.radians(arg_periapsis)), 0],
        [np.sin(np.radians(arg_periapsis)), np.cos(np.radians(arg_periapsis)), 0],
        [0, 0, 1]
    ])

    # Apply rotations to get cartesian coordinates
    cartesian_points = np.array(orbital_plane_coords)
    cartesian_points = R_raan @ R_i @ R_arg @ cartesian_points

    return cartesian_points.T

def equanoctial_to_cartesian(equanoctial_elements):
    """
    Convert modified equinoctial elements directly to Cartesian position vector.
    Valid for all eccentricities and inclinations including circular and equatorial.
    
    Inputs:
        a   -> semi-major axis
        f   -> e * cos(Ω + ω)
        g   -> e * sin(Ω + ω)
        h   -> tan(i/2) * cos(Ω)
        k   -> tan(i/2) * sin(Ω)
        L   -> true longitude (radians)
    Outputs:
        r   -> position vector in ECI [x, y, z]
    """
    a, f, g, h, k, L = equanoctial_elements

    # precompute trig
    cosL = np.cos(L)
    sinL = np.sin(L)
    
    # precompute auxiliaries
    s2 = 1 + h**2 + k**2          # this is X in Roth's notation
    W  = 1 + f*cosL + g*sinL
    p  = a * (1 - f**2 - g**2)    # semi latus rectum
    r  = p / W                     # radius
    
    # square root factors
    sqrt_mu_p = np.sqrt(mu / p)
    
    # position in equinoctial frame then rotated to ECI
    # using Roth's matrix M (equation 6)
    x = (r/s2) * ((1 + h**2 - k**2)*cosL + 2*h*k*sinL)
    y = (r/s2) * ((1 - h**2 + k**2)*sinL + 2*h*k*cosL)
    z = (r/s2) * (2*(h*sinL - k*cosL))
    
    r_vec = np.array([x, y, z])
    return r_vec

def analysis_kep_equ(keplerian, equanoctial):
    P1 = keplerian_to_cartesian(keplerian)
    P2 = equanoctial_to_cartesian(equanoctial)

    dist = np.linalg.norm(P1 - P2)
    return dist

def analysis_kep_kep(keplerian1, keplerian2):
    P1 = keplerian_to_cartesian(keplerian1)
    P2 = keplerian_to_cartesian(keplerian2)
    
    dist = np.linalg.norm(P1 - P2)
    return dist

