"""
Filename: integration.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0 
Updated Author:
Updated: 
  
This code handles all of the integrals acting along the full length of the tether, also
handling the averaging of simulation results across a given bias-voltage sweep.

It uses numerical integration methods to convert the force per metre distributions by the 
Lorentz Force model into overall mechanical effects across the tether, accounting for variations
in force magnitude and direction.

Additionally it provides methods for averaging simulation results across applied bias voltage 
sweep using the trapezoidal rule. 
"""

import numpy as np

from .utils import trapezoid


def _extrapolating_basis(s_pts, s_q):
    """
    Builds a piecewise linear interpolation between force evaluation points, and 
    extrapolates even beyond the two endpoints to capture the full tethers length. It
    constructs a full continuous tether force distribution from the discrete values
    used in the simulation.
    """
    n = len(s_pts)              # number of force evaluation points
    B = np.zeros((len(s_q), n)) # matrix to store interpolation basis values
    for k in range(n):
        y = np.zeros(n)
        y[k] = 1.0
        v = np.interp(s_q, s_pts, y)
        if n >= 2:
            lo, hi = s_q < s_pts[0], s_q > s_pts[-1]
            v[lo] = y[0] + (y[1] - y[0]) / (s_pts[1] - s_pts[0]) * (s_q[lo] - s_pts[0])
            v[hi] = y[-1] + (y[-1] - y[-2]) / (s_pts[-1] - s_pts[-2]) * (s_q[hi] - s_pts[-1])
        B[:, k] = v
    return B


def force_point_weights(s_pts, L, lever):
    """
    This function is to calculate the integral weights of the force per metre values at the 
    force points into total force and moment values across the whole tether.
    
    Force distribution is reconstructured between the force points using a spline
    where if fewer than 4 points are available or SciPy is not available, linear interpolation
    is instead iused. The distribution is also extended to both end of the tether.
    
    64 point Guass Legendre quadrature is then used to determine integration weights for 
    the total force and moments, where a simple mid point rule is returned for comparison
    
    The function returns:
        - w_q @ basis               --> w_net = int(q(s).ds)        Total Force
        - w_q * lever(s_q) @ basis  --> w_mom = int(lever(s).q(s))  Total Moment
        - lever(s_pts) * (L / n)    --> w_mid                       
    """
    n = len(s_pts)
    nodes, wts = np.polynomial.legendre.leggauss(64)    # generates 64 Gauss Legendre integration points and corresponding weights
    s_q, w_q = 0.5 * L * (nodes + 1.0), 0.5 * L * wts   # Converts integration points and weight from standard -1 to 1 to tether length 0 to L
    
    
    try:                                                # attempts to import SciPy cubic spine interpolation
                                                        # if there fewer than 4 point uses it uses linear interpolation
                                                        # if SciPy is also unavailable it also falls back to linear
        from scipy.interpolate import CubicSpline
        basis = CubicSpline(s_pts, np.eye(n), axis=0)(s_q) if n >= 4 else _extrapolating_basis(s_pts, s_q)
    except ImportError:
        basis = _extrapolating_basis(s_pts, s_q)
    return w_q @ basis, (w_q * lever(s_q)) @ basis, lever(s_pts) * (L / n)  # return sets of integration weights: 
                                                                            # [1] w_net - integrates force per metre length to calculate total force
                                                                            # [2] w_mom - integrates force multiplied by lever arm to calculate moment
                                                                            # [3] w_mid - calculates simple mid point rule approximation for comparison

def bias_average(x, V):
    """
    Average of a value x across the bias sweep V using the trapezoid rule
    """
    if len(V) < 2:      # if only 1 voltage is observed, no sweep is done and hence
                        # returns result for that voltage only
        return x[:, 0]
    return trapezoid(x, V, axis=1) / (V[-1] - V[0])


def sweep_mean(r, x):
    """
    Provides a convenient way to average some result across a bias sweep using 
    the results object
    """
    return bias_average(x, r.V_bias)


def integrate_force_vectors(f_mag, f_dir, ref_bearing, length):
    """
    Integrates the force distribution along the tether as vectors, accounting for
    changes in magnitude and direction at each evaluation point. It then resolves each
    of those force components into north and east components, suming these along the 
    tether to calculate the resultant force magnitudes and bearing. Also calculates the
    signed force component along the reference bearing where positive values act along
    the reference bearing and negative values act in the opposite direction. 
    
    This function returns,
        - F_total   - magnitude of the resultant force (N)
        - F_bearing - bearing of the resultant force relative to true north (deg)
        - F_signed  - signed force component along the reference bearing (N)
    """
    n_pts = f_mag.shape[2]                          
    dir_rad = np.radians(np.nan_to_num(f_dir))
    mag0 = np.nan_to_num(f_mag)
    ds = length / n_pts
    F_north = np.sum(mag0 * np.cos(dir_rad), axis=2) * ds       # resolves each force per metre into north and east components
    F_east = np.sum(mag0 * np.sin(dir_rad), axis=2) * ds        # multiply by ds to get force summing components along tether length
    F_total = np.hypot(F_north, F_east)                         # calculates magnitude of resultant force, and bearing to true north
    F_bearing = np.degrees(np.arctan2(F_east, F_north)) % 360.0 # ensure between 0 and 360 degrees
    ref_rad = np.radians(ref_bearing)[:, None]
    F_signed = F_north * np.cos(ref_rad) + F_east * np.sin(ref_rad)   # projects force onto reference bearing
    nan_rows = np.isnan(f_mag).all(axis=2)
    for arr in (F_total, F_bearing, F_signed):
        arr[nan_rows] = np.nan
    return F_total, F_bearing, F_signed
