"""
Integrals along the tether and averages over the bias sweep.

force_point_weights   quadrature weights turning force per metre at the force points into
                      net force and moment integrals over the whole tether
integrate_force_vectors   vector sum of the force per metre along the tether (total force,
                      bearing, and signed component along the reference bearing)
bias_average / sweep_mean   trapezoid-rule average over the bias sweep
"""

import numpy as np

from .utils import trapezoid


def _extrapolating_basis(s_pts, s_q):
    """Piecewise-linear basis through the force points, extended linearly past the two end points.
    Returns B with B[m, k] = value at s_q[m] of the interpolant that is 1 at force point k and 0 at the others."""
    n = len(s_pts)
    B = np.zeros((len(s_q), n))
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
    """Quadrature weights that turn the force per metre at the force points into integrals over the tether.

    q(s), the force per metre, is rebuilt from its values q_k at the force points s_pts as a cubic spline,
    extended to both ends of the tether (a piecewise-linear fit if there are fewer than 4 points or scipy is
    missing). Because the rebuilt q(s) is linear in the q_k, every integral is a weighted sum of them:
        net force      F = integral q ds                   = sum_k w_net[k] q_k
        moment         M = integral lever(s) q(s) ds       = sum_k w_mom[k] q_k
    The integrals are evaluated with 64-point Gauss-Legendre, so the only approximation left is the shape of
    q(s) between the force points. w_mid is the plain midpoint sum, lever(s_k) q_k L / n, for comparison."""
    n = len(s_pts)
    nodes, wts = np.polynomial.legendre.leggauss(64)
    s_q, w_q = 0.5 * L * (nodes + 1.0), 0.5 * L * wts
    try:
        from scipy.interpolate import CubicSpline
        basis = CubicSpline(s_pts, np.eye(n), axis=0)(s_q) if n >= 4 else _extrapolating_basis(s_pts, s_q)
    except ImportError:
        basis = _extrapolating_basis(s_pts, s_q)
    return w_q @ basis, (w_q * lever(s_q)) @ basis, lever(s_pts) * (L / n)


def bias_average(x, V):
    """Average of x over the bias sweep V by the trapezoid rule; the bias is axis 1 of x.
    x may be (n_orb, n_bias) or (n_orb, n_bias, n_pts)."""
    if len(V) < 2:
        return x[:, 0]
    return trapezoid(x, V, axis=1) / (V[-1] - V[0])


def sweep_mean(r, x):
    """Average of x (n_orb, n_bias) over the bias sweep of the results r, by the trapezoid rule."""
    return bias_average(x, r.V_bias)


def integrate_force_vectors(f_mag, f_dir, ref_bearing, length):
    """Integrate f(s) over the tether as vectors.

    f_mag, f_dir: force per metre (N/m) and its bearing (deg from true north), shape (n_orb, n_bias, n_pts).
    ref_bearing: reference bearing per orbit point (deg), shape (n_orb,): the force direction for upward current. length: tether length (m).
    Returns F_total (N), F_bearing (deg from true north) and F_signed (N, + along the reference bearing),
    each (n_orb, n_bias), NaN where an orbit point has no force data."""
    n_pts = f_mag.shape[2]
    dir_rad = np.radians(np.nan_to_num(f_dir))
    mag0 = np.nan_to_num(f_mag)
    ds = length / n_pts
    F_north = np.sum(mag0 * np.cos(dir_rad), axis=2) * ds
    F_east = np.sum(mag0 * np.sin(dir_rad), axis=2) * ds
    F_total = np.hypot(F_north, F_east)
    F_bearing = np.degrees(np.arctan2(F_east, F_north)) % 360.0
    ref_rad = np.radians(ref_bearing)[:, None]
    F_signed = F_north * np.cos(ref_rad) + F_east * np.sin(ref_rad)   # + along ref bearing
    nan_rows = np.isnan(f_mag).all(axis=2)
    for arr in (F_total, F_bearing, F_signed):
        arr[nan_rows] = np.nan
    return F_total, F_bearing, F_signed
