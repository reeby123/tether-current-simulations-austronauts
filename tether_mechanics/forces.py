"""
Lorentz force per metre along the tether.

Current sign convention used throughout the package: positive current flows UP the tether (towards the
satellite, away from the end mass); negative current flows down. oml_tether_current returns it that way,
and the reference bearing is the direction of the force for positive (upward) current.

current_profile / tether_current_profiles   the current along the tether that the force model uses
point_forces       the bias sweep and the forces at ONE orbit point (runs in a worker process)
travel_bearings / along_cross_components   resolve force bearings into the along-track / cross-track frame
mean_force_per_metre / end_mass_force_per_metre   sweep-averaged and end-of-tether forces
"""

import numpy as np
from types import SimpleNamespace

from Physics.FinalTetherCurrentModels.tether_current_determination import (
    get_motional_emf,
    oml_tether_current,
)
from Tether_Data_Sim import (
    EMF_CHECK_TOL, lorentz_force, preamp_transfer_function, derive_current_from_voltage,
    V_MEASURE_OFFSET, V_MEASURE_GAIN, V_MEASURE_MIN, V_MEASURE_MAX,
)

from . import config
from .integration import bias_average
from .utils import scalar


def current_profile(out):
    """Current along the tether (evenly spaced, s = 0 to L) from an oml_tether_current result, positive up the
    tether (towards the satellite). Uniform and equal to the endpoint current unless config.ATTENUATE_CURRENT
    is True."""
    if config.ATTENUATE_CURRENT:
        return np.asarray(out[6], dtype=float).ravel()
    return np.full(2, scalar(out[5]))


def tether_current_profiles(r, i, V_list=None):
    """Current along the tether that the force model uses at orbit point i, for each bias in V_list
    (default: the whole sweep). It repeats the oml_tether_current call made in point_forces with the inputs
    of that run (including the altitude of the orbit point, which sets the equivalent ion mass), so it
    reproduces the profile the forces were computed from (uniform and equal to the endpoint current when
    config.ATTENUATE_CURRENT is False).
    Returns (s, I, I_end): positions along the tether (m), I[j, k] = current (A, + up the tether) at s[k] for bias j,
    and the endpoint current for each bias. Returns None where there is no current (zero motional EMF)."""
    p = r.p
    pt = r.cache.pts[i]
    radius = p.diameter / 2.0
    alt = scalar(pt.alt)                            # km, as equivalent_ion_mass expects
    V_emf = get_motional_emf(pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd, p.length)[0]
    V_list = r.V_bias if V_list is None else np.atleast_1d(V_list)
    prof, end = [], []
    try:
        for Vb in V_list:
            out = oml_tether_current(Vb, pt.ne, pt.Te, 0, V_emf, p.length, radius, alt)
            prof.append(current_profile(out))
            end.append(scalar(out[5]))
    except UnboundLocalError:                       # the model returns nothing when the EMF is zero
        return None
    prof = np.array(prof)
    return np.linspace(0.0, p.length, prof.shape[1]), prof, np.array(end)


def travel_bearings(pts):
    """Bearing (rad, clockwise from true north) of the direction of travel at every orbit point."""
    return np.array([np.arctan2(scalar(pt.v_east), scalar(pt.v_north)) for pt in pts])


def along_cross_components(f_mag, f_dir_deg, travel_bearing):
    """Signed force per metre in the local frame: x = along-track (+ = direction of travel),
    y = cross-track (+ = left of travel). f_dir_deg is the force bearing (deg from true north) and
    travel_bearing the direction of travel (rad), broadcastable against it. A zero force gives exactly
    zero components even where its direction is undefined."""
    relative = np.radians(f_dir_deg) - travel_bearing
    qx = np.where(f_mag == 0.0, 0.0, f_mag * np.cos(relative))
    qy = np.where(f_mag == 0.0, 0.0, -f_mag * np.sin(relative))
    return qx, qy


def mean_force_per_metre(r):
    """Sweep-averaged force per metre (N/m) at every orbit point and force point, shape (n_orb, n_pts).
    Each force is resolved along the orbit point's reference bearing (+ = the direction for upward
    current), then averaged over the bias sweep. NaN where there is no force data."""
    f_signed = r.f_mag * np.cos(np.radians(r.f_dir - r.ref_bearing[:, None, None]))
    return bias_average(f_signed, r.V_bias)


def end_mass_force_per_metre(r):
    """Force per metre (N/m) at the end-mass end of the tether (s = L, where the endpoint current is
    measured and where the animation's force arrow acts), for every orbit point and bias, shape
    (n_orb, n_bias): B_perp x I_end, where B_perp = |l x B| in T = N/m per A for a vertical tether.
    Signed: + = along each orbit point's reference bearing (the direction for upward current), so an upward
    (positive) endpoint current gives a positive value.
    NaN where there is no current (zero motional EMF)."""
    B_perp = np.hypot(r.env["Bn"], r.env["Be"]) * 1e-9
    return B_perp[:, None] * r.iv_Iend


def iv_limits():
    """(low, high) current limits (A, + up the tether) used by the I-V analysis. The preamp's range is defined
    for current positive DOWN the tether, so it is mirrored here."""
    if config.PREAMP_CLIPPING:
        return (-(V_MEASURE_MAX - V_MEASURE_OFFSET) / V_MEASURE_GAIN,
                -(V_MEASURE_MIN - V_MEASURE_OFFSET) / V_MEASURE_GAIN)
    return -1e3, 1e3                                  # far beyond any real current: nothing counts as clipped


def point_forces(args):
    """Everything run_engine does for ONE orbit point: the bias sweep and the forces.
    lorentz_force is called once per point with a unit current; the force per metre at each force point is
    then |I| x (that result), with the direction flipped for negative current.

    Current is positive UP the tether. lorentz_force() takes positive current as flowing DOWN, so the force
    direction it returns for a positive current is turned through 180 degrees here, and the same is done to the
    reference bearing, so the force on the tether itself is unchanged."""
    i, pt, p, V_bias = args
    radius = p.diameter / 2.0
    alt = scalar(pt.alt)                              # km, as equivalent_ion_mass expects
    n_pts, n_v = p.points, len(V_bias)
    s_pts = (np.arange(n_pts) + 0.5) * p.length / n_pts
    V_emf, _, _, _ = get_motional_emf(pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd, p.length)

    res = SimpleNamespace(
        i=i, skipped=False, warning=None, ref_bearing=np.nan,
        f_mag=np.full((n_v, n_pts), np.nan), f_dir=np.full((n_v, n_pts), np.nan),
        iv_I=np.full(n_v, np.nan), iv_Iend=np.full(n_v, np.nan),
        env=dict(lat=pt.lat, lon=pt.lon, alt_km=pt.alt, speed=pt.speed, ne=scalar(pt.ne), Te=scalar(pt.Te),
                 Ti=scalar(pt.Ti) if pt.Ti is not None else np.nan,
                 Bn=scalar(pt.Bn), Be=scalar(pt.Be), Bd=scalar(pt.Bd),
                 Bmag=float(np.sqrt(scalar(pt.Bn) ** 2 + scalar(pt.Be) ** 2 + scalar(pt.Bd) ** 2)),
                 V_emf=scalar(V_emf), V_float=np.nan))

    try:
        for j, Vb in enumerate(V_bias):
            out = oml_tether_current(Vb, pt.ne, pt.Te, 0, V_emf, p.length, radius, alt)
            I = current_profile(out)
            res.iv_Iend[j] = scalar(out[5])
            # The preamp model is defined for current positive DOWN the tether: negate on the way in and out.
            res.iv_I[j] = (-derive_current_from_voltage(preamp_transfer_function(-res.iv_Iend[j]))
                           if config.PREAMP_CLIPPING else res.iv_Iend[j])
            if j == 0:
                res.env["V_float"] = scalar(out[4])
                unit = lorentz_force(np.ones(2), p.length, pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd,
                                     V_emf, n_points=n_pts)
                g_pos = np.asarray(unit["f_mag_N_per_m"], dtype=float)      # force per metre per amp
                # lorentz_force's positive current flows down; ours flows up, so turn the directions round
                d_pos = (np.asarray(unit["direction_deg"], dtype=float) + 180.0) % 360.0   # bearing for positive (up) current
                res.ref_bearing = (unit["bearing_pos_current_deg"] + 180.0) % 360.0
                if np.isfinite(unit["emf_ratio"]) and abs(unit["emf_ratio"] - 1.0) > EMF_CHECK_TOL:
                    res.warning = (f"WARNING: predicted v x B . L is {unit['emf_ratio']:.3g}x V_emf. "
                                   "Check B units / tether direction in lorentz_force().")
            I_pts = np.interp(s_pts, np.linspace(0.0, p.length, I.size), I)
            res.f_mag[j] = np.abs(I_pts) * g_pos
            res.f_dir[j] = np.where(I_pts >= 0.0, d_pos, (d_pos + 180.0) % 360.0)
    except UnboundLocalError:                        # the model returns nothing when the EMF is zero
        res.skipped = True
    return res