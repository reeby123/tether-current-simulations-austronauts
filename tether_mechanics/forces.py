"""
Filename: forces.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0 
Updated Author:
Updated: 

Lorentz force per metre of length across the whole tether.

Critical functionality to determine the torque induced by the tether on the larger satellite
where this provides the key outputs we use for modelling dynamic behaviour of the tether.

Sign convention follows the same used throughout the entire design of the satellite where,

    - positive x is along track and follows trajectory of satellite
    - positive y is cross track and left face of satellite
    - positive z is up from Earth surface (positive current is defined this way)

This code has a number of functions that are relevant summarised below:

current_profile / tether_current_profiles           the current along the tether that the force model uses
travel_bearings / along_cross_components            resolve force bearings into the along-track / cross-track frame
mean_force_per_metre / end_mass_force_per_metre     sweep-averaged and end-of-tether forces, used for further analytical solving 
                                                    and potential debugging wherever relevant
point_forces                                        the bias sweep and the forces at ONE orbit point (runs in a worker process)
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
    """
    Governs what type of current profile is being used across the tether based on configuration
    chosen. If ATTENUATE_CURRENT is set to True, this function returns the full varying current
    profile across tether length (more computationally expensive, however more accurately reflects)
    tether behaviour. If ATTENUATE_CURRENT is set to False, current profile across tether is unifrom
    and equal to the endpoint current.
    """
    if config.ATTENUATE_CURRENT:
        return np.asarray(out[6], dtype=float).ravel()
    return np.full(2, scalar(out[5]))


def tether_current_profiles(r, i, V_list=None):
    """
    The tether current is known to vary along the length of the tether even at the same orbit 
    point and bias due to the affects of OML theory. This function calculates and returns 
    the current distribution across the full length of the tether for multiple bias voltages 
    at a particular orbit point.
    """
    
    p = r.p
    pt = r.cache.pts[i]
    radius = p.diameter / 2.0
    alt = scalar(pt.alt)                                                               # retrieves the simulation parameters
                                                                                       # and environmental conditions 
    V_emf = get_motional_emf(pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd, p.length)[0]  # including emf induced across tether length
    
    V_list = r.V_bias if V_list is None else np.atleast_1d(V_list)  # determines bias voltage to evaluate for
    prof, end = [], []
    try:
        for Vb in V_list:
            out = oml_tether_current(Vb, pt.ne, pt.Te, 0, V_emf, p.length, radius, alt) 
            prof.append(current_profile(out))
            end.append(scalar(out[5]))      # solves for tether current profile across the tether length
    except UnboundLocalError:               # does not solve if EMF is 0 as it results in NaN        
        return None
    prof = np.array(prof)
    return np.linspace(0.0, p.length, prof.shape[1]), prof, np.array(end)


def travel_bearings(pts):
    """
    Determines the direction of satellite travel at every orbital point ensuring
    that in future we can solve the Lorentz Force induced into along track
    and cross track components.
    
    theta = arctan(v_east/v_north)
    """
    return np.array([np.arctan2(scalar(pt.v_east), scalar(pt.v_north)) for pt in pts])


def along_cross_components(f_mag, f_dir_deg, travel_bearing):
    """
    Resolves Lorentz Force into along track and cross track components. Here along track
    is positive in the direction of satellite travel (+x), and cross track is positive
    in the left direction of travel (+y). The force bearing is direction of force measured 
    relative to true north, where relative angle of force to travel direction is,
    
    alpha = f_dir_deg - travel_bearing
    
    And thus signed force directions are,
    
    Fx = Fcos(alpha)
    Fy = -Fsin(alpha)
    """
    relative = np.radians(f_dir_deg) - travel_bearing
    qx = np.where(f_mag == 0.0, 0.0, f_mag * np.cos(relative))      # where statement forces zero force to 
    qy = np.where(f_mag == 0.0, 0.0, -f_mag * np.sin(relative))     # produce 0 components
    return qx, qy


def mean_force_per_metre(r):
    """
    Calculates the average signed Lorentz Force per metre along the entire bias 
    voltage sweep. Kind of just used for verification and get a simplified understanding
    of tether behaviour
    """
    f_signed = r.f_mag * np.cos(np.radians(r.f_dir - r.ref_bearing[:, None, None]))
    return bias_average(f_signed, r.V_bias)     # determines average force for every orbital position
                                                # and every point along the tether


def end_mass_force_per_metre(r):
    """
    Calculate Lorentz force per metre length at the end mass end of the tether. Used
    to analytically determine deflection of endmass relative to the satellite. 
    """
    B_perp = np.hypot(r.env["Bn"], r.env["Be"]) * 1e-9
    return B_perp[:, None] * r.iv_Iend


def iv_limits():
    """
    Determine current that are clipped due to I-V Curve analysis. This is determined
    by maximum, minimum voltage that can be determined, offset as well as gain set by
    the circuit. Don't be concerned over this by setting PREAMP_CLIPPING to FALSE
    where clip range is much beyond what is to be expected
    """
    if config.PREAMP_CLIPPING:
        return (-(V_MEASURE_MAX - V_MEASURE_OFFSET) / V_MEASURE_GAIN,
                -(V_MEASURE_MIN - V_MEASURE_OFFSET) / V_MEASURE_GAIN)
    return -1e3, 1e3


def point_forces(args):
    """
    This is everything that the solver should be doing for one orbit point, namely
    solving for the current across an entire sweep, determining the force along length
    of tether.
    
    lorentz_force is solved once per force point with a unit current, where force per 
    metre length is simply 
    
    f = |I| x g_pos, 
    
    where g_pos is the force per metre per ampere and direction of force changing depending
    on direction of current.
    """
    i, pt, p, V_bias = args
    radius = p.diameter / 2.0
    alt = scalar(pt.alt)                              
    n_pts, n_v = p.points, len(V_bias)                  # extract key inputs
    s_pts = (np.arange(n_pts) + 0.5) * p.length / n_pts # positions along tether where force will be evaluated
    V_emf, _, _, _ = get_motional_emf(pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd, p.length) # obtain emf

    res = SimpleNamespace(                              # result storage
        i=i, skipped=False, warning=None, ref_bearing=np.nan,
        f_mag=np.full((n_v, n_pts), np.nan), f_dir=np.full((n_v, n_pts), np.nan),
        iv_I=np.full(n_v, np.nan), iv_Iend=np.full(n_v, np.nan),
        env=dict(lat=pt.lat, lon=pt.lon, alt_km=pt.alt, speed=pt.speed, ne=scalar(pt.ne), Te=scalar(pt.Te),
                 Ti=scalar(pt.Ti) if pt.Ti is not None else np.nan,
                 Bn=scalar(pt.Bn), Be=scalar(pt.Be), Bd=scalar(pt.Bd),
                 Bmag=float(np.sqrt(scalar(pt.Bn) ** 2 + scalar(pt.Be) ** 2 + scalar(pt.Bd) ** 2)),
                 V_emf=scalar(V_emf), V_float=np.nan))

    try:
        for j, Vb in enumerate(V_bias):             # perform bias sweeps
            out = oml_tether_current(Vb, pt.ne, pt.Te, 0, V_emf, p.length, radius, alt)
            I = current_profile(out)
            res.iv_Iend[j] = scalar(out[5])
            
            # The preamp model was defined a long time ago and hence uses previous coordinate systems
            # where it is defined for current positive DOWN the tether: negate on the way in and out.
            
            res.iv_I[j] = (-derive_current_from_voltage(preamp_transfer_function(-res.iv_Iend[j]))
                           if config.PREAMP_CLIPPING else res.iv_Iend[j])
            if j == 0:
                res.env["V_float"] = scalar(out[4])
                unit = lorentz_force(np.ones(2), p.length, pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd,
                                     V_emf, n_points=n_pts)
                g_pos = np.asarray(unit["f_mag_N_per_m"], dtype=float)      # force per metre per amp
                d_pos = np.asarray(unit["direction_deg"], dtype=float)      # bearing for positive (upward) current
                res.ref_bearing = unit["bearing_pos_current_deg"]
                if np.isfinite(unit["emf_ratio"]) and abs(unit["emf_ratio"] - 1.0) > EMF_CHECK_TOL:
                    res.warning = (f"WARNING: predicted v x B . L is {unit['emf_ratio']:.3g}x V_emf. "
                                   "Check B units / tether direction in lorentz_force().")
            I_pts = np.interp(s_pts, np.linspace(0.0, p.length, I.size), I) # interpolates current distribution to 
                                                                            # positions where Lorentz Force is determined
            res.f_mag[j] = np.abs(I_pts) * g_pos                            # calculates the actual force magnitude per metre
            res.f_dir[j] = np.where(I_pts >= 0.0, d_pos, (d_pos + 180.0) % 360.0)   # direction assignment
    except UnboundLocalError:                        # the model returns nothing when the EMF is zero
        res.skipped = True
    return res          # returns the complete force and current results for that
                        # orbital point 