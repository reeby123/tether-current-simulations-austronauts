"""
Filename: torque.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0 
Updated Author:
Updated: 
  

This module is the first that quantifies the actual effects of the tether on other systems
on the satellite, namely the ADCS response that it must be attuned for. The tether subjects a 
torque to the satellite due to the forces it is subject to, where the ADCS is to apply a 
restoring torque to maintain satellites orientation.

It accounts for the tether attachment point relative to the satellite's centre of mass 
and integrates the distributed Lorentz forces along the tether.
"""

import numpy as np
from types import SimpleNamespace

from . import config
from .forces import along_cross_components, travel_bearings
from .integration import force_point_weights, sweep_mean


def tether_lever_arm(L, satellite_end=None, attach_offset=0.0):
    """  
    Determines the distance between a satellites CoM and any point along the tether
    
    This allows the simulator software to calculate the moment contribution of forces 
    at various positions along the tether
    """
    end = config.TETHER_SATELLITE_END if satellite_end is None else satellite_end   # uses config to figure which end of satellite is at end of satellite
    if end == "s0":                                                                 # returns a function that calculates the lever arm at any position s of the tether
        return lambda s: attach_offset + np.asarray(s, dtype=float)                 # calculates change depending on which end is attached to satellite
    return lambda s: attach_offset + (L - np.asarray(s, dtype=float))               # attach offset accounts for distance between satellite CoM and tether attachment


def adcs_restoring_torque(r, attach_offset=0.0, satellite_end=None):
    """
    Integrates the distributed tether forces and calculates resultant satellite torque
    and thus determines the opposing ADCS restoring torque. The torque acts across 2 planes
    where these are,
    
        - roll:         due to forces in the cross track direction 
        - pitch:        due to forces in the along track direction,
        
    Where they are respectively given by, tether-induced torque:
        
        roll  = +attach_offset * Fy
        pitch = -attach_offset * Fx

    ADCS restoring torque is equal and opposite. The returned .roll/.pitch
    fields retain their existing ADCS-restoring meaning.
    """
    L = r.p.length
    travel_bearing = travel_bearings(r.cache.pts)           # resolve forces into two local components
                                                            # qx: along track force (+x)
                                                            # qy: cross track force (+y, left of travel)
    qx, qy = along_cross_components(r.f_mag, r.f_dir, travel_bearing[:, None, None])
    

    unit_lever = lambda s: np.ones_like(np.asarray(s, dtype=float)) # constant lever function 1
    w_net, _, w_mid = force_point_weights(r.s, L, unit_lever)       # integrates forces along tether length

    Fx = np.einsum("ijk,k->ij", qx, w_net)      # integrates the along track and cross track force 
    Fy = np.einsum("ijk,k->ij", qy, w_net)      # distributions across the tether
    Fx_mid = np.einsum("ijk,k->ij", qx, w_mid)  # calculates using both using the spline and midpoint approxiations
    Fy_mid = np.einsum("ijk,k->ij", qy, w_mid)  # Fx and Fy are the respective toal force magnitudes

    tether_roll = attach_offset * Fy                    # calculates roll and pitch moments caused by tether attachment
    tether_pitch = -attach_offset * Fx                  # offset from satellite CoM
    tether_mag = np.hypot(tether_roll, tether_pitch)    # total torque resultant magnitude

    ## IMPORTANT NOTE: IF ATTACHMENT_OFFSET = 0, torque is 0 as tether is attaches
    ## directly through the CoM, meaning this simplified attachment offset model produces zero torque

    tether_roll_mid = attach_offset * Fy_mid            # same thing using the midpoint rule
    tether_pitch_mid = -attach_offset * Fx_mid
    tether_mag_mid = np.hypot(tether_roll_mid, tether_pitch_mid)

    adcs_roll = -tether_roll            # ADCS restoring torque required. Simply reverse torque direction
    adcs_pitch = -tether_pitch
    adcs_mag = tether_mag

    return SimpleNamespace(
        qx=qx, qy=qy,
        Fx=Fx, Fy=Fy, F=np.hypot(Fx, Fy),
        tether_roll=tether_roll,
        tether_pitch=tether_pitch,
        tether_mag=tether_mag,
        tether_roll_mid=tether_roll_mid,
        tether_pitch_mid=tether_pitch_mid,
        roll=adcs_roll,
        pitch=adcs_pitch,
        mag=adcs_mag,
        M=tether_mag,
        M_mid=tether_mag_mid,
        roll_mid=-tether_roll_mid,
        pitch_mid=-tether_pitch_mid,
        w_net=w_net,
        w_mom=attach_offset * w_net,
        w_mid=w_mid,
        attach_offset=attach_offset,
        satellite_end=(
            config.TETHER_SATELLITE_END if satellite_end is None else satellite_end
        ),
    )


def adcs_summary_lines(r, T, i, j):
    """
    Generates a text summary of the calculated ADCS torque at a particular orbital position and bias voltage.
    """
    bias = r.V_bias[j]
    mean_roll, mean_pitch, mean_mag = sweep_mean(r, T.roll)[i], sweep_mean(r, T.pitch)[i], sweep_mean(r, T.mag)[i]
    peak = np.nanmax(T.mag[i]) if np.isfinite(T.mag[i]).any() else np.nan
    out = [f"Orbit point {i + 1}, V_bias = {bias:+.2f} V  (flexible tether, attached {T.attach_offset:g} m "
           f"below the centre of mass)",
           f"  integrated force: Fx (along-track) = {T.Fx[i, j]:+.4e} N, "
           f"Fy (cross-track, + left) = {T.Fy[i, j]:+.4e} N",
           f"  ADCS restoring torque: roll = {T.roll[i, j]:+.4e} N m, "
           f"pitch = {T.pitch[i, j]:+.4e} N m, yaw = 0",
           f"  torque magnitude = {T.mag[i, j]:.4e} N m",
           f"  over this orbit point's bias sweep: mean (steady part) roll {mean_roll:+.3e}, pitch {mean_pitch:+.3e}, "
           f"|M| mean {mean_mag:.3e}; peak |M| {peak:.3e} N m"]
    if np.isfinite(T.mag).any():
        k = np.unravel_index(np.nanargmax(T.mag), T.mag.shape)
        out.append(f"  whole run: peak |torque| = {T.mag[k]:.4e} N m at orbit point {k[0] + 1}, V_bias = {r.V_bias[k[1]]:+.1f} V")
    if T.attach_offset == 0:
        out.append("  NOTE: attach_offset = 0 (tether attached at the centre of mass), so the torque is zero. "
                   "Set attach_offset to the real offset, e.g. 0.15 for the bottom of a 3U cubesat.")
    elif np.isfinite(T.M[i, j]) and T.M[i, j] != 0:
        out.append(f"  torque magnitude from spline integration vs midpoint rule differs by "
                   f"{100 * (T.M_mid[i, j] / T.M[i, j] - 1):+.2f} %")
    return out
