"""
Tether-induced torque on the satellite and the restoring torque the ADCS must supply.

The tether attaches attach_offset metres below the centre of mass, so the integrated Lorentz force
acts through a lever arm. The lever arm of each force point along the tether, the force integrals
(spline quadrature) and the roll / pitch torques are computed here.
"""

import numpy as np
from types import SimpleNamespace

from . import config
from .forces import along_cross_components, travel_bearings
from .integration import force_point_weights, sweep_mean


def tether_lever_arm(L, satellite_end=None, attach_offset=0.0):
    """Function s -> distance (m) from the satellite's centre of mass to the tether point at profile position s.
    The satellite is at the s = L end of the current profile (where the model applies the bias and the
    endpoint current is measured) unless config.TETHER_SATELLITE_END = 's0'. attach_offset is how far below the
    centre of mass the tether is attached."""
    end = config.TETHER_SATELLITE_END if satellite_end is None else satellite_end
    if end == "s0":
        return lambda s: attach_offset + np.asarray(s, dtype=float)
    return lambda s: attach_offset + (L - np.asarray(s, dtype=float))


def adcs_restoring_torque(r, attach_offset=0.0, satellite_end=None):
    """Integrate local force components and calculate tether-induced and ADCS torques.

    Local axes: +x along-track, +y cross-track (+ left), +z up.
    The tether attaches attach_offset metres below the centre of mass.

    Tether-induced torque:
        roll  = +attach_offset * Fy
        pitch = -attach_offset * Fx

    ADCS restoring torque is equal and opposite. The returned .roll/.pitch
    fields retain their existing ADCS-restoring meaning.
    """
    L = r.p.length

    # Resolve force bearings into the local along-track / cross-track frame, signed force per metre:
    # +x along-track, +y left of travel.
    travel_bearing = travel_bearings(r.cache.pts)
    qx, qy = along_cross_components(r.f_mag, r.f_dir, travel_bearing[:, None, None])

    # Integrate each component along the tether. A unit lever makes w_net the
    # spline-integral weights and w_mid the ordinary midpoint-rule weights.
    unit_lever = lambda s: np.ones_like(np.asarray(s, dtype=float))
    w_net, _, w_mid = force_point_weights(r.s, L, unit_lever)

    Fx = np.einsum("ijk,k->ij", qx, w_net)
    Fy = np.einsum("ijk,k->ij", qy, w_net)
    Fx_mid = np.einsum("ijk,k->ij", qx, w_mid)
    Fy_mid = np.einsum("ijk,k->ij", qy, w_mid)

    # Moment from the attachment position (0, 0, -attach_offset) crossed
    # with the integrated force (Fx, Fy, 0).
    tether_roll = attach_offset * Fy
    tether_pitch = -attach_offset * Fx
    tether_mag = np.hypot(tether_roll, tether_pitch)

    tether_roll_mid = attach_offset * Fy_mid
    tether_pitch_mid = -attach_offset * Fx_mid
    tether_mag_mid = np.hypot(tether_roll_mid, tether_pitch_mid)

    # The ADCS torque required to restore the satellite is the opposite moment.
    adcs_roll = -tether_roll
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
        # Existing names continue to mean ADCS restoring torque.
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
    """Text summary of the ADCS torque at orbit point i and bias index j, for the tab and the console."""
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
