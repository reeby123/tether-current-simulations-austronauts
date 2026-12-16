"""
Filename: Tether_Data_Sim.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0
Updated Author:
Updated:

Tether data simulation: orbit sweep of the I-V curve, plasma-parameter analysis, Lorentz force and tether modes.

Current sign convention: tether current is positive UP the tether (towards the satellite) and negative down.
oml_tether_current returns it that way and lorentz_force takes it that way. The preamp model below is defined for
current positive DOWN the tether, so main() negates the current going into it and coming out.
"""

import os
import csv
import glob
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
    
from Physics.TetherSim import TetherSim
from Physics.FinalTetherCurrentModels.iri_wmm_determination import (
    get_iri_parameters,
    get_wmm_parameters,
)
from Physics.FinalTetherCurrentModels.tether_current_determination import (
    get_motional_emf,
    oml_tether_current,
    equivalent_ion_mass,
)

Earth_Rad = 6371e3
Earth_Mass = 5.972e24
Earth_G = 6.6743e-11

OUTPUT_DIR = "data_handling_tether"
SWEEP_DIR = os.path.join(OUTPUT_DIR, "voltage_sweep_points")   # one voltage_sweep_point_*.csv per orbit point
CLEAR_OLD_SWEEPS = True   # delete old voltage_sweep_point_*.csv in SWEEP_DIR before each new run
PLASMA_PARAMS_CSV = "plasma_parameters.csv"      # written into OUTPUT_DIR
CURRENT_TELEMETRY_CSV = "Simulated_Current_Telemetry.csv"   # current at each point along the tether
FORCE_TELEMETRY_CSV = "Tether_Force_Telemetry.csv"          # Lorentz force time series
LOG_CURRENT_PROFILE = True    # the profile file is large (orbit points x bias samples x tether points)
TETHER_MODES_CSV = "tether_modes.csv"             # transverse harmonics, written into OUTPUT_DIR
TETHER_PROPERTIES_CSV = "tether_properties.csv"   # tension, mu, fundamental frequencies, written into OUTPUT_DIR
N_FORCE_POINTS = 10                               # locations along the tether in the force file
N_MODES = 10                                      # number of transverse harmonics to list
TIMESTAMP_FMT = "%Y-%m-%d %H:%M:%S"

# ---- Tether materials: density (kg/m^3) and Young's modulus (Pa) --------------
MATERIALS = {
    "aluminium": {"rho": 2700.0, "E": 69e9},
    "copper":    {"rho": 8960.0, "E": 117e9},
}

# ---- Force calculation --------------------------------------------------------
B_UNITS_TO_TESLA = 1e-9       # WMM components are normally nT. Change if get_wmm_parameters returns T.
EMF_CHECK_TOL = 0.05          # warn once if the predicted v x B . L differs from V_emf by more than this

# ---- Placeholder preamp transfer function (I_endpoint -> V_measure) ----
# Approximate linear model: V_measure = V_MEASURE_OFFSET + V_MEASURE_GAIN * I_endpoint
# Clamped to the amp's supply rails. Replace with the real transimpedance
# transfer function once the preamp design is finalized.
# Defined for current positive DOWN the tether (the range is about -5 to +6 mA).
V_MEASURE_OFFSET = 1.5       # V, DC offset (approx. midpoint)
V_MEASURE_GAIN = 300         # V per A (approx. gain), TODO: replace with real transimpedance gain
V_MEASURE_MIN = 0.0          # V, lower rail clamp
V_MEASURE_MAX = 3.3          # V, upper rail clamp

# ---- Plasma analysis settings ------------------------------------------------
# The ion mass is not set here: it is taken from the current model,
# equivalent_ion_mass(altitude_km) in tether_current_determination.py, evaluated
# at the altitude of each orbit point, so the analysis and the model always use
# the same value (the ion composition changes with altitude).
SAT_TOL = 1e-3               # fraction of measurable range treated as clipped
ION_MARGIN_V = 2.0           # ion branch: V <= V_float - this (V)
ESAT_MARGIN_V = 1.0          # electron sat.: V >= V_plasma + this (V)
MIN_FIT_POINTS = 4           # minimum points for the ion / e-sat line fits

# Physical constants
E = 1.602176634e-19          # C
ME = 9.1093837015e-31        # kg
AMU = 1.66053906660e-27      # kg
EPS0 = 8.8541878128e-12      # F/m
K_PER_EV = 11604.518         # K per eV


def preamp_transfer_function(I_endpoint):
    """Placeholder linear approximation of the preamp's transfer function.
    I_endpoint is the current positive DOWN the tether (negate the model's up-positive current first)."""
    v = V_MEASURE_OFFSET + V_MEASURE_GAIN * I_endpoint
    return float(np.clip(v, V_MEASURE_MIN, V_MEASURE_MAX))


def derive_current_from_voltage(V_measure):
    """Invert the preamp transfer function: recover the current implied by the
    GPIO-measured voltage (positive DOWN the tether, like the transfer function). Uses the same
    offset/gain as preamp_transfer_function, so update both together when the real transimpedance
    gain is known."""
    return (V_measure - V_MEASURE_OFFSET) / V_MEASURE_GAIN


def orbit_velocity_directions(latlonalts, dlatlons):
    """Return (dlatlons, flipped): each sample's velocity direction, checked against the motion
    between neighbouring orbit points.

    The direction of travel sets the sign of the motional EMF (v x B), which flips the whole
    I-V curve. If one sample's dlatlons points opposite to where the satellite actually goes next
    (e.g. a bad first sample), that point's curve comes out mirrored. Any such sample is reversed
    and its index is returned so it can be reported."""
    n = len(latlonalts)
    out, flipped = [], []
    for i in range(n):
        d = np.asarray(dlatlons[i], dtype=float)
        if n > 1:
            a, b = (i, i + 1) if i < n - 1 else (i - 1, i)
            dlat = float(latlonalts[b][0] - latlonalts[a][0])
            dlon = float(latlonalts[b][1] - latlonalts[a][1])
            if abs(dlon) > 180.0:                       # longitude wrap-around (degrees)
                dlon -= 360.0 * np.sign(dlon)
            if dlat * d[0] + dlon * d[1] < 0:
                d = -d
                flipped.append(i)
        out.append(d)
    return out, flipped


def clear_old_sweep_files(output_dir=SWEEP_DIR):
    """Delete previous voltage_sweep_point_*.csv files so old points from a
    longer/earlier run can't mix with the new sweep. Only files matching that
    exact pattern in output_dir are removed."""
    old_files = glob.glob(os.path.join(output_dir, "voltage_sweep_point_*.csv"))
    for path in old_files:
        os.remove(path)
    if old_files:
        print(f"Removed {len(old_files)} old sweep file(s) from '{output_dir}/'.")
    return len(old_files)


def choose_material():
    """Prompt for aluminium / copper / other. 'other' asks for density and Young's modulus."""
    name = input("Tether material (aluminium / copper / other): ").strip().lower()
    if name.startswith("al"):
        name = "aluminium"
    elif name.startswith("cu") or name.startswith("cop"):
        name = "copper"
    if name in MATERIALS:
        return name, MATERIALS[name]["rho"], MATERIALS[name]["E"]
    label = name if name and name != "other" else "other"
    rho = float(input("  Density (kg/m^3): "))
    E_mod = float(input("  Young's modulus (Pa): "))
    return label, rho, E_mod


def tether_modal_analysis(m_sat, m_end, tether_length, tether_radius, rho, E_mod,
                          orbit_radius, n_modes=N_MODES, com_correction=False):
    """Gravity-gradient tension, including the tether's own mass, and natural frequencies of the tether.

    Main satellite (zenith) and end mass (nadir) on a vertical tether, circular orbit, orbital rate n = Omega.
      Omega^2 = GM / r^3
      lambda  = rho pi r^2                          (tether mass per metre, called mu below)
      T_sat   = 3 Omega^2 (m_e L + lambda L^2 / 2)  tension at the satellite attachment
      T_end   = 3 Omega^2 m_e L                     tension at the end mass
      f_n     = n / (2L) sqrt(T_sat / mu)           (transverse harmonics)
      f_long  = 1/(2 pi) sqrt((E A / L) / m_red)    (two masses on an elastic tether, m_red = m_sat m_end/(m_sat + m_end))

    This takes the satellite attachment to be at the system's centre of mass. With com_correction=True the
    centre-of-mass offset is included: the centre of mass sits x_c = (m_e L + lambda L^2 / 2) / M below the
    satellite, M = m_sat + lambda L + m_e, so T_sat = 3 Omega^2 m_sat x_c (the image formula times m_sat / M) and
    T_end = 3 Omega^2 m_e (L - x_c). Both reduce to the formulas above for a heavy satellite.

    The transverse modes treat the string as having the uniform tension T_sat, the largest value along the tether
    (the tension falls to T_end at the end mass)."""
    omega2 = Earth_G * Earth_Mass / orbit_radius ** 3
    m_red = m_sat * m_end / (m_sat + m_end)
    area = np.pi * tether_radius ** 2
    mu = rho * area                                           # tether mass per metre (lambda)
    L = tether_length
    m_tether = mu * L
    T_sat = 3.0 * omega2 * (m_end * L + mu * L ** 2 / 2.0)
    T_end = 3.0 * omega2 * m_end * L
    x_com = 0.0
    if com_correction:
        x_com = (m_end * L + mu * L ** 2 / 2.0) / (m_sat + m_tether + m_end)
        T_sat = 3.0 * omega2 * m_sat * x_com
        T_end = 3.0 * omega2 * m_end * (L - x_com)
    T = T_sat
    wave_speed = np.sqrt(T / mu)
    n = np.arange(1, n_modes + 1)
    f_trans = n * wave_speed / (2.0 * L)
    f_long = np.sqrt(E_mod * area / L / m_red) / (2.0 * np.pi)
    return dict(
        omega=np.sqrt(omega2), orbital_period_s=2 * np.pi / np.sqrt(omega2),
        m_red=m_red, tension_N=T, tension_end_N=T_end, tether_mass_kg=m_tether, com_offset_m=x_com,
        mu_kg_m=mu, wave_speed_mps=wave_speed,
        modes=n, f_transverse_Hz=f_trans, f_longitudinal_Hz=f_long,
        n_at_1Hz=2.0 * L * 1.0 / wave_speed,
        n_at_10Hz=2.0 * L * 10.0 / wave_speed,
    )


_trapz = getattr(np, "trapezoid", None) or np.trapz   # np.trapz was removed in NumPy 2.x


def lorentz_force(I_profile, tether_length, v_north, v_east, Bn, Be, Bd, V_emf,
                  n_points=N_FORCE_POINTS):
    """Lorentz force per metre of tether, f(s) = I(s) (l_hat x B), at n_points
    locations along the tether (midpoints of n_points equal segments, with I(s)
    interpolated from the full profile).

    Returns a dict with
      s_m            positions along the tether from s = 0 (m)
      f_mag_N_per_m  force per metre magnitude (N/m)
      direction_deg  bearing of the force, degrees clockwise from true north (0-360);
                     NaN where the current is zero
      emf_ratio      predicted / actual motional EMF magnitude (sanity check, ~1 expected)
      bearing_pos_current_deg  bearing of the force for positive (upward) current

    Assumptions: tether along the local vertical, I_profile evenly spaced from
    s = 0 to s = L, B in nT, and positive I flows UP the tether (towards the satellite), so l_hat is
    local up. get_motional_emf's V_emf is the EMF along the downward direction, so the EMF predicted
    here for l_hat = up is -V_emf and the sanity check compares magnitudes."""
    # IRI/WMM wrappers may return size-1 arrays; force plain floats so the vectors are shape (3,)
    def _f(x):
        return float(np.asarray(x, dtype=float).ravel()[0])
    v_north, v_east, Bn, Be, Bd, V_emf = (_f(x) for x in (v_north, v_east, Bn, Be, Bd, V_emf))

    I_profile = np.atleast_1d(np.asarray(I_profile, dtype=float)).ravel()
    n = I_profile.size
    s_profile = np.linspace(0.0, tether_length, n) if n >= 2 else np.array([0.0])
    s_pts = (np.arange(n_points) + 0.5) * tether_length / n_points
    I_pts = np.interp(s_pts, s_profile, I_profile) if n >= 2 else np.full(n_points, I_profile[0])

    B_T = np.array([Bn, Be, Bd]) * B_UNITS_TO_TESLA
    v = np.array([v_north, v_east, 0.0])
    l_hat = np.array([0.0, 0.0, -1.0])          # local up (NED: down is +z); positive current flows up

    emf_pred = tether_length * np.dot(np.cross(v, B_T), l_hat)
    emf_ratio = np.nan
    if V_emf != 0 and emf_pred != 0:
        emf_ratio = abs(emf_pred / V_emf)

    f_dir = np.cross(l_hat, B_T)                # N/m per ampere of upward current, in North-East-Down
    f_N = I_pts * f_dir[0]
    f_E = I_pts * f_dir[1]
    f_D = I_pts * f_dir[2]                      # zero for a vertical tether
    f_mag = np.sqrt(f_N ** 2 + f_E ** 2 + f_D ** 2)
    bearing = np.degrees(np.arctan2(f_E, f_N)) % 360.0
    bearing = np.where(f_mag > 0, bearing, np.nan)
    bearing_pos = float(np.degrees(np.arctan2(f_dir[1], f_dir[0])) % 360.0)
    return dict(s_m=s_pts, f_mag_N_per_m=f_mag, direction_deg=bearing, emf_ratio=emf_ratio,
                bearing_pos_current_deg=bearing_pos)


def linfit(x, y):
    """Least-squares line y = p[0]*x + p[1] and its R^2."""
    p = np.polyfit(x, y, 1)
    ss_res = np.sum((y - np.polyval(p, x)) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return p, r2


def analyze_iv_curve(V, I, area, mi, i_meas_min, i_meas_max):
    """Extract plasma parameters from one I_measure vs V_bias curve. Failed
    steps leave NaN and add a flag to the returned 'flags' list.
    mi is the ion mass in kg (the model's equivalent ion mass at the orbit point's altitude).
    I and the limits i_meas_min / i_meas_max are in the same sign convention (the curve is flipped below
    if it falls, so either sign convention gives the same result)."""
    r = dict(V_float=np.nan, V_plasma=np.nan, Te_eV=np.nan, Te_fit_R2=np.nan,
             ne_esat=np.nan, ni_isat=np.nan, n_valid=0, flags=[])

    V = np.asarray(V, dtype=float)
    I = np.asarray(I, dtype=float)
    good = np.isfinite(V) & np.isfinite(I)
    V, I = V[good], I[good]
    V, ord_ = np.unique(V, return_index=True)   # sorts ascending, drops duplicate biases
    I = I[ord_]

    # Mask samples clipped at the GPIO limits (they carry no information)
    tol = SAT_TOL * (i_meas_max - i_meas_min)
    valid = (I > i_meas_min + tol) & (I < i_meas_max - tol)
    r["n_valid"] = int(valid.sum())

    # Depending on the sign of V_emf the curve rises or falls with bias.
    # Flip it so the rest of the analysis always sees a rising curve.
    vi = np.where(valid)[0]
    if vi.size >= 2 and I[vi[-1]] < I[vi[0]]:
        I = -I

    # --- Floating potential: first negative-to-positive zero crossing ---
    k = np.where(valid[:-1] & valid[1:] & (I[:-1] < 0) & (I[1:] >= 0))[0]
    if k.size == 0:
        r["flags"].append("no_zero_crossing")
    else:
        k = k[0]
        r["V_float"] = V[k] - I[k] * (V[k + 1] - V[k]) / (I[k + 1] - I[k])

    # --- Ion branch: I_i^2 linear in V (OML cylinder) ---
    I_ion = np.zeros_like(I)
    if not np.isnan(r["V_float"]):
        sel = valid & (I < 0) & (V <= r["V_float"] - ION_MARGIN_V)
        if sel.sum() >= MIN_FIT_POINTS:
            p, _ = linfit(V[sel], I[sel] ** 2)
            if p[0] < 0:
                s = -p[0]                    # A^2/V
                v_int = -p[1] / p[0]         # V where fitted I_i^2 = 0
                r["ni_isat"] = (np.pi / area) * np.sqrt(s * mi / (2 * E ** 3))
                I_ion = -np.sqrt(np.maximum(s * (v_int - V), 0.0))
            else:
                r["flags"].append("ion_fit_failed")
        else:
            r["flags"].append("ion_fit_failed")
    I_e = I - I_ion                          # electron current

    # --- Plasma potential: knee = max dI_e/dV among consecutive valid samples ---
    dIdV = np.diff(I_e) / np.diff(V)
    pair = np.where(valid[:-1] & valid[1:])[0]
    if not np.isnan(r["V_float"]):
        pair = pair[V[pair] >= r["V_float"]]
    if pair.size < 2:
        r["flags"].append("knee_unresolved")
        return r
    kp = pair[np.argmax(dIdV[pair])]
    if kp + 1 >= len(V) - 1 or not valid[kp + 2]:   # steepest point touches clipped region
        r["flags"].append("knee_unresolved")
        return r
    r["V_plasma"] = 0.5 * (V[kp] + V[kp + 1])

    # --- Electron temperature: ln(I_e) vs V in the retardation region ---
    sel = valid & (V <= r["V_plasma"]) & (I_e > 0)
    if not np.isnan(r["V_float"]):
        sel &= V >= r["V_float"]
    if sel.any():
        ref = I_e[sel].max()
        sel &= (I_e >= 0.02 * ref) & (I_e <= 0.5 * ref)
    if sel.sum() >= 3:
        p, r2 = linfit(V[sel], np.log(I_e[sel]))
        if p[0] > 0:
            r["Te_eV"] = 1.0 / p[0]
            r["Te_fit_R2"] = r2
        else:
            r["flags"].append("te_fit_failed")
    else:
        r["flags"].append("te_fit_failed")

    # --- Electron density: I_e^2 linear in V above the knee ---
    sel = valid & (V >= r["V_plasma"] + ESAT_MARGIN_V)
    if sel.sum() >= MIN_FIT_POINTS:
        p, _ = linfit(V[sel], I_e[sel] ** 2)
        if p[0] > 0:
            r["ne_esat"] = (np.pi / area) * np.sqrt(p[0] * ME / (2 * E ** 3))
        else:
            r["flags"].append("esat_fit_failed")
    else:
        r["flags"].append("esat_fit_failed")
    return r


def main():
    # ---- Orbit / tether setup (mirrors TetherSimMain.py) ----
    init_alt = 628e3
    init_orbit = [Earth_Rad + init_alt, 0, 97.9, 0, 0, 0]
    init_time = datetime(2026, 1, 1, 0, 0, 0)

    tether_length = int(input("Tether Length in m: "))
    tether_thickness = 0.0001
    tether_radius = tether_thickness / 2

    satellite_mass = float(input("Main satellite mass (kg): "))
    end_mass = float(input("End mass (kg, deployed nadir): "))
    material, rho, E_mod = choose_material()

    # ---- Gravity-gradient tension (including the tether's own mass) and natural frequencies ----
    modal = tether_modal_analysis(satellite_mass, end_mass, tether_length, tether_radius,
                                  rho, E_mod, init_orbit[0])
    print(f"\nTether ({material}, rho={rho:g} kg/m^3, E={E_mod:.3g} Pa):")
    print(f"  mu                    = {modal['mu_kg_m']:.4g} kg/m  (tether mass {modal['tether_mass_kg']:.4g} kg)")
    print(f"  Gravity-gradient T    = {modal['tension_N']:.4g} N at the satellite, "
          f"{modal['tension_end_N']:.4g} N at the end mass")
    print(f"  Transverse f1         = {modal['f_transverse_Hz'][0]:.4g} Hz "
          f"(f_n = n * f1, wave speed {modal['wave_speed_mps']:.4g} m/s)")
    print(f"  Longitudinal f        = {modal['f_longitudinal_Hz']:.4g} Hz")
    print(f"  1-10 Hz bias spans transverse harmonics n = "
          f"{modal['n_at_1Hz']:.3g} to {modal['n_at_10Hz']:.3g}\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pd.DataFrame({"mode_n": modal["modes"],
                  "transverse_frequency_Hz": modal["f_transverse_Hz"]}
                 ).to_csv(os.path.join(OUTPUT_DIR, TETHER_MODES_CSV), index=False)
    pd.DataFrame([
        ("material", material, ""), ("density", rho, "kg/m^3"), ("youngs_modulus", E_mod, "Pa"),
        ("tether_length", tether_length, "m"), ("tether_diameter", tether_thickness, "m"),
        ("main_satellite_mass", satellite_mass, "kg"), ("end_mass", end_mass, "kg"),
        ("tether_mass", modal["tether_mass_kg"], "kg"),
        ("orbital_rate", modal["omega"], "rad/s"), ("linear_density_mu", modal["mu_kg_m"], "kg/m"),
        ("gravity_gradient_tension", modal["tension_N"], "N"),
        ("gravity_gradient_tension_at_end_mass", modal["tension_end_N"], "N"),
        ("wave_speed", modal["wave_speed_mps"], "m/s"),
        ("transverse_f1", modal["f_transverse_Hz"][0], "Hz"),
        ("longitudinal_f", modal["f_longitudinal_Hz"], "Hz"),
        ("harmonic_n_at_1Hz", modal["n_at_1Hz"], ""), ("harmonic_n_at_10Hz", modal["n_at_10Hz"], ""),
    ], columns=["quantity", "value", "unit"]).to_csv(
        os.path.join(OUTPUT_DIR, TETHER_PROPERTIES_CSV), index=False)

    orbital_velo = np.sqrt(Earth_G * Earth_Mass / init_orbit[0])

    # volt_bias is a required constructor arg but is never used for physics below
    # (see the monkey-patch), so a placeholder value is fine here.
    sim = TetherSim(
        init_orbit, init_time, satellite_mass,
        tether_length, tether_thickness, 0, orbital_velo,
    )

    # Zero out the tether-current -> Lorentz-force feedback into the orbit
    # propagation, so the trajectory (and therefore every orbit point we
    # sweep voltage over) is the same regardless of bias -- pure two-body
    # motion. This avoids duplicating TetherSim.step()'s ~80 lines of
    # orbital-mechanics code just to skip one force term.
    sim.CurrentCalc.calculate = lambda *args, **kwargs: (
        0.0, 0.0, 0.0, 0.0, 0.0, np.array([0.0])
    )

    duration = float(input("Duration in hours: ")) * 3600
    time_step = float(input("Time Step in seconds: "))
    sim.simulate(duration, time_step, debug=False)

    # ---- Voltage sweep setup (linear between two input values) ----
    v_min = float(input("Sweep Min Voltage (V): "))
    v_max = float(input("Sweep Max Voltage (V): "))
    v_steps = int(input("Number of Sweep Points: "))
    V_bias_sweep = np.linspace(v_min, v_max, v_steps)

    V_plasma = 0  # matches CurrentCalc's fixed plasma potential

    # Plasma-analysis geometry / measurable range (from the same preamp constants).
    # The equivalent ion mass depends on altitude, so it is evaluated per orbit point below.
    area = 2 * np.pi * tether_radius * tether_length                 # collecting area (m^2)
    # The preamp range is defined for current positive DOWN the tether; the currents handled here are positive UP,
    # so the range is mirrored.
    i_meas_max = -(V_MEASURE_MIN - V_MEASURE_OFFSET) / V_MEASURE_GAIN  # A
    i_meas_min = -(V_MEASURE_MAX - V_MEASURE_OFFSET) / V_MEASURE_GAIN  # A

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(SWEEP_DIR, exist_ok=True)
    if CLEAR_OLD_SWEEPS:
        clear_old_sweep_files()   # after all prompts, so cancelling early keeps the old data

    num_points = len(sim.latlonalts)
    dlatlons_checked, flipped = orbit_velocity_directions(sim.latlonalts, sim.dlatlons)
    if flipped:
        print("Warning: the velocity direction at orbit point(s) "
              f"{[k + 1 for k in flipped]} pointed against the satellite's motion and was reversed "
              "(this flips the motional EMF and mirrors that point's I-V curve).")
    curr_time = init_time
    param_rows = []   # one row per orbit point -> plasma_parameters.csv
    emf_warned = False

    current_path = os.path.join(OUTPUT_DIR, CURRENT_TELEMETRY_CSV)
    force_path = os.path.join(OUTPUT_DIR, FORCE_TELEMETRY_CSV)

    # Force per metre at N_FORCE_POINTS locations along the tether (positions fixed for the run)
    s_force = (np.arange(N_FORCE_POINTS) + 0.5) * tether_length / N_FORCE_POINTS
    force_header = ['Index', 'Time', 'V_bias']
    for k, s_k in enumerate(s_force):
        force_header += [f'Force P{k + 1} (N/m) @ {s_k:.2f} m',
                         f'Direction P{k + 1} (deg from true north)']
    current_header_written = False

    with open(force_path, 'w', newline='') as force_file, \
         open(current_path, 'w', newline='') if LOG_CURRENT_PROFILE else open(os.devnull, 'w') as current_file:
        force_writer = csv.writer(force_file)
        force_writer.writerow(force_header)
        current_writer = csv.writer(current_file)

        for i in range(num_points):
            lat, lon, alt = sim.latlonalts[i]          # alt in km, as the IRI/WMM lookups and the current model expect
            orbital_velo_i = sim.velos[i]
            d_latlon_i = dlatlons_checked[i]

            v_north = orbital_velo_i * d_latlon_i[0] / np.linalg.norm(d_latlon_i)
            v_east = orbital_velo_i * d_latlon_i[1] / np.linalg.norm(d_latlon_i)

            # Environment lookups -- independent of V_bias, computed once per orbit point
            iri_params = get_iri_parameters(curr_time, alt, lat, lon)
            ne_traj = iri_params['ne']
            Te_traj = iri_params['Te']

            wmm_params = get_wmm_parameters(curr_time, alt, lat, lon)
            Bn, Be, Bd = wmm_params['Bn'], wmm_params['Be'], wmm_params['Bd']

            V_emf, _, _, _ = get_motional_emf(v_north, v_east, Bn, Be, Bd, tether_length)

            # Equivalent ion mass at this altitude: the same value the current model uses below
            mi = equivalent_ion_mass(alt)

            # ---- Sweep V_bias at this orbit point ----
            # Currents in these files are positive UP the tether. I_measure is the current recovered from the
            # preamp voltage, converted back to up-positive (the preamp itself works with current positive down).
            rows = [['V_bias', 'I_endpoint', 'V_measure', 'I_measure']]
            I_measure_sweep = []
            curr_time_log = curr_time.strftime("%Y-%b-%d %H:%M:%S")

            for V_bias in V_bias_sweep:
                I_avg, I_e_avg, I_i_avg, I_min, V_float, I_endpoint, I = oml_tether_current(
                    V_bias, ne_traj, Te_traj, V_plasma, V_emf, tether_length, tether_radius, alt
                )
                V_measure = preamp_transfer_function(-I_endpoint)
                I_measure = -derive_current_from_voltage(V_measure)
                rows.append([V_bias, I_endpoint, V_measure, I_measure])
                I_measure_sweep.append(I_measure)

                # Current at each point along the tether
                I_profile = np.atleast_1d(I)
                if LOG_CURRENT_PROFILE:
                    if not current_header_written:
                        current_writer.writerow(
                            ['Index', 'Time', 'V_bias', 'V_emf', 'Floating Potential',
                             'Endpoint Current', 'Minimum Current']
                            + [f'Current P{p + 1}' for p in range(len(I_profile))]
                        )
                        current_header_written = True
                    current_writer.writerow([
                        i + 1, curr_time_log, V_bias, V_emf, V_float, I_endpoint, I_min,
                        *I_profile
                    ])

                # Lorentz force from the full current profile
                fr = lorentz_force(I_profile, tether_length, v_north, v_east, Bn, Be, Bd, V_emf)
                if (not emf_warned and np.isfinite(fr["emf_ratio"])
                        and abs(fr["emf_ratio"] - 1.0) > EMF_CHECK_TOL):
                    print(f"Warning: predicted v x B . L is {fr['emf_ratio']:.3g}x the V_emf from "
                          "get_motional_emf. Check B_UNITS_TO_TESLA and the tether-direction "
                          "assumption in lorentz_force().")
                    emf_warned = True
                force_cols = []
                for fm, fd in zip(fr["f_mag_N_per_m"], fr["direction_deg"]):
                    force_cols += [fm, fd]
                force_writer.writerow([
                    i + 1, curr_time_log, V_bias, *force_cols,
                ])

            curr_time_str = curr_time.strftime("%Y-%m-%d_%H-%M-%S")
            filename = os.path.join(SWEEP_DIR, f"voltage_sweep_point_{i + 1:05d}_{curr_time_str}.csv")
            with open(filename, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(rows)

            # ---- Derive plasma parameters from this point's I_measure vs V_bias curve ----
            r = analyze_iv_curve(V_bias_sweep, I_measure_sweep, area, mi, i_meas_min, i_meas_max)
            n_debye = r["ne_esat"] if not np.isnan(r["ne_esat"]) else r["ni_isat"]  # fall back to ion estimate
            debye = np.sqrt(EPS0 * r["Te_eV"] / (n_debye * E)) if n_debye > 0 else np.nan
            param_rows.append({
                "timestamp": curr_time.strftime(TIMESTAMP_FMT),
                "point_index": i + 1,
                "V_float_V": r["V_float"],
                "V_plasma_V": r["V_plasma"],
                "Te_eV": r["Te_eV"],
                "Te_K": r["Te_eV"] * K_PER_EV,
                "Te_fit_R2": r["Te_fit_R2"],
                "ne_esat_m3": r["ne_esat"],
                "ni_isat_m3": r["ni_isat"],
                "debye_length_m": debye,
                "n_unsaturated_points": r["n_valid"],
                "status": ";".join(r["flags"]) if r["flags"] else "ok",
                # true values the simulation used at this orbit point
                "ne_true_m3": float(ne_traj),
                "Te_true_K": float(Te_traj),
                "V_emf_V": float(V_emf),
            })

            print(f"[{i + 1}/{num_points}] wrote {filename}")

            curr_time += timedelta(seconds=time_step)

    print(f"\nDone. {num_points} voltage sweep CSV files written to '{SWEEP_DIR}/'.")
    print(f"Wrote force telemetry to {force_path}")
    if LOG_CURRENT_PROFILE:
        print(f"Wrote current telemetry to {current_path}")

    # ---- One timestamped CSV of derived + true plasma parameters ----
    out = pd.DataFrame(param_rows)
    out_path = os.path.join(OUTPUT_DIR, PLASMA_PARAMS_CSV)
    out.to_csv(out_path, index=False)
    print(f"Wrote plasma parameters to {out_path}")
    print(f"  V_float found:   {out['V_float_V'].notna().sum()}/{len(out)}")
    print(f"  V_plasma found:  {out['V_plasma_V'].notna().sum()}/{len(out)}")
    print(f"  Te fitted:       {out['Te_eV'].notna().sum()}/{len(out)}")
    print(f"  ne (e-sat):      {out['ne_esat_m3'].notna().sum()}/{len(out)}")
    print(f"  ni (ion branch): {out['ni_isat_m3'].notna().sum()}/{len(out)}")


if __name__ == "__main__":
    main()