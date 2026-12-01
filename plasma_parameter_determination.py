#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Sep 20 21:52:33 2026

@author: areeb
"""

"""
plasma_parameters_from_iv.py

Reads every voltage_sweep_point_*.csv written by Tether_Data_Sim.py
(columns: V_bias, I_endpoint, V_measure, I_measure), analyses each
I_measure vs V_bias curve as an OML cylindrical Langmuir probe, and writes ONE
csv (plasma_parameters.csv) with one row per orbit point. The timestamp comes
from the file name.

Method (per curve, using only I_measure and V_bias):
  1. Mask ADC/GPIO-saturated samples (I_measure at the 0 V / 3.3 V limits).
  2. V_float   : bias where I_measure crosses zero (linear interpolation).
  3. Ion branch (V well below V_float): OML cylinder gives I_i^2 linear in V,
         I_i^2 = (2/pi^2) A^2 n^2 e^3/m_i * (V_int - V)      ->  ni_isat
     The fitted ion current is extrapolated and subtracted to leave I_e.
  4. V_plasma  : knee = bias of maximum dI_e/dV (first-derivative method).
     Flagged "knee_unresolved" if the curve is clipped before/at the knee.
  5. Te        : electron retardation region, I_e ~ exp(V/Te) -> Te[eV] = 1/slope
     of ln(I_e) vs V (points between 2% and 50% of I_e at the knee).
  6. ne        : electron saturation (V > V_plasma), OML cylinder gives
         I_e^2 = (2/pi^2) A^2 n^2 e^3/m_e * (V - V_plasma + Te)  ->  ne_esat
  7. Debye length from Te and ne.

Assumptions / limits (read before trusting the numbers):
  * Collecting area A = 2*pi*r*L uses the whole tether. If the simulated
    current model (oml_tether_current) distributes potential along the tether
    (V_emf), the knee is smeared, so Te reads HIGH and ne is only an
    "effective" value. Compare against the IRI Ne/Te the simulation used.
  * Te needs several sweep points inside the retardation region (a few times
    Te wide, ~0.1-0.5 V). A coarse sweep (e.g. 0.6 V steps) gives Te = NaN
    with flag "te_fit_failed": sweep finely around the knee.
  * Ion species is assumed O+ (set ION_MASS_AMU for other altitudes).
  * Rows that cannot be fitted contain NaN and a status flag; nothing is
    silently guessed.

Space-weather relevance of the outputs: ne (density structure, TEC, radio
propagation), Te (ionospheric heating, storm response), V_float / V_plasma
(spacecraft charging), Debye length (sheath size, instrument design).

Usage:
    python plasma_parameters_from_iv.py
    python plasma_parameters_from_iv.py --data-dir path/to/data_handling_tether --tether-length 1000
"""

import argparse
import glob
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

# ---- Configuration ---------------------------------------------------------
DATA_DIR = "data_handling_tether"      # folder containing the sweep CSVs
OUTPUT_CSV = "plasma_parameters.csv"   # written inside DATA_DIR

TETHER_RADIUS = 0.0001 / 2             # m, matches tether_thickness/2 in Tether_Data_Sim.py

# Measurement chain (must match Tether_Data_Sim.py)
R_GAIN = 300.0                         # V/A
V_OFFSET = 1.5                         # V
V_GPIO_MIN = 0.0                       # V
V_GPIO_MAX = 3.3                       # V

# Analysis settings
ION_MASS_AMU = 16                      # O+ dominant near 400 km
SAT_TOL = 1e-3                         # fraction of measurable range treated as clipped
ION_MARGIN_V = 2.0                     # ion branch: V <= V_float - this (V)
ESAT_MARGIN_V = 1.0                    # electron sat.: V >= V_plasma + this (V)
MIN_FIT_POINTS = 4                     # minimum points for the ion / e-sat line fits

# ---- Constants ---------------------------------------------------------------
E = 1.602176634e-19        # C
ME = 9.1093837015e-31      # kg
AMU = 1.66053906660e-27    # kg
EPS0 = 8.8541878128e-12    # F/m
K_PER_EV = 11604.518       # K per eV

FILENAME_RE = re.compile(
    r"voltage_sweep_point_(\d+)_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})\.csv$"
)


def linfit(x, y):
    """Least-squares line y = p[0]*x + p[1] and its R^2."""
    p = np.polyfit(x, y, 1)
    ss_res = np.sum((y - np.polyval(p, x)) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return p, r2


def analyze_curve(V, I, area, mi, i_meas_min, i_meas_max):
    """Extract plasma parameters from one I-V curve. Failed steps leave NaN
    and add a flag to the returned 'flags' list."""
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


def main(data_dir=DATA_DIR, tether_length=None):
    if tether_length is None:
        tether_length = float(input("Tether length in m (same as used in the simulation): "))
    area = 2 * np.pi * TETHER_RADIUS * tether_length      # collecting area (m^2)
    mi = ION_MASS_AMU * AMU
    i_meas_max = (V_GPIO_MAX - V_OFFSET) / R_GAIN         # A
    i_meas_min = (V_GPIO_MIN - V_OFFSET) / R_GAIN         # A

    if not os.path.isdir(data_dir):
        raise SystemExit(f'Could not find folder "{data_dir}" (cwd: {os.getcwd()}).')
    files = sorted(glob.glob(os.path.join(data_dir, "voltage_sweep_point_*.csv")))
    if not files:
        raise SystemExit(f'No files matching voltage_sweep_point_*.csv found in "{data_dir}".')

    rows = []
    for n, path in enumerate(files, start=1):
        name = os.path.basename(path)
        m = FILENAME_RE.match(name)
        if m:
            point_index = int(m.group(1))
            timestamp = datetime.strptime(m.group(2), "%Y-%m-%d_%H-%M-%S")
        else:
            point_index, timestamp = n, pd.NaT

        df = pd.read_csv(path)
        if not {"V_bias", "I_measure"}.issubset(df.columns):
            raise SystemExit(
                f'"{name}" has no I_measure column. Regenerate the CSVs with the '
                "updated Tether_Data_Sim.py."
            )

        r = analyze_curve(df["V_bias"].to_numpy(), df["I_measure"].to_numpy(),
                          area, mi, i_meas_min, i_meas_max)

        Te_eV = r["Te_eV"]
        n_debye = r["ne_esat"] if not np.isnan(r["ne_esat"]) else r["ni_isat"]  # fall back to ion estimate
        debye = np.sqrt(EPS0 * Te_eV / (n_debye * E)) if n_debye > 0 else np.nan

        rows.append({
            "timestamp": timestamp,
            "point_index": point_index,
            "V_float_V": r["V_float"],
            "V_plasma_V": r["V_plasma"],
            "Te_eV": Te_eV,
            "Te_K": Te_eV * K_PER_EV,
            "Te_fit_R2": r["Te_fit_R2"],
            "ne_esat_m3": r["ne_esat"],
            "ni_isat_m3": r["ni_isat"],
            "debye_length_m": debye,
            "n_unsaturated_points": r["n_valid"],
            "status": ";".join(r["flags"]) if r["flags"] else "ok",
        })

    out = pd.DataFrame(rows)
    out_path = os.path.join(data_dir, OUTPUT_CSV)
    out.to_csv(out_path, index=False, date_format="%Y-%m-%d %H:%M:%S")

    print(f"Analysed {len(out)} orbit points -> {out_path}")
    print(f"  V_float found:   {out['V_float_V'].notna().sum()}")
    print(f"  V_plasma found:  {out['V_plasma_V'].notna().sum()}")
    print(f"  Te fitted:       {out['Te_eV'].notna().sum()}")
    print(f"  ne (e-sat):      {out['ne_esat_m3'].notna().sum()}")
    print(f"  ni (ion branch): {out['ni_isat_m3'].notna().sum()}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--tether-length", type=float, default=None,
                    help="tether length in m (prompted if omitted)")
    args = ap.parse_args()
    main(args.data_dir, args.tether_length)