#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 19:46:39 2026

@author: areeb
"""

import time
import numpy as np
import pandas as pd
from tether_deflection_v2 import simulate_deflection_from_force

# ---- Inputs ----
CSV_IN = 'best_precomputed_recovery_1.csv'
OUT_CSV = 'deflections_best_precomputed_recovery.csv'
OUT_XLSX = 'deflections_best_precomputed_recovery.xlsx'

# ---- Same tether system as before ----
tether_length = 1000.0     # m
M_MAIN = 50.0              # kg, deployment-end satellite
M_END = 1.0                # kg, end mass
ZETA = 0.1                 # libration damping ratio (0 = undamped)
R_ORBIT = 7006000.0        # m (6378 km + 628 km altitude, as on the 'Orbit Design' sheet)
DT = 20.0                  # s, simulation timestep

# Flip a sign here if the force direction convention needs reversing (+1 = use CSV as given)
FORCE_SIGN = 1.0

# ---- Read the forces ----
src = pd.read_csv(CSV_IN)
t = src['elapsed_s'].to_numpy(float)
assert np.allclose(np.diff(t), DT), f"elapsed_s is not on a uniform {DT:.0f} s step"

# orbital frame: x = along-track, y = normal (cross-track), z = radial = tether direction
F = FORCE_SIGN * src[['force_along_track_n', 'force_normal_n', 'force_radial_n']].to_numpy(float)
N_ROWS = len(t)
print(f"Rows: {N_ROWS}  (t = {t[0]:.0f} .. {t[-1]:.0f} s, step {DT:.0f} s)  damping ratio = {ZETA}")

# ---- Tether deflection (accumulates step to step; gravity gradient restores) ----
U = simulate_deflection_from_force(t, F, tether_length, M_MAIN, M_END, R_ORBIT, zeta=ZETA)

out = pd.DataFrame({'elapsed_s': t})
out['defl_x'] = tether_length * U[:, 0]            # m, +x = along-track
out['defl_y'] = tether_length * U[:, 1]            # m, +y = normal (cross-track)
out['defl_z'] = tether_length * (U[:, 2] - 1.0)    # m, along the tether (shortening as it swings)
out['defl_lateral'] = np.hypot(out['defl_x'], out['defl_y'])                                  # m
out['defl_mag'] = np.sqrt(out['defl_x']**2 + out['defl_y']**2 + out['defl_z']**2)             # m
out['tilt_deg'] = np.degrees(np.arccos(np.clip(U[:, 2], -1, 1)))                              # deg from vertical
out['defl_dir_deg'] = np.degrees(np.arctan2(U[:, 1], U[:, 0]))                                # 0 = +x, 90 = +y


def save_with_fallback(writer, name):
    """Run writer(name); if the file is locked (open in Excel / OneDrive), use a timestamped name."""
    try:
        writer(name)
        return name
    except PermissionError:
        alt = name.rsplit('.', 1)[0] + f'_{time.strftime("%Y%m%d_%H%M%S")}.' + name.rsplit('.', 1)[1]
        writer(alt)
        print(f"WARNING: {name} is locked (close it in Excel); saved as {alt} instead")
        return alt


csv_name = save_with_fallback(lambda p: out.to_csv(p, index=False), OUT_CSV)
xlsx_name = save_with_fallback(lambda p: out.to_excel(p, sheet_name='Deflection', index=False), OUT_XLSX)

k = int(out['defl_mag'].idxmax())
print(f"Max deflection {out['defl_mag'].iloc[k]:.1f} m at t = {t[k]:.0f} s (tilt {out['tilt_deg'].iloc[k]:.1f} deg); "
      f"max tilt {out['tilt_deg'].max():.1f} deg")
print("Done:", csv_name, "and", xlsx_name)