#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 14:33:13 2026

@author: areeb
"""

"""Sweep the libration damping ratio and report how much the end-mass deflection drops.
Reads the CSV written by test.py (no need to recompute currents)."""
import numpy as np
import pandas as pd
from tether_deflection import simulate_deflection

CSV = 'current_calcs_80V.csv'
L, M_MAIN, M_END = 1000.0, 50.0, 1.0
ZETAS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]

df = pd.read_csv(CSV)
t = df['t_sec'].to_numpy(float)
B = df[['Bx', 'By', 'Bz']].to_numpy(float)
I = df['I_avg_+80V'].to_numpy(float)
r_orbit = float(df['r_m'].iloc[0])

rows = []
for z in ZETAS:
    U = simulate_deflection(t, B, I, L, M_MAIN, M_END, r_orbit, zeta=z)
    d = L * np.linalg.norm(U - [0, 0, 1], axis=1)
    tilt = np.degrees(np.arccos(np.clip(U[:, 2], -1, 1)))
    rows.append(dict(zeta=z, max_defl_m=d.max(), rms_defl_m=np.sqrt((d**2).mean()),
                     max_tilt_deg=tilt.max(), frac_time_tilt_gt_90=(tilt > 90).mean(),
                     last_orbit_rms_m=np.sqrt((d[t > t[-1] - 5836.0]**2).mean())))
res = pd.DataFrame(rows)
base = res.loc[res.zeta == 0, 'rms_defl_m'].iloc[0]
res['rms_reduction_%'] = 100 * (1 - res['rms_defl_m'] / base)
print(res.round(3).to_string(index=False))
res.to_csv('damping_sweep.csv', index=False)