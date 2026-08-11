"""
tether_voltage_sweep.py

Runs a single orbit simulation with TetherSim, then at EACH orbit point sweeps
a range of tether bias voltages (V_bias) through the OML current model and
records the endpoint current (I_endpoint) for every swept voltage.

One CSV is written per orbit point into data_handling_tether/, containing:
    V_bias, I_endpoint, I_avg, I_min, V_float

Design notes:
- Ne, Te_K, and V_emf at a given orbit point come from IRI/WMM lookups and
  do NOT depend on V_bias. So those are computed once per orbit point, and
  only the (fast, pure-math) oml_tether_current call is repeated across the
  voltage sweep -- this avoids re-running the expensive ionosphere model
  calls once per swept voltage.
- The tether-current -> Lorentz-force feedback into orbit propagation is
  disabled (see the CurrentCalc.calculate monkey-patch below), so the orbit
  trajectory itself is bias-independent pure two-body motion, and every
  swept voltage at a given point is evaluated along the exact same path.
"""

import os
import csv
import numpy as np
from datetime import datetime, timedelta

from Physics.TetherSim import TetherSim
from Physics.FinalTetherCurrentModels.iri_wmm_determination import (
    get_iri_parameters,
    get_wmm_parameters,
)
from Physics.FinalTetherCurrentModels.tether_current_determination import (
    get_motional_emf,
    oml_tether_current,
)

Earth_Rad = 6371e3
Earth_Mass = 5.972e24
Earth_G = 6.6743e-11

OUTPUT_DIR = "data_handling_tether"


def main():
    # ---- Orbit / tether setup (mirrors TetherSimMain.py) ----
    init_alt = 628e3
    init_orbit = [Earth_Rad + init_alt, 0, 97.9, 0, 0, 0]
    init_time = datetime(2026, 1, 1, 0, 0, 0)
    satellite_mass = 50

    tether_length = int(input("Tether Length in m: "))
    tether_thickness = 0.0001
    tether_radius = tether_thickness / 2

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

    # ---- Voltage sweep setup ----
    v_min = float(input("Sweep Min Voltage (V): "))
    v_max = float(input("Sweep Max Voltage (V): "))
    v_steps = int(input("Number of Sweep Points: "))
    V_bias_sweep = np.linspace(v_min, v_max, v_steps)

    V_plasma = 0  # matches CurrentCalc's fixed plasma potential

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    num_points = len(sim.latlonalts)
    curr_time = init_time

    for i in range(num_points):
        lat, lon, alt = sim.latlonalts[i]
        orbital_velo_i = sim.velos[i]
        d_latlon_i = sim.dlatlons[i]

        v_north = orbital_velo_i * d_latlon_i[0] / np.linalg.norm(d_latlon_i)
        v_east = orbital_velo_i * d_latlon_i[1] / np.linalg.norm(d_latlon_i)

        # Environment lookups -- independent of V_bias, computed once per orbit point
        iri_params = get_iri_parameters(curr_time, alt, lat, lon)
        ne_traj = iri_params['ne']
        Te_traj = iri_params['Te']

        wmm_params = get_wmm_parameters(curr_time, alt, lat, lon)
        Bn, Be, Bd = wmm_params['Bn'], wmm_params['Be'], wmm_params['Bd']

        V_emf, _, _, _ = get_motional_emf(v_north, v_east, Bn, Be, Bd, tether_length)

        # ---- Sweep V_bias at this orbit point ----
        rows = [['V_bias', 'I_endpoint', 'I_avg', 'I_min', 'V_float']]
        for V_bias in V_bias_sweep:
            I_avg, I_e_avg, I_i_avg, I_min, V_float, I_endpoint, I = oml_tether_current(
                V_bias, ne_traj, Te_traj, V_plasma, V_emf, tether_length, tether_radius
            )
            rows.append([V_bias, I_endpoint, I_avg, I_min, V_float])

        curr_time_str = curr_time.strftime("%Y-%m-%d_%H-%M-%S")
        filename = os.path.join(OUTPUT_DIR, f"voltage_sweep_point_{i + 1:05d}_{curr_time_str}.csv")
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        print(f"[{i + 1}/{num_points}] wrote {filename}")

        curr_time += timedelta(seconds=time_step)

    print(f"\nDone. {num_points} CSV files written to '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()