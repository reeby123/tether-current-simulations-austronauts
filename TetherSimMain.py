from Physics.TetherSim import TetherSim
import numpy as np
from Physics import analysis
from Physics.TetherSim import mu as MU
import csv
from datetime import datetime, timedelta

Earth_Rad = 6371e3
Earth_Mass = 5.972e24
Earth_G = 6.6743e-11

def equanoctial_to_keplerian(equanoctial_elements):
    a, f, g, h, k, L = equanoctial_elements

    keplerian_elements = [
        a,
        np.sqrt(f**2 + g**2),
        2 * np.arctan(np.sqrt(h**2 + k**2)),
        np.arctan2(k,h),
        np.arctan2(g,f) - np.arctan2(k,h),
        L - np.arctan2(g,f),
    ]

    return keplerian_elements

# Example usage

# Define initial conditions
init_alt = 628e3
init_orbit = [Earth_Rad + init_alt, 0, 97.9, 0, 0, 0]  # [a, e, i, raan, arg_periapsis, true_anomaly]
init_time = [2026, 1, 1, 0, 0, 0]  # [year, month, day, hour, minute, second]
init_time = datetime(*init_time)
satellite_mass = 50  # mass of the satellite in kg
tether_length = int(input("Tether Length in m: "))  # length of the tether in meters
tether_thickness = float(input("Tether diameter (m): "))  # thickness of the tether in meters
volt_bias = int(input("Volt Bias: "))

orbital_velo = np.sqrt(Earth_G*Earth_Mass / init_orbit[0])

# Create a TetherSim instance
sim = TetherSim(init_orbit, init_time, satellite_mass, tether_length, tether_thickness, volt_bias, orbital_velo)

# Simulate for 1 day with a time step of 10 seconds
duration = float(input("Duration in hours: ")) * 3600
time_step = float(input("Time Step in seconds: ")) # time step in seconds
orbit_points, orbits = sim.simulate(duration, time_step, debug=False)
orbit_points_display = orbit_points / Earth_Rad

# Define a circular, elliptical, and parabolic orbit using keplerian elements (a, e, i, raan, arg_periapsis, true_anomaly)
circular_orbit = ('Circular Orbit', [1.1*Earth_Rad, 0, 0, 0, 0, 0], 'red')
elliptical_orbit = ('Elliptical Orbit', [1.3*Earth_Rad, 0.25, 30, 45, 60, 180], 'blue')
sun_synchronous_orbit = ('Sun Synchronous Orbit', init_orbit, 'white')

initial_orbits_display = [circular_orbit, elliptical_orbit, sun_synchronous_orbit]
initial_orbits_display[0][1][0] = initial_orbits_display[0][1][0] / Earth_Rad
initial_orbits_display[1][1][0] = initial_orbits_display[1][1][0] / Earth_Rad
initial_orbits_display[2][1][0] = initial_orbits_display[2][1][0] / Earth_Rad

"""
# Generate QtWindow and execute it
qt_app = QtWidgets.QApplication([])
window = QtRenderer.MainWindow(initial_orbits_display)
window.add_orbit_manual_points("Tether Orbit", orbit_points_display, 'green', init_orbit)
window.showMaximized()
qt_app.exec_()
"""
# Comparison
SSO_start = sun_synchronous_orbit[1]
Simulated_start = np.array(init_orbit)
Simulated_end = equanoctial_to_keplerian(orbits[-1])

SSO_start[0] = SSO_start[0] * Earth_Rad
Simulated_end[2:] = np.degrees(Simulated_end[2:]) % 360

SSO_start_cart = analysis.keplerian_to_cartesian(SSO_start)

T_SSO = 2*np.pi* np.sqrt(SSO_start[0]**3 / MU)
deg_rotated = 360 * (duration/T_SSO)

SSO_end = SSO_start.copy()
SSO_end[5] = (SSO_start[5] + deg_rotated) % 360

for i in range(0, len(Simulated_end)):
    Simulated_end[i] = float(Simulated_end[i])

print(
    f"SSO Start: {SSO_start} \n"
    f"SSO End: {SSO_end} \n"
    f"Simulated Start: {Simulated_start} \n"
    f"Simulated End: {Simulated_end} \n"
)

dist = analysis.analysis_kep_equ(SSO_end, orbits[-1])

print(f"Distance between: {dist}")

print(f"Writing to CSV \n")

actual_orbit_telemetry = [
    ['Index', 'Time', 'x', 'y', 'z', 'Semi-Major Axis, a', 'Eccentricity, e', 'Inclination, i', 'RAAN', 'Arg. Peri.', 'True Anomaly']
]

simulated_position_telemetry = [
    ['Index', 'Time', 'Distance', 'Latitude', 'Longitude', 'Altitude', 'x', 'y', 'z', 'Semi-Major Axis, a', 'Eccentricity, e', 'Inclination, i', 'RAAN', 'Arg. Peri.', 'True Anomaly', 'Semi-Major Axis, a', 'f', 'g', 'h', 'k', 'L']
]

velocity_telemetry = [
    ['Index', 'Time', 'Total Velo', 'dLat', 'dLon']
]

force_telemetry = [
    ['Index', 'Time', 'Compute Time', 'Acc. S', 'Acc. T', 'Acc. N','Average Current', 'Min Current', 'V_emf', 'V_float', 'Magnetic Field North', 'Magnetic Field East', 'Magnetic Field T', 'Magnetic Field N']
]

num_fixed_fields = 4

num_current_points = len(sim.current_telemetry[0]) - num_fixed_fields
current_telemetry = [
    ['Index', 'Time', 'V_emf', 'Floating Potential', 'Endpoint Current', 'Minimum Current']
    + [f'Current P{p+1}' for p in range(num_current_points)]
]

length = int(duration / time_step)
curr_time = init_time
actual_curr = SSO_start.copy()

for i in range(0,length):
    curr_time_str = curr_time.strftime("%Y-%b-%d %H:%M:%S.%f")[:-3]

    actual_curr_cart = analysis.keplerian_to_cartesian(actual_curr)
    actual_orbit_telemetry.append([
        i+1, curr_time_str,
        actual_curr_cart[0], actual_curr_cart[1], actual_curr_cart[2],
        actual_curr[0], actual_curr[1], actual_curr[2], actual_curr[3], actual_curr[4], actual_curr[5]
    ])

    lat, lon, alt = sim.latlonalts[i]
    x, y, z = sim.points[i]
    a, f, g, h, k, L = sim.orbits[i]
    a, e, inc, RAAN, arg_peri, true_anom = equanoctial_to_keplerian(sim.orbits[i])
    true_anom = np.degrees(true_anom)
    RAAN = np.degrees(RAAN)
    arg_peri = np.degrees(arg_peri)
    inc = np.degrees(inc)
    curr_dist = analysis.analysis_kep_kep(actual_curr, [a, e, inc, RAAN, arg_peri, true_anom])
    simulated_position_telemetry.append([
        i+1, curr_time_str, curr_dist,
        lat, lon, alt,
        x, y, z,
        a, e, inc, RAAN, arg_peri, true_anom,
        a, f, g, h, k, L
    ])

    velocity_telemetry.append([
        i+1, curr_time_str, sim.velos[i],
        sim.dlatlons[i][0], sim.dlatlons[i][1]
    ])

    S, T, N = sim.accs[i]
    V_emf, V_float = sim.voltages[i]
    mag_north, mag_east, mag_S, mag_N = sim.mag_fields[i]
    force_telemetry.append([
        i+1, curr_time_str, sim.compute_times[i],
        S, T, N,
        sim.currents[i][0], sim.currents[i][1], V_emf, V_float,
        mag_north, mag_east, mag_S, mag_N
    ])
    V_emf, V_float, I_endpoint, I_min = sim.current_telemetry[i][:num_fixed_fields]
    I_values = sim.current_telemetry[i][num_fixed_fields:]
    
    current_telemetry.append([
        i + 1,
        curr_time_str,
        V_emf,
        V_float,
        I_endpoint,
        I_min,
        *I_values
     ])
   

    actual_curr[5] = (actual_curr[5] + 360 * (time_step/T_SSO)) % 360
    curr_time += timedelta(seconds=time_step)
    

print(f"Writing Normal_SSO_Telemetry.csv \n")
with open('Normal_SSO_Telemetry.csv', 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(actual_orbit_telemetry)

print(f"Writing to Simulated_Positional_Telemetry.csv \n")
with open("Simulated_Positional_Telemetry.csv", 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(simulated_position_telemetry)

print(f"Writing to Simulated_Velocity_Telemetry.csv \n")
with open("Simulated_Velocity_Telemetry.csv", 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(velocity_telemetry)

print(f"Writing to Simulated_Force_Telemetry.csv \n")
with open("Simulated_Force_Telemetry.csv", 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(force_telemetry)
    
print(f"Writing to Simulated_Current_Telemetry.csv \n")

with open("Simulated_Current_Telemetry.csv", 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(current_telemetry)

print(f"Finished writing to CSV \n")