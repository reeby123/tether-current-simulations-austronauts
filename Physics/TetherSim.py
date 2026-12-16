"""
Filename: TetherSim.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0
Updated Author:
Updated:
"""

import numpy as np
from .MagFieldCalc import MagFieldCalc
from .FinalTetherCurrentModels.CurrentCalc import CurrentCalc
from datetime import datetime, timedelta
import subprocess
import json
from time import perf_counter, perf_counter_ns

# Constants
mu = 3.986004418e14  # Earth's gravitational parameter in m^3/s^2
Earth_Rotation = 7.2921e-5 # rad/s

class TetherSim:
    """
    A class to simulate the dynamics of an electrodynamic tether on a satellite.
    Initial Inputs:
    - init_orbit: An array of keplerian elements indicating initial position
    - init_time: The initial time of the simulation in format (year, month, day, hour, minute, second, microsecond)
    - satellite_mass: The mass of the satellite in kilograms.
    - tether_length: The length of the tether in meters.
    - tether_thickness: The thickness of the tether in meters.
    - init_orbital_velo: Initial orbital velocity in meters per second.
    """
    def __init__(self, init_orbit, init_time, satellite_mass, tether_length, tether_thickness, volt_bias, init_orbital_velo):
        self.orbits = [self.keplerian_to_equanoctial(init_orbit)]
        self.satellite_mass = satellite_mass
        self.tether_length = tether_length
        self.tether_thickness = tether_thickness
        self.volt_bias = volt_bias
        self.init_orbital_velo = init_orbital_velo

        self.init_time = init_time

        # Initiate the calculators
        self.MagFieldCalc = MagFieldCalc()
        self.CurrentCalc = CurrentCalc(self.tether_length, self.tether_thickness/2, self.volt_bias)

        self.time_elapsed = 0

        self.latlonalts = []
        self.velos = []
        self.dlatlons = []
        self.compute_times = []
        self.accs = []
        self.currents = []
        self.voltages = []
        self.mag_fields = []
        self.current_telemetry = []

    """
    Simulate the tether dynamics over a specified duration with a given time step.
    Inputs:
    - duration: The total time to simulate in seconds.
    - time_step: The time step for the simulation in seconds.

    Outputs:
    - points: A 2D array where each row represents the cartesian position (x, y, z) of the satellite at a given time step.
    """
    def simulate(self, duration, time_step, debug=False):
        self.curr_time = self.init_time
        self.num_points = int(duration / time_step)

        for i in range(1, self.num_points + 1):
            self.step(time_step)
            self.time_elapsed += time_step
            print(f"Simulated {self.time_elapsed} seconds out of {duration} seconds.")

        # convert each set of equanoctial elements to cartesian coordinates and store in points
        self.points = np.array([self.equanoctial_to_cartesian(orbit) for orbit in self.orbits])

        if debug:
            # diagnostic: compare simulated change in L to analytic mean motion
            a0 = self.orbits[0][0]
            L0 = self.orbits[0][5]
            Lf = self.orbits[-1][5]
            delta_L_sim = (Lf - L0) % (2 * np.pi)
            n_analytic = np.sqrt(mu / (a0**3))
            delta_L_expected = (n_analytic * (self.num_points * time_step)) % (2 * np.pi)
            drift = (delta_L_sim - delta_L_expected)
            print(f"L change simulated (deg): {np.degrees(delta_L_sim):.9f}")
            print(f"L change expected (deg):  {np.degrees(delta_L_expected):.9f}")
            print(f"L drift (deg):            {np.degrees(drift):.9f}")

            # Additional diagnostic: numerically integrate the Keplerian-only dL/dt
            # (i.e., set perturbing accelerations S,T,N = 0) using the same timestep
            # to form a reference for the true Keplerian longitude advance.
            a_k, f_k, g_k, h_k, k_k = a0, self.orbits[0][1], self.orbits[0][2], self.orbits[0][3], self.orbits[0][4]
            L_kepler = L0
            for _ in range(self.num_points):
                Wk = 1 + f_k * np.cos(L_kepler) + g_k * np.sin(L_kepler)
                p_k = a_k * (1 - f_k**2 - g_k**2)
                dLdt_kepler = np.sqrt(mu / (p_k**3)) * (Wk**2)
                L_kepler += dLdt_kepler * time_step

            delta_L_kepler = (L_kepler - L0) % (2 * np.pi)
            drift_vs_kepler = (delta_L_sim - delta_L_kepler)
            print(f"L change kepler (deg):   {np.degrees(delta_L_kepler):.9f}")
            print(f"L drift vs kepler (deg): {np.degrees(drift_vs_kepler):.9f}")

        return self.points, self.orbits

    """
    Step function to update the satellite's position and velocity based on the forces acting on it.
    - Appends self.points with the new position after each step.
    """
    def step(self, time_step):
        start_time = perf_counter()
        curr_pos = self.equanoctial_to_cartesian(self.orbits[-1])

        lat, lon = self.cartestian_to_latlon(curr_pos)

        d_latlon, orbital_velo = self.get_velo(curr_pos)
        v_direction = np.arctan2(d_latlon[1], d_latlon[0])
        self.velos.append(orbital_velo)
        self.dlatlons.append(d_latlon)

        curr_earth_rad = self.EllipsoidEarthRad(lat)
        alt = (np.linalg.norm(curr_pos) - curr_earth_rad) * 1e-3  # convert to km
        self.latlonalts.append([lat, lon, alt])

        MagField = self.MagFieldCalc.calculate(lat, lon, alt, self.curr_time)

        # Align the magnetic field to the direction of travel of the satellite (in the form STN)
        MagField_aligned = np.array([
            0.0,
            MagField['x'][0] * np.cos(v_direction) + MagField['y'][0] * np.sin(v_direction),
            - MagField['x'][0] * np.sin(v_direction) + MagField['y'][0] * np.cos(v_direction),
        ], dtype=float)
        self.mag_fields.append([MagField['x'][0], MagField['y'][0], MagField_aligned[1], MagField_aligned[2]])

        I_avg, I_min, V_emf, V_float, I_endpoint, I = self.CurrentCalc.calculate(self.curr_time, [lat, lon, alt], orbital_velo, d_latlon)
        #I_avg = 1e-9
        
        self.currents.append([I_avg, I_min])
        self.voltages.append([V_emf, V_float])
        self.current_telemetry.append([
            V_emf,
            V_float,
            I_endpoint,
            I_min,
            *I
        ])
        force = I_avg * self.tether_length * 1e-9 * np.cross([1,0,0], MagField_aligned)

        acc = force / self.satellite_mass
        S = acc[0]
        T = acc[1]
        N = acc[2]
        self.accs.append(acc)

        a, f, g, h, k, L = self.orbits[-1]

        W = 1 + f*np.cos(L) + g*np.sin(L)
        s = np.sqrt(1 - f**2 - g**2)

        p = a*s**2

        X = 1 + h**2 + k**2

        A = f + (np.cos(L))*(1 + W)
        B = g + (np.sin(L))*(1 + W)

        new_orbit = self.orbits[-1] + time_step * np.array([
            2*np.sqrt(a/mu)*(a/s) * ((f*np.sin(L) - g*np.cos(L))*S + W*T),
            np.sqrt(p/mu)*(1/W) * (W*np.sin(L)*S + A*T - g*(h*np.sin(L) - k*np.cos(L))*N),
            np.sqrt(p/mu)*(1/W) * (-W*np.cos(L)*S + B*T + f*(h*np.sin(L) + k*np.cos(L))*N),
            0.5*np.sqrt(p/mu)*(X/W)*np.cos(L)*N,
            0.5*np.sqrt(p/mu)*(X/W)*np.sin(L)*N,
            np.sqrt(mu/(p**3))*(W**2) + np.sqrt(p/mu)*(1/W)*(h*np.sin(L) - k*np.cos(L))*N,
        ])

        # keep longitude bounded to avoid numeric growth
        new_orbit[5] = new_orbit[5] % (2 * np.pi)
        self.orbits.append(new_orbit)

        self.curr_time += timedelta(seconds=time_step)
        end_time = perf_counter()
        self.compute_times.append(end_time-start_time)
    
    """
    ---------------------------------------------------------------------------------------------------------------------
    Helper functions:
    - caresian_to_latlon
        This method takes in cartesian coordinates and converts them to latitude and longitude.
        Inputs:
        - cartesian_coords: A list of the cartesian coordinates in the format [x, y, z]

        Outputs:
        - lat: The latitude in degrees
        - lon: The longitude in degrees
    
    - EllipsoidEarthRad
        This method takes in a latitude and calculates the radius of the Earth at that latitude using the WGS84 ellipsoid model.
        Inputs:
        - lat: The latitude in degrees

        Outputs:
        - curr_rad: The radius of the Earth at the given latitude in meters

    - equanoctial_to_cartesian
        This method takes in a set of equanoctial elements and converts them to cartesian coordinates.
        Inputs:
        - equanoctial_elements: A list of the 6 equanoctial elements (a, f, g, h, k, L)

        Outputs:
        - cartesian_points: The cartesian position in the format [x, y, z]

    - keplerian_to_equanoctial
        This method takes in a set of keplerian elements and converts them to equanoctial elements.
        Inputs:
        - keplerian_elements: A list of the 6 keplerian elements (a, e, i, raan, arg_periapsis, true_anomaly)

        Outputs:
        - equanoctial_elements: A list of the 6 equanoctial elements (a, f, g, h, k, L)
    ---------------------------------------------------------------------------------------------------------------------
    """
    def cartestian_to_latlon(self, cartesian_coords):
        x, y, z = cartesian_coords
        r = np.sqrt(x**2 + y**2 + z**2)
        lat = np.arcsin(z / r)
        lon = (np.arctan2(y, x) - Earth_Rotation * self.time_elapsed) % (2*np.pi) - np.pi
        return np.degrees(lat), np.degrees(lon)
    
    def EllipsoidEarthRad(self, lat):
        a = 6378137.0  # Semi-major axis in meters
        b = 6356752.3  # Semi-minor axis in meters
        lat_rad = np.radians(lat)
        curr_rad = (a * b) / np.sqrt(a**2 * np.sin(lat_rad)**2 + b**2 * np.cos(lat_rad)**2)
        return curr_rad

    def equanoctial_to_cartesian(self, equanoctial_elements):
        """
        Convert modified equinoctial elements directly to Cartesian position vector.
        Valid for all eccentricities and inclinations including circular and equatorial.
        
        Inputs:
            a   -> semi-major axis
            f   -> e * cos(Ω + ω)
            g   -> e * sin(Ω + ω)
            h   -> tan(i/2) * cos(Ω)
            k   -> tan(i/2) * sin(Ω)
            L   -> true longitude (radians)
        Outputs:
            r   -> position vector in ECI [x, y, z]
        """
        a, f, g, h, k, L = equanoctial_elements

        # precompute trig
        cosL = np.cos(L)
        sinL = np.sin(L)
        
        # precompute auxiliaries
        s2 = 1 + h**2 + k**2          # this is X in Roth's notation
        W  = 1 + f*cosL + g*sinL
        p  = a * (1 - f**2 - g**2)    # semi latus rectum
        r  = p / W                     # radius
        
        # square root factors
        sqrt_mu_p = np.sqrt(mu / p)
        
        # position in equinoctial frame then rotated to ECI
        # using Roth's matrix M (equation 6)
        x = (r/s2) * ((1 + h**2 - k**2)*cosL + 2*h*k*sinL)
        y = (r/s2) * ((1 - h**2 + k**2)*sinL + 2*h*k*cosL)
        z = (r/s2) * (2*(h*sinL - k*cosL))
        
        r_vec = np.array([x, y, z])
        return r_vec
    
    def keplerian_to_equanoctial(self, keplerian_elements):
        a, e, i_deg, raan_deg, arg_peri_deg, true_anom_deg = keplerian_elements

        # convert input angles (degrees) to radians for internal calculations
        i = np.radians(i_deg)
        raan = np.radians(raan_deg)
        arg_peri = np.radians(arg_peri_deg)
        true_anom = np.radians(true_anom_deg)

        # w_bar is argument of latitude: omega + Omega
        w_bar = arg_peri + raan

        # modified equinoctial elements (a, f, g, h, k, L)
        f = e * np.cos(w_bar)
        g = e * np.sin(w_bar)
        h = np.tan(i / 2.0) * np.cos(raan)
        k = np.tan(i / 2.0) * np.sin(raan)
        L = w_bar + true_anom

        equanoctial_elements = np.array([a, f, g, h, k, L], dtype=float)
        return equanoctial_elements
    
    def get_velo(self, curr_pos):
        curr_pos = np.array(curr_pos)

        test_time_step = 1e-3

        S = 0
        T = 0
        N = 0

        a, f, g, h, k, L = self.orbits[-1]

        W = 1 + f*np.cos(L) + g*np.sin(L)
        s = np.sqrt(1 - f**2 - g**2)

        p = a*s**2

        X = 1 + h**2 + k**2

        A = f + (np.cos(L))*(1 + W)
        B = g + (np.sin(L))*(1 + W)

        new_orbit = self.orbits[-1] + test_time_step * np.array([
            2*np.sqrt(a/mu)*(a/s) * ((f*np.sin(L))*S + W*T),
            np.sqrt(p/mu)*(1/W) * (W*np.sin(L)*S + A*T - g*(h*np.sin(L) - k*np.cos(L))*N),
            np.sqrt(p/mu)*(1/W) * (-W*np.cos(L)*S + B*T + f*(h*np.sin(L) + k*np.cos(L))*N),
            0.5*np.sqrt(p/mu)*(X/W)*np.cos(L)*N,
            0.5*np.sqrt(p/mu)*(X/W)*np.sin(L)*N,
            np.sqrt(mu/(p**3))*(W**2) + np.sqrt(p/mu)*(1/W)*(h*np.sin(L) - k*np.cos(L))*N,
        ])

        test_pos = np.array(self.equanoctial_to_cartesian(new_orbit))

        curr_pos_latlon = np.array(self.cartestian_to_latlon(curr_pos))
        test_pos_latlon = np.array(self.cartestian_to_latlon(test_pos))

        d_latlon = test_pos_latlon - curr_pos_latlon
        orbital_velo = np.linalg.norm(test_pos - curr_pos) / test_time_step
        return d_latlon, orbital_velo