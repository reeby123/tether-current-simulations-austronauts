"""
Filename: trajectory.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0
Updated Author:
Updated:
"""

import numpy as np
import datetime


# North and Eastwards components of Orbital Velocity 
def load_trajectory(csv_path):
    data     = np.loadtxt(csv_path, delimiter=',', skiprows=1)
    lat_traj = data[:, 0]
    lon_traj = data[:, 1]  # normalise to -180/180
    return lat_traj, lon_traj

def get_velocity_vectors(prev_lat, prev_lon, lat, lon, v_orbit):
    dlat = np.radians(lat - prev_lat)
    dlon_deg = lon - prev_lon
    if dlon_deg > 180:  dlon_deg -= 360
    elif dlon_deg < -180: dlon_deg += 360
    dlon = np.radians(dlon_deg)

    mag = np.sqrt(dlat**2 + dlon**2)
    if mag == 0:
        return 0.0, v_orbit  # fallback if no movement
    v_north = v_orbit * dlat / mag
    v_east  = v_orbit * dlon / mag
    return v_north, v_east
