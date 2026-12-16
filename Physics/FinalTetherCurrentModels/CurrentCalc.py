"""
Filename: CurrentCalc.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0
Updated Author:
Updated:
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from datetime import datetime
 
from .iri_wmm_determination import get_iri_parameters, get_wmm_parameters
from .trajectory  import load_trajectory, get_velocity_vectors
from .tether_current_determination import get_motional_emf, oml_tether_current


class CurrentCalc:
    def __init__(self, tether_length, tether_rad, volt_bias):
        self.tether_length = tether_length
        self.tether_rad = tether_rad
        self.volt_bias = volt_bias

    def calculate(self, time, pos, orbital_velo, d_latlon):
        dt = time

        lat_traj, lon_traj, alt = pos

        v_north = orbital_velo * d_latlon[0] / np.linalg.norm(d_latlon)
        v_east = orbital_velo * d_latlon[1] / np.linalg.norm(d_latlon)

        iri_params = get_iri_parameters(dt, alt, lat_traj, lon_traj)
        ne_traj = iri_params['ne']   # m^-3
        Te_traj = iri_params['Te']   # K
        Ti_traj = iri_params['Ti']   # K
        V_traj = 0
        wmm_params = get_wmm_parameters(dt, alt, lat_traj, lon_traj)
        Bn = wmm_params['Bn']   # nT northward
        Be = wmm_params['Be']   # nT eastward
        Bd = wmm_params['Bd']   # nT downward
        Bt = wmm_params['Bt']   # nT total

        V_emf, Bn_T, Be_T, Bd_T = get_motional_emf(v_north, v_east, Bn, Be, Bd, self.tether_length)
        
        I_avg, I_e_avg, I_i_avg, I_min, V_float, I_endpoint, I = oml_tether_current(self.volt_bias, ne_traj, Te_traj, V_traj, V_emf, self.tether_length, self.tether_rad)
        return I_avg, I_min, V_emf, V_float, I_endpoint, I