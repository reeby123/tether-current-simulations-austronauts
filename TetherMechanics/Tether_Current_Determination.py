"""
Filename: Tether_Current_Determination.py
Author: Areeb Nokhez
Date: 2026-12-21

Version 1.0
Updated Author:
Updated:
    
Description:    Uses iri and wmm models to solve for tether current profile generated 
                along length of an electrodynamic tether 
"""

import numpy as np
from scipy import constants
from scipy.integrate import cumulative_trapezoid
from scipy.special import erfcx


def equivalent_ion_mass(altitude_km):
    amu = constants.m_p

    # Array of percentage composition of ions in the ionosphere depending on altitude
    table = np.array([
        # alt    O+     H+    He+    O2+    NO+         # ion constituents present
        [100,     0,     0,     0,    20,    80],
        [120,     2,     0,     0,    12,    86],
        [150,    10,     0,     0,    10,    80],
        [175,    22,     0,     0,    15,    63],
        [200,    42,     0,     0,    20,    38],
        [225,    70,     0,     0,    12,    18],
        [250,    94,     0,     0,     3,     3],
        [300,    97,     2,     1,     0,     0],
        [400,    94,     4,     2,     0,     0],
        [500,    86,    11,     3,     0,     0],
        [600,    73,    23,     4,     0,     0],
        [700,    60,    35,     5,     0,     0],
        [800,    50,    45,     5,     0,     0],
        [900,    39,    54,     6,     0,     0],
        [1000,   31,    62,     7,     0,     0],
    ], dtype=float)

    ion_mass = np.array([16, 1, 4, 32, 30]) * amu   # ion masses of each constituent
    ion_charge = np.array([1, 1, 1, 1, 1])          # all singly ionised

    # Interpolate each species to this altitude, then normalise to fractions
    alt = np.clip(altitude_km, table[0, 0], table[-1, 0])
    frac = np.array([np.interp(alt, table[:, 0], table[:, i]) for i in range(1, 6)])
    frac = frac / frac.sum()

    return float(np.sum(frac * np.sqrt(ion_charge ** 3 / ion_mass)) ** (-2))

def get_motional_emf(v_north, v_east, Bn, Be, Bd, tether_length):
    Bn_T = Bn * 1e-9  
    Be_T = Be * 1e-9
    Bd_T = Bd * 1e-9
    V_emf = tether_length * (-v_east * Bn_T + v_north * Be_T)   # solves for emf induced across tether length
                                                                # V_emf = L * v x B
    return V_emf, Bn_T, Be_T, Bd_T

def oml_tether_current(V_bias, Ne, Te_K, V_plasma, V_emf, tether_length, tether_radius, alt, current_points):

    ## Constants
    amu = constants.m_p
    me  = constants.m_e
    e   = constants.e
    kB  = constants.k

    mi_eq = equivalent_ion_mass(alt)
    
    s = np.linspace(0, tether_length, current_points)   # current_points refer to num_points to have current determined for
                                                        # more increased computational cost but more accuracy opp for less
    Ne = np.atleast_1d(Ne)  
    N = len(Ne)
    I_avg, I_e_avg, I_i_avg, V_float = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)

    if V_emf == 0:      # skips instances of 0 emf (will result in error)
        pass
    else:
        # sign convention. Positive current strictly up the tether (along z-axis)
        #   negative emf results in free end of tether with lower potential than
        #   satellite end, and hence tether current is positive
        #   positive emf results in free end of tether with higher potential, and
        #   hence tether current is negative 
        sign = -np.sign(V_emf)
        
        Te_eV = kB * Te_K / e       # converting temperatures from K to eV

        # Floating potential from electron/ion balance (no EMF), solved via iteration:
        # exp(chi) = 2 sqrt(|chi| me / (pi mi_eq)),  chi = e (V_float - V_plasma) / kTe
        chi = -3.7
        for _ in range(30):
            chi = np.log(2.0 * np.sqrt(abs(chi) * me / (np.pi * mi_eq)))
        V_float = V_plasma + chi * Te_eV

        # V_bias = potential of the satellite end (the high-potential end) relative to the plasma.
        # V_emf > 0: anode at s = L.  V_emf < 0: anode at s = 0.
        frac = (1.0 - s / tether_length) if V_emf > 0 else (s / tether_length)
        dV = V_bias - abs(V_emf) * frac          # local tether potential (V)
        chi_s = dV / Te_eV

        # Electron current per metre: full cylindrical OML.
        #   dV >= 0: I_th * (erfcx(sqrt(chi)) + 2 sqrt(chi/pi))  
        #   dV <  0: I_th * exp(chi)                             
        chi_pos = np.maximum(chi_s, 0.0)
        f_e = np.where(chi_s >= 0,
                       erfcx(np.sqrt(chi_pos)) + 2.0 * np.sqrt(chi_pos / np.pi),
                       np.exp(np.minimum(chi_s, 0.0)))
        j_e = e * Ne * tether_radius * np.sqrt(2.0 * np.pi * kB * Te_K / me) * f_e

        # Ion current per metre where the tether is below plasma potential (same as electron)
        j_i = np.where(dV < 0,
                       e * Ne * 2 * tether_radius * np.sqrt(2 * e * np.maximum(-dV, 0.0) / mi_eq),
                       0.0)

        I_e = sign * cumulative_trapezoid(j_e, s, initial=0)
        I_i = -sign * cumulative_trapezoid(j_i, s, initial=0)
        I = I_e + I_i

        _tz = getattr(np, "trapezoid", None) or np.trapz
        I_avg = _tz(I, s) / tether_length
        I_e_avg = _tz(I_e, s) / tether_length
        I_i_avg = _tz(I_i, s) / tether_length

        I_endpoint = I[-1]
        I_min = min(I)

        # Outputs average current (total, electron and ion), minimum current, 
        # the floating potential, I_endpoint (current at satellite end, this is
        # the current to be measured) and I which is the full current profile
        # of the tether for a certain bias at a certain point.

    return I_avg, I_e_avg, I_i_avg, I_min, V_float, I_endpoint, I