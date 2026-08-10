import numpy as np
from datetime import datetime
import iricore
import numpy as np
import PyIRI.sh_library as sh
from datetime import datetime
import iricore
import astropy.units as u
from wmm import wmm_calc
from .iri_wmm_determination import get_iri_parameters
from scipy import constants
from scipy.integrate import cumulative_trapezoid


def get_motional_emf(v_north, v_east, Bn, Be, Bd, tether_length):
    Bn_T = Bn * 1e-9  
    Be_T = Be * 1e-9
    Bd_T = Bd * 1e-9
    V_emf = tether_length * (-v_east * Bn_T + v_north * Be_T)
    return V_emf, Bn_T, Be_T, Bd_T

def oml_tether_current(V_bias, Ne, Te_K, V_plasma, V_emf, tether_length, tether_radius):
    
    ## Constants 
    amu = constants.m_p        # amu unit
    me  = constants.m_e        # Electron mass (kg)
    e   = constants.e          # Elementary charge (C)
    kB  = constants.k          # Boltzmann constant 

    class  ions:                # ion species present in the ionosphere
        mass = {             # respective ion masses (fixed)
            'O_plus': 16 * amu,
            'He_plus':  4 * amu,
            'H_plus' : amu,
            'NO_plus' : (14 + 16) * amu,
            'O_2plus' : (16 + 16) * amu,
            }
        constit = {             # ionosphere composition (changes with altitude)
            'O_plus': 0.75,
            'He_plus': 0.05,
            'H_plus': 0.2,
            'NO_plus': 0,
            'O_2plus': 0,
            }
        charge = {              # ion integer charge (fixed)
            'O_plus': 1,
            'He_plus': 1,
            'H_plus': 1,
            'NO_plus': 1,
            'O_2plus': 2,
            }
        
    mi = sum(ions.constit[k] * ions.mass[k] for k in ions.mass) # ion weighted average mass
    mi_eq = sum(ions.constit[k] * np.sqrt(ions.charge[k]**3/ions.mass[k]) \
                for k in ions.mass)**(-2)  # ion equivalent mass
        
    tether_diamater = 2 * tether_radius
    
    s = np.linspace(0, tether_length, 1000) # position along tether
    N = len(Ne) # number of points throughout orbit
    I_avg, I_e_avg, I_i_avg, V_float = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N) # initialising storage arrays

    if V_emf == 0: # avoids EMFs induced of 0 to ensure no indefinite solutions
        pass
    else:
        Te_eV = kB * Te_K / e

        V_float = V_plasma - Te_eV * np.log(
            np.sqrt(mi_eq / (2 * np.pi * me))
        )
        
        V_eff = V_bias + V_float
        
        dV = (
            V_eff
            - V_emf
            - V_plasma
            + (V_emf / tether_length) * s
        )
        
        Ci = (
            (2 / 3)
            * tether_length / V_emf
            * e * Ne
            * 2 * tether_radius
            * np.sqrt(2 * e / mi_eq)
        )
        
        
        # Local current per unit length dI/ds
        j_e = np.zeros_like(s)
        j_i = np.zeros_like(s)
        
        # Electron collection where dV > 0
        mask_e = dV > 0
        j_e[mask_e] = (
            e * Ne * 2* tether_radius
            * np.sqrt(
                2 * e * np.maximum(dV[mask_e], 0) / me
            )
        )
        
        # Ion collection where dV <= 0
        mask_i = dV <= 0
        j_i[mask_i] = (
            e * Ne * 2 * tether_radius
            * np.sqrt(
                2 * e * np.maximum(-dV[mask_i], 0) / mi_eq
            )
        )
        
        # Cumulative integration from s = 0
        # I_e(0) = I_i(0) = 0
        I_e = cumulative_trapezoid(j_e, s, initial=0)
        I_i = cumulative_trapezoid(j_i, s, initial=0)
        
        # Net tether current
        I = I_e - I_i
        
        # Average currents
        I_avg = np.trapz(I, s) / tether_length
        I_e_avg = np.trapz(I_e, s) / tether_length
        I_i_avg = np.trapz(I_i, s) / tether_length
        
        # tether current profile confirm 
        I_endpoint = I[-1]
        I_min = min(I)

    return I_avg, I_e_avg, I_i_avg, I_min, V_float, I_endpoint, I
