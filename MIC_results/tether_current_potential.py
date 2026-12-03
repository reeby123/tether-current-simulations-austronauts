import numpy as np
from datetime import datetime
import iricore
import PyIRI.sh_library as sh
import astropy.units as u
from wmm import wmm_calc
from iri_wmm_determination import get_iri
from scipy import constants
from scipy.integrate import cumulative_trapezoid, trapezoid


def get_motional_emf(vx, vy, Bx, By, tether_length):
    V_emf = tether_length * (-vy * Bx + vx * By)
    return V_emf

def oml_tether_current(V_bias, Ne, Te_K, V_plasma, V_emf, tether_length, tether_radius):

    ## Constants
    amu = constants.atomic_mass  # atomic mass unit (kg)
    me  = constants.m_e          # Electron mass (kg)
    e   = constants.e            # Elementary charge (C)
    kB  = constants.k            # Boltzmann constant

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

    mi = sum(ions.constit[k] * ions.mass[k] for k in ions.mass) # ion weighted average mass

    Ne = float(np.squeeze(Ne))
    Te_K = float(np.squeeze(Te_K))

    s = np.linspace(0, tether_length, 1000) # position along tether, from the satellite end

    Te_eV = kB * Te_K / e
    V_float = V_plasma - Te_eV * np.log(np.sqrt(mi / (2 * np.pi * me)))

    # Potential relative to plasma along the tether (bias applied at s = 0)
    dV = V_bias + V_float - V_plasma - (V_emf / tether_length) * s

    # Local collected current per unit length
    j_e = np.zeros_like(s)
    j_i = np.zeros_like(s)

    # Electron collection where dV > 0
    mask_e = dV > 0
    j_e[mask_e] = e * Ne * 2 * tether_radius * np.sqrt(2 * e * dV[mask_e] / me)

    # Ion collection where dV <= 0
    mask_i = dV <= 0
    j_i[mask_i] = e * Ne * 2 * tether_radius * np.sqrt(2 * e * (-dV[mask_i]) / mi)

    # Sign convention: current is positive along +s (satellite end toward end mass).
    # Charge conservation along the tether: dI/ds = -j_e + j_i, with the free
    # end mass carrying no current, I(L) = 0. Electrons collected beyond s return
    # to the satellite through s, giving positive current there; collected ions
    # give negative current. The direction therefore follows the net collection
    # set by the bias and the emf, not the sign of the emf alone.
    cum_e = cumulative_trapezoid(j_e, s, initial=0)
    cum_i = cumulative_trapezoid(j_i, s, initial=0)
    I = (cum_e[-1] - cum_e) - (cum_i[-1] - cum_i)

    # Average current along the tether
    I_avg = trapezoid(I, s) / tether_length

    return I_avg