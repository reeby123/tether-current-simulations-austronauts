"""
Filename: Tether_Current_Orbit.py
Author: Areeb Nokhez
Date: 2026-12-21

Version 1.0
Updated Author:
Updated:

Description: Tether current along an orbit for a customisable bias waveform.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "EnvironmentAndOrbit"))

# Importing necessary current determination functions
from Tether_Current_Determination import get_motional_emf, oml_tether_current

OMEGA_EARTH = np.array([0.0, 0.0, 7.2921159e-5])  # Earth rotation rate in rad/s

def relative_velocity_ned(orbit, env, epoch):
    """
    As the Earth and associated environment (ionosphere and magnetic field) are rotating
    below the satellite, the satellite has some relative velocity to the environment
    and this function converts what we know in inertial frames of reference into 
    north, east and down components (m/s)
    """
    from Orbit_Environment import eci_to_ecef_dcm # uses inertial frame to fixed frame convertor

    out = []
    for i, t in enumerate(orbit["times"]):
        r, v = orbit["positions"][i], orbit["velocities"][i]                # inertial frame characteristics
        v_rel = eci_to_ecef_dcm(epoch + timedelta(seconds=float(t))) @ (    # converts to fixed frame reference
            v - np.cross(OMEGA_EARTH, r))  # subtract plasma velocity (omega x r) to get rel velocity
        lat, lon = np.radians(env["lat"][i]), np.radians(env["lon"][i])     # lat and lon positions
        sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)     
        ecef_to_ned = np.array([[-sl * co, -sl * so, cl],                   
                                [-so, co, 0.0],
                                [-cl * co, -cl * so, -sl]])                 # converts fixed frame reference to ned coordinates
        out.append(ecef_to_ned @ v_rel)
    return np.array(out)


def evaluate_bias(bias, times):
    """
    Turn a bias input into one voltage for the desired sample time. The bias shape
    depending on desired shape, where that can be a constant or an array with a 
    value that changes throughout the time stepping operation.
    """
    if callable(bias):
        values = np.array([bias(t) for t in times], dtype=float)
    else:
        values = np.asarray(bias, dtype=float)
    return np.array(np.broadcast_to(values, times.shape))


class waveforms:

    """
    Function that defines the shape of the desired bias application to the 
    
    Future iterations should update and feature more types of waveforms
    """    

    def square_wave(v_min, v_max, period, duty=0.5, delay=0.0):
        """
        Bias is set to maximum voltage for the first fraction of the period set by the 
        duty call, where it then drops down to the desired minimum bias voltage. Thus
        creating a recurring square wave.
        """
        
        if period <= 0 or not 0.0 <= duty <= 1.0:
            raise ValueError("Need period > 0 and 0 <= duty <= 1")  # duty is a fraction of period

        def bias(t):
            phase = ((t - delay) / period) % 1.0
            return v_max if phase < duty else v_min
        return bias


    def sawtooth_wave(v_min, v_max, period, fall_fraction=0.0, delay=0.0):
        """
        Rising edge from v_min to v_max, then a sharp drop back to v_min, where the
        time required for the fall is the fall fraction, and is the fratction of the
        period required for voltage to return to a minimum from maximum. Thus creating
        a recurring sawtooth like bias application.
        """
        if period <= 0 or not 0.0 <= fall_fraction < 1.0:
            raise ValueError("Need period > 0 and 0 <= fall_fraction < 1")
        rise = 1.0 - fall_fraction  # rising edge of sawtooth fraction

        def bias(t):
            phase = ((t - delay) / period) % 1.0
            if phase < rise:
                level = phase / rise
            else:
                level = (1.0 - phase) / fall_fraction
            return v_min + (v_max - v_min) * level
        return bias


def make_bias(bias_waveform, v_min, v_max, period):
    """
    Constructs the desired bias waveform based on input from user. 
    """
    name = bias_waveform.strip().lower()
    if name == "sawtooth":
        return waveforms.sawtooth_wave(v_min, v_max, period)
    elif name == "square":
        return waveforms.square_wave(v_min, v_max, period)
    elif name == "constant":
        return v_max
    raise ValueError('bias_waveform must be "sawtooth", "square" or "constant"')


def current_along_orbit(orbit, env, epoch, bias, tether_length,
                        tether_radius, curr_points=100, V_plasma=0.0,
                        time_step=1.0, samples_per_step=50, t_start=0.0, t_end=None):
    """
    Tether current over time and orbit for a bias applied at the satellite end of the tether.
    
    Uses orbit inputs, environmental inputs, bias waveforms as well as tether properties 
    and desired user stepping parameters to determine the current induced across the entire 
    length of an electrodynamic tether.
    
    Current user input parameters,
        - curr_points:      vary amount of points at which current is determined across
                            tethers length
        - time_step:        time step for which applied periodic bias is applied across
        - samples_per_step: current_calculations within each sweep
        - t_start, t_end:   time window across which current functions are determined

    Assumes a straight tether along the local vertical.
    Points with exactly zero EMF are left as NaN.
    Environmental parameters are interpolated from orbit points available and are mapped
    onto time step
    """
    t_orbit = orbit["times"] 
    t_end = t_orbit[-1] if t_end is None else t_end
    if not t_orbit[0] <= t_start < t_end <= t_orbit[-1]:
        raise ValueError("t_start and t_end must lie within the orbit times")

    n_steps = int((t_end - t_start) / time_step + 1e-9)  # whole sweeps only
    if n_steps < 1:
        raise ValueError("The time window is shorter than one time_step")
    k = np.arange(n_steps * samples_per_step)
    times = t_start + k * time_step / samples_per_step
    V_bias = evaluate_bias(bias, times)

    v_ned = relative_velocity_ned(orbit, env, epoch)
    v_north = np.interp(times, t_orbit, v_ned[:, 0])
    v_east = np.interp(times, t_orbit, v_ned[:, 1])

    env_names = ["Bn", "Be", "Bd", "Bt", "ne", "ni", "Te", "Ti", "Tn", "alt"]
    env_t = {name: np.interp(times, t_orbit, env[name]) for name in env_names}

    emf = get_motional_emf(v_north, v_east, env_t["Bn"], env_t["Be"],
                           env_t["Bd"], tether_length)[0]
    ne, Te, alt = env_t["ne"], env_t["Te"], env_t["alt"]

    keys = ["V_emf", "I_avg", "I_e_avg", "I_i_avg", "I_endpoint", "V_float"]
    out = {k: np.full(len(times), np.nan) for k in keys}
    profiles = []

    for i in range(len(times)):
        V_emf = emf[i]
        out["V_emf"][i] = V_emf
        if V_emf == 0:
            profiles.append(np.full(curr_points, np.nan))
            continue

        I_avg, I_e, I_i, _, V_float, I_end, I = oml_tether_current(
            V_bias[i], ne[i], Te[i], V_plasma,
            V_emf, tether_length, tether_radius, alt[i], curr_points)

        out["I_avg"][i], out["I_e_avg"][i], out["I_i_avg"][i] = I_avg, I_e, I_i
        out["I_endpoint"][i], out["V_float"][i] = I_end, V_float
        profiles.append(I)

    out.update(t=times, V_bias=V_bias, I_profile=np.array(profiles), **env_t)
    return out


def plot_current(result, bias_waveform=""):
    short = result["t"][-1] - result["t"][0] < 300.0
    t = result["t"] if short else result["t"] / 60.0
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 9))
    for ax, keys, label in zip(
            axes, [["V_bias"], ["V_emf"], ["I_avg", "I_endpoint"]],
            ["Bias [V]", "Motional EMF [V]", "Current [A]"]):
        for k in keys:
            ax.plot(t, result[k], label=k)
        ax.set_ylabel(label)
        ax.legend(loc="upper right")
        ax.grid(True)
    axes[0].set_title(f"Bias waveform: {bias_waveform}" if bias_waveform else "Bias")
    axes[-1].set_xlabel(f"Time since epoch [{'s' if short else 'min'}]")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    from Orbit_Constructor import create_orbit
    from Orbit_Environment import environment_along_orbit

    epoch = datetime(2026, 1, 1, 1, 0, 0)  # UTC
    orbit = create_orbit(num_orbits=1, points_per_orbit=180)
    env = environment_along_orbit(orbit, epoch)

    bias_waveform = "sawtooth"
    time_step = 1.0
    bias = make_bias(bias_waveform, v_min=-34.0, v_max=30.0, period=time_step)

    result = current_along_orbit(orbit, env, epoch, bias=bias,
                                 tether_length=100.0, tether_radius=0.5e-3,
                                 curr_points=100, time_step=time_step,
                                 samples_per_step=50, t_end=10)
    plot_current(result, bias_waveform)