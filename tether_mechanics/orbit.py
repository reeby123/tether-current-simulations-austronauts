"""
Filename: orbit.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0 
Updated Author:
Updated: 

This code essentially constructs the orbit used by the simulation software

It uses the key orbital elements determined in orbit_elements.py to grant the positional
data of the satellite throughout an orbit. These are namely the latitude, longitude and 
altitude as well as the orbital trajectory of the satellite. Hence is set as the orbit 
propagator.

Beyond just that, these inputs are necessary for the environmental data used for 
ionospheric and magnetic field modelling (necessary) for tether, where thse are determined
here.

Often times it was observed that orbit propagation and environmental look up data would
consume the most of time in solving, and hence option of applying a coarser grid is 
available for this capability, reducing computational cost as all data is interpolated 
to the step size chosen with relatively high accuracy.
"""

import io
import contextlib
from datetime import timedelta
from types import SimpleNamespace

import numpy as np

from Physics.TetherSim import TetherSim
from Physics.FinalTetherCurrentModels.iri_wmm_determination import (
    get_iri_parameters,
    get_wmm_parameters,
)
from Tether_Data_Sim import orbit_velocity_directions

from . import config
from .orbit_elements import (
    initial_orbit_elements, orbital_speed_mps, orbit_cache_key, effective_inclination_deg,
)
from .utils import scalar


def build_orbit_cache(p, log, progress):
    """
    Propagates the orbit based on orbital element inputs, determining positional and environmental
    data throughout the orbit based on user inputted step sizes.
    IRI and WMM are evaluated on a coarse grid of orbit points, to be interpolated in between them.
    None of this depends on tether properties, and hence is cached unless orbit or time grid changes.
    """
    orbit = initial_orbit_elements(p)                   # receive orbit elements 
    orbital_velo = orbital_speed_mps(orbit[0])          # receive orbit velocity
    
    log(f"Orbit: circular, {p.altitude_km:g} km altitude, inclination {effective_inclination_deg(p):.2f} deg "
        f"({'sun-synchronous' if p.orbit_type == 'sso' else 'custom'}), speed {orbital_velo:.1f} m/s")
   
    sim = TetherSim(list(orbit), config.INIT_TIME, p.sat_mass, # defines orbital condition as well 
                    p.length, p.diameter, 0, orbital_velo)     # satellite and tether properties
    
    sim.CurrentCalc.calculate = lambda *a, **k: (0.0, 0.0, 0.0, 0.0, 0.0, np.array([0.0]))  # satellites orbital trajectory is determined without considering forces 
                                                                                            # satellite is subject due to the tether
                                                                                            # future modelling should actually consider this, however not so significant
                                                                                            # when considering design of tether alone

    prop_dt = max(p.step_s, p.prop_s)                               # propagates based on desired propagation steps
                                                                    # for ideal cases keep prop_s >= step_s
    log(f"Propagating orbit (step {prop_dt:g} s"
        + (f", interpolated onto the {p.step_s:g} s grid" if prop_dt > p.step_s else "") + ") ...")
    with contextlib.redirect_stdout(io.StringIO()):
        sim.simulate(p.duration_h * 3600.0, prop_dt, debug=False)

    lla, dll_raw, velos = sim.latlonalts, sim.dlatlons, sim.velos   # retrieves orbital data
                                                                    # lla = latitude, longitude and altitude
                                                                    # dll_raw = direction of satellite movement
                                                                    # velos = satellite velocity
    if prop_dt > p.step_s:
        n_c = len(lla)
        t_c = np.arange(n_c) * prop_dt
        t_f = np.arange(int(round((n_c - 1) * prop_dt / p.step_s)) + 1) * p.step_s

        def resample(a):
            a = np.asarray(a, dtype=float)
            flat = a.reshape(len(a), -1)
            cols = [np.interp(t_f, t_c, flat[:, c]) for c in range(flat.shape[1])]
            return np.column_stack(cols).reshape((len(t_f),) + a.shape[1:])

        lla = np.array(lla, dtype=float)
        lon0 = lla[:, 1].copy()
        lla[:, 1] = np.degrees(np.unwrap(np.radians(lon0)))     # no jump at the +-180 deg wrap
        lla, dll_raw, velos = resample(lla), resample(dll_raw), resample(velos)
        lla[:, 1] = np.mod(lla[:, 1], 360.0) if lon0.min() >= 0 else (lla[:, 1] + 180.0) % 360.0 - 180.0

    n_orb = len(lla)    # number of orbit points considered with interpolation of propagation to step size
    
    dlls, flipped = orbit_velocity_directions(lla, dll_raw)     # determines direction of satellite at each orbital point
                                                                # while making sure that direction of trajectory is correct
    if flipped:
        log(f"WARNING: velocity direction at orbit point(s) {[k + 1 for k in flipped]} pointed against "
            "the motion and was reversed.")

    stride = max(1, int(round(p.lookup_s / p.step_s)))          # determines how frequently environmental models are obtained
                                                                # for ideal cases keep lookup_s >= step_s
    idx = sorted(set(range(0, n_orb, stride)) | {n_orb - 1})
    log(f"Looking up plasma and magnetic field at {len(idx)} of {n_orb} orbit points "
        f"(every {stride * p.step_s:g} s, interpolated in between) ...")
    samples = []
    
    for c, i in enumerate(idx):                         # obtains environmental data based on desired environmental step sizing
        lat, lon, alt = lla[i]
        t = config.INIT_TIME + timedelta(seconds=i * p.step_s)
        iri = get_iri_parameters(t, alt, lat, lon)      # retrieves electron density and temperature as well as corresponding for ions 
        wmm = get_wmm_parameters(t, alt, lat, lon)      # retrieves magnetic field components
        samples.append({"ne": iri["ne"], "Te": iri["Te"], "Ti": iri["Ti"] if "Ti" in iri else None,
                        "Bn": wmm["Bn"], "Be": wmm["Be"], "Bd": wmm["Bd"]})
        progress(int(100 * (c + 1) / len(idx)))

    k_all = np.arange(n_orb)
    xs = np.asarray(idx, dtype=float)

    def interp(key, log_scale=False):           # interpolates environmental data
        """Value of samples[...][key] at every orbit point, in the same array shape the lookup returned."""
        ys = np.array([scalar(sm[key]) for sm in samples])
        if log_scale and np.all(ys > 0):
            full = np.exp(np.interp(k_all, xs, np.log(ys)))
        else:
            full = np.interp(k_all, xs, ys)
        shape = np.shape(np.asarray(samples[0][key], dtype=float))
        return [np.zeros(shape) + v for v in full]
    
    ne_all, Te_all = interp("ne", True), interp("Te")
    Ti_all = interp("Ti") if samples[0]["Ti"] is not None else [None] * n_orb
    Bn_all, Be_all, Bd_all = interp("Bn"), interp("Be"), interp("Bd")

    pts = []
    for i in range(n_orb):
        lat, lon, alt = lla[i]
        speed = velos[i]
        dll = dlls[i]
        norm = np.linalg.norm(dll)
        pts.append(SimpleNamespace(
            time=config.INIT_TIME + timedelta(seconds=i * p.step_s), lat=lat, lon=lon, alt=alt, speed=speed,
            v_north=speed * dll[0] / norm, v_east=speed * dll[1] / norm,
            ne=ne_all[i], Te=Te_all[i], Ti=Ti_all[i], Bn=Bn_all[i], Be=Be_all[i], Bd=Bd_all[i],
        ))
    return SimpleNamespace(key=orbit_cache_key(p), pts=pts)     # returns all orbital and environmental data
                                                                # as well as cache key if data is to be reused
