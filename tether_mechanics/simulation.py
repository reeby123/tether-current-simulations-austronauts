"""
Filename: simulation.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0
Updated Author:
Updated:

This code acts as the main engine for running the electrodynamic tether
simulation, bringing together the orbital environment, force calculations
and numerical integration to determine the overall forces acting on the tether.

It first generates or reuses the orbital and environmental data, then evaluates
the Lorentz force per metre at each tether position, orbital point and applied
bias voltage. The resulting force distributions are subsequently integrated
to determine the total resultant force and its bearing.

Additionally, it supports parallel processing to reduce computation time and
reuses previously calculated orbital data when the simulation parameters have
not changed. The results are returned in a namespace that can be accessed by
the GUI, torque model and vibration model.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from . import config
from .forces import iv_limits, point_forces
from .integration import integrate_force_vectors
from .orbit import build_orbit_cache
from .orbit_elements import orbit_cache_key


def _map_points(jobs, log):
    """
    Evaluates the force calculations for each orbital point using separate
    worker processes when parallel processing is enabled.

    The results are yielded in their original order. If parallel processing
    fails during execution, the remaining calculations are completed serially.
    """
    done = 0
    n_workers = min(config.N_WORKERS, len(jobs))
    if config.USE_PARALLEL and n_workers > 1 and len(jobs) >= 8:
        log(f"Using {n_workers} worker processes.")
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for res in ex.map(point_forces, jobs, chunksize=max(1, len(jobs) // (n_workers * 8))):
                    done += 1
                    yield res
            return
        except Exception as exc:
            log(f"Parallel run failed ({exc!r}); finishing the remaining {len(jobs) - done} points serially.")
    for job in jobs[done:]:
        yield point_forces(job)


def run_engine(p, cache=None, log=print, progress=lambda pct: None):
    """
    Runs the main electrodynamic tether simulation by evaluating the Lorentz
    force per metre at every tether position, orbital point and bias voltage.

    Reuses the previously calculated orbital and environmental data when the
    simulation parameters have not changed. Otherwise, a new orbit cache is
    generated before the force calculations begin.

    The resulting force distributions are integrated along the tether to
    determine the total force magnitude, bearing and signed force component.

    Returns:
        A results namespace containing the simulation parameters, orbital
        data, environmental conditions, force distributions, I-V sweep data
        and integrated force results.
    """
    if cache is not None and cache.key == orbit_cache_key(p):
        log("Reusing the orbit and environment from the last run (only the forces are recomputed).")
        base = 0.0
    else:
        cache = build_orbit_cache(p, log, lambda pct: progress(int(pct * 0.3)))
        base = 30.0
    pts = cache.pts
    n_orb = len(pts)
    V_bias = np.linspace(p.vmin, p.vmax, p.vsteps)
    n_pts = p.points
    s_pts = (np.arange(n_pts) + 0.5) * p.length / n_pts

    shape = (n_orb, p.vsteps, n_pts)
    f_mag = np.full(shape, np.nan)
    f_dir = np.full(shape, np.nan)
    ref_bearing = np.full(n_orb, np.nan)
    env = {k: np.full(n_orb, np.nan) for k in
           ("lat", "lon", "alt_km", "speed", "ne", "Te", "Ti", "Bn", "Be", "Bd", "Bmag", "V_emf", "V_float")}
    times = [pt.time for pt in pts]
    emf_warned = False

    # Calculate the I-V response at every orbital point across the applied bias-voltage range.
    iv_I = np.full((n_orb, p.vsteps), np.nan)          # Measured current (A), positive up the tether.
    iv_Iend = np.full((n_orb, p.vsteps), np.nan)       # Modelled endpoint current before preamplifier effects (A).
    iv_lo, iv_hi = iv_limits()

    log(f"Evaluating forces: {n_orb} orbit points x {p.vsteps} bias values x {n_pts} tether points ...")
    if not config.ATTENUATE_CURRENT:
        log("Current taken as uniform along the tether (equal to the endpoint current); no attenuation.")

    # Create a smaller parameter object containing only the values needed by the force calculation.
    p_small = SimpleNamespace(length=p.length, diameter=p.diameter, points=p.points)   # Light-weight and picklable.
    jobs = [(i, pt, p_small, V_bias) for i, pt in enumerate(pts)]

    # Evaluate the force distribution at each orbital point and store the corresponding results.
    for done, res in enumerate(_map_points(jobs, log), start=1):
        i = res.i
        for key, val in res.env.items():
            env[key][i] = val
        if res.skipped:
            log(f"WARNING: orbit point {i + 1} has zero motional EMF; skipped.")
        else:
            f_mag[i], f_dir[i], ref_bearing[i] = res.f_mag, res.f_dir, res.ref_bearing
        iv_I[i], iv_Iend[i] = res.iv_I, res.iv_Iend
        if res.warning and not emf_warned:
            log(res.warning)
            emf_warned = True

        # Update the simulation progress as each orbital point is completed.
        progress(int(base + (100.0 - base) * done / n_orb))

    # Integrate the distributed force vectors along the tether to determine the resultant force
    F_total, F_bearing, F_signed = integrate_force_vectors(f_mag, f_dir, ref_bearing, p.length)

    # Return the simulation results in a namespace for use by the GUI and other simulation modules.
    return SimpleNamespace(
        p=replace(p), cache=cache, times=times, t_min=np.arange(n_orb) * p.step_s / 60.0,
        V_bias=V_bias, s=s_pts, f_mag=f_mag, f_dir=f_dir, ref_bearing=ref_bearing,
        F_total=F_total, F_bearing=F_bearing, F_signed=F_signed, env=env,
        iv_I=iv_I, iv_Iend=iv_Iend, iv_limits=(iv_lo, iv_hi), iv_clipped=config.PREAMP_CLIPPING,
    )