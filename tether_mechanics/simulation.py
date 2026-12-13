"""
Top-level run: orbit + environment, then the forces at every orbit point and bias, then the totals.

run_engine(p) returns a results namespace used by the GUI, the torque model and the vibration model.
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
    """Yield point_forces(job) for every job, in order, using worker processes when enabled.
    If the pool fails part-way, the remaining points are finished serially."""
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
    """Evaluate the Lorentz force per metre at p.points locations along the tether for every
    orbit point and every bias voltage. Reuses the orbit cache when it is still valid."""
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

    # I-V sweep at every orbit point, as the instrument would see it
    iv_I = np.full((n_orb, p.vsteps), np.nan)          # measured current (A, + up the tether)
    iv_Iend = np.full((n_orb, p.vsteps), np.nan)       # model current at the tether end, before the preamp (A, + up the tether)
    iv_lo, iv_hi = iv_limits()

    log(f"Evaluating forces: {n_orb} orbit points x {p.vsteps} bias values x {n_pts} tether points ...")
    if not config.ATTENUATE_CURRENT:
        log("Current taken as uniform along the tether (equal to the endpoint current); no attenuation.")

    p_small = SimpleNamespace(length=p.length, diameter=p.diameter, points=p.points)   # light and picklable
    jobs = [(i, pt, p_small, V_bias) for i, pt in enumerate(pts)]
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
        progress(int(base + (100.0 - base) * done / n_orb))

    # ---- Derived totals: integrate f(s) over the tether as vectors ----
    F_total, F_bearing, F_signed = integrate_force_vectors(f_mag, f_dir, ref_bearing, p.length)

    return SimpleNamespace(
        p=replace(p), cache=cache, times=times, t_min=np.arange(n_orb) * p.step_s / 60.0,
        V_bias=V_bias, s=s_pts, f_mag=f_mag, f_dir=f_dir, ref_bearing=ref_bearing,
        F_total=F_total, F_bearing=F_bearing, F_signed=F_signed, env=env,
        iv_I=iv_I, iv_Iend=iv_Iend, iv_limits=(iv_lo, iv_hi), iv_clipped=config.PREAMP_CLIPPING,
    )
