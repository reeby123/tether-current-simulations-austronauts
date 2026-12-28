"""Calculation layer (no GUI code)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "EnvironmentAndOrbit"))

from Orbit_Constructor import create_orbit
from Orbit_Environment import eci_to_ecef_dcm, environment_along_orbit


def start(orbit_args, epoch, workers):
    """Build the orbit, then share the IRI/WMM lookups between worker processes."""
    orbit = create_orbit(**orbit_args)
    n = len(orbit["times"])
    workers = max(1, min(workers, n))
    pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
    chunks = np.array_split(np.arange(n), min(n, workers * 4))
    futures = [pool.submit(environment_along_orbit,
                           {"times": orbit["times"][c], "positions": orbit["positions"][c]},
                           epoch) for c in chunks]
    return orbit, pool, futures


def finish(orbit, futures, sweep_hz):
    """Join the chunks and interpolate to one value per bias sweep."""
    parts = [f.result() for f in futures]
    env = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    t0 = orbit["times"]
    step = 1.0 / sweep_hz
    t = np.arange(int(t0[-1] / step) + 1) * step
    env["lon"] = np.degrees(np.unwrap(np.radians(env["lon"])))
    out = {k: np.interp(t, t0, v) for k, v in env.items() if k not in ("t", "B_eci")}
    out["lon"] = (out["lon"] + 180.0) % 360.0 - 180.0
    out["speed"] = np.interp(t, t0, np.linalg.norm(orbit["velocities"], axis=1))
    out["position"] = np.column_stack(
        [np.interp(t, t0, orbit["positions"][:, j]) for j in range(3)])
    out["t"] = t
    out["orbit_path"] = orbit["positions"]
    return out
