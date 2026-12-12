"""
Transverse deflection (vibration) of the tether under the time-varying Lorentz force.

The satellite end (s = 0) is held fixed and the end mass at s = L is free, so the tether is a taut
string with a lumped end mass:  mu y_tt = T y_ss - mu*gamma*y_t + f(s, t).  The current follows the
bias instantaneously (quasi-static sheath), so f(s, t) = B_perp * I(s, V_bias(t)).

Pipeline, one function per step (run_vibration calls them in this order):

    bias_waveform            V_bias(t)
    string_discretisation    grid, time step and storage stride
    current_table            I(s) tabulated over the bias range from the OML current model
    current_row_interpolator I(s) at any bias from that table
    cycle_mean_current       the mean current over one bias cycle (the slow, steady part)
    drive_force_function     f(s, t) in N/m at every node
    simulate_string          time-march the string
    force_axis_split         share of the displacement along-track (x) and cross-track (y)
    drive_resonance          how close the drive frequency is to a transverse mode
"""

import numpy as np
from types import SimpleNamespace

from Physics.FinalTetherCurrentModels.tether_current_determination import (
    get_motional_emf,
    oml_tether_current,
)
from Tether_Data_Sim import tether_modal_analysis

from . import config
from .utils import scalar

N_MAX_NODES = 20000          # upper limit on the number of string nodes
N_TABLE = 201                # bias points in the tabulated current profile
N_CYCLE = 400                # samples used for the cycle-mean current


def simulate_string(L, N, T, mu, m_end, gamma, dt, nsteps, force_at, stride=1, progress=None,
                    keep_force=True):
    """Transverse vibration of a taut string (symplectic Euler on N nodes).

        mu y_tt = T y_ss - mu*gamma*y_t + f(s,t)

    s = 0 (satellite) is held fixed. The s = L end carries the lumped end mass:
        (m_end + mu dx/2) y_tt = -T y_s(L) + f(L) dx/2.
    force_at(t) returns the force per metre at every node (N/m).
    Returns (Y, F): float32 arrays of displacement and force, one row per stored step
    (F is None when keep_force is False)."""
    dx = L / (N - 1)
    M = m_end + mu * dx / 2.0
    y = np.zeros(N)
    v = np.zeros(N)
    n_store = nsteps // stride + 1
    Y = np.zeros((n_store, N), dtype=np.float32)
    F = np.zeros((n_store, N), dtype=np.float32) if keep_force else None
    k = 0
    c2 = T / mu
    for n in range(nsteps + 1):
        f = force_at(n * dt)
        if n % stride == 0:
            Y[k] = y
            if keep_force:
                F[k] = f
            k += 1
        if n == nsteps:
            break
        v[1:-1] += dt * (c2 * (y[2:] - 2.0 * y[1:-1] + y[:-2]) / dx ** 2
                         + f[1:-1] / mu - gamma * v[1:-1])
        v[-1] += dt * ((-T * (y[-1] - y[-2]) / dx + f[-1] * dx / 2.0) / M)
        y += dt * v
        y[0] = 0.0
        v[0] = 0.0
        if progress is not None and n % 200 == 0:
            progress(int(100 * n / nsteps))
    return Y[:k], (F[:k] if keep_force else None)


def bias_waveform(t, waveform, vmin, vmax, f_mod):
    """Bias voltage at time t. Starts at vmin. 'sawtooth' is one full vmin -> vmax sweep per period
    (then back to vmin); 'triangle' ramps up and down between vmin and vmax."""
    mid, amp = 0.5 * (vmax + vmin), 0.5 * (vmax - vmin)
    phase = (f_mod * t) % 1.0
    if waveform == "sawtooth":
        return vmin + (vmax - vmin) * phase
    if waveform == "sine":
        return mid - amp * np.cos(2 * np.pi * phase)
    wave = -1.0 + 4.0 * phase if phase < 0.5 else 3.0 - 4.0 * phase
    return mid + amp * wave


def string_discretisation(L, c0, f_mod, anim_time, n_max=N_MAX_NODES):
    """Grid and time step for the string: >= 10 nodes per wavelength at f_mod, CFL <= 0.5 and
    >= 40 steps per cycle. stride thins the stored frames to keep the output small.
    under_resolved is True when even n_max nodes cannot resolve the wavelength at f_mod."""
    N = int(np.clip(np.ceil(L / (c0 / (10.0 * f_mod))) + 1, 101, n_max))
    dx = L / (N - 1)
    under_resolved = bool(dx > c0 / (6.0 * f_mod))
    dt = min(0.5 * dx / c0, 1.0 / (40.0 * f_mod))
    nsteps = int(np.ceil(anim_time / dt))
    stride = max(1, int(np.ceil(nsteps * N / 1.5e7)))
    return SimpleNamespace(N=N, dx=dx, dt=dt, nsteps=nsteps, stride=stride, under_resolved=under_resolved)



def current_table(pt, V_emf, L, radius, alt_km, vmin, vmax, N, n_tab=N_TABLE):
    """Current along the tether for n_tab biases between vmin and vmax.

    Uses the updated OML current model with altitude-dependent
    equivalent ion mass.

    Returns:
        V_tab: Bias voltage array
        I_tab: Current distribution for each bias
        s_grid: Spatial grid along the tether
    """
    V_tab = np.linspace(vmin, vmax, n_tab)
    s_grid = np.linspace(0.0, L, N)
    I_tab = np.zeros((n_tab, N))

    for k, Vb in enumerate(V_tab):

        result = oml_tether_current(
            Vb,
            pt.ne,
            pt.Te,
            0,                  # Plasma potential
            V_emf,
            L,
            radius,
            alt_km
        )

        # Seventh return value: current distribution along tether
        I_profile = np.asarray(result[-1], dtype=float)

        # Interpolate onto vibration simulation spatial grid
        s_profile = np.linspace(0.0, L, len(I_profile))

        I_tab[k] = np.interp(
            s_grid,
            s_profile,
            I_profile
        )

    return V_tab, I_tab, s_grid


def current_row_interpolator(I_tab, vmin, vmax):
    """Function V_bias -> current along the tether (A at every node), linear in bias between table rows."""
    n_tab = len(I_tab)

    def row_at(Vb):
        x = np.clip((Vb - vmin) / (vmax - vmin), 0.0, 1.0) * (n_tab - 1)
        k0 = min(int(x), n_tab - 2)
        w = x - k0
        return (1.0 - w) * I_tab[k0] + w * I_tab[k0 + 1]

    return row_at


def cycle_mean_current(row_at, waveform, vmin, vmax, f_mod, n=N_CYCLE):
    """Mean current along the tether over one modulation cycle. Its steady push is the slow
    (libration / drift) part, so by default only the oscillating part of the force is simulated."""
    cycle = [row_at(bias_waveform((q + 0.5) / n / f_mod, waveform, vmin, vmax, f_mod)) for q in range(n)]
    return np.mean(cycle, axis=0)


def drive_force_function(row_at, I_mean, g, waveform, vmin, vmax, f_mod, keep_mean):
    """Function t -> force per metre (N/m) at every node. g = |l x B| in T (= N/m per A for a vertical
    tether). Every sweep is the full vmin -> vmax range; the cycle mean is removed unless keep_mean."""

    def force_at(t):
        Vb = bias_waveform(t, waveform, vmin, vmax, f_mod)
        row = row_at(Vb) if keep_mean else row_at(Vb) - I_mean
        return g * row

    return force_at


def force_axis_split(pt, ref_bearing):
    """Split the force direction against the direction of travel.

    The force is horizontal and perpendicular to B, along bearing ref_bearing for positive current.
    x = along-track (in the orbital plane), y = cross-track (out of it, + = left of travel).
    Returns (v_bearing, delta, ca, cl): travel bearing (deg), force angle clockwise from travel (deg),
    and the along-track and cross-track shares of a displacement along the force."""
    v_bearing = float(np.degrees(np.arctan2(scalar(pt.v_east), scalar(pt.v_north))) % 360.0)
    delta = float((ref_bearing - v_bearing + 180.0) % 360.0 - 180.0)
    ca = float(np.cos(np.radians(delta)))
    cl = float(-np.sin(np.radians(delta)))
    return v_bearing, delta, ca, cl


def drive_resonance(f_mod, f1):
    """(n_harm, off): the drive frequency as a multiple of the first transverse mode, and its distance
    from the nearest harmonic as a fraction of f1."""
    n_harm = f_mod / f1
    off = abs(f_mod - round(n_harm) * f1) / f1
    return n_harm, off


def run_vibration(r, i, a, log=print, progress=lambda pct: None):
    """Vibration of the tether at orbit point i, using the current inputs a (tether, masses,
    material, bias range and modulation). Only the orbit position, plasma and magnetic field
    come from the last run. The current follows the bias instantaneously (quasi-static
    sheath), so f(s,t) = B_perp * I(s, V_bias(t))."""
    e = r.env
    pt = r.cache.pts[i]
    ref = r.ref_bearing[i]
    V_emf_i = scalar(get_motional_emf(pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd, a.length)[0])
    if not np.isfinite(ref) or V_emf_i == 0:
        raise ValueError("no force data at this orbit point (zero motional EMF).")
    L = a.length
    modal = tether_modal_analysis(a.sat_mass, a.end_mass, L, a.diameter / 2.0,
                                  a.density, a.youngs, config.INIT_ORBIT[0], n_modes=3)
    T, mu, c0, f1 = modal["tension_N"], modal["mu_kg_m"], modal["wave_speed_mps"], modal["f_transverse_Hz"][0]
    f_mod = 1.0 / a.step_s                      # one full bias sweep per orbit time step
    anim_time = a.anim_sweeps * a.step_s
    g = np.hypot(e["Bn"][i], e["Be"][i]) * 1e-9          # |l x B| in T = N/m per A (vertical tether)

    grid = string_discretisation(L, c0, f_mod, anim_time)
    N, dt, nsteps, stride = grid.N, grid.dt, grid.nsteps, grid.stride
    if grid.under_resolved:
        log(f"WARNING: the wavelength at {f_mod:g} Hz is only {c0 / f_mod:.3g} m, too short to resolve "
            f"with {N_MAX_NODES} nodes. Results will be inaccurate; use a longer step_s (slower sweep) or a higher tension.")
    log(f"Vibration at orbit point {i + 1}: {N} nodes, dt = {dt * 1e3:.2f} ms, {nsteps} steps; "
        f"T = {T:.3g} N, wave speed {c0:.3g} m/s, f1 = {f1:.3g} Hz")

    alt_km = scalar(e["alt_km"][i])

    V_tab, I_tab, s_grid = current_table(
        pt,
        V_emf_i,
        L,
        a.diameter / 2.0,
        alt_km,
        a.vmin,
        a.vmax,
        N
    )
    row_at = current_row_interpolator(I_tab, a.vmin, a.vmax)
    I_mean = cycle_mean_current(row_at, a.waveform, a.vmin, a.vmax, f_mod)
    keep_mean = a.mean_force == "yes"
    force_at = drive_force_function(row_at, I_mean, g, a.waveform, a.vmin, a.vmax, f_mod, keep_mean)

    gamma = 2.0 * a.damping * 2.0 * np.pi * f_mod               # decay rate set by damping ratio at f_mod
    Y, _ = simulate_string(L, N, T, mu, a.end_mass, gamma, dt, nsteps, force_at, stride, progress,
                           keep_force=False)
    t = np.arange(len(Y)) * dt * stride
    V = np.array([bias_waveform(tt, a.waveform, a.vmin, a.vmax, f_mod) for tt in t])

    # Current at the tether end over time, and the part of it that actually drives the motion
    # (the cycle mean is removed unless mean_force is 'yes'). Its sign sets the force direction.
    I_end_t = np.interp(V, V_tab, I_tab[:, -1])                    # signed endpoint current (A)
    drive_end_t = I_end_t if keep_mean else I_end_t - float(I_mean[-1])

    v_bearing, delta, ca, cl = force_axis_split(pt, ref)
    n_harm, off = drive_resonance(f_mod, f1)
    return SimpleNamespace(
        s=s_grid, t=t, V=V, y=Y, v_bearing=v_bearing, delta=delta, ca=ca, cl=cl, dt_store=dt * stride, L=L, N=N,
        orbit_point=i + 1, ref_bearing=float(ref), f_mod=f_mod, f1=f1, n_harm=n_harm, off=off,
        T=T, mu=mu, c0=c0, waveform=a.waveform, damping=a.damping, vmin=a.vmin, vmax=a.vmax,
        y_max=float(np.abs(Y).max()), mean_removed=not keep_mean,
        I_end=I_end_t, drive_end=drive_end_t, I_mean_end=float(I_mean[-1]),
    )
