#!/usr/bin/env python3
"""
Tether Mechanics Console
========================
A desktop application for exploring the Lorentz forces on an electrodynamic
tether. Edit the inputs in the panel at the top left (or type commands into the
console below it; both change the same values). Results appear in the console
and in the tabs on the right:

    Forces       force per metre along the tether, total force vs bias / time
    Current profile  the current along the tether that the force model uses, with the currents at the
                 force points, and against bias
    ADCS torque  the restoring torque the ADCS must supply to hold the tether against the Lorentz force
    IV curves    the current-voltage sweep at each orbit point (with CSV export)
    Animation    3D animation of the tether vibrating under the time-varying bias,
                 split into x (along-track) and y (cross-track) motion, with a force arrow
                 that flips with the direction of the current
    Positions    where each force point sits (orbit position + tether schematic)
    Environment  plasma density/temperature, magnetic field, EMF along the orbit

Animation axis convention: x = along-track (+ = direction of travel), y = cross-track
(+ = left of travel), z = up, away from the Earth's surface (right-handed).

The force model uses the current profile along the tether returned by the Physics model, so the
current varies along the tether. Set ATTENUATE_CURRENT = False below to force a uniform current
(equal to the endpoint current) instead.

Run it from the repo root (next to Tether_Data_Sim.py):

    python Tether_Visualiser.py

Requires PyQt5 and matplotlib (plus the project's Physics package).
"""

import os
import io
import sys
import csv
import glob
import html
import shlex
import contextlib
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.cm
import matplotlib.colors
import matplotlib.ticker
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavToolbar,
)
from PyQt5 import QtCore, QtGui, QtWidgets

from Physics.TetherSim import TetherSim
from Physics.FinalTetherCurrentModels.iri_wmm_determination import (
    get_iri_parameters,
    get_wmm_parameters,
)
from Physics.FinalTetherCurrentModels.tether_current_determination import (
    get_motional_emf,
    oml_tether_current,
)
from Tether_Data_Sim import (
    Earth_Rad, Earth_Mass, Earth_G,
    MATERIALS, OUTPUT_DIR, EMF_CHECK_TOL,
    lorentz_force, tether_modal_analysis, orbit_velocity_directions,
    preamp_transfer_function, derive_current_from_voltage,
    SAT_TOL, V_MEASURE_OFFSET, V_MEASURE_GAIN, V_MEASURE_MIN, V_MEASURE_MAX,
)

# ----------------------------------------------------------------------------
# Fixed mission setup (same as Tether_Data_Sim.py / TetherSimMain.py)
# ----------------------------------------------------------------------------
INIT_ALT = 628e3
INIT_ORBIT = [Earth_Rad + INIT_ALT, 0, 97.9, 0, 0, 0]
INIT_TIME = datetime(2026, 1, 1, 0, 0, 0)
EXPORT_CSV = "Visualiser_Force_Export.csv"
IV_EXPORT_DIR = os.path.join(OUTPUT_DIR, "iv_curves")      # one iv_curve_point_*.csv per orbit point

# True:  the force model uses the current profile returned by oml_tether_current (the original behaviour).
# False: the current is uniform along the tether and equal to the endpoint current.
ATTENUATE_CURRENT = True

# False: the measured I-V current is the endpoint current itself (no preamp clamp, nothing cut off).
# True:  pass it through the preamp model of Tether_Data_Sim.py, which clamps it to the rails
#        (about -5 to +6 mA), so the top of each sweep is flattened.
PREAMP_CLIPPING = False

# Which end of the model's current profile the satellite is at. 'L': the s = L end, where the current model
# applies the bias and the endpoint current is measured (the current is zero at s = 0). 's0': the s = 0 end.
# This sets the lever arm of each force point in the ADCS torque calculation.
TETHER_SATELLITE_END = "L"

# Run the orbit points in parallel worker processes (set False to debug or profile serially).
USE_PARALLEL = True
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)

# ----------------------------------------------------------------------------
# Theme
# ----------------------------------------------------------------------------
BG = "#1b1c23"
PANEL = "#242630"
GRID = "#3a3d4d"
TEXT = "#d8dae5"
MUTED = "#8d90a3"
ACCENT = "#4fa3ff"
ORANGE = "#ffa14f"
GREEN = "#5fd38d"
RED = "#ff6b6b"

STYLESHEET = f"""
QWidget {{ background: {BG}; color: {TEXT}; font-size: 10pt; }}
QMainWindow, QSplitter::handle {{ background: {BG}; }}
QTabWidget::pane {{ border: 1px solid {GRID}; }}
QTabBar::tab {{ background: {PANEL}; padding: 7px 18px; border: 1px solid {GRID}; border-bottom: none; }}
QTabBar::tab:selected {{ background: {BG}; color: {ACCENT}; }}
QTextEdit, QLineEdit {{ background: {PANEL}; border: 1px solid {GRID}; padding: 4px; }}
QLineEdit:focus {{ border: 1px solid {ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: {GRID}; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; margin: -6px 0; border-radius: 7px; }}
QTableWidget {{ background: {PANEL}; gridline-color: {GRID}; border: 1px solid {GRID}; }}
QHeaderView::section {{ background: {BG}; color: {MUTED}; border: 1px solid {GRID}; padding: 3px; }}
QProgressBar {{ border: 1px solid {GRID}; background: {PANEL}; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; }}
QLabel#readout {{ background: {PANEL}; border: 1px solid {GRID}; padding: 6px; }}
QToolBar, QToolButton {{ background: {BG}; }}
QGroupBox {{ border: 1px solid {GRID}; margin-top: 10px; padding-top: 4px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; color: {ACCENT}; }}
QPushButton {{ background: {PANEL}; border: 1px solid {GRID}; padding: 6px 12px; }}
QPushButton:hover {{ border: 1px solid {ACCENT}; }}
QPushButton:disabled {{ color: {MUTED}; }}
QComboBox {{ background: {PANEL}; border: 1px solid {GRID}; padding: 3px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: {ACCENT}; }}
QScrollArea {{ border: none; }}
"""


def style_axes(ax):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    ax.grid(True, color=GRID, alpha=0.5, lw=0.5)


def make_figure():
    fig = Figure(figsize=(8, 6), facecolor=BG, layout="constrained")
    return fig


# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
@dataclass
class Params:
    length: float = 100.0        # tether length (m)
    diameter: float = 1e-3       # tether diameter (m)
    sat_mass: float = 3.0       # main satellite mass (kg)
    end_mass: float = 0.1        # nadir end mass (kg)
    material: str = "aluminium"
    density: float = 2700.0      # kg/m^3
    youngs: float = 69e9         # Pa
    duration_h: float = 1.0      # simulated duration (h)
    step_s: float = 10           # orbit time step (s)
    prop_s: float = 10.0         # orbit propagation step (s); interpolated onto step_s if coarser
    lookup_s: float = 100.0      # time between IRI/WMM lookups (s); points in between are interpolated
    vmin: float = -34.0         # bias sweep min (V)
    vmax: float = 30.0           # bias sweep max (V)
    vsteps: int = 50             # bias sweep points
    points: int = 10             # force points along the tether
    damping: float = 0.02        # damping ratio at the sweep frequency (1 / step_s)
    anim_sweeps: int = 5         # number of orbit steps (= bias sweeps) to simulate
    waveform: str = "sawtooth"   # sawtooth = one vmin -> vmax ramp per orbit step; or triangle / sine
    mean_force: str = "no"       # include the cycle-mean force in the animation (yes/no)
    attach_offset: float = 0.15  # tether attachment point below the satellite centre of mass (m)


# key -> (label, unit, cast, minimum allowed)
PARAM_INFO = {
    "length":     ("Tether length",        "m",      float, 0.0),
    "diameter":   ("Tether diameter",      "m",      float, 0.0),
    "sat_mass":   ("Main satellite mass",  "kg",     float, 0.0),
    "end_mass":   ("End mass (nadir)",     "kg",     float, 0.0),
    "material":   ("Material",             "",       str,   None),
    "density":    ("Density",              "kg/m^3", float, 0.0),
    "youngs":     ("Young's modulus",      "Pa",     float, 0.0),
    "duration_h": ("Duration",             "h",      float, 0.0),
    "step_s":     ("Orbit time step",      "s",      float, 0.0),
    "prop_s":     ("Orbit propagation step", "s",     float, 0.0),
    "lookup_s":   ("IRI/WMM lookup interval", "s",     float, 0.0),
    "vmin":       ("Sweep min voltage",    "V",      float, None),
    "vmax":       ("Sweep max voltage",    "V",      float, None),
    "vsteps":     ("Sweep points",         "",       int,   1),
    "points":     ("Force points on tether", "",     int,   0),
    "damping":    ("Damping ratio",        "",       float, 0.0),
    "anim_sweeps": ("Sweeps to animate (1 per orbit step)", "", int, 0),
    "waveform":   ("Bias waveform",        "",       str,   None),
    "mean_force": ("Include mean force",   "yes/no", str,   None),
    "attach_offset": ("Tether attachment below CoM", "m", float, None),
}
SETUP_ORDER = ["length", "sat_mass", "end_mass", "material", "duration_h",
               "step_s", "lookup_s", "vmin", "vmax", "vsteps"]


def apply_param(p, key, raw):
    """Set one parameter from console text. Returns a message; raises ValueError."""
    if key not in PARAM_INFO:
        raise ValueError(f"unknown parameter '{key}'. Type 'show' to list them.")
    label, unit, cast, minimum = PARAM_INFO[key]
    if key == "material":
        name = raw.strip().lower()
        if name.startswith("al"):
            name = "aluminium"
        elif name.startswith("cu") or name.startswith("cop"):
            name = "copper"
        p.material = name
        if name in MATERIALS:
            p.density, p.youngs = MATERIALS[name]["rho"], MATERIALS[name]["E"]
            return f"material = {name} (density {p.density:g} kg/m^3, E = {p.youngs:.3g} Pa)"
        return (f"material = {name}. Set its properties with "
                "'set density <kg/m^3>' and 'set youngs <Pa>'.")
    if key == "mean_force":
        name = raw.strip().lower()
        if name not in ("yes", "no"):
            raise ValueError("mean_force must be 'yes' or 'no'")
        p.mean_force = name
        return f"mean_force = {name}"
    if key == "waveform":
        name = raw.strip().lower()
        if name not in ("sawtooth", "triangle", "sine"):
            raise ValueError("waveform must be 'sawtooth', 'triangle' or 'sine'")
        p.waveform = name
        return f"waveform = {name}"
    value = cast(float(raw)) if cast is int else cast(raw)
    if cast is int and float(raw) != int(float(raw)):
        raise ValueError(f"{key} must be a whole number")
    if minimum is not None and value <= minimum:
        raise ValueError(f"{key} must be greater than {minimum:g}")
    if key in ("density", "youngs"):
        p.material = p.material if p.material not in MATERIALS else "other"
    setattr(p, key, value)
    return f"{label} = {value:g} {unit}".rstrip()


# ----------------------------------------------------------------------------
# Simulation engine (no GUI code here)
# ----------------------------------------------------------------------------
def _s(x):
    """Scalar float from a float or a size-1 array."""
    return float(np.asarray(x, dtype=float).ravel()[0])


def current_profile(out):
    """Current along the tether (evenly spaced, s = 0 to L) from an oml_tether_current result.
    Uniform and equal to the endpoint current unless ATTENUATE_CURRENT is True."""
    if ATTENUATE_CURRENT:
        return np.asarray(out[6], dtype=float).ravel()
    return np.full(2, _s(out[5]))


def tether_current_profiles(r, i, V_list=None):
    """Current along the tether that the force model uses at orbit point i, for each bias in V_list
    (default: the whole sweep). It repeats the oml_tether_current call made in run_engine with the inputs
    of that run, so it reproduces the profile the forces were computed from (uniform and equal to the
    endpoint current when ATTENUATE_CURRENT is False).
    Returns (s, I, I_end): positions along the tether (m), I[j, k] = current (A) at s[k] for bias j,
    and the endpoint current for each bias. Returns None where there is no current (zero motional EMF)."""
    p = r.p
    pt = r.cache.pts[i]
    radius = p.diameter / 2.0
    V_emf = get_motional_emf(pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd, p.length)[0]
    V_list = r.V_bias if V_list is None else np.atleast_1d(V_list)
    prof, end = [], []
    try:
        for Vb in V_list:
            out = oml_tether_current(Vb, pt.ne, pt.Te, 0, V_emf, p.length, radius)
            prof.append(current_profile(out))
            end.append(_s(out[5]))
    except UnboundLocalError:                       # the model returns nothing when the EMF is zero
        return None
    prof = np.array(prof)
    return np.linspace(0.0, p.length, prof.shape[1]), prof, np.array(end)


def _extrapolating_basis(s_pts, s_q):
    """Piecewise-linear basis through the force points, extended linearly past the two end points.
    Returns B with B[m, k] = value at s_q[m] of the interpolant that is 1 at force point k and 0 at the others."""
    n = len(s_pts)
    B = np.zeros((len(s_q), n))
    for k in range(n):
        y = np.zeros(n)
        y[k] = 1.0
        v = np.interp(s_q, s_pts, y)
        if n >= 2:
            lo, hi = s_q < s_pts[0], s_q > s_pts[-1]
            v[lo] = y[0] + (y[1] - y[0]) / (s_pts[1] - s_pts[0]) * (s_q[lo] - s_pts[0])
            v[hi] = y[-1] + (y[-1] - y[-2]) / (s_pts[-1] - s_pts[-2]) * (s_q[hi] - s_pts[-1])
        B[:, k] = v
    return B


def force_point_weights(s_pts, L, lever):
    """Quadrature weights that turn the force per metre at the force points into integrals over the tether.

    q(s), the force per metre, is rebuilt from its values q_k at the force points s_pts as a cubic spline,
    extended to both ends of the tether (a piecewise-linear fit if there are fewer than 4 points or scipy is
    missing). Because the rebuilt q(s) is linear in the q_k, every integral is a weighted sum of them:
        net force      F = integral q ds                   = sum_k w_net[k] q_k
        moment         M = integral lever(s) q(s) ds       = sum_k w_mom[k] q_k
    The integrals are evaluated with 64-point Gauss-Legendre, so the only approximation left is the shape of
    q(s) between the force points. w_mid is the plain midpoint sum, lever(s_k) q_k L / n, for comparison."""
    n = len(s_pts)
    nodes, wts = np.polynomial.legendre.leggauss(64)
    s_q, w_q = 0.5 * L * (nodes + 1.0), 0.5 * L * wts
    try:
        from scipy.interpolate import CubicSpline
        basis = CubicSpline(s_pts, np.eye(n), axis=0)(s_q) if n >= 4 else _extrapolating_basis(s_pts, s_q)
    except ImportError:
        basis = _extrapolating_basis(s_pts, s_q)
    return w_q @ basis, (w_q * lever(s_q)) @ basis, lever(s_pts) * (L / n)


def tether_lever_arm(L, satellite_end=None, attach_offset=0.0):
    """Function s -> distance (m) from the satellite's centre of mass to the tether point at profile position s.
    The satellite is at the s = L end of the current profile (where the model applies the bias and the
    endpoint current is measured) unless TETHER_SATELLITE_END = 's0'. attach_offset is how far below the
    centre of mass the tether is attached."""
    end = TETHER_SATELLITE_END if satellite_end is None else satellite_end
    if end == "s0":
        return lambda s: attach_offset + np.asarray(s, dtype=float)
    return lambda s: attach_offset + (L - np.asarray(s, dtype=float))


def adcs_restoring_torque(r, attach_offset=0.0, satellite_end=None):
    """Integrate local force components and calculate tether-induced and ADCS torques.

    Local axes: +x along-track, +y cross-track (+ left), +z up.
    The tether attaches attach_offset metres below the centre of mass.

    Tether-induced torque:
        roll  = +attach_offset * Fy
        pitch = -attach_offset * Fx

    ADCS restoring torque is equal and opposite. The returned .roll/.pitch
    fields retain their existing ADCS-restoring meaning.
    """
    L = r.p.length

    # Resolve force bearings into the local along-track / cross-track frame.
    travel_bearing = np.array([
        np.arctan2(_s(pt.v_east), _s(pt.v_north))
        for pt in r.cache.pts
    ])
    relative_bearing = np.radians(r.f_dir) - travel_bearing[:, None, None]

    # Signed force per metre: +x along-track, +y left of travel.
    qx = np.where(
        r.f_mag == 0.0,
        0.0,
        r.f_mag * np.cos(relative_bearing),
    )
    qy = np.where(
        r.f_mag == 0.0,
        0.0,
        -r.f_mag * np.sin(relative_bearing),
    )

    # Integrate each component along the tether. A unit lever makes w_net the
    # spline-integral weights and w_mid the ordinary midpoint-rule weights.
    unit_lever = lambda s: np.ones_like(np.asarray(s, dtype=float))
    w_net, _, w_mid = force_point_weights(r.s, L, unit_lever)

    Fx = np.einsum("ijk,k->ij", qx, w_net)
    Fy = np.einsum("ijk,k->ij", qy, w_net)
    Fx_mid = np.einsum("ijk,k->ij", qx, w_mid)
    Fy_mid = np.einsum("ijk,k->ij", qy, w_mid)

    # Moment from the attachment position (0, 0, -attach_offset) crossed
    # with the integrated force (Fx, Fy, 0).
    tether_roll = attach_offset * Fy
    tether_pitch = -attach_offset * Fx
    tether_mag = np.hypot(tether_roll, tether_pitch)

    tether_roll_mid = attach_offset * Fy_mid
    tether_pitch_mid = -attach_offset * Fx_mid
    tether_mag_mid = np.hypot(tether_roll_mid, tether_pitch_mid)

    # The ADCS torque required to restore the satellite is the opposite moment.
    adcs_roll = -tether_roll
    adcs_pitch = -tether_pitch
    adcs_mag = tether_mag

    return SimpleNamespace(
        qx=qx, qy=qy,
        Fx=Fx, Fy=Fy, F=np.hypot(Fx, Fy),
        tether_roll=tether_roll,
        tether_pitch=tether_pitch,
        tether_mag=tether_mag,
        tether_roll_mid=tether_roll_mid,
        tether_pitch_mid=tether_pitch_mid,
        # Existing names continue to mean ADCS restoring torque.
        roll=adcs_roll,
        pitch=adcs_pitch,
        mag=adcs_mag,
        M=tether_mag,
        M_mid=tether_mag_mid,
        roll_mid=-tether_roll_mid,
        pitch_mid=-tether_pitch_mid,
        w_net=w_net,
        w_mom=attach_offset * w_net,
        w_mid=w_mid,
        attach_offset=attach_offset,
        satellite_end=(
            TETHER_SATELLITE_END if satellite_end is None else satellite_end
        ),
    )


def sweep_mean(r, x):
    """Average of x (n_orb, n_bias) over the bias sweep, by the trapezoid rule."""
    V = r.V_bias
    if len(V) < 2:
        return x[:, 0]
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return trapz(x, V, axis=1) / (V[-1] - V[0])


def adcs_summary_lines(r, T, i, j):
    """Text summary of the ADCS torque at orbit point i and bias index j, for the tab and the console."""
    bias = r.V_bias[j]
    mean_roll, mean_pitch, mean_mag = sweep_mean(r, T.roll)[i], sweep_mean(r, T.pitch)[i], sweep_mean(r, T.mag)[i]
    peak = np.nanmax(T.mag[i]) if np.isfinite(T.mag[i]).any() else np.nan
    out = [f"Orbit point {i + 1}, V_bias = {bias:+.2f} V  (flexible tether, attached {T.attach_offset:g} m "
           f"below the centre of mass)",
           f"  integrated force: Fx (along-track) = {T.Fx[i, j]:+.4e} N, "
           f"Fy (cross-track, + left) = {T.Fy[i, j]:+.4e} N",
           f"  ADCS restoring torque: roll = {T.roll[i, j]:+.4e} N m, "
           f"pitch = {T.pitch[i, j]:+.4e} N m, yaw = 0",
           f"  torque magnitude = {T.mag[i, j]:.4e} N m",
           f"  over this orbit point's bias sweep: mean (steady part) roll {mean_roll:+.3e}, pitch {mean_pitch:+.3e}, "
           f"|M| mean {mean_mag:.3e}; peak |M| {peak:.3e} N m"]
    if np.isfinite(T.mag).any():
        k = np.unravel_index(np.nanargmax(T.mag), T.mag.shape)
        out.append(f"  whole run: peak |torque| = {T.mag[k]:.4e} N m at orbit point {k[0] + 1}, V_bias = {r.V_bias[k[1]]:+.1f} V")
    if T.attach_offset == 0:
        out.append("  NOTE: attach_offset = 0 (tether attached at the centre of mass), so the torque is zero. "
                   "Set attach_offset to the real offset, e.g. 0.15 for the bottom of a 3U cubesat.")
    elif np.isfinite(T.M[i, j]) and T.M[i, j] != 0:
        out.append(f"  torque magnitude from spline integration vs midpoint rule differs by "
                   f"{100 * (T.M_mid[i, j] / T.M[i, j] - 1):+.2f} %")
    return out


def build_orbit_cache(p, log, progress):
    """Propagate the orbit and look up the plasma and magnetic field along it.
    IRI and WMM are evaluated on a coarse grid of orbit points and interpolated in between.
    None of this depends on the tether, so it is reused unless duration or time step change."""
    orbital_velo = np.sqrt(Earth_G * Earth_Mass / INIT_ORBIT[0])
    sim = TetherSim(list(INIT_ORBIT), INIT_TIME, p.sat_mass, p.length, p.diameter, 0, orbital_velo)
    # No tether-current feedback into the orbit: pure two-body motion (as in Tether_Data_Sim.py)
    sim.CurrentCalc.calculate = lambda *a, **k: (0.0, 0.0, 0.0, 0.0, 0.0, np.array([0.0]))

    prop_dt = max(p.step_s, p.prop_s)                   # propagate no finer than needed
    log(f"Propagating orbit (step {prop_dt:g} s"
        + (f", interpolated onto the {p.step_s:g} s grid" if prop_dt > p.step_s else "") + ") ...")
    with contextlib.redirect_stdout(io.StringIO()):     # silence TetherSim's per-step prints
        sim.simulate(p.duration_h * 3600.0, prop_dt, debug=False)

    lla, dll_raw, velos = sim.latlonalts, sim.dlatlons, sim.velos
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

    n_orb = len(lla)
    dlls, flipped = orbit_velocity_directions(lla, dll_raw)
    if flipped:
        log(f"WARNING: velocity direction at orbit point(s) {[k + 1 for k in flipped]} pointed against "
            "the motion and was reversed.")

    stride = max(1, int(round(p.lookup_s / p.step_s)))
    idx = sorted(set(range(0, n_orb, stride)) | {n_orb - 1})
    log(f"Looking up plasma and magnetic field at {len(idx)} of {n_orb} orbit points "
        f"(every {stride * p.step_s:g} s, interpolated in between) ...")
    samples = []
    for c, i in enumerate(idx):
        lat, lon, alt = lla[i]
        t = INIT_TIME + timedelta(seconds=i * p.step_s)
        iri = get_iri_parameters(t, alt, lat, lon)
        wmm = get_wmm_parameters(t, alt, lat, lon)
        samples.append({"ne": iri["ne"], "Te": iri["Te"], "Ti": iri["Ti"] if "Ti" in iri else None,
                        "Bn": wmm["Bn"], "Be": wmm["Be"], "Bd": wmm["Bd"]})
        progress(int(100 * (c + 1) / len(idx)))

    k_all = np.arange(n_orb)
    xs = np.asarray(idx, dtype=float)

    def interp(key, log_scale=False):
        """Value of samples[...][key] at every orbit point, in the same array shape the lookup returned."""
        ys = np.array([_s(sm[key]) for sm in samples])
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
            time=INIT_TIME + timedelta(seconds=i * p.step_s), lat=lat, lon=lon, alt=alt, speed=speed,
            v_north=speed * dll[0] / norm, v_east=speed * dll[1] / norm,
            ne=ne_all[i], Te=Te_all[i], Ti=Ti_all[i], Bn=Bn_all[i], Be=Be_all[i], Bd=Bd_all[i],
        ))
    return SimpleNamespace(key=(p.duration_h, p.step_s, p.prop_s, p.lookup_s), pts=pts)


def mean_force_per_metre(r):
    """Sweep-averaged force per metre (N/m) at every orbit point and force point, shape (n_orb, n_pts).
    Each force is resolved along the orbit point's reference bearing (+ = the direction for downward
    current), then averaged over the bias sweep. NaN where there is no force data."""
    f_signed = r.f_mag * np.cos(np.radians(r.f_dir - r.ref_bearing[:, None, None]))
    V = r.V_bias
    if len(V) < 2:
        return f_signed[:, 0, :]
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return trapz(f_signed, V, axis=1) / (V[-1] - V[0])


def end_mass_force_per_metre(r):
    """Force per metre (N/m) at the end-mass end of the tether (s = L, where the endpoint current is
    measured and where the animation's force arrow acts), for every orbit point and bias, shape
    (n_orb, n_bias): B_perp x I_end, where B_perp = |l x B| in T = N/m per A for a vertical tether.
    Signed: + = along each orbit point's reference bearing (the direction for downward current).
    NaN where there is no current (zero motional EMF)."""
    B_perp = np.hypot(r.env["Bn"], r.env["Be"]) * 1e-9
    return B_perp[:, None] * r.iv_Iend


def _iv_limits():
    """(low, high) current limits (A) used by the I-V analysis."""
    if PREAMP_CLIPPING:
        return ((V_MEASURE_MIN - V_MEASURE_OFFSET) / V_MEASURE_GAIN,
                (V_MEASURE_MAX - V_MEASURE_OFFSET) / V_MEASURE_GAIN)
    return -1e3, 1e3                                  # far beyond any real current: nothing counts as clipped


def _point_worker(args):
    """Everything run_engine does for ONE orbit point: the bias sweep and the forces.
    lorentz_force is called once per point with a unit current; the force per metre at each force point is
    then |I| x (that result), with the direction flipped for negative current."""
    i, pt, p, V_bias = args
    radius = p.diameter / 2.0
    n_pts, n_v = p.points, len(V_bias)
    s_pts = (np.arange(n_pts) + 0.5) * p.length / n_pts
    V_emf, _, _, _ = get_motional_emf(pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd, p.length)

    res = SimpleNamespace(
        i=i, skipped=False, warning=None, ref_bearing=np.nan,
        f_mag=np.full((n_v, n_pts), np.nan), f_dir=np.full((n_v, n_pts), np.nan),
        iv_I=np.full(n_v, np.nan), iv_Iend=np.full(n_v, np.nan),
        env=dict(lat=pt.lat, lon=pt.lon, alt_km=pt.alt, speed=pt.speed, ne=_s(pt.ne), Te=_s(pt.Te),
                 Ti=_s(pt.Ti) if pt.Ti is not None else np.nan,
                 Bn=_s(pt.Bn), Be=_s(pt.Be), Bd=_s(pt.Bd),
                 Bmag=float(np.sqrt(_s(pt.Bn) ** 2 + _s(pt.Be) ** 2 + _s(pt.Bd) ** 2)),
                 V_emf=_s(V_emf), V_float=np.nan))

    try:
        for j, Vb in enumerate(V_bias):
            out = oml_tether_current(Vb, pt.ne, pt.Te, 0, V_emf, p.length, radius)
            I = current_profile(out)
            res.iv_Iend[j] = _s(out[5])
            res.iv_I[j] = (derive_current_from_voltage(preamp_transfer_function(res.iv_Iend[j]))
                           if PREAMP_CLIPPING else res.iv_Iend[j])
            if j == 0:
                res.env["V_float"] = _s(out[4])
                unit = lorentz_force(np.ones(2), p.length, pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd,
                                     V_emf, n_points=n_pts)
                g_pos = np.asarray(unit["f_mag_N_per_m"], dtype=float)      # force per metre per amp
                d_pos = np.asarray(unit["direction_deg"], dtype=float)      # bearing for positive current
                res.ref_bearing = unit["bearing_pos_current_deg"]
                if np.isfinite(unit["emf_ratio"]) and abs(unit["emf_ratio"] - 1.0) > EMF_CHECK_TOL:
                    res.warning = (f"WARNING: predicted v x B . L is {unit['emf_ratio']:.3g}x V_emf. "
                                   "Check B units / tether direction in lorentz_force().")
            I_pts = np.interp(s_pts, np.linspace(0.0, p.length, I.size), I)
            res.f_mag[j] = np.abs(I_pts) * g_pos
            res.f_dir[j] = np.where(I_pts >= 0.0, d_pos, (d_pos + 180.0) % 360.0)
    except UnboundLocalError:                        # the model returns nothing when the EMF is zero
        res.skipped = True
    return res


def _map_points(jobs, log):
    """Yield _point_worker(job) for every job, in order, using worker processes when enabled.
    If the pool fails part-way, the remaining points are finished serially."""
    done = 0
    n_workers = min(N_WORKERS, len(jobs))
    if USE_PARALLEL and n_workers > 1 and len(jobs) >= 8:
        log(f"Using {n_workers} worker processes.")
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for res in ex.map(_point_worker, jobs, chunksize=max(1, len(jobs) // (n_workers * 8))):
                    done += 1
                    yield res
            return
        except Exception as exc:
            log(f"Parallel run failed ({exc!r}); finishing the remaining {len(jobs) - done} points serially.")
    for job in jobs[done:]:
        yield _point_worker(job)


def run_engine(p, cache=None, log=print, progress=lambda pct: None):
    """Evaluate the Lorentz force per metre at p.points locations along the tether for every
    orbit point and every bias voltage. Reuses the orbit cache when it is still valid."""
    if cache is not None and cache.key == (p.duration_h, p.step_s, p.prop_s, p.lookup_s):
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
    iv_I = np.full((n_orb, p.vsteps), np.nan)          # measured current (A)
    iv_Iend = np.full((n_orb, p.vsteps), np.nan)       # model current at the tether end, before the preamp (A)
    iv_lo, iv_hi = _iv_limits()

    log(f"Evaluating forces: {n_orb} orbit points x {p.vsteps} bias values x {n_pts} tether points ...")
    if not ATTENUATE_CURRENT:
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
    dir_rad = np.radians(np.nan_to_num(f_dir))
    mag0 = np.nan_to_num(f_mag)
    ds = p.length / n_pts
    F_north = np.sum(mag0 * np.cos(dir_rad), axis=2) * ds
    F_east = np.sum(mag0 * np.sin(dir_rad), axis=2) * ds
    F_total = np.hypot(F_north, F_east)
    F_bearing = np.degrees(np.arctan2(F_east, F_north)) % 360.0
    ref_rad = np.radians(ref_bearing)[:, None]
    F_signed = F_north * np.cos(ref_rad) + F_east * np.sin(ref_rad)   # + along ref bearing
    nan_rows = np.isnan(f_mag).all(axis=2)
    for arr in (F_total, F_bearing, F_signed):
        arr[nan_rows] = np.nan

    return SimpleNamespace(
        p=replace(p), cache=cache, times=times, t_min=np.arange(n_orb) * p.step_s / 60.0,
        V_bias=V_bias, s=s_pts, f_mag=f_mag, f_dir=f_dir, ref_bearing=ref_bearing,
        F_total=F_total, F_bearing=F_bearing, F_signed=F_signed, env=env,
        iv_I=iv_I, iv_Iend=iv_Iend, iv_limits=(iv_lo, iv_hi), iv_clipped=PREAMP_CLIPPING,
    )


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


def run_vibration(r, i, a, log=print, progress=lambda pct: None):
    """Vibration of the tether at orbit point i, using the current inputs a (tether, masses,
    material, bias range and modulation). Only the orbit position, plasma and magnetic field
    come from the last run. The current follows the bias instantaneously (quasi-static
    sheath), so f(s,t) = B_perp * I(s, V_bias(t))."""
    g_p = a
    e = r.env
    pt = r.cache.pts[i]
    ref = r.ref_bearing[i]
    V_emf_i = _s(get_motional_emf(pt.v_north, pt.v_east, pt.Bn, pt.Be, pt.Bd, a.length)[0])
    if not np.isfinite(ref) or V_emf_i == 0:
        raise ValueError("no force data at this orbit point (zero motional EMF).")
    L = g_p.length
    modal = tether_modal_analysis(g_p.sat_mass, g_p.end_mass, L, g_p.diameter / 2.0,
                                  g_p.density, g_p.youngs, INIT_ORBIT[0], n_modes=3)
    T, mu, c0, f1 = modal["tension_N"], modal["mu_kg_m"], modal["wave_speed_mps"], modal["f_transverse_Hz"][0]
    f_mod = 1.0 / a.step_s                      # one full bias sweep per orbit time step
    anim_time = a.anim_sweeps * a.step_s
    g = np.hypot(e["Bn"][i], e["Be"][i]) * 1e-9          # |l x B| in T = N/m per A (vertical tether)

    # grid and time step: >= 10 nodes per wavelength at f_mod, CFL <= 0.5, >= 40 steps per cycle
    N_MAX = 20000
    N = int(np.clip(np.ceil(L / (c0 / (10.0 * f_mod))) + 1, 101, N_MAX))
    dx = L / (N - 1)
    if dx > c0 / (6.0 * f_mod):
        log(f"WARNING: the wavelength at {f_mod:g} Hz is only {c0 / f_mod:.3g} m, too short to resolve "
            f"with {N_MAX} nodes. Results will be inaccurate; use a longer step_s (slower sweep) or a higher tension.")
    dt = min(0.5 * dx / c0, 1.0 / (40.0 * f_mod))
    nsteps = int(np.ceil(anim_time / dt))
    stride = max(1, int(np.ceil(nsteps * N / 1.5e7)))
    log(f"Vibration at orbit point {i + 1}: {N} nodes, dt = {dt * 1e3:.2f} ms, {nsteps} steps; "
        f"T = {T:.3g} N, wave speed {c0:.3g} m/s, f1 = {f1:.3g} Hz")

    # current profile table over the bias range (so the time loop doesn't call the OML model)
    radius = g_p.diameter / 2.0
    n_tab = 201
    V_tab = np.linspace(a.vmin, a.vmax, n_tab)
    s_grid = np.linspace(0.0, L, N)
    I_tab = np.zeros((n_tab, N))
    for k, Vb in enumerate(V_tab):
        out = oml_tether_current(Vb, pt.ne, pt.Te, 0, V_emf_i, L, radius)
        prof = current_profile(out)
        s_prof = np.linspace(0.0, L, prof.size)          # evenly spaced along the tether, any length
        I_tab[k] = np.interp(s_grid, s_prof, prof)

    def row_at(Vb):
        x = np.clip((Vb - a.vmin) / (a.vmax - a.vmin), 0.0, 1.0) * (n_tab - 1)
        k0 = min(int(x), n_tab - 2)
        w = x - k0
        return (1.0 - w) * I_tab[k0] + w * I_tab[k0 + 1]

    # Mean current over one modulation cycle. Its steady push is the slow (libration / drift)
    # part, so by default only the oscillating part of the force is simulated.
    cycle = [row_at(bias_waveform((q + 0.5) / 400.0 / f_mod, a.waveform, a.vmin, a.vmax, f_mod))
             for q in range(400)]
    I_mean = np.mean(cycle, axis=0)
    keep_mean = a.mean_force == "yes"

    def force_at(t):
        Vb = bias_waveform(t, a.waveform, a.vmin, a.vmax, f_mod)
        row = row_at(Vb) if keep_mean else row_at(Vb) - I_mean
        return g * row                                              # every sweep is the full vmin -> vmax range

    gamma = 2.0 * a.damping * 2.0 * np.pi * f_mod               # decay rate set by damping ratio at f_mod
    Y, _ = simulate_string(L, N, T, mu, g_p.end_mass, gamma, dt, nsteps, force_at, stride, progress,
                           keep_force=False)
    t = np.arange(len(Y)) * dt * stride
    V = np.array([bias_waveform(tt, a.waveform, a.vmin, a.vmax, f_mod) for tt in t])

    # Current at the tether end over time, and the part of it that actually drives the motion
    # (the cycle mean is removed unless mean_force is 'yes'). Its sign sets the force direction.
    I_end_t = np.interp(V, V_tab, I_tab[:, -1])                    # signed endpoint current (A)
    drive_end_t = I_end_t if keep_mean else I_end_t - float(I_mean[-1])

    # The force is horizontal and perpendicular to B, along bearing 'ref' for positive current.
    # Split it against the direction of travel: x = along-track (in the orbital plane),
    # y = cross-track (out of the orbital plane, + = left of travel).
    v_bearing = float(np.degrees(np.arctan2(_s(pt.v_east), _s(pt.v_north))) % 360.0)
    delta = float((ref - v_bearing + 180.0) % 360.0 - 180.0)      # force, clockwise from travel direction
    ca = float(np.cos(np.radians(delta)))                         # x: along-track share
    cl = float(-np.sin(np.radians(delta)))                        # y: cross-track share, + = left of travel
    n_harm = f_mod / f1
    off = abs(f_mod - round(n_harm) * f1) / f1
    return SimpleNamespace(
        s=s_grid, t=t, V=V, y=Y, v_bearing=v_bearing, delta=delta, ca=ca, cl=cl, dt_store=dt * stride, L=L, N=N,
        orbit_point=i + 1, ref_bearing=float(ref), f_mod=f_mod, f1=f1, n_harm=n_harm, off=off,
        T=T, mu=mu, c0=c0, waveform=a.waveform, damping=a.damping, vmin=a.vmin, vmax=a.vmax,
        y_max=float(np.abs(Y).max()), mean_removed=not keep_mean,
        I_end=I_end_t, drive_end=drive_end_t, I_mean_end=float(I_mean[-1]),
    )


class VibWorker(QtCore.QThread):
    log = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(int)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, results, i, anim):
        super().__init__()
        self.results, self.i, self.anim = results, i, anim

    def run(self):
        try:
            self.done.emit(run_vibration(self.results, self.i, self.anim, self.log.emit, self.progress.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())


class Worker(QtCore.QThread):
    log = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(int)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, params, cache=None):
        super().__init__()
        self.params, self.cache = params, cache

    def run(self):
        try:
            res = run_engine(self.params, self.cache, self.log.emit, self.progress.emit)
            self.done.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


# ----------------------------------------------------------------------------
# Console widget
# ----------------------------------------------------------------------------
class ParamsPanel(QtWidgets.QWidget):
    """Editable inputs. Edits go through apply_param, exactly like the console's 'set' command."""
    GROUPS = [
        ("Tether", ["length", "diameter", "material", "density", "youngs"]),
        ("Masses", ["sat_mass", "end_mass"]),
        ("Orbit", ["duration_h", "step_s", "prop_s", "lookup_s"]),
        ("Bias sweep (forces)", ["vmin", "vmax", "vsteps", "points"]),
        ("Vibration animation", ["damping", "anim_sweeps", "waveform", "mean_force"]),
        ("ADCS torque", ["attach_offset"]),
    ]
    CHOICES = {"material": ["aluminium", "copper", "other"],
               "waveform": ["sawtooth", "triangle", "sine"], "mean_force": ["no", "yes"]}

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.fields = {}
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        inner = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 4, 0)
        for title, keys in self.GROUPS:
            box = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(box)
            form.setContentsMargins(8, 6, 8, 6)
            form.setVerticalSpacing(4)
            for key in keys:
                label, unit, _, _ = PARAM_INFO[key]
                if key in self.CHOICES:
                    w = QtWidgets.QComboBox()
                    w.addItems(self.CHOICES[key])
                    w.activated[str].connect(lambda text, k=key: self.commit(k, text))
                else:
                    w = QtWidgets.QLineEdit()
                    w.editingFinished.connect(lambda k=key: self.commit(k, self.fields[k].text()))
                self.fields[key] = w
                form.addRow(f"{label}" + (f" ({unit})" if unit and unit != "yes/no" else ""), w)
            lay.addWidget(box)
        lay.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        outer.addWidget(scroll, 1)

        self.stale = QtWidgets.QLabel("")
        self.stale.setWordWrap(True)
        self.stale.setStyleSheet(f"color:{ORANGE}; font-size:8pt;")
        outer.addWidget(self.stale)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Run", win.run_clicked), ("Animate", win.animate_clicked), ("Properties", win.props_clicked)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        outer.addLayout(row)
        self.refresh()

    def commit(self, key, text):
        self.win.set_param(key, text)

    def refresh(self):
        """Show the current Params values (called after any change, wherever it came from)."""
        p = self.win.params
        for key, w in self.fields.items():
            val = getattr(p, key)
            if isinstance(w, QtWidgets.QComboBox):
                idx = w.findText(str(val))
                w.setCurrentIndex(idx if idx >= 0 else w.findText("other"))
            elif not w.hasFocus():
                w.setText(val if isinstance(val, str) else f"{val:g}")
            w.setStyleSheet("")

    def mark_bad(self, key):
        self.fields[key].setStyleSheet(f"border: 1px solid {RED};")

    def set_stale(self, text):
        self.stale.setText(text)


class HistoryLineEdit(QtWidgets.QLineEdit):
    def __init__(self):
        super().__init__()
        self.history, self.pos = [], 0

    def remember(self, text):
        if text.strip():
            self.history.append(text)
        self.pos = len(self.history)

    def keyPressEvent(self, e):
        if e.key() == QtCore.Qt.Key_Up and self.history:
            self.pos = max(0, self.pos - 1)
            self.setText(self.history[self.pos])
        elif e.key() == QtCore.Qt.Key_Down and self.history:
            self.pos = min(len(self.history), self.pos + 1)
            self.setText(self.history[self.pos] if self.pos < len(self.history) else "")
        else:
            super().keyPressEvent(e)


class Console(QtWidgets.QWidget):
    submitted = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.out = QtWidgets.QTextEdit()
        self.out.setReadOnly(True)
        self.out.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.prompt = QtWidgets.QLabel(">")
        self.prompt.setStyleSheet(f"color:{ACCENT}; font-weight:bold;")
        self.inp = HistoryLineEdit()
        self.inp.setFont(self.out.font())
        self.inp.returnPressed.connect(self._enter)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.prompt)
        row.addWidget(self.inp)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.out, 1)
        lay.addLayout(row)

    def _enter(self):
        text = self.inp.text()
        self.inp.remember(text)
        self.inp.clear()
        self.submitted.emit(text)

    def write(self, text, color=TEXT):
        self.out.append(f'<pre style="margin:0; color:{color}">{html.escape(text)}</pre>')
        self.out.verticalScrollBar().setValue(self.out.verticalScrollBar().maximum())
        self.out.horizontalScrollBar().setValue(0)

    def echo(self, text):
        self.write(f"> {text}", ACCENT)

    def clear(self):
        self.out.clear()

    def set_prompt(self, text):
        self.prompt.setText(text)


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
class Selector(QtWidgets.QWidget):
    """Orbit-point and bias sliders shared by the Forces and Positions tabs."""
    changed = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.pt = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.bias = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.pt_label = QtWidgets.QLabel("orbit point: -")
        self.bias_label = QtWidgets.QLabel("V_bias: -")
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(self.pt_label, 0, 0)
        grid.addWidget(self.pt, 0, 1)
        grid.addWidget(self.bias_label, 1, 0)
        grid.addWidget(self.bias, 1, 1)
        grid.setColumnStretch(1, 1)
        self.pt.valueChanged.connect(lambda _: self.changed.emit())
        self.bias.valueChanged.connect(lambda _: self.changed.emit())
        self.setEnabled(False)

    def configure(self, n_orb, n_bias, pt=0, bias=0):
        for sl, n, v in ((self.pt, n_orb, pt), (self.bias, n_bias, bias)):
            sl.blockSignals(True)
            sl.setRange(0, max(n - 1, 0))
            sl.setValue(v)
            sl.blockSignals(False)
        self.setEnabled(True)

    def set(self, pt=None, bias=None):
        for sl, v in ((self.pt, pt), (self.bias, bias)):
            if v is not None:
                sl.blockSignals(True)
                sl.setValue(int(np.clip(v, sl.minimum(), sl.maximum())))
                sl.blockSignals(False)

    def values(self):
        return self.pt.value(), self.bias.value()


class ForcesTab(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.fig = make_figure()
        self.canvas = FigureCanvas(self.fig)
        self.readout = QtWidgets.QLabel("")
        self.readout.setObjectName("readout")
        self.readout.setWordWrap(True)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.readout)
        lay.addWidget(NavToolbar(self.canvas, self))
        lay.addWidget(self.canvas, 1)

    def draw(self):
        r = self.win.results
        self.fig.clear()

        if r is None:
            self.fig.text(
                0.5, 0.5,
                "No results yet.\nType 'setup' or 'run' in the console.",
                ha="center", va="center", color=MUTED, fontsize=13,
            )
            self.canvas.draw_idle()
            return

        i, j = self.win.selector.values()
        gs = self.fig.add_gridspec(1, 2)
        ax_profile = self.fig.add_subplot(gs[0, 0])
        ax_orbit = self.fig.add_subplot(gs[0, 1])

        for ax in (ax_profile, ax_orbit):
            style_axes(ax)

        # Local CubeSat frame: x = along-track, y = cross-track (+ left), z = up.
        pt = r.cache.pts[i]
        v_bearing = np.arctan2(_s(pt.v_east), _s(pt.v_north))

        # Force components at each tether point. Bearings are clockwise from north.
        force_angle = np.radians(r.f_dir[i, j])
        relative_angle = force_angle - v_bearing
        force_mag = r.f_mag[i, j]
        force_x = force_mag * np.cos(relative_angle)
        force_y = -force_mag * np.sin(relative_angle)

        ax_profile.plot(r.s, force_mag, "o-", color=MUTED, label="magnitude")
        ax_profile.plot(r.s, force_x, "o-", color=ACCENT, label="x: along-track")
        ax_profile.plot(r.s, force_y, "o-", color=ORANGE, label="y: cross-track (+ left)")
        ax_profile.axhline(0, color=GRID, lw=0.8)
        ax_profile.set_xlabel("position along tether s (m)")
        ax_profile.set_ylabel("force per metre (N/m)")
        ax_profile.set_title(f"Force per metre, point {i + 1}, V_bias = {r.V_bias[j]:+.2f} V")
        ax_profile.legend(fontsize=8, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

        # Integrated force components across the orbit at the selected bias.
        ds = r.p.length / len(r.s)
        all_mag = np.nan_to_num(r.f_mag[:, j, :])
        all_angle = np.radians(np.nan_to_num(r.f_dir[:, j, :]))
        all_x = np.empty(len(r.t_min))
        all_y = np.empty(len(r.t_min))

        for k, orbit_pt in enumerate(r.cache.pts):
            travel_bearing = np.arctan2(
                _s(orbit_pt.v_east), _s(orbit_pt.v_north)
            )
            relative = all_angle[k] - travel_bearing
            all_x[k] = np.sum(all_mag[k] * np.cos(relative)) * ds
            all_y[k] = np.sum(-all_mag[k] * np.sin(relative)) * ds

        no_data = np.isnan(r.f_mag[:, j, :]).all(axis=1)
        all_x[no_data] = np.nan
        all_y[no_data] = np.nan
        all_total = np.hypot(all_x, all_y)

        ax_orbit.plot(r.t_min, all_total, "-", color=MUTED, label="magnitude")
        ax_orbit.plot(r.t_min, all_x, "-", color=ACCENT, label="x: along-track")
        ax_orbit.plot(r.t_min, all_y, "-", color=ORANGE, label="y: cross-track (+ left)")
        ax_orbit.plot(
            r.t_min[i], all_total[i], "o", color=GREEN,
            label=f"selected point {i + 1}",
        )
        ax_orbit.axhline(0, color=GRID, lw=0.8)
        ax_orbit.set_xlabel("time (min)")
        ax_orbit.set_ylabel("total force (N)")
        ax_orbit.set_title(f"Total force over orbit, V_bias = {r.V_bias[j]:+.2f} V")
        ax_orbit.legend(fontsize=8, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

        self.readout.setText(
            f"Orbit point {i + 1}/{len(r.t_min)}  |  "
            f"{r.times[i]:%Y-%m-%d %H:%M:%S}  |  V_bias = {r.V_bias[j]:+.2f} V\n"
            f"Total force = {r.F_total[i, j]:.3e} N at bearing "
            f"{r.F_bearing[i, j]:.1f} deg from true north  |  "
            f"x along-track = {all_x[i]:+.3e} N, "
            f"y cross-track (+ left) = {all_y[i]:+.3e} N"
        )
        self.canvas.draw_idle()

def style_axes3d(ax):
    ax.set_facecolor(PANEL)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.14, 0.15, 0.19, 1.0))
        try:
            axis.line.set_color(GRID)
            axis._axinfo["grid"].update(color=GRID, linewidth=0.5)
        except Exception:
            pass
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.zaxis.label.set_color(TEXT)


def pick_unit(x):
    """(scale, name) so that x is a readable number of the chosen length unit."""
    for scale, name in ((1.0, "m"), (1e3, "mm"), (1e6, "um"), (1e9, "nm")):
        if x * scale >= 1.0:
            return scale, name
    return 1e9, "nm"


class AnimationTab(QtWidgets.QWidget):
    TICK_MS = 40

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.v = None
        self.k = 0
        self.t_play = 0.0
        self.speed = 0.25
        self.uname = "m"
        self.fig = make_figure()
        self.canvas = FigureCanvas(self.fig)
        self.readout = QtWidgets.QLabel("")
        self.readout.setObjectName("readout")
        self.readout.setWordWrap(True)
        self.btn = QtWidgets.QPushButton("Pause")
        self.btn.setEnabled(False)
        self.btn.clicked.connect(self.toggle)
        self.scrub = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.scrub.valueChanged.connect(self.on_scrub)
        self.speed_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.speed_slider.setRange(0, 100)
        self.speed_slider.setMaximumWidth(180)
        self.speed_slider.valueChanged.connect(self.on_speed_slider)
        self.speed_label = QtWidgets.QLabel("")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.btn)
        row.addWidget(self.scrub, 1)
        row.addWidget(QtWidgets.QLabel("speed"))
        row.addWidget(self.speed_slider)
        row.addWidget(self.speed_label)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.readout)
        lay.addWidget(self.canvas, 1)
        lay.addLayout(row)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(self.TICK_MS)
        self.timer.timeout.connect(self.tick)
        self.bg = None
        self.animated = []
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.set_speed(self.speed)
        self.placeholder()

    def placeholder(self):
        self.fig.clear()
        self.fig.text(0.5, 0.5, "No animation yet.\nRun a simulation, then type 'animate' in the console.",
                      ha="center", va="center", color=MUTED, fontsize=13)
        self.canvas.draw_idle()

    def draw(self):
        if self.v is None:
            self.placeholder()

    # ---- speed ----
    def set_speed(self, x):
        self.speed = float(np.clip(x, 0.02, 200.0))
        self.speed_slider.blockSignals(True)
        self.speed_slider.setValue(int(round(100 * (np.log10(self.speed) + 1.7) / 4.0)))
        self.speed_slider.blockSignals(False)
        self.speed_label.setText(f"{self.speed:.2f}x")

    def on_speed_slider(self, val):
        self.set_speed(10 ** (-1.7 + 4.0 * val / 100.0))

    # ---- playback ----
    def toggle(self):
        if self.timer.isActive():
            self.pause()
        else:
            self.play()

    def play(self):
        if self.v is not None:
            self.timer.start()
            self.btn.setText("Pause")

    def pause(self):
        self.timer.stop()
        self.btn.setText("Play")

    def tick(self):
        self.t_play += self.TICK_MS / 1000.0 * self.speed
        k = int(self.t_play / self.v.dt_store)
        if k >= len(self.v.t):
            self.t_play, k = 0.0, 0
        self.show_frame(k)

    def on_scrub(self, k):
        if self.v is not None and k != self.k:
            self.t_play = k * self.v.dt_store
            self.show_frame(k, from_scrub=True)

    def _on_draw(self, _event):
        """After every full draw: keep the static background and paint the moving artists on top."""
        self.bg = self.canvas.copy_from_bbox(self.fig.bbox)
        for ax, art in self.animated:
            ax.draw_artist(art)

    def _blit(self):
        if self.bg is None:
            self.canvas.draw()
            return
        self.canvas.restore_region(self.bg)
        for ax, art in self.animated:
            ax.draw_artist(art)
        self.canvas.blit(self.fig.bbox)

    def show_frame(self, k, from_scrub=False):
        v = self.v
        self.k = k
        sc = self.scale
        yk = v.y[k, self.di] * sc
        ya, yl = yk * v.ca, yk * v.cl                    # x (along-track), y (cross-track, + left)
        z = self.z_disp
        lim = self.lim
        self.line3d.set_data_3d(ya, yl, z)
        self.shadow_a.set_data_3d(ya, np.full_like(ya, lim), z)       # x projection (back wall)
        self.shadow_c.set_data_3d(np.full_like(yl, -lim), yl, z)      # y projection (side wall)
        e = float(v.y[k, -1]) * sc
        self.endm3d.set_data_3d([e * v.ca], [e * v.cl], [-v.L])
        self.line_top.set_data(ya, yl)
        for dot, idx in zip(self.dots_top, self.idx_q):
            q = float(v.y[k, idx]) * sc
            dot.set_data([q * v.ca], [q * v.cl])

        # force arrow: flips direction (and colour) with the sign of the driving current
        d = float(v.drive_end[k])
        sgn = 1.0 if d >= 0 else -1.0
        col = GREEN if sgn > 0 else RED
        arr = 0.6 * lim * sgn
        self.force_top.set_data([0, arr * v.ca], [0, arr * v.cl])
        self.force_top.set_color(col)
        self.force3d.set_data_3d([e * v.ca, e * v.ca + arr * v.ca],
                                 [e * v.cl, e * v.cl + arr * v.cl], [-v.L, -v.L])
        self.force3d.set_color(col)

        self.cur_y.set_xdata([v.t[k]])
        self.dot_v.set_data([v.t[k]], [v.V[k]])
        self.cur_v.set_xdata([v.t[k]])
        self.dot_i.set_data([v.t[k]], [v.I_end[k] * 1e3])
        fx, fy = sgn * v.ca, sgn * v.cl
        self.time_txt.set_text(
            f"t = {v.t[k]:.3f} s\nV_bias = {v.V[k]:+.1f} V\n"
            f"I_end = {v.I_end[k] * 1e3:+.2f} mA\n"
            f"force: {'forward' if fx >= 0 else 'backward'} {abs(fx):.2f}, "
            f"{'left' if fy >= 0 else 'right'} {abs(fy):.2f}\n"
            f"end mass: x = {e * v.ca:+.3g}, y = {e * v.cl:+.3g} {self.uname}")
        if not from_scrub:
            self.scrub.blockSignals(True)
            self.scrub.setValue(k)
            self.scrub.blockSignals(False)
        self._blit()

    # ---- build the figure for new data ----
    def set_data(self, v):
        self.pause()
        self.v = v
        self.k, self.t_play = 0, 0.0
        self.set_speed(max(0.02, float(v.t[-1]) / 30.0))        # about 30 s of playback
        self.scale, uname = pick_unit(v.y_max if v.y_max > 0 else 1e-12)
        self.uname = uname
        sc = self.scale
        lim = 1.15 * max(v.y_max, 1e-15) * sc
        self.lim = lim
        self.di = np.unique(np.linspace(0, v.N - 1, min(v.N, 1000)).astype(int))   # nodes drawn in 3D
        self.z_disp = -v.s[self.di]
        self.idx_q = [int(f * (v.N - 1)) for f in (0.25, 0.5, 0.75, 1.0)]
        self.fig.clear()
        self.bg = None
        gs = self.fig.add_gridspec(3, 2, width_ratios=[1.7, 1], height_ratios=[1.5, 1, 0.8])

        # ---- 3D view ----
        a3 = self.fig.add_subplot(gs[:, 0], projection="3d")
        style_axes3d(a3)
        a3.set_xlim(-lim, lim)
        a3.set_ylim(-lim, lim)
        a3.set_zlim(-v.L, 0)
        a3.set_box_aspect((1, 1, 1.9))
        a3.view_init(elev=16, azim=-58)
        a3.set_xlabel(f"x: along-track, + = direction of travel ({uname})", fontsize=8, labelpad=4)
        a3.set_ylabel(f"y: cross-track, + = left of travel ({uname})", fontsize=8, labelpad=4)
        a3.set_zlabel("z: up, away from Earth (m; 0 = satellite)", fontsize=8, labelpad=2)
        a3.set_title("Tether in 3D (horizontal scale exaggerated; drag to rotate)", color=TEXT, fontsize=10)

        # axis triad at the satellite, labelled with the direction convention
        la, lz = 0.9 * lim, 0.15 * v.L
        for d, col in (((la, 0, 0), ACCENT), ((0, la, 0), ORANGE), ((0, 0, lz), GREEN)):
            a3.quiver(0, 0, 0, *d, color=col, arrow_length_ratio=0.15, lw=1.6)
        a3.text(la * 1.1, 0, 0, "+x travel", color=ACCENT, fontsize=8)
        a3.text(0, la * 1.1, 0, "+y left", color=ORANGE, fontsize=8)
        a3.text(0, 0, lz * 1.15, "+z up", color=GREEN, fontsize=8)
        a3.text(0, 0, -v.L * 1.04, "Earth below", color=MUTED, fontsize=8, ha="center")

        a3.plot([0, 0], [0, 0], [0, -v.L], color=MUTED, lw=0.8, ls="--")                     # undeflected tether
        a3.plot([0], [0], [0], "s", color=GREEN, ms=10)                                       # satellite
        self.line3d, = a3.plot(np.zeros_like(self.z_disp), np.zeros_like(self.z_disp), self.z_disp,
                               color="white", lw=1.8)
        self.shadow_a, = a3.plot(np.zeros_like(self.z_disp), np.full_like(self.z_disp, lim), self.z_disp,
                                 color=ACCENT, lw=1.2)
        self.shadow_c, = a3.plot(np.full_like(self.z_disp, -lim), np.zeros_like(self.z_disp), self.z_disp,
                                 color=ORANGE, lw=1.2)
        self.endm3d, = a3.plot([0], [0], [-v.L], "o", color=RED, ms=8)
        self.force3d, = a3.plot([0, 0], [0, 0], [-v.L, -v.L], color=GREEN, lw=3)             # force arrow at end mass

        # ---- top-down view ----
        at = self.fig.add_subplot(gs[0, 1])
        style_axes(at)
        at.set_xlim(-lim, lim)
        at.set_ylim(-lim, lim)
        at.set_aspect("equal", adjustable="box")
        at.axhline(0, color=MUTED, lw=0.6)
        at.axvline(0, color=MUTED, lw=0.6)
        ax_dir = np.array([v.ca, v.cl]) * lim
        at.plot([-ax_dir[0], ax_dir[0]], [-ax_dir[1], ax_dir[1]], color=GRID, lw=1.2, ls="--")   # force axis
        at.annotate("", xy=(0.9 * lim, 0), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5))
        at.annotate("+x travel", (0.9 * lim, 0), xytext=(-4, 6), textcoords="offset points",
                    ha="right", color=ACCENT, fontsize=8)
        at.annotate("", xy=(0, 0.9 * lim), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5))
        at.annotate("+y left", (0, 0.9 * lim), xytext=(6, -2), textcoords="offset points",
                    color=ORANGE, fontsize=8)
        at.text(0.97, 0.03, "z: out of page = up,\naway from Earth", transform=at.transAxes,
                ha="right", va="bottom", color=GREEN, fontsize=7)
        self.line_top, = at.plot([0], [0], color="white", lw=1.4)
        self.force_top, = at.plot([0, 0], [0, 0], color=GREEN, lw=3, marker="o", markevery=[1], ms=6)
        cols = (ACCENT, GREEN, ORANGE, RED)
        self.dots_top = [at.plot([0], [0], "o", color=c, ms=5 if i < 3 else 7)[0] for i, c in enumerate(cols)]
        self.time_txt = at.text(0.03, 0.97, "", transform=at.transAxes, va="top", color=TEXT, fontsize=8)
        at.set_xlabel(f"x: along-track ({uname})", fontsize=8)
        at.set_ylabel(f"y: cross-track, + left ({uname})", fontsize=8)
        at.set_title("Looking down the tether from above (z toward you)", color=TEXT, fontsize=10)

        # ---- displacement over time ----
        ay = self.fig.add_subplot(gs[1, 1])
        style_axes(ay)
        q = self.idx_q[2]
        ay.plot(v.t, v.y[:, q] * sc * v.ca, color=ACCENT, lw=0.9, label="x (along-track)")
        ay.plot(v.t, v.y[:, q] * sc * v.cl, color=ORANGE, lw=0.9, label="y (cross-track, + left)")
        self.cur_y = ay.axvline(v.t[0], color="white", lw=0.8)
        ay.set_ylabel(f"displacement ({uname})", fontsize=8)
        ay.set_title(f"At s = {0.75 * v.L:g} m", color=TEXT, fontsize=10)
        ay.legend(fontsize=7, ncol=2, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

        # ---- bias and end current ----
        av = self.fig.add_subplot(gs[2, 1])
        style_axes(av)
        av.plot(v.t, v.V, color=GREEN, lw=1)
        self.dot_v, = av.plot([v.t[0]], [v.V[0]], "o", color=ORANGE)
        self.cur_v = av.axvline(v.t[0], color="white", lw=0.8)
        av.set_xlabel("time (s)", fontsize=8)
        av.set_ylabel("V_bias (V)", fontsize=8, color=GREEN)
        av.set_title(f"Bias (green) and end current (red), {v.waveform}, sweep per {1.0 / v.f_mod:g} s",
                     color=TEXT, fontsize=9)
        avi = av.twinx()
        avi.plot(v.t, v.I_end * 1e3, color=RED, lw=1)
        avi.axhline(0, color=GRID, lw=0.6)
        avi.set_ylabel("I_end (mA)", fontsize=8, color=RED)
        avi.tick_params(colors=MUTED, labelsize=8)
        self.dot_i, = avi.plot([v.t[0]], [v.I_end[0] * 1e3], "o", color=RED)

        self.animated = [(a3, self.line3d), (a3, self.shadow_a), (a3, self.shadow_c), (a3, self.endm3d),
                         (a3, self.force3d), (at, self.line_top), (at, self.time_txt), (at, self.force_top),
                         (ay, self.cur_y), (av, self.dot_v), (av, self.cur_v), (avi, self.dot_i)
                         ] + [(at, d) for d in self.dots_top]
        for _, art in self.animated:
            art.set_animated(True)
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, len(v.t) - 1)
        self.scrub.setValue(0)
        self.scrub.blockSignals(False)
        self.btn.setEnabled(True)
        near = ("close to a resonance" if v.off < 0.1 else "between resonances")
        self.readout.setText(
            f"Orbit point {v.orbit_point}  |  force bearing {v.ref_bearing:.1f} deg, travel bearing {v.v_bearing:.1f} deg "
            f"-> force is {abs(v.delta):.0f} deg {'clockwise' if v.delta >= 0 else 'anticlockwise'} of the travel direction: "
            f"x (along-track) x{abs(v.ca):.2f}, y (cross-track) x{abs(v.cl):.2f} of the amplitude\n"
            f"T = {v.T:.3g} N, wave speed {v.c0:.3g} m/s, f1 = {v.f1:.3g} Hz  |  drive = harmonic {v.n_harm:.1f} ({near})  |  "
            f"peak displacement = {v.y_max * sc:.3g} {uname} "
            f"(x along-track {v.y_max * sc * abs(v.ca):.3g}, y cross-track {v.y_max * sc * abs(v.cl):.3g})\n"
            + ("Oscillating part of the force only (the mean force, which drives the slow drift / libration, is removed; "
               "'set mean_force yes' includes it)." if v.mean_removed else
               "Mean force included: the tether drifts as well as vibrates.")
            + "\nForce arrow: green = positive drive current, red = negative (flips 180 deg with the current).")
        self.show_frame(0)
        self.play()


# ----------------------------------------------------------------------------
# I-V curves: the sweep at each orbit point
# ----------------------------------------------------------------------------
def export_iv_curves(r, points=None, out_dir=IV_EXPORT_DIR):
    """Write the I-V curves to CSV: one file per orbit point holding only the applied bias and the
    resulting endpoint current (before the preamp model). points = None exports every orbit point
    (and clears older iv_curve_point_*.csv files first); otherwise only the listed 0-based points.
    Returns the list of files written."""
    os.makedirs(out_dir, exist_ok=True)
    if points is None:
        points = range(len(r.t_min))
        for old in glob.glob(os.path.join(out_dir, "iv_curve_point_*.csv")):
            os.remove(old)
    paths = []
    for i in points:
        if not np.isfinite(r.iv_Iend[i]).all():
            continue                                       # no sweep here (zero motional EMF)
        name = f"iv_curve_point_{i + 1:05d}_{r.times[i]:%Y-%m-%d_%H-%M-%S}.csv"
        path = os.path.join(out_dir, name)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["V_bias (V)", "I_endpoint (A)"])
            for v, cur in zip(r.V_bias, r.iv_Iend[i]):
                w.writerow([v, cur])
        paths.append(path)
    return paths


def iv_position_rows(r, i):
    e = r.env
    V = r.V_bias
    return [
        ("Orbit point", f"{i + 1} / {len(r.t_min)}"),
        ("Time (UTC)", f"{r.times[i]:%Y-%m-%d %H:%M:%S}"),
        ("Latitude (deg)", f"{e['lat'][i]:.3f}"),
        ("Longitude (deg)", f"{e['lon'][i]:.3f}"),
        ("Altitude (km)", f"{e['alt_km'][i]:.2f}"),
        ("Orbital speed (m/s)", f"{e['speed'][i]:.1f}"),
        ("Motional EMF (V)", f"{e['V_emf'][i]:.3f}"),
        ("|B| (nT)", f"{e['Bmag'][i]:.0f}"),
        ("Bias sweep", f"{V[0]:+g} to {V[-1]:+g} V, {len(V)} points"),
    ]


def draw_iv_figure(fig, r, i, j):
    """The selected sweep, and every sweep over the orbit coloured by time."""
    fig.clear()
    V = r.V_bias
    n = len(r.t_min)
    t = r.t_min
    I_mA, Iend_mA = r.iv_I * 1e3, r.iv_Iend * 1e3
    lo, hi = (x * 1e3 for x in r.iv_limits)
    tol = SAT_TOL * (hi - lo)
    gs = fig.add_gridspec(2, 1)

    # ---- selected sweep ----
    ax = fig.add_subplot(gs[0, 0])
    style_axes(ax)
    row = I_mA[i]
    if np.isfinite(row).all():
        valid = (row > lo + tol) & (row < hi - tol)
        ax.plot(V, Iend_mA[i], ":", color=MUTED, lw=1.2, label="model current at tether end (before preamp)")
        ax.plot(V, row, "-", color=GRID, lw=1.2)
        ax.plot(V[valid], row[valid], "o", color=ACCENT, ms=4, label="measured")
        if (~valid).any():
            ax.plot(V[~valid], row[~valid], "x", color=RED, ms=6, label="clipped at preamp limit")
        ax.plot(V[j], row[j], "o", mfc="none", mec=ORANGE, ms=11, mew=1.6, label="selected bias (slider)")
        ax.axhline(0, color=GRID, lw=0.8)
        ax.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="upper left")
    else:
        ax.text(0.5, 0.5, "no sweep at this orbit point\n(zero motional EMF)", transform=ax.transAxes,
                ha="center", va="center", color=MUTED)
    ax.set_xlabel("V_bias (V)")
    ax.set_ylabel("measured current (mA)")
    rng = f"preamp range {lo:+.1f} to {hi:+.1f} mA" if r.iv_clipped else "no preamp clipping"
    ax.set_title(f"I-V curve, orbit point {i + 1}  ({rng})", fontsize=10)

    # ---- every sweep, coloured by time ----
    ax2 = fig.add_subplot(gs[1, 0])
    style_axes(ax2)
    good = np.isfinite(I_mA).all(axis=1)
    if good.any():
        segs = np.stack([np.broadcast_to(V, I_mA.shape), I_mA], axis=-1)[good]
        cols = matplotlib.colormaps["viridis"](np.linspace(0.0, 1.0, max(n, 2)))[:n][good]
        ax2.add_collection(LineCollection(segs, colors=cols, linewidths=0.8, alpha=0.75))
        if good[i]:
            ax2.plot(V, I_mA[i], color="white", lw=2.0, label="selected orbit point")
            ax2.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="upper left")
        ymin, ymax = float(np.nanmin(I_mA[good])), float(np.nanmax(I_mA[good]))
        pad = 0.06 * (ymax - ymin if ymax > ymin else 1.0)
        ax2.set_xlim(float(V.min()), float(V.max()))
        ax2.set_ylim(ymin - pad, ymax + pad)
        sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(float(t[0]), float(max(t[-1], t[0] + 1e-9))),
                                          cmap="viridis")
        cb = fig.colorbar(sm, ax=ax2)
        cb.set_label("time (min)", color=TEXT)
        cb.ax.tick_params(colors=MUTED, labelsize=8)
    ax2.axhline(0, color=GRID, lw=0.8)
    ax2.set_xlabel("V_bias (V)")
    ax2.set_ylabel("measured current (mA)")
    ax2.set_title(f"All {int(good.sum())} sweeps", fontsize=10)


class IVTab(QtWidgets.QWidget):
    """The I-V sweep at the selected orbit point, all sweeps over the orbit, and the position data."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.fig = make_figure()
        self.canvas = FigureCanvas(self.fig)
        self.readout = QtWidgets.QLabel("")
        self.readout.setObjectName("readout")
        self.readout.setWordWrap(True)
        b_all = QtWidgets.QPushButton("Export IV curves (all points)")
        b_sel = QtWidgets.QPushButton("Export this point")
        b_all.clicked.connect(lambda: win.ivexport_clicked(False))
        b_sel.clicked.connect(lambda: win.ivexport_clicked(True))
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(b_all)
        bar.addWidget(b_sel)
        bar.addWidget(NavToolbar(self.canvas, self), 1)
        self.pos_table = QtWidgets.QTableWidget(0, 2)
        self.pos_table.setHorizontalHeaderLabels(["Position / sweep", "Value"])
        self.pos_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.pos_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.pos_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.canvas)
        split.addWidget(self.pos_table)
        split.setSizes([560, 230])
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.readout)
        lay.addLayout(bar)
        lay.addWidget(split, 1)

    def draw(self):
        r = self.win.results
        self.pos_table.setRowCount(0)
        if r is None or not hasattr(r, "iv_I"):
            self.fig.clear()
            self.fig.text(0.5, 0.5, "No results yet.\nPress Run (or type 'run').", ha="center", va="center",
                          color=MUTED, fontsize=13)
            self.canvas.draw_idle()
            self.readout.setText("")
            return
        i, j = self.win.selector.values()
        draw_iv_figure(self.fig, r, i, j)
        self.canvas.draw_idle()

        rows = iv_position_rows(r, i)
        self.pos_table.setRowCount(len(rows))
        for k, (a, b) in enumerate(rows):
            self.pos_table.setItem(k, 0, QtWidgets.QTableWidgetItem(a))
            it = QtWidgets.QTableWidgetItem(b)
            it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self.pos_table.setItem(k, 1, it)

        e = r.env
        self.readout.setText(
            f"Orbit point {i + 1}/{len(r.t_min)}  |  {r.times[i]:%Y-%m-%d %H:%M:%S} UTC  |  "
            f"lat {e['lat'][i]:.2f}, lon {e['lon'][i]:.2f}, altitude {e['alt_km'][i]:.1f} km  |  "
            f"V_bias = {r.V_bias[j]:+.2f} V")


class CurrentProfileTab(QtWidgets.QWidget):
    """The current along the tether that the force model uses, at the selected orbit point and bias."""
    COLS = ["Point", "s (m)", "Current used (A)", "Force per metre (N/m)"]

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.cache = None                      # (results id, orbit point) -> sweep of profiles
        self.fig = make_figure()
        self.canvas = FigureCanvas(self.fig)
        self.readout = QtWidgets.QLabel("")
        self.readout.setObjectName("readout")
        self.readout.setWordWrap(True)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.note = QtWidgets.QLabel(
            "The force at each point is |current| x B_perp (the field component perpendicular to the tether), so "
            "the force profile has the shape of this current. The model's current is zero at s = 0 and builds up "
            "to the endpoint current at s = L. Positive = the direction the motional EMF drives current.")
        self.note.setStyleSheet(f"color:{MUTED}; font-size:8pt;")
        self.note.setWordWrap(True)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.canvas)
        split.addWidget(self.table)
        split.setSizes([520, 220])
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.readout)
        lay.addWidget(NavToolbar(self.canvas, self))
        lay.addWidget(split, 1)
        lay.addWidget(self.note)

    def sweep(self, r, i):
        key = (id(r), i)
        if self.cache is None or self.cache[0] != key:
            self.cache = (key, tether_current_profiles(r, i))
        return self.cache[1]

    def draw(self):
        r = self.win.results
        self.fig.clear()
        self.table.setRowCount(0)
        if r is None:
            self.readout.setText("")
            self.fig.text(0.5, 0.5, "No results yet.\nPress Run (or type 'run').", ha="center", va="center",
                          color=MUTED, fontsize=13)
            self.canvas.draw_idle()
            return
        i, j = self.win.selector.values()
        data = self.sweep(r, i)
        if data is None:
            self.readout.setText("")
            self.fig.text(0.5, 0.5, "No current at this orbit point\n(zero motional EMF).", ha="center",
                          va="center", color=MUTED, fontsize=13)
            self.canvas.draw_idle()
            return
        s, I, I_end = data
        V = r.V_bias
        Vb = V[j]
        mA = 1e3
        L = r.p.length
        I_pts = np.interp(r.s, s, I[j])                   # what lorentz_force interpolates onto the force points
        model = ("current profile from oml_tether_current" if ATTENUATE_CURRENT
                 else "uniform current equal to the endpoint current (ATTENUATE_CURRENT = False)")

        ax1 = self.fig.add_subplot(1, 2, 1)
        ax2 = self.fig.add_subplot(1, 2, 2)
        for ax in (ax1, ax2):
            style_axes(ax)

        # ---- current along the tether at the selected bias ----
        ax1.plot(s, I[j] * mA, "-", color=ACCENT, lw=1.8, label="current along the tether")
        ax1.plot(r.s, I_pts * mA, "o", color=ORANGE, ms=5, label=f"at the {len(r.s)} force points")
        ax1.plot([s[-1]], [I_end[j] * mA], "s", color=GREEN, ms=7, label="endpoint current")
        ax1.axhline(0, color=GRID, lw=0.8)
        ax1.set_xlabel("position along tether s (m)")
        ax1.set_ylabel("current (mA)")
        ax1.set_title(f"Current along the tether, V_bias = {Vb:+.1f} V", fontsize=10)
        ax1.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="best")

        # ---- current against bias at three positions ----
        for frac, col in ((0.0, MUTED), (0.5, GREEN), (1.0, ACCENT)):
            k = int(round(frac * (len(s) - 1)))
            ax2.plot(V, I[:, k] * mA, color=col, lw=1.4, label=f"s = {s[k]:.3g} m")
        ax2.axvline(Vb, color=ORANGE, lw=0.8)
        ax2.axhline(0, color=GRID, lw=0.8)
        ax2.set_xlabel("V_bias (V)")
        ax2.set_ylabel("current (mA)")
        ax2.set_title("Current against bias at the ends and middle", fontsize=10)
        ax2.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

        self.canvas.draw_idle()

        # ---- table: the currents the force model used ----
        self.table.setRowCount(len(r.s))
        for k in range(len(r.s)):
            vals = [f"P{k + 1}", f"{r.s[k]:.2f}", f"{I_pts[k]:+.4e}", f"{r.f_mag[i, j, k]:.4e}"]
            for c, text in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignCenter)
                self.table.setItem(k, c, item)

        self.readout.setText(
            f"Orbit point {i + 1}/{len(r.t_min)}  |  {r.times[i]:%Y-%m-%d %H:%M:%S}  |  V_bias = {Vb:+.2f} V  |  "
            f"motional EMF = {r.env['V_emf'][i]:+.3f} V\n"
            f"Model: {model}\n"
            f"Current at s = 0: {I[j, 0]:+.3e} A   at s = L ({L:g} m): {I[j, -1]:+.3e} A   endpoint: {I_end[j]:+.3e} A   "
            f"peak |current|: {np.max(np.abs(I[j])):.3e} A")


class AdcsTorqueTab(QtWidgets.QWidget):
    """Display tether-induced torque and the opposite ADCS restoring torque."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.cache = None
        self.fig = make_figure()
        self.canvas = FigureCanvas(self.fig)

        self.readout = QtWidgets.QLabel("")
        self.readout.setObjectName("readout")
        self.readout.setWordWrap(True)

        self.note = QtWidgets.QLabel(
            "The tether is hinged at the satellite attachment point. Its force per metre is resolved into "
            "x (along-track) and y (cross-track, + left), then integrated along the tether. For an attachment "
            "below the centre of mass, the induced torque is roll = +attach_offset * Fy and "
            "pitch = -attach_offset * Fx. The ADCS restoring torque is equal and opposite."
        )
        self.note.setStyleSheet(f"color:{MUTED}; font-size:8pt;")
        self.note.setWordWrap(True)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.readout)
        lay.addWidget(NavToolbar(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.note)

    def torque(self, r):
        end = TETHER_SATELLITE_END
        offset = self.win.params.attach_offset
        key = (id(r), offset, end)
        if self.cache is None or self.cache[0] != key:
            self.cache = (
                key,
                adcs_restoring_torque(r, offset, end),
            )
        return self.cache[1]

    def draw(self):
        r = self.win.results
        self.fig.clear()

        if r is None:
            self.readout.setText("")
            self.fig.text(
                0.5,
                0.5,
                "No results yet.\nPress Run (or type 'run').",
                ha="center",
                va="center",
                color=MUTED,
                fontsize=13,
            )
            self.canvas.draw_idle()
            return

        # Use the current slider values on every redraw.
        i, j = self.win.selector.values()
        T = self.torque(r)
        V, t = r.V_bias, r.t_min
        mN = 1e3  # N m -> mN m

        gs = self.fig.add_gridspec(2, 2)
        ax_bias = self.fig.add_subplot(gs[0, 0])
        ax_time = self.fig.add_subplot(gs[0, 1])
        ax_points = self.fig.add_subplot(gs[1, :])
        for ax in (ax_bias, ax_time, ax_points):
            style_axes(ax)

        # Bias sweep at the selected orbit point; mark the selected bias.
        ax_bias.plot(V, T.tether_roll[i] * mN, color=ACCENT, label="induced roll")
        ax_bias.plot(V, T.tether_pitch[i] * mN, color=GREEN, label="induced pitch")
        ax_bias.plot(
            V,
            T.tether_mag[i] * mN,
            color=MUTED,
            ls="--",
            lw=1.0,
            label="induced torque magnitude",
        )
        ax_bias.axvline(V[j], color=ORANGE, lw=1.0, label=f"selected bias {V[j]:+.2f} V")
        ax_bias.plot(V[j], T.tether_roll[i, j] * mN, "o", color=ACCENT, ms=6)
        ax_bias.plot(V[j], T.tether_pitch[i, j] * mN, "o", color=GREEN, ms=6)
        ax_bias.axhline(0, color=GRID, lw=0.8)
        ax_bias.set_xlabel("V_bias (V)")
        ax_bias.set_ylabel("tether-induced torque (mN m)")
        ax_bias.set_title(f"Bias sweep at selected orbit point {i + 1}")
        ax_bias.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

        # Orbit history at the selected bias; mark the selected orbit point.
        ax_time.plot(t, T.tether_roll[:, j] * mN, color=ACCENT, label="induced roll")
        ax_time.plot(t, T.tether_pitch[:, j] * mN, color=GREEN, label="induced pitch")
        ax_time.axvline(t[i], color=ORANGE, lw=1.0, label=f"selected time {t[i]:.2f} min")
        ax_time.plot(t[i], T.tether_roll[i, j] * mN, "o", color=ACCENT, ms=6)
        ax_time.plot(t[i], T.tether_pitch[i, j] * mN, "o", color=GREEN, ms=6)
        ax_time.axhline(0, color=GRID, lw=0.8)
        ax_time.set_xlabel("time (min)")
        ax_time.set_ylabel("tether-induced torque (mN m)")
        ax_time.set_title(f"Orbit history at selected bias {V[j]:+.2f} V")
        ax_time.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

        # Force-point contributions for the exact selected orbit point and bias.
        n_points = len(r.s)
        width = 0.36 * r.p.length / n_points
        roll_contrib = T.attach_offset * T.w_net * T.qy[i, j] * mN
        pitch_contrib = -T.attach_offset * T.w_net * T.qx[i, j] * mN

        ax_points.bar(
            r.s - width / 2,
            roll_contrib,
            width=width,
            color=ACCENT,
            label="induced roll contribution",
        )
        ax_points.bar(
            r.s + width / 2,
            pitch_contrib,
            width=width,
            color=GREEN,
            label="induced pitch contribution",
        )
        ax_points.axhline(0, color=GRID, lw=0.8)
        ax_points.set_xlabel("position along tether s (m)")
        ax_points.set_ylabel("torque contribution (mN m)")
        ax_points.set_title(
            f"Contributions at orbit point {i + 1}, V_bias = {V[j]:+.2f} V "
            f"(roll {T.tether_roll[i, j] * mN:+.3g}, "
            f"pitch {T.tether_pitch[i, j] * mN:+.3g} mN m)"
        )
        ax_points.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

        self.readout.setText(
            f"Orbit point {i + 1}/{len(t)}  |  time = {t[i]:.2f} min  |  "
            f"V_bias = {V[j]:+.2f} V  |  attachment offset = {T.attach_offset:g} m\n"
            f"Tether-induced torque: roll = {T.tether_roll[i, j]:+.4e} N m, "
            f"pitch = {T.tether_pitch[i, j]:+.4e} N m, "
            f"magnitude = {T.tether_mag[i, j]:.4e} N m  |  "
            f"ADCS restoring torque: roll = {T.roll[i, j]:+.4e} N m, "
            f"pitch = {T.pitch[i, j]:+.4e} N m"
        )

        self.canvas.draw_idle()


class PositionsTab(QtWidgets.QWidget):
    COLS = ["Point", "s from satellite (m)", "Altitude (km)", "Force (N/m)", "Bearing (deg from N)"]

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.fig = make_figure()
        self.canvas = FigureCanvas(self.fig)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.note = QtWidgets.QLabel(
            "The tether is treated as hanging on the local vertical, hinged at the satellite. "
            "Force per metre is resolved into x (along-track) and y (cross-track, + left), then "
            "integrated along the tether. The net force acts at the attachment point below the "
            "centre of mass. With the existing sign convention, roll = -attach_offset * Fy and "
            "pitch = -attach_offset * Fx; yaw is zero. Force components between force points are "
            "reconstructed using spline integration.")
        self.note.setStyleSheet(f"color:{MUTED}; font-size:8pt;")
        self.note.setWordWrap(True)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.canvas)
        split.addWidget(self.table)
        split.setSizes([450, 250])
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(split, 1)
        lay.addWidget(self.note)

    def draw(self):
        r = self.win.results
        self.fig.clear()
        self.table.setRowCount(0)
        if r is None:
            self.fig.text(0.5, 0.5, "No results yet.", ha="center", va="center", color=MUTED, fontsize=13)
            self.canvas.draw_idle()
            return
        i, j = self.win.selector.values()
        env = r.env
        alt_pts = env["alt_km"][i] - r.s / 1000.0

        # Ground track
        ax1 = self.fig.add_subplot(1, 2, 1)
        style_axes(ax1)
        sc = ax1.scatter(env["lon"], env["lat"], c=r.t_min, cmap="viridis", s=14)
        ax1.plot(env["lon"][i], env["lat"][i], "*", color=ORANGE, ms=16, zorder=5)
        ax1.set_xlabel("longitude (deg)")
        ax1.set_ylabel("latitude (deg)")
        ax1.set_title("Orbit position (ground track)")
        cb = self.fig.colorbar(sc, ax=ax1)
        cb.set_label("time (min)", color=TEXT)
        cb.ax.tick_params(colors=MUTED, labelsize=8)

        # Tether schematic
        ax2 = self.fig.add_subplot(1, 2, 2)
        style_axes(ax2)
        top = env["alt_km"][i]
        bottom = top - r.p.length / 1000.0
        ax2.plot([0, 0], [top, bottom], color=MUTED, lw=1.5, zorder=1)
        fmax = np.nanmax(r.f_mag[i, j]) if np.isfinite(r.f_mag[i, j]).any() else 0
        sizes = 40 + 160 * (r.f_mag[i, j] / fmax if fmax > 0 else np.zeros_like(r.s))
        ax2.scatter(np.zeros_like(alt_pts), alt_pts, s=sizes, color=ACCENT, zorder=3)
        for k in range(len(r.s)):
            ax2.annotate(f"P{k + 1}  {r.f_mag[i, j, k]:.2e} N/m", (0, alt_pts[k]),
                         xytext=(14, 0), textcoords="offset points",
                         va="center", color=TEXT, fontsize=8)
        ax2.plot(0, top, "s", color=GREEN, ms=11, zorder=4)
        ax2.plot(0, bottom, "o", color=RED, ms=9, zorder=4)
        ax2.annotate("satellite", (0, top), xytext=(-14, 0), textcoords="offset points",
                     ha="right", va="center", color=GREEN, fontsize=8)
        ax2.annotate("end mass", (0, bottom), xytext=(-14, 0), textcoords="offset points",
                     ha="right", va="center", color=RED, fontsize=8)
        pad = 0.08 * (top - bottom)
        ax2.set_ylim(bottom - pad, top + pad)
        ax2.set_xlim(-1, 1.6)
        ax2.set_xticks([])
        ax2.set_ylabel("altitude (km)")
        ax2.set_title(f"Tether points (orbit pt {i + 1}, V_bias = {r.V_bias[j]:+.1f} V)")
        self.canvas.draw_idle()

        # Table
        self.table.setRowCount(len(r.s))
        for k in range(len(r.s)):
            vals = [f"P{k + 1}", f"{r.s[k]:.2f}", f"{alt_pts[k]:.4f}",
                    f"{r.f_mag[i, j, k]:.4e}",
                    "-" if np.isnan(r.f_dir[i, j, k]) else f"{r.f_dir[i, j, k]:.2f}"]
            for c, v in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(v)
                item.setTextAlignment(QtCore.Qt.AlignCenter)
                self.table.setItem(k, c, item)


class EnvironmentTab(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.fig = make_figure()
        self.canvas = FigureCanvas(self.fig)
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Variable", "Value"])
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setMaximumWidth(380)
        lay = QtWidgets.QHBoxLayout(self)
        lay.addWidget(self.table)
        lay.addWidget(self.canvas, 1)

    def draw(self):
        r = self.win.results
        self.fig.clear()
        self.table.setRowCount(0)
        if r is None:
            self.fig.text(0.5, 0.5, "No results yet.", ha="center", va="center", color=MUTED, fontsize=13)
            self.canvas.draw_idle()
            return
        i, _ = self.win.selector.values()
        e, t = r.env, r.t_min

        def panel(n, title, ylabel):
            ax = self.fig.add_subplot(3, 2, n)
            style_axes(ax)
            ax.set_title(title, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.axvline(t[i], color=ORANGE, lw=0.8)
            if n >= 5:
                ax.set_xlabel("time (min)", fontsize=8)
            return ax

        ax = panel(1, "Electron density", "n_e (m^-3)")
        ax.semilogy(t, e["ne"], color=ACCENT)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax = panel(2, "Plasma temperatures", "K")
        ax.plot(t, e["Te"], color=ORANGE, label="Te")
        if np.isfinite(e["Ti"]).any():
            ax.plot(t, e["Ti"], color=GREEN, label="Ti")
        ax.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
        ax = panel(3, "Magnetic field (WMM)", "nT")
        for key, col in (("Bn", ACCENT), ("Be", ORANGE), ("Bd", GREEN)):
            ax.plot(t, e[key], color=col, lw=1, label=key)
        ax.plot(t, e["Bmag"], color=TEXT, lw=1.5, label="|B|")
        ax.legend(fontsize=7, ncol=4, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
        ax = panel(4, "Motional EMF and floating potential", "V")
        ax.plot(t, e["V_emf"], color=ACCENT, label="V_emf")
        ax.plot(t, e["V_float"], color=ORANGE, label="V_float")
        ax.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
        ax = panel(5, "Altitude", "km")
        ax.plot(t, e["alt_km"], color=GREEN)
        ax = panel(6, "Orbital speed", "m/s")
        ax.plot(t, e["speed"], color=ACCENT)

        rows = [
            ("Time (UTC)", f"{r.times[i]:%Y-%m-%d %H:%M:%S}"),
            ("Latitude (deg)", f"{e['lat'][i]:.3f}"), ("Longitude (deg)", f"{e['lon'][i]:.3f}"),
            ("Altitude (km)", f"{e['alt_km'][i]:.2f}"), ("Orbital speed (m/s)", f"{e['speed'][i]:.1f}"),
            ("Electron density (m^-3)", f"{e['ne'][i]:.3e}"), ("Te (K)", f"{e['Te'][i]:.0f}"),
            ("Ti (K)", f"{e['Ti'][i]:.0f}"),
            ("B north (nT)", f"{e['Bn'][i]:.0f}"), ("B east (nT)", f"{e['Be'][i]:.0f}"),
            ("B down (nT)", f"{e['Bd'][i]:.0f}"), ("|B| (nT)", f"{e['Bmag'][i]:.0f}"),
            ("Motional EMF (V)", f"{e['V_emf'][i]:.3f}"), ("Floating potential (V)", f"{e['V_float'][i]:.3f}"),
        ]
        self.table.setRowCount(len(rows))
        for k, (a, b) in enumerate(rows):
            self.table.setItem(k, 0, QtWidgets.QTableWidgetItem(a))
            it = QtWidgets.QTableWidgetItem(b)
            it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self.table.setItem(k, 1, it)
        self.canvas.draw_idle()


# ----------------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------------
HELP = """\
Commands
  setup                 guided prompts for the main inputs (Enter keeps the default)
  show                  list the current inputs
  set <name> <value>    change one input, e.g.  set length 250
  props                 gravity-gradient tension and natural frequencies
  run                   run the simulation (can take a while)
  profile               show the current along the tether used for the force model (selected point and bias)
  torque                show the ADCS restoring torque needed to hold the tether on the vertical (selected point and bias)
  iv                    open the IV curves tab and print the position data for the selected point
  ivexport [selected]   write the IV curves (applied bias and endpoint current only) to CSV,
                        one file per orbit point in data_handling_tether/iv_curves
                        (or just the selected orbit point)
  animate               animate the vibrating tether at the selected orbit point
  play / pause          control the animation   (speed <x> sets playback speed)
  point <n>             select orbit point n          (or use the sliders)
  bias <V>              select the bias nearest to V volts
  table                 force table for the selected point and bias
  summary               headline results for the whole run, including the mean force per metre at the
                        end-mass end of the tether for each bias (averaged over the orbit)
  export                write the force results to CSV
  clear / help / quit

Input names
  length diameter sat_mass end_mass material density youngs
  duration_h step_s prop_s lookup_s vmin vmax vsteps points
  (prop_s = orbit propagation step; if larger than step_s the orbit is propagated at prop_s and
  interpolated onto the step_s grid, which makes small step_s values much cheaper.)
  (lookup_s = seconds between IRI/WMM lookups; values in between are interpolated. Set it equal to
  step_s for a lookup at every orbit point.)
  Animation inputs: damping (ratio), anim_sweeps (number of orbit steps to simulate),
  waveform (sawtooth/triangle/sine), mean_force (yes/no). One full bias sweep from vmin to
  vmax is applied during each orbit time step (step_s), so the sweep frequency is 1 / step_s.
  Animation axes: x = along-track (+ = travel), y = cross-track (+ = left of travel), z = up.
  The force arrow flips direction (green/red) with the sign of the driving current.
  ADCS input: attach_offset (how far below the satellite centre of mass the tether is attached, m)
  (material: aluminium, copper, or other -> then set density and youngs)
"""


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tether Mechanics Console")
        self.resize(1500, 880)
        self.params = Params()
        self.results = None
        self.worker = None
        self.wizard = None

        self.cache = None
        self.console = Console()
        self.panel = ParamsPanel(self)
        self.selector = Selector()
        self.forces = ForcesTab(self)
        self.positions = PositionsTab(self)
        self.environment = EnvironmentTab(self)
        self.iv = IVTab(self)
        self.profile = CurrentProfileTab(self)
        self.adcs = AdcsTorqueTab(self)
        self.animation = AnimationTab(self)
        self.vib_worker = None
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.forces, "Forces")
        self.tabs.addTab(self.profile, "Current profile")
        self.tabs.addTab(self.adcs, "ADCS torque")
        self.tabs.addTab(self.iv, "IV curves")
        self.tabs.addTab(self.animation, "Animation")
        self.tabs.addTab(self.positions, "Positions")
        self.tabs.addTab(self.environment, "Environment")

        split = QtWidgets.QSplitter()
        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        rlay.setContentsMargins(4, 4, 4, 4)
        rlay.addWidget(self.selector)
        rlay.addWidget(self.tabs, 1)
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(self.panel)
        left.addWidget(self.console)
        left.setSizes([470, 380])
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([500, 1000])
        self.setCentralWidget(split)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(260)
        self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("Ready")

        self.console.submitted.connect(self.handle)
        self.selector.changed.connect(self.refresh)
        self.tabs.currentChanged.connect(lambda _: self.refresh())

        self.console.write("TETHER MECHANICS CONSOLE", ACCENT)
        self.console.write("Lorentz-force explorer for an electrodynamic tether.")
        self.console.write("Type 'setup' to enter inputs, or 'run' to use the defaults. 'help' lists commands.\n", MUTED)
        self.refresh()
        self.update_stale()
        self.console.inp.setFocus()

    # ---- drawing ----
    def refresh(self):
        i, j = self.selector.values()
        if self.results is not None:
            r = self.results
            self.selector.pt_label.setText(f"orbit point: {i + 1}/{len(r.t_min)}   t = {r.t_min[i]:.1f} min")
            self.selector.bias_label.setText(f"V_bias: {r.V_bias[j]:+.2f} V")
        self.tabs.currentWidget().draw()

    # ---- command handling ----
    def handle(self, line):
        self.console.echo(line)
        try:
            self._handle(line)
        finally:
            self.panel.refresh()
            self.update_stale()

    def set_param(self, key, text):
        """Apply an edit made in the inputs panel."""
        try:
            self.console.write(apply_param(self.params, key, text), GREEN)
        except ValueError as e:
            self.console.write(f"Error: {e}", RED)
            self.panel.refresh()
            self.panel.mark_bad(key)
        else:
            self.panel.refresh()
        self.update_stale()

    RUN_FIELDS = ("length", "diameter", "sat_mass", "end_mass", "material", "density", "youngs",
                  "duration_h", "step_s", "prop_s", "lookup_s", "vmin", "vmax", "vsteps", "points")

    def update_stale(self):
        if self.results is None:
            self.panel.set_stale("No results yet. Press Run (or type 'run').")
            return
        rp = self.results.p
        changed = [k for k in self.RUN_FIELDS if getattr(rp, k) != getattr(self.params, k)]
        if changed:
            self.panel.set_stale("Inputs changed since the last Run: the Forces, Positions and Environment "
                                 "tabs show the old results. Press Run to update (fast unless duration or "
                                 "time step changed). Animate always uses the current inputs.")
        else:
            self.panel.set_stale("")

    # ---- button handlers (errors go to the console, like typed commands) ----
    def _safe(self, fn):
        try:
            fn()
        except ValueError as e:
            self.console.write(f"Error: {e}", RED)

    def run_clicked(self):
        self.console.echo("run")
        self._safe(self.cmd_run)

    def animate_clicked(self):
        self.console.echo("animate")
        self._safe(self.cmd_animate)

    def props_clicked(self):
        self.console.echo("props")
        self._safe(self.cmd_props)

    def ivexport_clicked(self, selected):
        self.console.echo("ivexport selected" if selected else "ivexport")
        self._safe(lambda: self.cmd_ivexport(["selected"] if selected else []))

    def _handle(self, line):
        if self.wizard is not None:
            self.wizard_input(line.strip())
            return
        try:
            parts = shlex.split(line)
        except ValueError as e:
            self.console.write(f"Parse error: {e}", RED)
            return
        if not parts:
            return
        cmd, args = parts[0].lower(), parts[1:]
        table = {
            "help": lambda a: self.console.write(HELP, MUTED),
            "?": lambda a: self.console.write(HELP, MUTED),
            "show": lambda a: self.cmd_show(),
            "params": lambda a: self.cmd_show(),
            "set": self.cmd_set,
            "setup": lambda a: self.start_wizard(),
            "props": lambda a: self.cmd_props(),
            "run": lambda a: self.cmd_run(),
            "iv": lambda a: self.cmd_iv(),
            "profile": lambda a: self.cmd_profile(),
            "torque": lambda a: self.cmd_torque(),
            "ivexport": self.cmd_ivexport,
            "animate": lambda a: self.cmd_animate(),
            "play": lambda a: self.animation.play(),
            "pause": lambda a: self.animation.pause(),
            "speed": self.cmd_speed,
            "point": self.cmd_point,
            "bias": self.cmd_bias,
            "table": lambda a: self.cmd_table(),
            "summary": lambda a: self.cmd_summary(),
            "export": lambda a: self.cmd_export(),
            "clear": lambda a: self.console.clear(),
            "quit": lambda a: self.close(),
            "exit": lambda a: self.close(),
        }
        fn = table.get(cmd)
        if fn is None:
            self.console.write(f"Unknown command '{cmd}'. Type 'help'.", RED)
            return
        try:
            fn(args)
        except ValueError as e:
            self.console.write(f"Error: {e}", RED)

    def cmd_show(self):
        p = self.params
        self.console.write("Current inputs")
        for key, (label, unit, _, _) in PARAM_INFO.items():
            val = getattr(p, key)
            vs = val if isinstance(val, str) else f"{val:g}"
            self.console.write(f"  {key:<11} {label:<24} {vs} {unit}")

    def cmd_set(self, args):
        if len(args) != 2:
            raise ValueError("usage: set <name> <value>")
        self.console.write(apply_param(self.params, args[0].lower(), args[1]), GREEN)

    # ---- guided setup ----
    def start_wizard(self):
        self.wizard = list(SETUP_ORDER)
        self.console.write("Setup: press Enter to keep the value shown, or type 'q' to stop.", MUTED)
        self.ask_next()

    def ask_next(self):
        if not self.wizard:
            self.wizard = None
            self.console.set_prompt(">")
            self.console.write("Setup complete. Type 'run' to simulate, or 'show' to review.", GREEN)
            return
        key = self.wizard[0]
        label, unit, _, _ = PARAM_INFO[key]
        val = getattr(self.params, key)
        vs = val if isinstance(val, str) else f"{val:g}"
        self.console.write(f"{label} ({unit}) [{vs}]" if unit else f"{label} [{vs}]", ACCENT)
        self.console.set_prompt("?")

    def wizard_input(self, text):
        if text.lower() == "q":
            self.wizard = None
            self.console.set_prompt(">")
            self.console.write("Setup stopped.", MUTED)
            return
        key = self.wizard[0]
        if text:
            try:
                self.console.write(apply_param(self.params, key, text), GREEN)
                if key == "material" and self.params.material not in MATERIALS:
                    self.wizard[1:1] = ["density", "youngs"]
            except ValueError as e:
                self.console.write(f"Error: {e}  (try again)", RED)
                return
        self.wizard.pop(0)
        self.ask_next()

    # ---- physics helpers ----
    def cmd_props(self):
        p = self.params
        m = tether_modal_analysis(p.sat_mass, p.end_mass, p.length, p.diameter / 2.0,
                                  p.density, p.youngs, INIT_ORBIT[0], n_modes=5)
        c = self.console
        c.write(f"Tether: {p.material}, {p.length:g} m, {p.diameter * 1e3:g} mm diameter")
        c.write(f"  linear density mu      = {m['mu_kg_m']:.4g} kg/m")
        c.write(f"  gravity-gradient T     = {m['tension_N']:.4g} N")
        c.write(f"  transverse wave speed  = {m['wave_speed_mps']:.4g} m/s")
        c.write(f"  transverse f1          = {m['f_transverse_Hz'][0]:.4g} Hz  (f_n = n * f1)")
        c.write(f"  longitudinal f         = {m['f_longitudinal_Hz']:.4g} Hz")

    def cmd_run(self):
        if self.worker is not None and self.worker.isRunning():
            raise ValueError("a simulation is already running")
        p = self.params
        if p.vmin >= p.vmax:
            raise ValueError("vmin must be less than vmax")
        if p.step_s > p.duration_h * 3600:
            raise ValueError("time step is longer than the duration")
        self.console.write(f"Running: {p.length:g} m {p.material} tether, {p.sat_mass:g} kg satellite, "
                           f"{p.end_mass:g} kg end mass, {p.duration_h:g} h in {p.step_s:g} s steps, "
                           f"bias {p.vmin:g} to {p.vmax:g} V ({p.vsteps} pts)", MUTED)
        self.worker = Worker(replace(p), self.cache)
        self.worker.log.connect(lambda s: self.console.write(s, MUTED))
        self.worker.progress.connect(self.progress.setValue)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.statusBar().showMessage("Running simulation ...")
        self.worker.start()

    def on_failed(self, tb):
        self.progress.setVisible(False)
        self.statusBar().showMessage("Simulation failed")
        self.console.write("Simulation failed:\n" + tb, RED)

    def on_done(self, res):
        self.progress.setVisible(False)
        self.statusBar().showMessage("Done")
        self.results = res
        self.cache = res.cache
        self.update_stale()
        n_orb, n_v = len(res.t_min), len(res.V_bias)
        start_bias = int(np.nanargmax(np.abs(res.F_signed[0]))) if np.isfinite(res.F_signed[0]).any() else n_v - 1
        self.selector.configure(n_orb, n_v, 0, start_bias)
        self.console.write("Simulation finished.\n", GREEN)
        self.cmd_summary()
        self.refresh()

    def cmd_animate(self):
        self.need_results()
        if self.vib_worker is not None and self.vib_worker.isRunning():
            raise ValueError("an animation is already being computed")
        a = self.params
        if a.vmin >= a.vmax:
            raise ValueError("vmin must be less than vmax")
        i, _ = self.selector.values()
        self.console.write(f"Animating orbit point {i + 1}: {a.waveform} bias {a.vmin:g} to {a.vmax:g} V, one "
                           f"sweep per {a.step_s:g} s orbit step ({1.0 / a.step_s:.4g} Hz), {a.anim_sweeps} sweeps "
                           f"({a.anim_sweeps * a.step_s:g} s), damping ratio {a.damping:g}", MUTED)
        self.vib_worker = VibWorker(self.results, i, replace(a))
        self.vib_worker.log.connect(lambda s: self.console.write(s, MUTED))
        self.vib_worker.progress.connect(self.progress.setValue)
        self.vib_worker.done.connect(self.on_vib_done)
        self.vib_worker.failed.connect(self.on_failed)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.statusBar().showMessage("Computing vibration ...")
        self.vib_worker.start()

    def on_vib_done(self, v):
        self.progress.setVisible(False)
        self.statusBar().showMessage("Done")
        c = self.console
        unit_scale, uname = pick_unit(v.y_max if v.y_max > 0 else 1e-12)
        c.write("Vibration computed.", GREEN)
        c.write(f"  peak displacement = {v.y_max * unit_scale:.4g} {uname}  "
                f"(x along-track {v.y_max * unit_scale * abs(v.ca):.4g}, y cross-track {v.y_max * unit_scale * abs(v.cl):.4g})")
        c.write(f"  force is {abs(v.delta):.0f} deg {'clockwise' if v.delta >= 0 else 'anticlockwise'} of the "
                f"travel direction (x x{abs(v.ca):.2f}, y x{abs(v.cl):.2f} of the amplitude)")
        pos = float(np.mean(v.drive_end >= 0))
        c.write(f"  driving current at the tether end is positive {100 * pos:.0f}% of the time "
                f"and negative {100 * (1 - pos):.0f}% (mean current at the end {v.I_mean_end * 1e3:+.3g} mA)")
        c.write(f"  drive frequency = {v.f_mod:g} Hz = harmonic {v.n_harm:.2f} of f1 = {v.f1:.4g} Hz "
                f"(nearest mode is {100 * v.off:.0f}% of f1 away)")
        c.write("  play / pause / speed <x> control playback, or use the controls under the animation.", MUTED)
        self.animation.set_data(v)
        self.tabs.setCurrentWidget(self.animation)

    def cmd_iv(self):
        self.need_results()
        self.tabs.setCurrentWidget(self.iv)
        r = self.results
        i, _ = self.selector.values()
        c = self.console
        c.write(f"I-V sweep at orbit point {i + 1} ({r.times[i]:%H:%M:%S})")
        for name, val in iv_position_rows(r, i):
            c.write(f"  {name:<22}{val}")

    def cmd_profile(self):
        """Print the current along the tether used for the force model, at the selected orbit point and bias."""
        self.need_results()
        self.tabs.setCurrentWidget(self.profile)
        r = self.results
        i, j = self.selector.values()
        data = tether_current_profiles(r, i, r.V_bias[j])
        if data is None:
            raise ValueError("no current at this orbit point (zero motional EMF).")
        s, I, I_end = data
        I_pts = np.interp(r.s, s, I[0])
        c = self.console
        c.write(f"Current along the tether, orbit point {i + 1}, V_bias = {r.V_bias[j]:+.2f} V "
                f"({'oml_tether_current profile' if ATTENUATE_CURRENT else 'uniform = endpoint current'})")
        c.write(f"  {'pt':<4}{'s (m)':>9}{'current (A)':>16}{'force (N/m)':>16}")
        for k in range(len(r.s)):
            c.write(f"  P{k + 1:<3}{r.s[k]:>9.2f}{I_pts[k]:>16.4e}{r.f_mag[i, j, k]:>16.4e}")
        c.write(f"  s = 0: {I[0, 0]:+.4e} A    s = L: {I[0, -1]:+.4e} A    endpoint: {I_end[0]:+.4e} A")

    def cmd_torque(self):
        """Print the ADCS restoring torque at the selected orbit point and bias."""
        self.need_results()
        self.tabs.setCurrentWidget(self.adcs)
        r = self.results
        i, j = self.selector.values()
        T = self.adcs.torque(r)
        for line in adcs_summary_lines(r, T, i, j):
            self.console.write(line)

    def cmd_ivexport(self, args):
        """Write the IV curves (applied bias, endpoint current) to CSV. 'selected' = current orbit point only."""
        self.need_results()
        if len(args) > 1 or (args and args[0].lower() not in ("selected", "sel", "this")):
            raise ValueError("usage: ivexport [selected]")
        if args:
            i, _ = self.selector.values()
            paths = export_iv_curves(self.results, points=[i])
        else:
            paths = export_iv_curves(self.results)
        if not paths:
            raise ValueError("no IV curves to export (no sweep data at these orbit points).")
        self.console.write(f"Wrote {len(paths)} IV curve file(s) to {os.path.dirname(paths[0])}"
                           + (f": {os.path.basename(paths[0])}" if len(paths) == 1 else ""), GREEN)

    def cmd_speed(self, args):
        if len(args) != 1:
            raise ValueError("usage: speed <multiplier>, e.g. speed 0.5")
        self.animation.set_speed(float(args[0]))

    # ---- selection ----
    def cmd_point(self, args):
        self.need_results()
        if len(args) != 1:
            raise ValueError("usage: point <n>")
        n = int(args[0])
        if not 1 <= n <= len(self.results.t_min):
            raise ValueError(f"point must be between 1 and {len(self.results.t_min)}")
        self.selector.set(pt=n - 1)
        self.refresh()
        self.cmd_table()

    def cmd_bias(self, args):
        self.need_results()
        if len(args) != 1:
            raise ValueError("usage: bias <volts>")
        j = int(np.argmin(np.abs(self.results.V_bias - float(args[0]))))
        self.selector.set(bias=j)
        self.refresh()
        self.cmd_table()

    def need_results(self):
        if self.results is None:
            raise ValueError("no results yet. Type 'run' first.")

    # ---- outputs ----
    def cmd_table(self):
        self.need_results()
        r = self.results
        i, j = self.selector.values()
        alt = r.env["alt_km"][i] - r.s / 1000.0
        c = self.console
        c.write(f"Orbit point {i + 1}, {r.times[i]:%H:%M:%S}, V_bias = {r.V_bias[j]:+.2f} V")
        c.write(f"  {'pt':<4}{'s (m)':>9}{'alt (km)':>11}{'force (N/m)':>14}{'bearing (deg)':>15}")
        for k in range(len(r.s)):
            d = r.f_dir[i, j, k]
            c.write(f"  P{k + 1:<3}{r.s[k]:>9.2f}{alt[k]:>11.4f}{r.f_mag[i, j, k]:>14.4e}"
                    f"{('-' if np.isnan(d) else f'{d:.2f}'):>15}")
        c.write(f"  total force = {r.F_total[i, j]:.4e} N at {r.F_bearing[i, j]:.2f} deg from true north")
    
    def cmd_summary(self):
        self.need_results()
        r = self.results
        c = self.console
        if not np.isfinite(r.F_total).any():
            c.write("No valid force data (zero EMF everywhere?).", RED)
            return
    
        flat = np.nanargmax(r.F_total)
        i, j = np.unravel_index(flat, r.F_total.shape)
        c.write("Summary")
        c.write(f"  orbit points x biases x tether points = {len(r.t_min)} x {len(r.V_bias)} x {len(r.s)}")
        c.write(f"  peak total force   = {r.F_total[i, j]:.4e} N "
                f"(orbit pt {i + 1}, V_bias = {r.V_bias[j]:+.1f} V, bearing {r.F_bearing[i, j]:.1f} deg)")
        c.write(f"  peak force per metre = {np.nanmax(r.f_mag):.4e} N/m")
        c.write(f"  motional EMF range = {np.nanmin(r.env['V_emf']):+.3f} to {np.nanmax(r.env['V_emf']):+.3f} V")
        c.write(f"  electron density   = {np.nanmin(r.env['ne']):.2e} to {np.nanmax(r.env['ne']):.2e} m^-3")
    
        fm = mean_force_per_metre(r)
        fm_len = np.mean(fm, axis=1)  # along tether, per orbit point
        good = np.isfinite(fm_len)
        if good.any():
            kp = int(np.nanargmax(np.abs(fm_len)))
            sel, _ = self.selector.values()
            c.write("  mean force per metre (averaged over the bias sweep, + = along the reference bearing):")
            c.write(f"    whole run          = {np.nanmean(fm_len):+.4e} N/m   "
                    f"(mean magnitude {np.nanmean(np.abs(fm_len)):.4e} N/m)")
            c.write(f"    peak orbit point   = {fm_len[kp]:+.4e} N/m at orbit pt {kp + 1}")
            if good[sel]:
                c.write(f"    selected point {sel + 1:<5} = {fm_len[sel]:+.4e} N/m   "
                        f"(s = {r.s[0]:.1f} m: {fm[sel, 0]:+.3e}, s = {r.s[-1]:.1f} m: {fm[sel, -1]:+.3e})")
                c.write(f"    mean total force   = {fm_len[sel] * r.p.length:+.4e} N over {r.p.length:g} m")
                data = tether_current_profiles(r, sel)
                if data is not None:
                    s_c, I_c, _ = data
                    trapz = getattr(np, "trapezoid", None) or np.trapz
                    I_bar = trapz(I_c, r.V_bias, axis=0) / (r.V_bias[-1] - r.V_bias[0])
                    pt = r.cache.pts[sel]
                    B_perp = np.hypot(_s(pt.Bn), _s(pt.Be)) * 1e-9
                    c.write(f"    at s = {s_c[-1]:g} m (tether end) = {B_perp * I_bar[-1]:+.4e} N/m   "
                            f"(at s = 0: {B_perp * I_bar[0]:+.3e})")
    
        # Average end-mass force per unit length over the bias sweep at each orbit
        # point, then report the orbit mean and its one-standard-deviation range.
        f_end = end_mass_force_per_metre(r)  # (n_orb, n_bias), signed N/m
        valid_bias_counts = np.isfinite(f_end).sum(axis=1)
        orbit_averaged_f_end = np.divide(
            np.nansum(f_end, axis=1),
            valid_bias_counts,
            out=np.full(len(r.t_min), np.nan),
            where=valid_bias_counts > 0,
        )
        valid_orbit_averages = orbit_averaged_f_end[np.isfinite(orbit_averaged_f_end)]
    
        if valid_orbit_averages.size:
            end_mean = float(np.mean(valid_orbit_averages))
            end_std = float(np.std(valid_orbit_averages))
            c.write(
                f"  end-mass force per unit length (bias-averaged at each orbit point): "
                f"{end_mean:+.4e} ± {end_std:.4e} N/m (mean ± 1σ)"
            )
            c.write(
                f"    1σ range = [{end_mean - end_std:+.4e}, "
                f"{end_mean + end_std:+.4e}] N/m "
                f"across {valid_orbit_averages.size} valid orbit points"
            )
        else:
            c.write("  No valid end-mass force-per-unit-length data.")
    

    def cmd_export(self):
        self.need_results()
        r = self.results
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        path = os.path.join(OUTPUT_DIR, EXPORT_CSV)
        header = ["Index", "Time", "V_bias"]
        for k, s in enumerate(r.s):
            header += [f"Force P{k + 1} (N/m) @ {s:.2f} m", f"Direction P{k + 1} (deg from true north)"]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i in range(len(r.t_min)):
                for j, v in enumerate(r.V_bias):
                    cols = []
                    for k in range(len(r.s)):
                        cols += [r.f_mag[i, j, k], r.f_dir[i, j, k]]
                    w.writerow([i + 1, f"{r.times[i]:%Y-%b-%d %H:%M:%S}", v, *cols])
        self.console.write(f"Wrote {path}", GREEN)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()