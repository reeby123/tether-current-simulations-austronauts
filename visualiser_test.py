#!/usr/bin/env python3
"""
Tether Mechanics Console
========================
A desktop application for exploring the Lorentz forces on an electrodynamic
tether. Type commands into the console on the left; results appear in the
console and in the tabs on the right:

    Forces       force per metre along the tether, total force vs bias / time
    Positions    where each force point sits (orbit position + tether schematic)
    Environment  plasma density/temperature, magnetic field, EMF along the orbit
    Deflection   3D animation of the tether being pushed in and out of the
                 orbital plane by those forces, accumulating along the orbit

Run it from the repo root (next to Tether_Data_Sim.py):

    python Tether_Visualiser.py

Typical use with the output of Tether_Data_Sim.py:

    > load                 (reads data_handling_tether/Tether_Force_Telemetry.csv)
    > play                 (animates the deflection)

Requires PyQt5 and matplotlib (plus the project's Physics package).
"""

import os
import io
import re
import sys
import csv
import html
import shlex
import time
import contextlib
import traceback
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.colors
import matplotlib.ticker
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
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
    FORCE_TELEMETRY_CSV, TETHER_PROPERTIES_CSV,
    lorentz_force, tether_modal_analysis,
)

# ----------------------------------------------------------------------------
# Fixed mission setup (same as Tether_Data_Sim.py / TetherSimMain.py)
# ----------------------------------------------------------------------------
INIT_ALT = 628e3
INIT_ORBIT = [Earth_Rad + INIT_ALT, 0, 97.9, 0, 0, 0]
INIT_TIME = datetime(2026, 1, 1, 0, 0, 0)
EXPORT_CSV = "Visualiser_Force_Export.csv"
CSV_TIME_FMT = "%Y-%b-%d %H:%M:%S"      # Time column written by Tether_Data_Sim.py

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
QPushButton {{ background: {PANEL}; border: 1px solid {GRID}; padding: 5px 14px; }}
QPushButton:hover {{ border: 1px solid {ACCENT}; }}
QComboBox {{ background: {PANEL}; border: 1px solid {GRID}; padding: 3px 8px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: {GRID}; }}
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


def point_colors(n):
    """One distinct colour per force point; used for markers, labels, trails, table."""
    cmap = matplotlib.colormaps["turbo"]
    return [matplotlib.colors.to_hex(cmap(v)) for v in np.linspace(0.08, 0.92, max(n, 1))]


# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
@dataclass
class Params:
    length: float = 100.0        # tether length (m)
    diameter: float = 1e-4       # tether diameter (m)
    sat_mass: float = 50.0       # main satellite mass (kg)
    end_mass: float = 1.0        # nadir end mass (kg)
    material: str = "aluminium"
    density: float = 2700.0      # kg/m^3
    youngs: float = 69e9         # Pa
    duration_h: float = 1.0      # simulated duration (h)
    step_s: float = 60.0         # orbit time step (s)
    vmin: float = -30.0          # bias sweep min (V)
    vmax: float = 30.0           # bias sweep max (V)
    vsteps: int = 31             # bias sweep points
    points: int = 10             # force points along the tether
    damping: float = 0.01        # modal damping ratio used by the deflection model
    substeps: int = 10           # animation sub-steps per orbit time step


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
    "vmin":       ("Sweep min voltage",    "V",      float, None),
    "vmax":       ("Sweep max voltage",    "V",      float, None),
    "vsteps":     ("Sweep points",         "",       int,   1),
    "points":     ("Force points on tether", "",     int,   0),
    "damping":    ("Modal damping ratio",  "",       float, -1.0),
    "substeps":   ("Animation sub-steps per orbit step", "", int, 0),
}
SETUP_ORDER = ["length", "sat_mass", "end_mass", "material", "duration_h",
               "step_s", "vmin", "vmax", "vsteps", "damping"]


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
    value = cast(float(raw)) if cast is int else cast(raw)
    if cast is int and float(raw) != int(float(raw)):
        raise ValueError(f"{key} must be a whole number")
    if minimum is not None and value <= minimum:
        raise ValueError(f"{key} must be greater than {minimum:g}")
    if key == "damping" and not 0.0 <= value < 1.0:
        raise ValueError("damping must be between 0 and 1 (e.g. 0.01 = 1 % of critical)")
    if key == "substeps" and value > 60:
        raise ValueError("substeps must be 60 or fewer")
    if key in ("density", "youngs"):
        p.material = p.material if p.material not in MATERIALS else "other"
    setattr(p, key, value)
    return f"{label} = {value:g} {unit}".rstrip()


# ----------------------------------------------------------------------------
# Reading the output of Tether_Data_Sim.py
# ----------------------------------------------------------------------------
def default_force_csv():
    """First existing Tether_Force_Telemetry.csv: the sim's output folder, then the cwd."""
    for path in (os.path.join(OUTPUT_DIR, FORCE_TELEMETRY_CSV), FORCE_TELEMETRY_CSV):
        if os.path.isfile(path):
            return path
    return os.path.join(OUTPUT_DIR, FORCE_TELEMETRY_CSV)


def read_force_csv(path):
    """Parse Tether_Force_Telemetry.csv (rows = orbit point x bias, columns = force
    magnitude and bearing at each tether point). Everything the engine needs about
    the sweep is recovered from the file itself."""
    import pandas as pd
    df = pd.read_csv(path)
    fcols = [c for c in df.columns if c.startswith("Force P")]
    dcols = [c for c in df.columns if c.startswith("Direction P")]
    if not fcols or len(fcols) != len(dcols) or not {"Index", "Time", "V_bias"} <= set(df.columns):
        raise ValueError("this does not look like a Tether_Force_Telemetry.csv file")
    s_pts = []
    for c in fcols:
        m = re.search(r"@\s*([-+\d.eE]+)\s*m", c)
        if m is None:
            raise ValueError(f"cannot read the tether position from column '{c}'")
        s_pts.append(float(m.group(1)))
    n_pts = len(fcols)
    idx = df["Index"].to_numpy()
    n_orb = len(np.unique(idx))
    V_bias = df.loc[df["Index"] == idx[0], "V_bias"].to_numpy(float)
    n_v = len(V_bias)
    if len(df) != n_orb * n_v:
        raise ValueError(f"expected {n_orb} orbit points x {n_v} biases = {n_orb * n_v} rows, "
                         f"found {len(df)}")
    f_mag = df[fcols].to_numpy(float).reshape(n_orb, n_v, n_pts)
    f_dir = df[dcols].to_numpy(float).reshape(n_orb, n_v, n_pts)
    times = [datetime.strptime(t, CSV_TIME_FMT) for t in df["Time"].iloc[::n_v]]
    step_s = (times[1] - times[0]).total_seconds() if n_orb > 1 else 60.0
    return dict(f_mag=f_mag, f_dir=f_dir, V_bias=V_bias, s_pts=np.array(s_pts),
                n_orb=n_orb, n_pts=n_pts, step_s=step_s, times=times,
                length=round(2.0 * n_pts * s_pts[0], 6))   # s_k = (k + 1/2) L / n


def read_tether_properties(folder):
    """tether_properties.csv written next to the telemetry, or None."""
    path = os.path.join(folder, TETHER_PROPERTIES_CSV)
    if not os.path.isfile(path):
        return None
    import pandas as pd
    df = pd.read_csv(path)
    return {str(q): v for q, v in zip(df["quantity"], df["value"])}


# ----------------------------------------------------------------------------
# Simulation engine (no GUI code here)
# ----------------------------------------------------------------------------
def _s(x):
    """Scalar float from a float or a size-1 array."""
    return float(np.asarray(x, dtype=float).ravel()[0])


def run_engine(p, log=print, progress=lambda pct: None, data=None):
    """Propagate the orbit, then evaluate the Lorentz force per metre at p.points
    locations along the tether for every orbit point and every bias voltage.

    If `data` (from read_force_csv) is given, the forces are taken from it instead
    of being recomputed; the orbit and environment are still propagated so the
    force bearings can be resolved against the direction of travel."""
    orbital_velo = np.sqrt(Earth_G * Earth_Mass / INIT_ORBIT[0])
    sim = TetherSim(list(INIT_ORBIT), INIT_TIME, p.sat_mass, p.length, p.diameter, 0, orbital_velo)
    # No tether-current feedback into the orbit: pure two-body motion (as in Tether_Data_Sim.py)
    sim.CurrentCalc.calculate = lambda *a, **k: (0.0, 0.0, 0.0, 0.0, 0.0, np.array([0.0]))

    log("Propagating orbit ...")
    with contextlib.redirect_stdout(io.StringIO()):     # silence TetherSim's per-step prints
        sim.simulate(p.duration_h * 3600.0, p.step_s, debug=False)

    n_orb = len(sim.latlonalts)
    if data is not None:
        if n_orb != data["n_orb"]:
            log(f"WARNING: orbit has {n_orb} points but the CSV has {data['n_orb']}; "
                f"using the first {min(n_orb, data['n_orb'])}.")
        n_orb = min(n_orb, data["n_orb"])
        V_bias = np.asarray(data["V_bias"], dtype=float)
    else:
        V_bias = np.linspace(p.vmin, p.vmax, p.vsteps)
    n_v = len(V_bias)
    radius = p.diameter / 2.0
    n_pts = p.points
    s_pts = (np.arange(n_pts) + 0.5) * p.length / n_pts

    shape = (n_orb, n_v, n_pts)
    f_mag = np.full(shape, np.nan)
    f_dir = np.full(shape, np.nan)
    ref_bearing = np.full(n_orb, np.nan)
    heading = np.full(n_orb, np.nan)          # bearing of the velocity vector (deg from N)
    env = {k: np.full(n_orb, np.nan) for k in
           ("lat", "lon", "alt_km", "speed", "ne", "Te", "Ti", "Bn", "Be", "Bd", "Bmag", "V_emf", "V_float")}
    times = []
    emf_warned = False

    if data is None:
        log(f"Evaluating forces: {n_orb} orbit points x {n_v} bias values x {n_pts} tether points ...")
    else:
        log(f"Using forces from the CSV ({n_orb} x {n_v} x {n_pts}); evaluating the environment ...")
    for i in range(n_orb):
        lat, lon, alt = sim.latlonalts[i]
        speed = sim.velos[i]
        dll = sim.dlatlons[i]
        norm = np.linalg.norm(dll)
        v_north = speed * dll[0] / norm
        v_east = speed * dll[1] / norm
        heading[i] = np.degrees(np.arctan2(v_east, v_north)) % 360.0
        t = INIT_TIME + timedelta(seconds=i * p.step_s)
        times.append(t)

        iri = get_iri_parameters(t, alt, lat, lon)
        ne, Te = iri["ne"], iri["Te"]
        wmm = get_wmm_parameters(t, alt, lat, lon)
        Bn, Be, Bd = wmm["Bn"], wmm["Be"], wmm["Bd"]
        V_emf, _, _, _ = get_motional_emf(v_north, v_east, Bn, Be, Bd, p.length)

        env["lat"][i], env["lon"][i], env["alt_km"][i], env["speed"][i] = lat, lon, alt, speed
        env["ne"][i], env["Te"][i] = _s(ne), _s(Te)
        env["Ti"][i] = _s(iri["Ti"]) if "Ti" in iri else np.nan
        env["Bn"][i], env["Be"][i], env["Bd"][i] = _s(Bn), _s(Be), _s(Bd)
        env["Bmag"][i] = np.sqrt(_s(Bn) ** 2 + _s(Be) ** 2 + _s(Bd) ** 2)
        env["V_emf"][i] = _s(V_emf)

        if data is not None:
            f_mag[i] = data["f_mag"][i]
            f_dir[i] = data["f_dir"][i]
            # bearing of the force for positive current, for the signed total force
            fr = lorentz_force(1.0, p.length, v_north, v_east, Bn, Be, Bd, V_emf, n_points=n_pts)
            ref_bearing[i] = fr["bearing_pos_current_deg"]
        else:
            try:
                for j, Vb in enumerate(V_bias):
                    out = oml_tether_current(Vb, ne, Te, 0, V_emf, p.length, radius)
                    I = out[6]
                    if j == 0:
                        env["V_float"][i] = _s(out[4])
                    fr = lorentz_force(I, p.length, v_north, v_east, Bn, Be, Bd, V_emf, n_points=n_pts)
                    f_mag[i, j] = fr["f_mag_N_per_m"]
                    f_dir[i, j] = fr["direction_deg"]
                    ref_bearing[i] = fr["bearing_pos_current_deg"]
                    if (not emf_warned and np.isfinite(fr["emf_ratio"])
                            and abs(fr["emf_ratio"] - 1.0) > EMF_CHECK_TOL):
                        log(f"WARNING: predicted v x B . L is {fr['emf_ratio']:.3g}x V_emf. "
                            "Check B units / tether direction in lorentz_force().")
                        emf_warned = True
            except UnboundLocalError:
                log(f"WARNING: orbit point {i + 1} has zero motional EMF; skipped.")

        progress(int(100 * (i + 1) / n_orb))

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
        p=replace(p), times=times, t_min=np.arange(n_orb) * p.step_s / 60.0,
        V_bias=V_bias, s=s_pts, f_mag=f_mag, f_dir=f_dir, ref_bearing=ref_bearing,
        heading=heading, F_total=F_total, F_bearing=F_bearing, F_signed=F_signed, env=env,
    )


# ----------------------------------------------------------------------------
# Bias profile and tether deflection model (no GUI code here)
# ----------------------------------------------------------------------------
def bias_profile_indices(V_bias, n_orb, step_s, profile):
    """Index into V_bias of the bias applied during each orbit time step.

    profile = (kind, args):
      ("const", (V,))               one fixed bias
      ("ramp", ())                  lowest to highest swept bias, once across the run
      ("triangle", (period_min,))   low -> high -> low, repeating
      ("saw", (period_min,))        low -> high, then jump back, repeating
      ("steps", (dwell, V1, V2..))  hold each listed bias for `dwell` orbit points, cycling"""
    kind, a = profile
    V_bias = np.asarray(V_bias, dtype=float)
    lo, hi = float(V_bias.min()), float(V_bias.max())
    t_min = np.arange(n_orb) * step_s / 60.0
    if kind == "const":
        v = np.full(n_orb, a[0])
    elif kind == "ramp":
        v = np.linspace(lo, hi, n_orb)
    elif kind in ("triangle", "saw"):
        ph = (t_min % a[0]) / a[0]
        x = 1.0 - np.abs(2.0 * ph - 1.0) if kind == "triangle" else ph
        v = lo + x * (hi - lo)
    elif kind == "steps":
        volts = np.array(a[1:], dtype=float)
        v = volts[(np.arange(n_orb) // int(a[0])) % len(volts)]
    else:
        raise ValueError(f"unknown bias profile '{kind}'")
    return np.argmin(np.abs(V_bias[None, :] - v[:, None]), axis=1)


def bias_profile_text(profile, V_bias):
    kind, a = profile
    lo, hi = float(np.min(V_bias)), float(np.max(V_bias))
    if kind == "const":
        return f"constant {a[0]:+.1f} V"
    if kind == "ramp":
        return f"ramp {lo:+.0f} to {hi:+.0f} V across the run"
    if kind in ("triangle", "saw"):
        return f"{kind} wave {lo:+.0f} to {hi:+.0f} V, period {a[0]:g} min"
    return f"steps {', '.join(f'{x:+g}' for x in a[1:])} V, {int(a[0])} orbit pt(s) each"


def free_end_wavenumbers(L, mu, m_end, n_modes):
    """Mode wavenumbers k_n of a string fixed at s = 0 (satellite) whose far end (s = L) carries
    the free end mass: tension balances the end mass's inertia, T y'(L) = -m_end y_tt(L), which
    gives  k L tan(k L) = mu L / m_end.  Mode 1 is the end mass swinging like a pendulum."""
    beta = mu * L / m_end
    g = lambda t: t * np.sin(t) - beta * np.cos(t)
    x = np.zeros(n_modes)
    for n in range(n_modes):
        lo, hi = n * np.pi, n * np.pi + np.pi / 2.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if g(lo) * g(mid) <= 0:
                hi = mid
            else:
                lo = mid
        x[n] = 0.5 * (lo + hi)
    return x / L


def tether_dynamics(r, damping=0.01, n_sub=10, n_modes=16, n_grid=41):
    """Calculate tether deflection for EVERY bias at EVERY orbit point.

    The force data in ``r.f_mag`` / ``r.f_dir`` have shape
        (orbit_point, bias, tether_point).

    Each bias is propagated independently through the complete orbit.  Thus, for
    example, the -30 V solution uses the -30 V force at orbit point 1, then the
    -30 V force at orbit point 2, etc.  The +34 V solution is propagated in the
    same way as a separate trajectory.  The bias sweep is therefore local to
    every orbit point, while the mechanical state carries from one consecutive
    orbit point to the next for each bias.

    The main satellite end (s=0) is fixed and the nadir end mass (s=L) is free.
    The restoring force is the string tension only.  Force is resolved into
    along-track (in-plane) and cross-track (out-of-plane) components using the
    orbital heading.

    Returned deflection arrays retain the bias dimension:
        y_in/y_out : (frame, bias, grid_position)
        pt_in/pt_out : (frame, bias, force_point)
        F_in_tot/F_out_tot : (orbit_point, bias)
    """
    p = r.p
    L = p.length
    n_orb, n_v, n_pts = len(r.t_min), len(r.V_bias), len(r.s)

    modal = tether_modal_analysis(
        p.sat_mass, p.end_mass, L, p.diameter / 2.0, p.density,
        p.youngs, INIT_ORBIT[0], n_modes=1
    )
    mu, c_wave = modal["mu_kg_m"], modal["wave_speed_mps"]
    k = free_end_wavenumbers(L, mu, p.end_mass, n_modes)
    w = c_wave * k
    zeta = float(np.clip(damping, 0.0, 0.999))
    wd = w * np.sqrt(1.0 - zeta ** 2)
    h = p.step_s / n_sub
    nF = n_orb * n_sub + 1

    # ---------------------------------------------------------------
    # Force at EVERY orbit point and EVERY bias
    # ---------------------------------------------------------------
    mag = np.nan_to_num(r.f_mag, nan=0.0, posinf=0.0, neginf=0.0)
    ang = np.radians(np.nan_to_num(r.f_dir, nan=0.0, posinf=0.0, neginf=0.0))
    head = np.radians(r.heading)[:, None, None]

    f_in = mag * np.cos(ang - head)       # (orbit, bias, tether point)
    f_out = mag * np.sin(ang - head)

    # ---------------------------------------------------------------
    # Modal masses and force projection
    # ---------------------------------------------------------------
    M = (mu * (L / 2.0 - np.sin(2.0 * k * L) / (4.0 * k))
         + p.end_mass * np.sin(k * L) ** 2)

    edges = np.linspace(0.0, L, n_pts + 1)
    a, b = edges[:-1], edges[1:]
    G = (np.cos(k[:, None] * a) - np.cos(k[:, None] * b)) / k[:, None]

    # (orbit,bias,point) x (point,mode) -> (orbit,bias,mode)
    acc_in = np.einsum('ibp,mp->ibm', f_in, G) / M[None, None, :]
    acc_out = np.einsum('ibp,mp->ibm', f_out, G) / M[None, None, :]

    E = np.exp(-zeta * w * h)
    c = np.cos(wd * h)
    sn = np.sin(wd * h)

    def propagate(acc):
        """Propagate all biases independently; acc shape = (orbit,bias,mode)."""
        q = np.zeros((nF, n_v, n_modes))
        qc = np.zeros((n_v, n_modes))
        vel = np.zeros((n_v, n_modes))

        for i in range(n_orb):
            q_eq = acc[i] / w[None, :] ** 2
            for sub in range(n_sub):
                q[i * n_sub + sub] = qc
                x = qc - q_eq
                xn = E[None, :] * (
                    x * c[None, :]
                    + (vel + zeta * w[None, :] * x) / wd[None, :] * sn[None, :]
                )
                vn = E[None, :] * (
                    vel * c[None, :]
                    - (zeta * w[None, :] * vel + w[None, :] ** 2 * x)
                    / wd[None, :] * sn[None, :]
                )
                qc, vel = q_eq + xn, vn

        q[-1] = qc
        return q

    q_in = propagate(acc_in)
    q_out = propagate(acc_out)

    # ---------------------------------------------------------------
    # Convert modal coordinates to physical tether deflection
    # ---------------------------------------------------------------
    s_grid = np.linspace(0.0, L, n_grid)
    phi_grid = np.sin(k[:, None] * s_grid)
    phi_pts = np.sin(k[:, None] * r.s)

    # (frame,bias,mode) x (mode,position) -> (frame,bias,position)
    y_in = np.einsum('ibm,mp->ibp', q_in, phi_grid)
    y_out = np.einsum('ibm,mp->ibp', q_out, phi_grid)
    pt_in = np.einsum('ibm,mp->ibp', q_in, phi_pts)
    pt_out = np.einsum('ibm,mp->ibp', q_out, phi_pts)

    # Total force for every orbit point and every bias
    ds = L / n_pts
    F_in_tot = f_in.sum(axis=2) * ds
    F_out_tot = f_out.sum(axis=2) * ds

    # Frame -> orbit-point mapping
    pt_index = np.minimum(np.arange(nF) // n_sub, n_orb - 1)

    def impulse(F):
        """Time-integrated force; preserves the bias dimension."""
        cum = np.concatenate(
            [np.zeros((1, n_v)), np.cumsum(F * p.step_s, axis=0)], axis=0
        )
        ii = np.arange(nF) // n_sub
        kk = np.arange(nF) % n_sub
        return cum[ii] + F[ii] * (kk[:, None] * h)

    abs_in = np.abs(y_in).max(axis=2)       # (frame,bias)
    abs_out = np.abs(y_out).max(axis=2)

    peak_in_by_bias = abs_in.max(axis=0)
    peak_out_by_bias = abs_out.max(axis=0)
    frame_peak_in_by_bias = abs_in.argmax(axis=0)
    frame_peak_out_by_bias = abs_out.argmax(axis=0)

    return SimpleNamespace(
        modal=modal,
        freqs_hz=w / (2.0 * np.pi),
        tension_N=modal["tension_N"],
        damping=zeta,
        n_sub=n_sub,
        h=h,
        n_frames=nF,
        pt_index=pt_index,

        # All-bias results
        V_bias=np.asarray(r.V_bias, dtype=float),
        n_bias=n_v,
        selected_bias_index=0,
        t_frame=np.arange(nF) * h / 60.0,
        s_grid=s_grid,
        y_in=y_in,
        y_out=y_out,
        pt_in=pt_in,
        pt_out=pt_out,
        f_in=f_in,
        f_out=f_out,
        F_in_tot=F_in_tot,
        F_out_tot=F_out_tot,
        imp_in=impulse(F_in_tot),
        imp_out=impulse(F_out_tot),

        # Overall peaks across ALL biases
        peak_in=float(peak_in_by_bias.max()),
        peak_out=float(peak_out_by_bias.max()),
        frame_peak_in=int(frame_peak_in_by_bias[np.argmax(peak_in_by_bias)]),
        frame_peak_out=int(frame_peak_out_by_bias[np.argmax(peak_out_by_bias)]),

        # Peaks for each individual bias
        peak_in_by_bias=peak_in_by_bias,
        peak_out_by_bias=peak_out_by_bias,
        frame_peak_in_by_bias=frame_peak_in_by_bias,
        frame_peak_out_by_bias=frame_peak_out_by_bias,
        abs_in=abs_in,
        abs_out=abs_out,

        profile_text="all biases evaluated independently",
        profile_kind="all",
    )


class Worker(QtCore.QThread):
    log = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(int)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, params, data=None):
        super().__init__()
        self.params = params
        self.data = data

    def run(self):
        try:
            res = run_engine(self.params, self.log.emit, self.progress.emit, data=self.data)
            self.done.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


# ----------------------------------------------------------------------------
# 3D deflection scene (matplotlib only: the Qt tab just drives it)
# ----------------------------------------------------------------------------
def _move_text(t, x, y, z):
    try:
        t.set_position_3d((x, y, z))
    except Exception:                       # older matplotlib
        t.set_position((x, y))
        t.set_3d_properties(z, "z")


class DeflectionScene:
    """Axes convention (all lengths in metres):
         x = out-of-plane (cross-track, + to the right of the velocity)
         y = in-plane     (along-track,  + forward)
         z = -s           (0 at the main satellite, -L at the nadir end mass)
    The lateral axes are drawn exaggerated by `exag` (tick labels show true millimetres)."""

    def __init__(self, fig3, fig2):
        self.fig3, self.fig2 = fig3, fig2
        self.show = dict(trails=True, ghosts=True, arrows=True, labels=True)
        self.ready = False

    # ---- construction ----
    def build(self, r, d, exag=None):
        self.r, self.d = r, d
        L, n_pts = r.p.length, len(r.s)
        self.cols = cols = point_colors(n_pts)
        peak = max(d.peak_in, d.peak_out)
        if exag is None:
            exag = max(float(f"{0.2 * L / peak:.1g}"), 1.0) if peak > 0 else 1.0
        self.exag = exag
        self.lim = lim = max(1.3 * exag * peak, 0.02 * L)
        # Maximum arrow scale across all biases, so changing the bias does not resize the axes.
        self.fmax_pt = np.hypot(d.f_in, d.f_out).max(axis=(0, 1))
        self._build_3d(L, n_pts, lim, exag)
        self._build_side(n_pts)
        self.ready = True
        self.update(0, True)

    def _build_3d(self, L, n_pts, lim, exag):
        d, r, cols = self.d, self.r, self.cols
        fig = self.fig3
        fig.clear()
        ax = self.ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor(BG)
        pane = matplotlib.colors.to_rgba(PANEL, 1.0)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color(pane)
            try:
                axis._axinfo["grid"]["color"] = GRID
                axis.line.set_color(GRID)
            except Exception:
                pass
        ax.tick_params(colors=MUTED, labelsize=7)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-L * 1.02, L * 0.02)
        ax.set_box_aspect((1, 1, 1.6))
        ax.view_init(elev=14, azim=-52)
        span_mm = 2.0 * lim / exag * 1e3
        mag10 = 10.0 ** np.floor(np.log10(span_mm / 4.0))
        step_mm = next(m * mag10 for m in (1, 2, 5, 10) if m * mag10 >= span_mm / 4.0)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.MultipleLocator(step_mm * 1e-3 * exag))
        fmt_lat = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / exag * 1e3:.4g}")
        ax.xaxis.set_major_formatter(fmt_lat)
        ax.yaxis.set_major_formatter(fmt_lat)
        ax.zaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{-v:g}"))
        ax.set_xlabel("OUT-of-plane (mm)", color=TEXT, fontsize=8, labelpad=4)
        ax.set_ylabel("IN-plane (mm)", color=TEXT, fontsize=8, labelpad=4)
        ax.set_zlabel("s (m)", color=TEXT, fontsize=8, labelpad=2)

        # orbital plane (contains the tether and the direction of travel) and the undeflected tether
        yy, zz = np.meshgrid([-lim, lim], [-L, 0.0])
        ax.plot_surface(np.zeros_like(yy), yy, zz, color=ORANGE, alpha=0.07,
                        shade=False, linewidth=0, antialiased=False)
        ax.text(0, lim, -0.04 * L, "orbital plane", color=ORANGE, fontsize=7, ha="right")
        ax.plot([0, 0], [0, 0], [0, -L], color=MUTED, lw=1, ls="--")
        ax.plot([0], [0], [0], "s", color=GREEN, ms=9)
        self.end_mark, = ax.plot([0], [0], [-L], "o", color=RED, ms=8)
        ax.text(0, 0, 0.05 * L, "satellite (fixed)", color=GREEN, fontsize=8, ha="center")
        self.end_label = ax.text(0, 0, -L * 1.06, "end mass (free)", color=RED, fontsize=8,
                                 ha="center", va="top")

        # animated artists
        self.ghost, = ax.plot([], [], [], color=ACCENT, lw=0.6, alpha=0.28)
        self.trails = [ax.plot([], [], [], color=c, lw=1.0, alpha=0.7)[0] for c in cols]
        self.ar_in, = ax.plot([], [], [], color=ORANGE, lw=1.8)
        self.ar_out, = ax.plot([], [], [], color=GREEN, lw=1.8)
        self.tip_in, = ax.plot([], [], [], "o", color=ORANGE, ms=3.5, ls="none")
        self.tip_out, = ax.plot([], [], [], "o", color=GREEN, ms=3.5, ls="none")
        self.tether, = ax.plot([], [], [], color=ACCENT, lw=2.8)
        self.marks = [ax.plot([0], [0], [0], "o", color=c, ms=7, mec="white", mew=0.7, ls="none")[0]
                      for c in cols]
        self.labels = [ax.text(0, 0, 0, f"P{k + 1}", color=c, fontsize=8, fontweight="bold")
                       for k, c in enumerate(cols)]
        self.hud = ax.text2D(0.0, 1.0, "", transform=ax.transAxes, color=TEXT, fontsize=8,
                             va="top", family="monospace")
        handles = [
            Line2D([], [], color=ACCENT, lw=2.8, label="tether (now)"),
            Line2D([], [], color=ACCENT, lw=0.8, alpha=0.5, label="snapshot at each orbit point"),
            Line2D([], [], color=MUTED, lw=1.2, label="path of each force point P1-P10"),
            Line2D([], [], color=ORANGE, lw=1.8, label="force per metre, in-plane part"),
            Line2D([], [], color=GREEN, lw=1.8, label="force per metre, out-of-plane part"),
        ]
        fig.legend(handles=handles, loc="upper right", fontsize=7, facecolor=PANEL,
                   edgecolor=GRID, labelcolor=TEXT)

    def _build_side(self, n_pts):
        d, r, cols = self.d, self.r, self.cols
        fig = self.fig2
        fig.clear()
        axs = fig.subplots(4, 1, sharex=True,
                           gridspec_kw=dict(height_ratios=[0.8, 1.2, 1.2, 1.0]))
        for ax in axs:
            style_axes(ax)

        t = d.t_frame
        j = int(np.clip(d.selected_bias_index, 0, d.n_bias - 1))
        V = d.V_bias[j]

        axs[0].plot(r.t_min, np.full_like(r.t_min, V), color=ACCENT)
        axs[0].plot(r.t_min, np.full_like(r.t_min, V), ".", color=ACCENT, ms=3)
        axs[0].set_ylabel("selected\nV_bias (V)", fontsize=8)
        axs[0].set_title(
            f"Deflection for V_bias = {V:+.2f} V (all bias values are propagated independently)",
            fontsize=9, color=ACCENT)

        for k in range(n_pts):
            axs[1].plot(t, d.pt_in[:, j, k] * 1e3,
                        color=cols[k], lw=1.1, label=f"P{k + 1}")
            axs[2].plot(t, d.pt_out[:, j, k] * 1e3,
                        color=cols[k], lw=1.1)
        axs[1].plot(t, d.y_in[:, j, -1] * 1e3, "--", color="white", lw=1.4,
                    label="end mass")
        axs[2].plot(t, d.y_out[:, j, -1] * 1e3, "--", color="white", lw=1.4)
        axs[1].set_ylabel("IN-plane\ndeflection (mm)", fontsize=8)
        axs[2].set_ylabel("OUT-of-plane\ndeflection (mm)", fontsize=8)
        axs[1].legend(ncol=6, fontsize=6, facecolor=PANEL, edgecolor=GRID,
                      labelcolor=TEXT, loc="upper left")

        axs[3].step(r.t_min, d.F_in_tot[:, j] * 1e6, where="post",
                    color=ORANGE, label="in-plane")
        axs[3].step(r.t_min, d.F_out_tot[:, j] * 1e6, where="post",
                    color=GREEN, label="out-of-plane")
        axs[3].plot(r.t_min, np.zeros_like(r.t_min), "|", color=MUTED, ms=8)
        axs[3].set_ylabel("total force (uN)", fontsize=8)
        axs[3].set_xlabel("time (min)   ticks on the zero line = orbit points", fontsize=8)
        axs[3].legend(fontsize=7, facecolor=PANEL, edgecolor=GRID,
                      labelcolor=TEXT, ncol=2)
        for ax in axs[1:3]:
            ax.axhline(0, color=GRID, lw=0.8)
        self.cursors = [ax.axvline(0, color="white", lw=1.0, alpha=0.8)
                        for ax in axs]

    # ---- per-frame update ----
    def update(self, f, full=True):
        if not self.ready:
            return
        d, r, ex, lim = self.d, self.r, self.exag, self.lim
        sh = self.show
        i = int(d.pt_index[f])
        j = int(np.clip(d.selected_bias_index, 0, d.n_bias - 1))
        z_pts = -r.s
        xp, yp = d.pt_out[f, j] * ex, d.pt_in[f, j] * ex

        self.tether.set_data_3d(d.y_out[f, j] * ex,
                                d.y_in[f, j] * ex,
                                -d.s_grid)
        xe, ye = d.y_out[f, j, -1] * ex, d.y_in[f, j, -1] * ex
        self.end_mark.set_data_3d([xe], [ye], [-r.p.length])
        _move_text(self.end_label, xe, ye, -r.p.length * 1.06)

        for k in range(len(r.s)):
            self.marks[k].set_data_3d([xp[k]], [yp[k]], [z_pts[k]])
            self.labels[k].set_visible(sh["labels"])
            _move_text(self.labels[k], xp[k] + 0.06 * lim, yp[k], z_pts[k])
            self.trails[k].set_visible(sh["trails"])
            self.trails[k].set_data_3d(
                d.pt_out[:f + 1, j, k] * ex,
                d.pt_in[:f + 1, j, k] * ex,
                np.full(f + 1, z_pts[k])
            )

        idx = np.arange(0, f + 1, d.n_sub)
        nan_col = np.full((len(idx), 1), np.nan)
        self.ghost.set_visible(sh["ghosts"])
        self.ghost.set_data_3d(
            np.hstack([d.y_out[idx, j] * ex, nan_col]).ravel(),
            np.hstack([d.y_in[idx, j] * ex, nan_col]).ravel(),
            np.tile(np.append(-d.s_grid, np.nan), len(idx))
        )

        fsc = 0.8 * lim / self.fmax_pt[i] if self.fmax_pt[i] > 0 else 0.0
        fi, fo = d.f_in[i, j] * fsc, d.f_out[i, j] * fsc
        nan = np.full_like(xp, np.nan)
        z3 = np.column_stack([z_pts, z_pts, nan]).ravel()
        self.ar_in.set_data_3d(
            np.column_stack([xp, xp, nan]).ravel(),
            np.column_stack([yp, yp + fi, nan]).ravel(), z3)
        self.ar_out.set_data_3d(
            np.column_stack([xp, xp + fo, nan]).ravel(),
            np.column_stack([yp, yp, nan]).ravel(), z3)
        self.tip_in.set_data_3d(xp, yp + fi, z_pts)
        self.tip_out.set_data_3d(xp + fo, yp, z_pts)
        for art in (self.ar_in, self.ar_out, self.tip_in, self.tip_out):
            art.set_visible(sh["arrows"])

        V = d.V_bias[j]
        self.hud.set_text(
            f"orbit point {i + 1}/{len(r.t_min)}\n"
            f"t = {f * d.h / 60.0:.2f} min\n"
            f"V_bias = {V:+.2f} V  (independent bias trajectory)\n"
            f"lateral motion x{ex:g} (ticks = true mm)\n"
            f"arrows: longest = {np.hypot(d.f_in[i, j], d.f_out[i, j]).max():.2e} N/m")
        if full:
            tt = f * d.h / 60.0
            for c in self.cursors:
                c.set_xdata([tt, tt])


# ----------------------------------------------------------------------------
# Console widget
# ----------------------------------------------------------------------------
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
    """Orbit-point and bias sliders shared by the Forces, Positions and Deflection tabs."""
    changed = QtCore.pyqtSignal()
    bias_moved = QtCore.pyqtSignal()        # the bias slider was moved by hand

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
        self.bias.valueChanged.connect(lambda _: (self.bias_moved.emit(), self.changed.emit()))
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
            self.fig.text(0.5, 0.5, "No results yet.\nType 'load' (to read the sim's CSV), "
                          "'setup' or 'run' in the console.",
                          ha="center", va="center", color=MUTED, fontsize=13)
            self.canvas.draw_idle()
            return
        i, j = self.win.selector.values()
        ax1 = self.fig.add_subplot(2, 2, 1)
        ax2 = self.fig.add_subplot(2, 2, 2)
        ax3 = self.fig.add_subplot(2, 2, 3)
        ax4 = self.fig.add_subplot(2, 2, 4)
        for ax in (ax1, ax2, ax3, ax4):
            style_axes(ax)

        # 1. force per metre along the tether (+ bearing)
        ax1.plot(r.s, r.f_mag[i, j], "o-", color=ACCENT)
        ax1.set_xlabel("position along tether s (m)")
        ax1.set_ylabel("force per metre (N/m)", color=ACCENT)
        ax1.set_title("Force per metre along tether")
        ax1b = ax1.twinx()
        ax1b.plot(r.s, r.f_dir[i, j], "s", color=ORANGE, ms=4)
        ax1b.set_ylim(0, 360)
        ax1b.set_yticks([0, 90, 180, 270, 360])
        ax1b.set_ylabel("bearing (deg from N)", color=ORANGE)
        ax1b.tick_params(colors=MUTED, labelsize=8)
        for sp in ax1b.spines.values():
            sp.set_color(GRID)

        # 2. total force vs bias at this orbit point
        ax2.plot(r.V_bias, r.F_signed[i], "-", color=GREEN)
        ax2.plot(r.V_bias[j], r.F_signed[i, j], "o", color=ORANGE)
        ax2.axhline(0, color=GRID, lw=0.8)
        ax2.set_xlabel("V_bias (V)")
        ax2.set_ylabel("total force (N)")
        ax2.set_title("Total force vs bias (this orbit point)")

        # 3. total force vs orbit time at this bias
        ax3.plot(r.t_min, r.F_signed[:, j], "-", color=GREEN)
        ax3.plot(r.t_min[i], r.F_signed[i, j], "o", color=ORANGE)
        ax3.axhline(0, color=GRID, lw=0.8)
        ax3.set_xlabel("time (min)")
        ax3.set_ylabel("total force (N)")
        ax3.set_title("Total force over the orbit (this bias)")

        # 4. heatmap of total force over orbit time x bias
        n_t, n_v = len(r.t_min), len(r.V_bias)
        dt = r.p.step_s / 60.0
        dv = (r.V_bias[-1] - r.V_bias[0]) / (n_v - 1) if n_v > 1 else 1.0
        extent = [r.t_min[0] - dt / 2, r.t_min[-1] + dt / 2,
                  r.V_bias[0] - dv / 2, r.V_bias[-1] + dv / 2]
        peak = np.nanmax(np.abs(r.F_signed)) if np.isfinite(r.F_signed).any() else 1.0
        peak = peak if peak > 0 else 1.0
        im = ax4.imshow(r.F_signed.T, origin="lower", aspect="auto", extent=extent,
                        cmap="RdBu_r", vmin=-peak, vmax=peak)
        ax4.axvline(r.t_min[i], color=ORANGE, lw=0.8)
        ax4.axhline(r.V_bias[j], color=ORANGE, lw=0.8)
        ax4.set_xlabel("time (min)")
        ax4.set_ylabel("V_bias (V)")
        ax4.set_title("Total force map (N)")
        ax4.grid(False)
        cb = self.fig.colorbar(im, ax=ax4)
        cb.ax.tick_params(colors=MUTED, labelsize=8)

        Ft, Fb, Fs = r.F_total[i, j], r.F_bearing[i, j], r.F_signed[i, j]
        self.readout.setText(
            f"Orbit point {i + 1}/{n_t}  |  {r.times[i]:%Y-%m-%d %H:%M:%S}  |  V_bias = {r.V_bias[j]:+.2f} V\n"
            f"Total force = {Ft:.3e} N at bearing {Fb:.1f} deg from true north   |   "
            f"signed = {Fs:+.3e} N (+ = along {r.ref_bearing[i]:.1f} deg, the direction for downward current)"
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
            "s is measured from the s = 0 end of the current profile, assumed to be the main "
            "satellite; the end mass hangs nadir, so altitude = satellite altitude - s.")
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
        if np.isfinite(e["V_float"]).any():
            ax.plot(t, e["V_float"], color=ORANGE, label="V_float")
        ax.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
        ax = panel(5, "Altitude", "km")
        ax.plot(t, e["alt_km"], color=GREEN)
        ax = panel(6, "Orbital speed", "m/s")
        ax.plot(t, e["speed"], color=ACCENT)

        def fmt(key, spec):
            v = e[key][i]
            return "-" if not np.isfinite(v) else format(v, spec)

        rows = [
            ("Time (UTC)", f"{r.times[i]:%Y-%m-%d %H:%M:%S}"),
            ("Latitude (deg)", f"{e['lat'][i]:.3f}"), ("Longitude (deg)", f"{e['lon'][i]:.3f}"),
            ("Altitude (km)", f"{e['alt_km'][i]:.2f}"), ("Orbital speed (m/s)", f"{e['speed'][i]:.1f}"),
            ("Heading (deg from N)", f"{r.heading[i]:.1f}"),
            ("Electron density (m^-3)", f"{e['ne'][i]:.3e}"), ("Te (K)", f"{e['Te'][i]:.0f}"),
            ("Ti (K)", fmt("Ti", ".0f")),
            ("B north (nT)", f"{e['Bn'][i]:.0f}"), ("B east (nT)", f"{e['Be'][i]:.0f}"),
            ("B down (nT)", f"{e['Bd'][i]:.0f}"), ("|B| (nT)", f"{e['Bmag'][i]:.0f}"),
            ("Motional EMF (V)", f"{e['V_emf'][i]:.3f}"), ("Floating potential (V)", fmt("V_float", ".3f")),
        ]
        self.table.setRowCount(len(rows))
        for k, (a, b) in enumerate(rows):
            self.table.setItem(k, 0, QtWidgets.QTableWidgetItem(a))
            it = QtWidgets.QTableWidgetItem(b)
            it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self.table.setItem(k, 1, it)
        self.canvas.draw_idle()


class DeflectionTab(QtWidgets.QWidget):
    """3D animation of the tether deflecting in and out of the orbital plane."""
    COLS = ["Point", "s (m)", "F in-plane (N/m)", "F out-of-plane (N/m)",
            "in-plane defl. (mm)", "out-of-plane defl. (mm)"]
    SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    FPS = 25.0                 # animation frames per second at 1x

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.dyn = None
        self.key = None
        self.frame = 0
        self.fpos = 0.0
        self.tick = 0
        self.last_t = 0.0
        self.speed = 1.0
        self.user_exag = None

        self.fig3, self.fig2 = make_figure(), make_figure()
        self.canvas3, self.canvas2 = FigureCanvas(self.fig3), FigureCanvas(self.fig2)
        self.scene = DeflectionScene(self.fig3, self.fig2)

        self.readout = QtWidgets.QLabel("")
        self.readout.setObjectName("readout")
        self.readout.setWordWrap(True)

        self.btn_play = QtWidgets.QPushButton("Play")
        self.btn_restart = QtWidgets.QPushButton("Restart")
        self.speed_box = QtWidgets.QComboBox()
        for s in self.SPEEDS:
            self.speed_box.addItem(f"{s:g}x", s)
        self.speed_box.setCurrentIndex(self.SPEEDS.index(1.0))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.checks = {}
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(self.btn_play)
        controls.addWidget(self.btn_restart)
        controls.addWidget(QtWidgets.QLabel("speed"))
        controls.addWidget(self.speed_box)
        controls.addWidget(self.slider, 1)
        for key, label, on in (("trails", "Paths", True), ("ghosts", "Snapshots", True),
                               ("arrows", "Force arrows", True), ("labels", "Labels", True),
                               ("loop", "Loop", False)):
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(on)
            cb.toggled.connect(lambda state, k=key: self._toggle(k, state))
            self.checks[key] = cb
            controls.addWidget(cb)

        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.note = QtWidgets.QLabel(
            "Taut-string model: gravity-gradient tension, main satellite end fixed, nadir end mass FREE "
            "(it swings), modal damping ratio 'damping'. The applied bias VARIES with time (top-right "
            "plot, HUD and readout; change it with 'profile'); each orbit step uses the force for its "
            "bias and the motion carries on to the next orbit point. In-plane = along-track (+ forward), out-of-plane = cross-track "
            "(+ right of the velocity). Lateral motion is exaggerated on screen; axis ticks and the "
            "table are true values.")
        self.note.setStyleSheet(f"color:{MUTED}; font-size:8pt;")
        self.note.setWordWrap(True)

        left = QtWidgets.QWidget()
        llay = QtWidgets.QVBoxLayout(left)
        llay.setContentsMargins(0, 0, 0, 0)
        llay.addWidget(NavToolbar(self.canvas3, self))
        llay.addWidget(self.canvas3, 1)
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        right.addWidget(self.canvas2)
        right.addWidget(self.table)
        right.setSizes([430, 260])
        split = QtWidgets.QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([700, 480])

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.readout)
        lay.addLayout(controls)
        lay.addWidget(split, 1)
        lay.addWidget(self.note)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._tick)
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_restart.clicked.connect(lambda: self.restart())
        self.speed_box.currentIndexChanged.connect(lambda _: self.set_speed(self.speed_box.currentData()))
        self.slider.valueChanged.connect(self._slider_moved)

    # ---- controls ----
    def _toggle(self, key, state):
        if key in self.scene.show:
            self.scene.show[key] = state
            if self.dyn is not None:
                self.seek(self.frame)

    def set_speed(self, value):
        self.speed = float(value)
        i = self.speed_box.findData(self.speed)
        if i < 0:
            self.speed_box.blockSignals(True)
            self.speed_box.addItem(f"{self.speed:g}x", self.speed)
            i = self.speed_box.count() - 1
            self.speed_box.blockSignals(False)
        self.speed_box.blockSignals(True)
        self.speed_box.setCurrentIndex(i)
        self.speed_box.blockSignals(False)

    def set_scale(self, value):
        """value = None for automatic exaggeration, or a number."""
        self.user_exag = value
        self.key = None            # force a rebuild
        self.draw()

    def toggle_play(self):
        if self.timer.isActive():
            self.pause()
        else:
            self.play()

    def play(self):
        if self.dyn is None:
            self.draw()
        if self.dyn is None:
            return
        if self.frame >= self.dyn.n_frames - 1:
            self.seek(0)
        self.fpos = float(self.frame)
        self.last_t = time.monotonic()
        self.timer.start()
        self.btn_play.setText("Pause")

    def pause(self):
        self.timer.stop()
        self.btn_play.setText("Play")
        if self.dyn is not None:
            self.seek(self.frame)

    def restart(self):
        if self.dyn is not None:
            self.fpos = 0.0
            self.seek(0)

    def _slider_moved(self, v):
        self.fpos = float(v)
        if self.dyn is not None:
            self.seek(v)

    def _tick(self):
        d = self.dyn
        if d is None:
            self.pause()
            return
        now = time.monotonic()
        self.fpos += self.speed * self.FPS * (now - self.last_t)     # wall-clock based, independent of draw time
        self.last_t = now
        f = int(self.fpos)
        last = d.n_frames - 1
        if f >= last:
            if self.checks["loop"].isChecked():
                self.fpos, f = 0.0, 0
            else:
                self.timer.stop()
                self.btn_play.setText("Play")
                self.seek(last)
                return
        self.tick += 1
        self.seek(f, full=(self.tick % 3 == 0))

    # ---- drawing ----
    def _placeholder(self, text):
        for fig, canvas in ((self.fig3, self.canvas3), (self.fig2, self.canvas2)):
            fig.clear()
            fig.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, fontsize=13)
            canvas.draw_idle()
        self.scene.ready = False
        self.table.setRowCount(0)
        self.readout.setText("")

    def draw(self):
        r = self.win.results
        if r is None:
            self.timer.stop()
            self.btn_play.setText("Play")
            self.dyn, self.key = None, None
            self._placeholder("No results yet.\nType 'load' to read the sim's CSV, or 'run'.")
            return
        i, _ = self.win.selector.values()
        d, key = self.win.get_dynamics()
        if key != self.key:
            self.dyn, self.key = d, key
            self.scene.build(r, d, self.user_exag)
            self.slider.blockSignals(True)
            self.slider.setRange(0, d.n_frames - 1)
            self.slider.blockSignals(False)
            self.frame = min(i * d.n_sub, d.n_frames - 1)
            self.fpos = float(self.frame)
        elif int(d.pt_index[self.frame]) != i:        # the orbit-point slider was moved by hand
            self.frame = min(i * d.n_sub, d.n_frames - 1)
            self.fpos = float(self.frame)
        self.seek(self.frame)

    def seek(self, f, full=True):
        d, r = self.dyn, self.win.results
        if d is None or r is None:
            return
        f = int(np.clip(f, 0, d.n_frames - 1))
        self.frame = f
        self.slider.blockSignals(True)
        self.slider.setValue(f)
        self.slider.blockSignals(False)
        i = int(d.pt_index[f])
        # Keep whichever bias the user selected; do NOT replace it with a time profile.
        j = int(self.win.selector.values()[1])
        d.selected_bias_index = j
        if self.win.selector.values()[0] != i:
            self.win.selector.set(pt=i)
            self.win.sync_labels()
        self.scene.update(f, full)
        self.canvas3.draw_idle()
        if full:
            self.canvas2.draw_idle()
            self._update_table(f, i, j)
            self._update_readout(f, i, j)

    def _update_readout(self, f, i, j):
        d, r = self.dyn, self.win.results
        t = r.times[0] + timedelta(seconds=f * d.h)
        env = r.env
        V = d.V_bias[j]
        self.readout.setText(
            f"Orbit point {i + 1}/{len(r.t_min)}  |  {t:%Y-%m-%d %H:%M:%S} UTC  |  "
            f"V_bias = {V:+.2f} V  |  lat {env['lat'][i]:.1f}, lon {env['lon'][i]:.1f}  |  "
            f"heading {r.heading[i]:.1f} deg\n"
            f"Total force: in-plane {d.F_in_tot[i, j] * 1e6:+.3f} uN, "
            f"out-of-plane {d.F_out_tot[i, j] * 1e6:+.3f} uN  |  "
            f"accumulated impulse: in-plane {d.imp_in[f, j] * 1e6:+.1f} uN.s, "
            f"out-of-plane {d.imp_out[f, j] * 1e6:+.1f} uN.s  |  "
            f"max deflection now: in-plane {d.abs_in[f, j] * 1e3:.2f} mm, "
            f"out-of-plane {d.abs_out[f, j] * 1e3:.2f} mm "
            f"(end mass: {d.y_in[f, j, -1] * 1e3:+.2f} / "
            f"{d.y_out[f, j, -1] * 1e3:+.2f} mm)  |  drawn x{self.scene.exag:g}"
        )

    def _update_table(self, f, i, j):
        d, r = self.dyn, self.win.results
        self.table.setRowCount(len(r.s) + 1)
        rows = [
            [f"P{k + 1}", f"{r.s[k]:.2f}", f"{d.f_in[i, j, k]:+.3e}",
             f"{d.f_out[i, j, k]:+.3e}",
             f"{d.pt_in[f, j, k] * 1e3:+.3f}",
             f"{d.pt_out[f, j, k] * 1e3:+.3f}"]
            for k in range(len(r.s))
        ]
        rows.append([
            "End mass", f"{r.p.length:.2f}", "-", "-",
            f"{d.y_in[f, j, -1] * 1e3:+.3f}",
            f"{d.y_out[f, j, -1] * 1e3:+.3f}"
        ])
        for k, vals in enumerate(rows):
            for c, v in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(v)
                item.setTextAlignment(QtCore.Qt.AlignCenter)
                if c == 0 and k < len(self.scene.cols):
                    item.setForeground(QtGui.QBrush(QtGui.QColor(self.scene.cols[k])))
                self.table.setItem(k, c, item)


# ----------------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------------
HELP = """\
Commands
  load [file]           read Tether_Force_Telemetry.csv from Tether_Data_Sim.py (default:
                        data_handling_tether/Tether_Force_Telemetry.csv) instead of re-running
  setup                 guided prompts for the main inputs (Enter keeps the default)
  show                  list the current inputs
  set <name> <value>    change one input, e.g.  set length 250
  props                 gravity-gradient tension and natural frequencies
  run                   run the simulation (can take a while)
  point <n>             select orbit point n          (or use the sliders)
  bias <V>              select the bias nearest to V volts (also fixes the deflection bias)
  profile                legacy command; deflection now evaluates every V_bias at every orbit point
                        and propagates each bias independently. Use the bias slider or "bias <V>" to select one.
  table                 force table for the selected point and bias
  summary               headline results for the whole run
  export                write the force results to CSV
  play / pause          animate the 3D tether deflection (Deflection tab)
  speed <x>             animation speed, e.g. speed 0.5 or speed 4
  scale <auto|x>        exaggeration of the drawn lateral deflection
  defl                  deflection and impulse summary at the selected bias
  clear / help / quit

Input names
  length diameter sat_mass end_mass material density youngs
  duration_h step_s vmin vmax vsteps points damping substeps
  (material: aluminium, copper, or other -> then set density and youngs)
  damping = modal damping ratio of the deflection model (default 0.01)
  substeps = animation frames per orbit step (default 10)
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
        self._dyn = None
        self._dyn_key = None

        self.console = Console()
        self.selector = Selector()
        self.forces = ForcesTab(self)
        self.positions = PositionsTab(self)
        self.environment = EnvironmentTab(self)
        self.deflection = DeflectionTab(self)
        self.tab_list = (self.forces, self.positions, self.environment, self.deflection)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.forces, "Forces")
        self.tabs.addTab(self.positions, "Positions")
        self.tabs.addTab(self.environment, "Environment")
        self.tabs.addTab(self.deflection, "Deflection (3D)")

        split = QtWidgets.QSplitter()
        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        rlay.setContentsMargins(4, 4, 4, 4)
        rlay.addWidget(self.selector)
        rlay.addWidget(self.tabs, 1)
        split.addWidget(self.console)
        split.addWidget(right)
        split.setSizes([480, 1020])
        self.setCentralWidget(split)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(260)
        self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("Ready")

        self.console.submitted.connect(self.handle)
        self.selector.bias_moved.connect(self._bias_moved)
        self.selector.changed.connect(self.refresh)
        self.tabs.currentChanged.connect(self._tab_changed)

        self.console.write("TETHER MECHANICS CONSOLE", ACCENT)
        self.console.write("Lorentz-force explorer for an electrodynamic tether.")
        self.console.write("Type 'load' to read the CSV from Tether_Data_Sim.py, 'setup' to enter inputs, "
                           "or 'run' to use the defaults. 'help' lists commands.\n", MUTED)
        self.refresh()
        self.console.inp.setFocus()

    # ---- drawing ----
    def sync_labels(self):
        if self.results is not None:
            i, j = self.selector.values()
            r = self.results
            self.selector.pt_label.setText(f"orbit point: {i + 1}/{len(r.t_min)}   t = {r.t_min[i]:.1f} min")
            self.selector.bias_label.setText(f"V_bias: {r.V_bias[j]:+.2f} V")

    def refresh(self):
        self.sync_labels()
        self.tab_list[self.tabs.currentIndex()].draw()

    def _tab_changed(self, _):
        if self.tabs.currentWidget() is not self.deflection:
            self.deflection.timer.stop()
            self.deflection.btn_play.setText("Play")
        self.refresh()

    def get_dynamics(self):
        """Deflection model containing the full orbit x bias sweep."""
        p, r = self.params, self.results
        key = (id(r), p.damping, p.substeps)
        if key != self._dyn_key:
            d = tether_dynamics(r, p.damping, p.substeps)
            self._dyn, self._dyn_key = d, key
        return self._dyn, key

    def _bias_moved(self):
        """Bias slider selects which of the independently propagated bias solutions is shown."""
        if self.results is not None and self.tabs.currentWidget() is self.deflection:
            self.deflection.draw()

    # ---- command handling ----
    def handle(self, line):
        self.console.echo(line)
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
            "load": self.cmd_load,
            "point": self.cmd_point,
            "bias": self.cmd_bias,
            "profile": self.cmd_profile,
            "table": lambda a: self.cmd_table(),
            "summary": lambda a: self.cmd_summary(),
            "export": lambda a: self.cmd_export(),
            "play": lambda a: self.cmd_play(),
            "animate": lambda a: self.cmd_play(),
            "pause": lambda a: self.deflection.pause(),
            "speed": self.cmd_speed,
            "scale": self.cmd_scale,
            "defl": lambda a: self.cmd_defl(),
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
        if args[0].lower() in ("damping", "substeps") and self.results is not None:
            self.refresh()          # the deflection model is cheap to recompute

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

    def _start_worker(self, params, data=None):
        self.worker = Worker(params, data)
        self.worker.log.connect(lambda s: self.console.write(s, MUTED))
        self.worker.progress.connect(self.progress.setValue)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.statusBar().showMessage("Running simulation ...")
        self.worker.start()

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
        self._start_worker(replace(p))

    def cmd_load(self, args):
        """Load the force telemetry written by Tether_Data_Sim.py."""
        if self.worker is not None and self.worker.isRunning():
            raise ValueError("a simulation is already running")
        path = args[0] if args else default_force_csv()
        if not os.path.isfile(path):
            raise ValueError(f"file not found: {path}")
        try:
            data = read_force_csv(path)
        except Exception as e:
            raise ValueError(f"could not read {path}: {e}")
        c, p = self.console, self.params
        p.length, p.points, p.step_s = data["length"], data["n_pts"], data["step_s"]
        p.duration_h = data["n_orb"] * data["step_s"] / 3600.0
        p.vmin, p.vmax, p.vsteps = float(data["V_bias"].min()), float(data["V_bias"].max()), len(data["V_bias"])
        if data["times"][0] != INIT_TIME:
            c.write(f"WARNING: the CSV starts at {data['times'][0]:%Y-%m-%d %H:%M:%S}, not "
                    f"{INIT_TIME:%Y-%m-%d %H:%M:%S}; the orbit is always propagated from the latter.", RED)
        props = read_tether_properties(os.path.dirname(os.path.abspath(path)))
        if props is not None:
            try:
                p.material = str(props["material"])
                p.density, p.youngs = float(props["density"]), float(props["youngs_modulus"])
                p.diameter = float(props["tether_diameter"])
                p.sat_mass, p.end_mass = float(props["main_satellite_mass"]), float(props["end_mass"])
                c.write(f"Tether properties read from {TETHER_PROPERTIES_CSV}.", MUTED)
            except (KeyError, ValueError):
                c.write(f"{TETHER_PROPERTIES_CSV} is incomplete; keeping the current material and masses.", RED)
        else:
            c.write(f"{TETHER_PROPERTIES_CSV} not found next to the CSV; the deflection model uses the "
                    "current material, diameter and masses ('show', 'set').", RED)
        c.write(f"Loaded {path}: {data['n_orb']} orbit points x {len(data['V_bias'])} biases "
                f"({p.vmin:g} to {p.vmax:g} V) x {data['n_pts']} tether points, "
                f"{p.length:g} m tether, {p.step_s:g} s steps.", MUTED)
        self._start_worker(replace(p), data)

    def on_failed(self, tb):
        self.progress.setVisible(False)
        self.statusBar().showMessage("Simulation failed")
        self.console.write("Simulation failed:\n" + tb, RED)

    def on_done(self, res):
        self.progress.setVisible(False)
        self.statusBar().showMessage("Done")
        self.deflection.timer.stop()
        self.deflection.btn_play.setText("Play")
        self.results = res
        n_orb, n_v = len(res.t_min), len(res.V_bias)
        start_bias = int(np.nanargmax(np.abs(res.F_signed[0]))) if np.isfinite(res.F_signed[0]).any() else n_v - 1
        self.selector.configure(n_orb, n_v, 0, start_bias)
        self.profile = ("ramp", ())
        self.console.write("Simulation finished.\n", GREEN)
        self.cmd_summary()
        self.refresh()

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
        self.profile = ("const", (float(self.results.V_bias[j]),))
        self.console.write("Deflection bias set to this constant value; 'profile ramp' restores a varying bias.", MUTED)
        self.refresh()
        self.cmd_table()

    def cmd_profile(self, args):
        self.need_results()
        self.console.write(
            "Deflection no longer uses a single time-varying bias profile. "
            "Every V_bias is evaluated at every orbit point and propagated independently.",
            GREEN)
        self.console.write(
            "Use the bias slider or 'bias <V>' to select which bias trajectory is displayed.",
            MUTED)

    def need_results(self):
        if self.results is None:
            raise ValueError("no results yet. Type 'load' or 'run' first.")

    # ---- animation ----
    def cmd_play(self):
        self.need_results()
        self.tabs.setCurrentWidget(self.deflection)
        self.deflection.play()

    def cmd_speed(self, args):
        if len(args) != 1:
            raise ValueError("usage: speed <multiplier>, e.g. speed 0.5")
        v = float(args[0])
        if not 0.05 <= v <= 50:
            raise ValueError("speed must be between 0.05 and 50")
        self.deflection.set_speed(v)
        self.console.write(f"Animation speed = {v:g}x", GREEN)

    def cmd_scale(self, args):
        if len(args) != 1:
            raise ValueError("usage: scale <auto|multiplier>")
        if args[0].lower() == "auto":
            self.deflection.set_scale(None)
            self.console.write("Lateral exaggeration: automatic", GREEN)
            return
        v = float(args[0])
        if v <= 0:
            raise ValueError("scale must be positive")
        self.deflection.set_scale(v)
        self.console.write(f"Lateral exaggeration = x{v:g}", GREEN)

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

    def cmd_defl(self):
        self.need_results()
        r = self.results
        d, _ = self.get_dynamics()
        j = self.selector.values()[1]
        V = r.V_bias[j]
        c = self.console
        c.write(f"Tether deflection for selected bias: {V:+.2f} V  "
                f"(all {len(r.V_bias)} bias values are evaluated at every orbit point; "
                f"damping ratio {d.damping:g}, {d.n_sub} sub-steps per orbit step)")
        c.write(f"  satellite end fixed, end mass free: tension T = {d.tension_N:.4g} N, "
                f"end-mass swing mode = {d.freqs_hz[0]:.4g} Hz (period {1 / d.freqs_hz[0] / 60:.1f} min), "
                f"next mode = {d.freqs_hz[1]:.4g} Hz")
        c.write(f"  peak in-plane deflection     = {d.peak_in_by_bias[j] * 1e3:.3f} mm  at orbit pt "
                f"{d.pt_index[d.frame_peak_in_by_bias[j]] + 1}")
        c.write(f"  peak out-of-plane deflection = {d.peak_out_by_bias[j] * 1e3:.3f} mm  at orbit pt "
                f"{d.pt_index[d.frame_peak_out_by_bias[j]] + 1}")
        c.write(f"  accumulated impulse at the end: in-plane {d.imp_in[-1, j] * 1e6:+.2f} uN.s, "
                f"out-of-plane {d.imp_out[-1, j] * 1e6:+.2f} uN.s")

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
        self.cmd_defl()
        c.write("Use 'play' for the 3D deflection, 'point <n>' / 'bias <V>' or the sliders to inspect, "
                "'table' for the details.", MUTED)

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