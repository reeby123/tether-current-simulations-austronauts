#!/usr/bin/env python3
"""
Filename: Tether_Visualiser.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0 
Updated Author:
Updated: 


 Mechanics Console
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
    Deployment   the tether paid out straight down through a barber pole: launch velocity, wraps and friction
                 are set on the tab; animation of the deployment with speed, tension and energy against length
    Positions    where each force point sits (orbit position + tether schematic)
    Environment  plasma density/temperature, magnetic field, EMF, and the ion composition (with the
                 equivalent ion mass) along the orbit; the plots scroll vertically

Orbit: circular, altitude 100 to 1000 km. Orbit type 'sso' (sun-synchronous) computes the inclination from the
altitude; 'custom' uses the inclination you enter (typing an inclination switches the type to custom).

Current sign convention: tether current is positive UP the tether (towards the satellite, away from the end
mass) and negative down. The force direction used as the "reference bearing" is the one for upward current.

Animation axis convention: x = along-track (+ = direction of travel), y = cross-track
(+ = left of travel), z = up, away from the Earth's surface (right-handed).

The force model uses the current profile along the tether returned by the Physics model, so the
current varies along the tether. Set config.ATTENUATE_CURRENT = False (tether_mechanics/config.py) to
force a uniform current (equal to the endpoint current) instead.

This file holds the GUI only. The physics lives in the tether_mechanics package:

    tether_mechanics/
        config.py        mission setup and model switches
        params.py        Params dataclass and apply_param
        orbit_elements.py  altitude / inclination / orbit type -> orbital elements (sun-synchronous inclination)
        orbit.py         orbit propagation, plasma and magnetic field
        forces.py        Lorentz force per metre, current profile, along/cross-track components
        integration.py   force-point quadrature, vector totals, bias-sweep averages
        torque.py        tether-induced torque and ADCS restoring torque
        vibration.py     transverse deflection of the tether under the time-varying bias
        simulation.py    run_engine (orbit + forces + totals)
        deployment.py    barber-pole deployment solver (self-contained: launch energy, pole tension, friction)

Run it from the repo root (next to Tether_Data_Sim.py and the tether_mechanics folder):

    python Tether_Visualiser.py

Requires PyQt5 and matplotlib (plus the project's Physics package).
"""

import os
import sys
import csv
import glob
import html
import shlex
import traceback
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from scipy import constants

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.cm
import matplotlib.colors
import matplotlib.ticker
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavToolbar,
)
from PyQt5 import QtCore, QtGui, QtWidgets

from Physics.FinalTetherCurrentModels.tether_current_determination import equivalent_ion_mass
from Tether_Data_Sim import (
    OUTPUT_DIR, MATERIALS, SAT_TOL, tether_modal_analysis,
)

from tether_mechanics import (
    config, Params, PARAM_INFO, SETUP_ORDER, apply_param,
    semi_major_axis_m, effective_inclination_deg,
    run_engine, run_vibration, tether_current_profiles,
    mean_force_per_metre, end_mass_force_per_metre,
    adcs_restoring_torque, adcs_summary_lines,
    DeployParams, DEPLOY_PARAM_INFO, DEPLOY_CHOICES, apply_deploy_param, run_deployment,
    deployment_summary_lines, deployment_rows,
)
from tether_mechanics.utils import scalar

from tether_mechanics.deployment import (
    parse_wraps_schedule, format_wraps_schedule, check_stage_triggers, suggest_next_stage,
)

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
PURPLE = "#c58cff"

ION_COLORS = {"O+": ACCENT, "H+": ORANGE, "He+": GREEN, "O2+": PURPLE, "NO+": RED}

# Ion composition by altitude, for plotting only. This is a copy of the table inside equivalent_ion_mass()
# in tether_current_determination.py (left untouched there), so keep the two in step if that table changes.
# Columns: altitude_km, O+, H+, He+, O2+, NO+  (percent)
ION_SPECIES = ("O+", "H+", "He+", "O2+", "NO+")
ION_TABLE = np.array([
    [100,     0,     0,     0,    20,    80],
    [120,     2,     0,     0,    12,    86],
    [150,    10,     0,     0,    10,    80],
    [175,    22,     0,     0,    15,    63],
    [200,    42,     0,     0,    20,    38],
    [225,    70,     0,     0,    12,    18],
    [250,    94,     0,     0,     3,     3],
    [300,    97,     2,     1,     0,     0],
    [400,    94,     4,     2,     0,     0],
    [500,    86,    11,     3,     0,     0],
    [600,    73,    23,     4,     0,     0],
    [700,    60,    35,     5,     0,     0],
    [800,    50,    45,     5,     0,     0],
    [900,    39,    54,     6,     0,     0],
    [1000,   31,    62,     7,     0,     0],
], dtype=float)


def ion_fractions(altitude_km):
    """Fractional composition (O+, H+, He+, O2+, NO+; sums to 1) at an altitude, as equivalent_ion_mass() sees it."""
    alt = float(np.clip(np.asarray(altitude_km, dtype=float).ravel()[0], ION_TABLE[0, 0], ION_TABLE[-1, 0]))
    frac = np.array([np.interp(alt, ION_TABLE[:, 0], ION_TABLE[:, i]) for i in range(1, 6)])
    return frac / frac.sum()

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


class ScrollableCanvas(FigureCanvas):
    """Figure canvas that passes the mouse wheel on to the QScrollArea around it."""

    def wheelEvent(self, event):
        event.ignore()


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
        ("Orbit", ["altitude_km", "orbit_type", "inclination_deg", "duration_h", "step_s", "prop_s", "lookup_s"]),
        ("Bias sweep (forces)", ["vmin", "vmax", "vsteps", "points"]),
        ("Vibration animation", ["damping", "anim_sweeps", "waveform", "mean_force"]),
        ("ADCS torque", ["attach_offset"]),
    ]
    CHOICES = {"material": ["aluminium", "copper", "other"], "orbit_type": ["sso", "custom"],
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
            elif not (w.hasFocus() and w.isModified()):      # never overwrite text being typed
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
        v_bearing = np.arctan2(scalar(pt.v_east), scalar(pt.v_north))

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
                scalar(orbit_pt.v_east), scalar(orbit_pt.v_north)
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
        avi.set_ylabel("I_end (mA, + up)", fontsize=8, color=RED)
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
            + "\nForce arrow: green = positive (upward) drive current, red = negative (downward); it flips 180 deg with the current.")
        self.show_frame(0)
        self.play()


# ----------------------------------------------------------------------------
# I-V curves: the sweep at each orbit point
# ----------------------------------------------------------------------------
def export_iv_curves(r, points=None, out_dir=config.IV_EXPORT_DIR):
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
            w.writerow(["V_bias (V)", "I_endpoint (A, + up the tether)"])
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
    ax.set_ylabel("measured current (mA, + up)")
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
    ax2.set_ylabel("measured current (mA, + up)")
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
            "to the endpoint current at s = L. Positive = current flowing up the tether (towards the satellite); negative = down (towards the end mass).")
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
        model = ("current profile from oml_tether_current" if config.ATTENUATE_CURRENT
                 else "uniform current equal to the endpoint current (config.ATTENUATE_CURRENT = False)")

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
        ax1.set_ylabel("current (mA, + up the tether)")
        ax1.set_title(f"Current along the tether, V_bias = {Vb:+.1f} V", fontsize=10)
        ax1.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="best")

        # ---- current against bias at three positions ----
        for frac, col in ((0.0, MUTED), (0.5, GREEN), (1.0, ACCENT)):
            k = int(round(frac * (len(s) - 1)))
            ax2.plot(V, I[:, k] * mA, color=col, lw=1.4, label=f"s = {s[k]:.3g} m")
        ax2.axvline(Vb, color=ORANGE, lw=0.8)
        ax2.axhline(0, color=GRID, lw=0.8)
        ax2.set_xlabel("V_bias (V)")
        ax2.set_ylabel("current (mA, + up the tether)")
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
        end = config.TETHER_SATELLITE_END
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


# ----------------------------------------------------------------------------
# Deployment: the tether paid out straight down through a barber pole
# ----------------------------------------------------------------------------
def build_deployment_plots(fig, d):
    """Draw the deployment figure for the result d (from tether_mechanics.deployment) and return a namespace holding
    the moving artists (h.animated is a list of (axes, artist))."""
    fig.clear()
    L, lam = d.L, d.lam
    m = d.moving
    gs = fig.add_gridspec(4, 2, width_ratios=[0.8, 1.5])
    h = SimpleNamespace()

    # ---- the tether hanging straight down from the satellite (z up, so the end mass is at z = -l) ----
    a0 = fig.add_subplot(gs[:, 0])
    style_axes(a0)
    a0.set_xlim(-1.0, 1.0)
    a0.set_ylim(-1.1 * L, 0.14 * L)
    a0.set_xticks([])
    a0.set_ylabel("z: up from the satellite (m)", fontsize=8)
    a0.set_title("Deploying straight down (z up)", color=TEXT, fontsize=10)
    a0.axhline(-L, color=MUTED, lw=0.8, ls="--")
    a0.annotate(f"full length {L:g} m", (0.95, -L), xytext=(0, 4), textcoords="offset points", ha="right",
                color=MUTED, fontsize=8)
    if d.brake_start > 0:
        a0.axhline(-d.brake_start, color=ORANGE, lw=0.8, ls=":")
        a0.annotate("pole acts from here", (-0.95, -d.brake_start), xytext=(0, 4), textcoords="offset points",
                    color=ORANGE, fontsize=8)
    
    if d.wraps_by == "length":
        for x, w in d.schedule:
            a0.axhline(-x, color=PURPLE, lw=0.7, ls=":")
            a0.annotate(f"{w:g} wraps", (0.95, -x), xytext=(0, 3), textcoords="offset points", ha="right",
                    color=PURPLE, fontsize=7)
    
    a0.add_patch(Rectangle((0.15, 0.0), 0.35, 0.1 * L, fc=PANEL, ec=ORANGE, lw=1.5))          # barber pole
    a0.annotate("barber pole", (0.5, 0.05 * L), xytext=(4, 0), textcoords="offset points", color=ORANGE,
                fontsize=8, va="center")
    a0.plot([0], [0], "s", color=GREEN, ms=12)
    a0.annotate("satellite", (-0.1, 0), xytext=(-4, 0), textcoords="offset points", ha="right", color=GREEN,
                fontsize=8)
    h.line, = a0.plot([0, 0], [0, 0], color="white", lw=2.0)
    h.endm, = a0.plot([0], [0], "o", color=RED, ms=9)
    h.txt = a0.text(0.03, 0.02, "", transform=a0.transAxes, va="bottom", color=TEXT, fontsize=8)

    # ---- speed against time ----
    a1 = fig.add_subplot(gs[0, 1])
    style_axes(a1)
    a1.plot(d.t, d.v, color=GREEN)
    if np.ptp(d.n_wraps[d.moving]) > 0:
        a1w = a1.twinx()
        a1w.step(d.t[d.moving], d.n_wraps[d.moving], where="post", color=PURPLE, lw=1.0)
        a1w.set_ylabel("wraps", fontsize=8, color=PURPLE)
        a1w.tick_params(colors=MUTED, labelsize=8)
        for sp in a1w.spines.values():
            sp.set_color(GRID)
    a1.set_ylabel("speed (m/s)", fontsize=8)
    a1.set_xlabel("time (s)", fontsize=8)
    a1.set_title("Deployment speed (purple: wraps)" if np.ptp(d.n_wraps[d.moving]) > 0 else "Deployment speed",
                 color=TEXT, fontsize=10)
    h.cur1 = a1.axvline(d.t[0], color="white", lw=0.8)

    # ---- speed against deployed length, with the speed above which the pole's multiplier does not apply ----
    a2 = fig.add_subplot(gs[1, 1])
    style_axes(a2)
    a2.plot(d.l[m], d.v[m], color=GREEN, label="speed")
    a2.plot(d.l[m], np.sqrt(d.T0[m] / lam), color=RED, ls="--", lw=1.0, label="sqrt(T0 / lambda)")
    if d.brake_start > 0:
        a2.axvline(d.brake_start, color=ORANGE, lw=0.8, ls=":")
    a2.set_ylabel("speed (m/s)", fontsize=8)
    a2.set_xlabel("deployed length (m)", fontsize=8)
    a2.set_title("Speed against length (pole multiplier works below the dashed line)", color=TEXT, fontsize=9)
    a2.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    h.dot2, = a2.plot([d.l[0]], [d.v[0]], "o", color=ORANGE)

    # ---- tension against deployed length ----
    a3 = fig.add_subplot(gs[2, 1])
    style_axes(a3)
    a3.plot(d.l[m], d.T0[m] * 1e3, color=ACCENT, label="T0: natural tension (drive)")
    a3.plot(d.l[m], d.tension[m] * 1e3, color=ORANGE, label="tension in the tether (pole + friction)")
    if np.max(d.amp_arr) > 1.0:
        cap = np.where(d.l >= d.brake_start, d.T0 * d.amp_arr, np.nan)
        a3.plot(d.l[m], cap[m] * 1e3, color=MUTED, ls="--", lw=1.0, label="holding capacity T0 x multiplier")
    a3.set_ylabel("tension (mN)", fontsize=8)
    a3.set_xlabel("deployed length (m)", fontsize=8)
    a3.set_title("Tension", color=TEXT, fontsize=10)
    a3.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    h.cur3 = a3.axvline(d.l[0], color="white", lw=0.8)

    # ---- energy of the end mass against deployed length ----
    a4 = fig.add_subplot(gs[3, 1])
    style_axes(a4)
    a4.plot(d.l[m], d.KE[m] * 1e3, color=GREEN, label="kinetic energy")
    a4.plot(d.l[m], d.W_brake[m] * 1e3, color=ORANGE, label="absorbed by the pole")
    a4.plot(d.l[m], d.W_friction[m] * 1e3, color=RED, label="absorbed by friction")
    a4.plot(d.l[m], d.W_gravity_gradient[m] * 1e3, color=ACCENT, label="gravity-gradient work")
    a4.set_ylabel("energy (mJ)", fontsize=8)
    a4.set_xlabel("deployed length (m)", fontsize=8)
    a4.set_title("Energy: launch energy is absorbed along the length", color=TEXT, fontsize=10)
    a4.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    h.cur4 = a4.axvline(d.l[0], color="white", lw=0.8)

    h.animated = [(a0, h.line), (a0, h.endm), (a0, h.txt), (a1, h.cur1), (a2, h.dot2), (a3, h.cur3), (a4, h.cur4)]
    return h


def update_deployment_frame(h, d, k):
    """Move the deployment artists to frame k."""
    l, v = float(d.l[k]), float(d.v[k])
    h.line.set_data([0.0, 0.0], [0.0, -l])
    h.endm.set_data([0.0], [-l])
    if d.moving[k]:
        state = "deploying"
    else:
        state = "end of the tether reached" if d.reached_end else "stopped, held by the barber pole"
    h.txt.set_text(f"t = {d.t[k]:.1f} s   {state}\nlength {l:.2f} m   speed {v:.3f} m/s\n"
                   f"tension {d.tension[k] * 1e3:.4f} mN   (natural tension T0 {d.T0[k] * 1e3:.4f} mN)\n"
                   f"barber pole: {d.n_wraps[k]:g} wraps (multiplier x{d.amp_arr[k]:.3g})")
    h.cur1.set_xdata([d.t[k]])
    h.dot2.set_data([l], [v])
    h.cur3.set_xdata([l])
    h.cur4.set_xdata([l])


class DeployPlayer(AnimationTab):
    """Animation and plots of one deployment run. Playback, scrubbing and speed come from AnimationTab."""

    def placeholder(self):
        self.fig.clear()
        self.fig.text(0.5, 0.5, "No deployment yet.\nSet the inputs on the left and press Run deployment "
                      "(or type 'deploy').", ha="center", va="center", color=MUTED, fontsize=13)
        self.canvas.draw_idle()

    def show_frame(self, k, from_scrub=False):
        self.k = k
        update_deployment_frame(self.h, self.v, k)
        if not from_scrub:
            self.scrub.blockSignals(True)
            self.scrub.setValue(k)
            self.scrub.blockSignals(False)
        self._blit()

    def set_data(self, d):
        self.pause()
        self.v = d
        self.k, self.t_play = 0, 0.0
        self.set_speed(max(0.02, float(d.t[-1]) / 30.0))                 # about 30 s of playback
        self.bg = None
        self.h = build_deployment_plots(self.fig, d)
        self.animated = self.h.animated
        for _, art in self.animated:
            art.set_animated(True)
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, len(d.t) - 1)
        self.scrub.setValue(0)
        self.scrub.blockSignals(False)
        self.btn.setEnabled(True)
        self.readout.setText("\n".join(deployment_summary_lines(d)))
        self.show_frame(0)
        self.play()


class DeploymentTab(QtWidgets.QWidget):
    """Deployment inputs (launch velocity, barber pole, friction) on the left, the animation and plots on the right.
    The tether length, end mass, material, diameter and orbit altitude come from the main inputs."""
    GROUPS = [
        ("Launch velocity", ["velocity_source", "deploy_speed", "spring_k", "spring_x_initial", "spring_x_final"]),
        ("Barber pole", ["wraps", "friction_mu", "pole_radius", "pole_height", "brake_start"]),
        ("Natural tension and friction", ["t0_source", "t0_constant", "include_drive", "spool_friction"]),
        ("Simulation", ["sim_time"]),
    ]

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.dp = DeployParams()
        self.fields = {}
        inner = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 4, 0)
        for title, keys in self.GROUPS:
            box = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(box)
            form.setContentsMargins(8, 6, 8, 6)
            form.setVerticalSpacing(4)
            for key in keys:
                label, unit, _, _, _ = DEPLOY_PARAM_INFO[key]
                if key in DEPLOY_CHOICES:
                    w = QtWidgets.QComboBox()
                    w.addItems(list(DEPLOY_CHOICES[key]))
                    w.activated[str].connect(lambda text, k=key: self.commit(k, text))
                else:
                    w = QtWidgets.QLineEdit()
                    w.editingFinished.connect(lambda k=key: self.commit(k, self.fields[k].text()))
                    if key == "wraps_schedule":
                        w.setPlaceholderText("e.g. 100:1, 200:2   (m or s : wraps)")
                self.fields[key] = w
                form.addRow(label + (f" ({unit})" if unit and unit != "yes/no" else ""), w)
            lay.addWidget(box)
            if title == "Barber pole":
                lay.addWidget(self.build_stage_box())
        self.shared = QtWidgets.QLabel("")
        self.shared.setWordWrap(True)
        self.shared.setStyleSheet(f"color:{MUTED}; font-size:8pt;")
        lay.addWidget(self.shared)
        lay.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        run = QtWidgets.QPushButton("Run deployment")
        run.clicked.connect(win.deploy_clicked)
        left = QtWidgets.QWidget()
        left.setFixedWidth(360)
        llay = QtWidgets.QVBoxLayout(left)
        llay.setContentsMargins(0, 0, 0, 0)
        llay.addWidget(scroll, 1)
        llay.addWidget(run)
        self.player = DeployPlayer(win)
        row = QtWidgets.QHBoxLayout(self)
        row.addWidget(left)
        row.addWidget(self.player, 1)
        self.refresh_fields()

    def commit(self, key, text):
        self.win.set_deploy_param(key, text)

        # ---- wraps stages: a table with any number of rows ----
    def build_stage_box(self):
        box = QtWidgets.QGroupBox("Wraps stages (change the wraps during deployment)")
        v = QtWidgets.QVBoxLayout(box)
        form = QtWidgets.QFormLayout()
        combo = QtWidgets.QComboBox()
        combo.addItems(list(DEPLOY_CHOICES["wraps_by"]))
        combo.activated[str].connect(lambda text: self.commit("wraps_by", text))
        self.fields["wraps_by"] = combo
        form.addRow("Stages trigger on (constant = no stages)", combo)
        v.addLayout(form)
        self.stage_hint = QtWidgets.QLabel("")
        self.stage_hint.setWordWrap(True)
        self.stage_hint.setStyleSheet(f"color:{MUTED}; font-size:8pt;")
        v.addWidget(self.stage_hint)
        self.stage_table = QtWidgets.QTableWidget(0, 2)
        self.stage_table.setMinimumHeight(150)
        self.stage_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.stage_table.itemChanged.connect(self.on_stage_edited)
        v.addWidget(self.stage_table)
        buttons = QtWidgets.QHBoxLayout()
        for text, fn in (("Add stage", self.add_stage), ("Remove selected", self.remove_stage),
                         ("Clear all", self.clear_stages)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            buttons.addWidget(b)
        v.addLayout(buttons)
        return box

    def current_stages(self):
        try:
            return parse_wraps_schedule(self.dp.wraps_schedule)
        except ValueError:
            return []

    def refresh_stage_table(self):
        by = self.dp.wraps_by
        stages = self.current_stages()
        self._updating = True
        try:
            self.stage_table.setRowCount(len(stages))
            for r, row in enumerate(stages):
                for c, val in enumerate(row):
                    item = QtWidgets.QTableWidgetItem(f"{val:g}")
                    item.setTextAlignment(QtCore.Qt.AlignCenter)
                    self.stage_table.setItem(r, c, item)
            first = {"length": "Deployed length reached (m)", "time": "Time since release (s)"}.get(
                by, "Trigger (choose length or time)")
            self.stage_table.setHorizontalHeaderLabels([first, "Wraps from then on"])
        finally:
            self._updating = False
        if by == "constant":
            self.stage_hint.setText("Stages are off: the pole keeps the starting wraps set above. Press Add stage "
                                    "(or choose length or time) to change the wraps during deployment.")
        else:
            what = "deployed length" if by == "length" else "time since release"
            tail = f" Length stages must be shorter than the tether ({self.win.params.length:g} m)." if by == "length" else ""
            self.stage_hint.setText(f"The pole starts with {self.dp.wraps:g} wraps (above). Each row sets the wraps "
                                    f"once the {what} reaches its trigger. Add as many stages as you like; edit a "
                                    f"cell to change it; rows sort themselves.{tail}")

    def stages_from_table(self):
        out = []
        for r in range(self.stage_table.rowCount()):
            try:
                out.append((float(self.stage_table.item(r, 0).text()), float(self.stage_table.item(r, 1).text())))
            except (ValueError, AttributeError):
                raise ValueError(f"stage {r + 1}: enter numbers for the trigger and the wraps")
        return sorted(out)

    def on_stage_edited(self, _item):
        if not self._updating:
            QtCore.QTimer.singleShot(0, self.apply_stage_edits)      # after the cell editor has closed

    def apply_stage_edits(self):
        if self.dp.wraps_by == "constant":
            self.win.set_deploy_param("wraps_by", "length")
        try:
            stages = self.stages_from_table()
            check_stage_triggers(stages, self.dp.wraps_by, self.win.params.length)
        except ValueError as e:
            self.win.console.write(f"Error: {e}", RED)
            self.stage_table.setStyleSheet(f"border: 1px solid {RED};")
            return
        self.stage_table.setStyleSheet("")
        self.win.set_deploy_param("wraps_schedule", format_wraps_schedule(stages))

    def add_stage(self):
        stages = self.current_stages()
        if self.dp.wraps_by == "constant":
            self.win.set_deploy_param("wraps_by", "length")
        try:
            stages.append(suggest_next_stage(stages, self.dp.wraps_by, self.win.params.length, self.dp.wraps))
        except ValueError as e:
            self.win.console.write(f"Error: {e}", RED)
            return
        self.win.set_deploy_param("wraps_schedule", format_wraps_schedule(stages))

    def remove_stage(self):
        stages = self.current_stages()
        rows = sorted({i.row() for i in self.stage_table.selectedIndexes()}) or ([len(stages) - 1] if stages else [])
        stages = [s for i, s in enumerate(stages) if i not in rows]
        self.win.set_deploy_param("wraps_schedule", format_wraps_schedule(stages))

    def clear_stages(self):
        self.win.set_deploy_param("wraps_schedule", "")

    def refresh_fields(self):
        """Show the current DeployParams values (called after any change, wherever it came from)."""
        for key, w in self.fields.items():
            val = getattr(self.dp, key)
            if isinstance(w, QtWidgets.QComboBox):
                w.setCurrentIndex(max(w.findText(str(val)), 0))
            elif not (w.hasFocus() and w.isModified()):
                w.setText(val if isinstance(val, str) else f"{val:g}")
            w.setStyleSheet("")
        self.refresh_stage_table()

    def mark_bad(self, key):
        (self.stage_table if key == "wraps_schedule" else self.fields[key]).setStyleSheet(f"border: 1px solid {RED};")

    def update_shared(self):
        p = self.win.params
        lam = p.density * np.pi * (p.diameter / 2.0) ** 2
        self.shared.setText(
            f"From the main inputs: tether {p.length:g} m, {p.diameter * 1e3:g} mm {p.material} "
            f"({lam * 1e3:.3g} g/m), end mass {p.end_mass:g} kg, circular orbit at {p.altitude_km:g} km. "
            f"The tether hangs straight down from the satellite. The wraps can change during deployment: choose length or "
            f"time in 'Wraps change with' and give 'trigger:wraps' pairs, e.g. 100:1, 200:2. Launch energy is 1/2 m v^2 of the end mass; the pole "
            f"tension is T = (T0 - lambda v^2) exp(2 pi mu n cos theta) + lambda v^2 with tan theta = h / (2 pi n R).")

    def draw(self):
        self.update_shared()
        self.player.draw()

    def show_result(self, d):
        self.player.set_data(d)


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
    """Environment along the orbit. The plots sit in a scroll area (mouse wheel or scroll bar) so that
    more panels fit than the window is tall: plasma, magnetic field, EMF, then the ion composition."""
    PLOT_HEIGHT_PX = 1150          # height of the scrolled figure; the window shows part of it

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.ion_cache = None                    # (id(results), fractions, equivalent mass) per orbit point
        self.fig = make_figure()
        self.canvas = ScrollableCanvas(self.fig)
        self.canvas.setMinimumHeight(self.PLOT_HEIGHT_PX)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.canvas)
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Variable", "Value"])
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setMaximumWidth(380)
        lay = QtWidgets.QHBoxLayout(self)
        lay.addWidget(self.table)
        lay.addWidget(self.scroll, 1)

    def ion_data(self, r):
        """Ion fractions (n_orb, n_species) and equivalent ion mass (in proton masses) at every orbit point."""
        if self.ion_cache is None or self.ion_cache[0] != id(r):
            alt = r.env["alt_km"]
            frac = np.array([ion_fractions(a) for a in alt])
            mass = np.array([equivalent_ion_mass(a) for a in alt]) / constants.m_p
            self.ion_cache = (id(r), frac, mass)
        return self.ion_cache[1], self.ion_cache[2]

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
        frac, mass = self.ion_data(r)
        gs = self.fig.add_gridspec(4, 2)

        def panel(n, title, ylabel):
            ax = self.fig.add_subplot(gs[(n - 1) // 2, (n - 1) % 2])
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

        # ---- ion composition through the orbit (stacked shares) ----
        ax = panel(7, "Ion composition at the satellite altitude", "share of ions (%)")
        ax.stackplot(t, *(100.0 * frac.T), colors=[ION_COLORS[s] for s in ION_SPECIES], labels=list(ION_SPECIES),
                     alpha=0.9)
        ax.set_ylim(0, 100)
        ax.set_xlim(float(t[0]), float(max(t[-1], t[0] + 1e-9)))
        present = [k for k in range(len(ION_SPECIES)) if np.nanmax(frac[:, k]) >= 0.005]
        handles, labels = ax.get_legend_handles_labels()
        ax.legend([handles[k] for k in present], [labels[k] for k in present], fontsize=7, ncol=len(present),
                  loc="lower center", facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, framealpha=0.85)
        ax = panel(8, "Equivalent ion mass (as used by the current model)", "m_eq (proton masses)")
        ax.plot(t, mass, color=ACCENT)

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
        rows += [(f"{name} share (%)", f"{100.0 * frac[i, k]:.1f}") for k, name in enumerate(ION_SPECIES)]
        rows.append(("Equivalent ion mass (m_p)", f"{mass[i]:.2f}"))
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
  props                 gravity-gradient tension (incl. the tether's own mass) and natural frequencies
  run                   run the simulation (can take a while)
  profile               show the current along the tether used for the force model (selected point and bias)
  torque                show the ADCS restoring torque needed to hold the tether on the vertical (selected point and bias)
  iv                    open the IV curves tab and print the position data for the selected point
  ivexport [selected]   write the IV curves (applied bias and endpoint current only) to CSV,
                        one file per orbit point in data_handling_tether/iv_curves
                        (or just the selected orbit point)
  animate               animate the vibrating tether at the selected orbit point
  deploy                deploy the tether straight down through the barber pole (Deployment tab)
  depexport             write the deployment time series to CSV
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
  altitude_km orbit_type inclination_deg duration_h step_s prop_s lookup_s vmin vmax vsteps points
  (Orbit: circular, altitude_km from 100 to 1000. orbit_type sso = sun-synchronous, inclination computed from
  the altitude; orbit_type custom = use inclination_deg. Setting inclination_deg switches the type to custom.)
  (prop_s = orbit propagation step; if larger than step_s the orbit is propagated at prop_s and
  interpolated onto the step_s grid, which makes small step_s values much cheaper.)
  (lookup_s = seconds between IRI/WMM lookups; values in between are interpolated. Set it equal to
  step_s for a lookup at every orbit point.)
  Animation inputs: damping (ratio), anim_sweeps (number of orbit steps to simulate),
  waveform (sawtooth/triangle/sine), mean_force (yes/no). One full bias sweep from vmin to
  vmax is applied during each orbit time step (step_s), so the sweep frequency is 1 / step_s.
  Animation axes: x = along-track (+ = travel), y = cross-track (+ = left of travel), z = up.
  The force arrow flips direction (green/red) with the sign of the driving current.
  Deployment inputs (set them on the Deployment tab or with 'set'): velocity_source (direct/springs), deploy_speed,
  spring_k, spring_x_initial, spring_x_final, wraps, wraps_by (constant/length/time), wraps_schedule (e.g.
  "100:1, 200:2": the wraps become 1 at 100 m, 2 at 200 m, or at 100 s / 200 s when wraps_by is time), friction_mu, pole_radius, pole_height, brake_start,
  t0_source (gravity/constant), t0_constant, include_drive (yes/no), spool_friction, sim_time.
  The tether length, end mass, material, diameter and altitude come from the main inputs.
  Current sign: positive = up the tether (towards the satellite), negative = down. Applies to the current profile,
  the I-V curves and their CSV export, the animation's current and force arrow, and the signed forces.
  ADCS input: attach_offset (how far below the satellite centre of mass the tether is attached, m)
  (material: aluminium, copper, or other -> then set density and youngs)
  Environment tab: scroll down (mouse wheel or scroll bar) for the ion composition and equivalent ion mass.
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
        self.deployment = DeploymentTab(self)
        self.deployment_result = None
        self.vib_worker = None
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.forces, "Forces")
        self.tabs.addTab(self.profile, "Current profile")
        self.tabs.addTab(self.adcs, "ADCS torque")
        self.tabs.addTab(self.iv, "IV curves")
        self.tabs.addTab(self.animation, "Animation")
        self.tabs.addTab(self.deployment, "Deployment")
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
            self.deployment.refresh_fields()
            self.update_stale()

    def set_deploy_param(self, key, text):
        """Apply an edit made in the Deployment tab's inputs."""
        try:
            self.console.write(apply_deploy_param(self.deployment.dp, key, text), GREEN)
        except ValueError as e:
            self.console.write(f"Error: {e}", RED)
            self.deployment.refresh_fields()
            self.deployment.mark_bad(key)
        else:
            self.deployment.refresh_fields()

    def deploy_clicked(self):
        self.console.echo("deploy")
        self._safe(self.cmd_deploy)

    def cmd_deploy(self):
        """Deploy the tether straight down through the barber pole with the current inputs."""
        try:
            d = run_deployment(self.params, self.deployment.dp)
        except ValueError:
            raise
        except Exception:
            self.on_failed(traceback.format_exc())
            return
        c = self.console
        c.write("Deployment computed.", GREEN)
        for line in deployment_summary_lines(d):
            c.write("  " + line)
        c.write("  play / pause / speed <x> control playback; 'depexport' writes the time series to CSV.", MUTED)
        self.deployment_result = d
        self.deployment.show_result(d)
        self.tabs.setCurrentWidget(self.deployment)

    def cmd_depexport(self, args=None):
        if getattr(self, "deployment_result", None) is None:
            raise ValueError("no deployment yet. Type 'deploy' first.")
        head, rows = deployment_rows(self.deployment_result)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        path = os.path.join(OUTPUT_DIR, config.DEPLOY_CSV)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(rows)
        self.console.write(f"Wrote {path}", GREEN)

    def motion_tab(self):
        """The player that play / pause / speed apply to: the deployment's when that tab is showing."""
        return self.deployment.player if self.tabs.currentWidget() is self.deployment else self.animation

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
                  "altitude_km", "orbit_type", "inclination_deg", "duration_h", "step_s", "prop_s", "lookup_s", "vmin", "vmax", "vsteps", "points")

    def update_stale(self):
        if self.results is None:
            self.panel.set_stale("No results yet. Press Run (or type 'run').")
            return
        rp = self.results.p
        changed = [k for k in self.RUN_FIELDS if getattr(rp, k) != getattr(self.params, k)]
        if changed:
            self.panel.set_stale("Inputs changed since the last Run: the Forces, Positions and Environment "
                                 "tabs show the old results. Press Run to update (fast unless duration or "
                                 "orbit or time step changed). Animate uses the current tether inputs.")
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
            "deploy": lambda a: self.cmd_deploy(),
            "depexport": self.cmd_depexport,
            "play": lambda a: self.motion_tab().play(),
            "pause": lambda a: self.motion_tab().pause(),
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
        self.console.write("Deployment inputs (also on the Deployment tab)")
        for key, (label, unit, _, _, _) in DEPLOY_PARAM_INFO.items():
            val = getattr(self.deployment.dp, key)
            vs = val if isinstance(val, str) else f"{val:g}"
            self.console.write(f"  {key:<16} {label:<34} {vs} {unit}")

    def cmd_set(self, args):
        if len(args) != 2:
            raise ValueError("usage: set <name> <value>")
        key = args[0].lower()
        if key in DEPLOY_PARAM_INFO:
            self.console.write(apply_deploy_param(self.deployment.dp, key, args[1]), GREEN)
            return
        self.console.write(apply_param(self.params, key, args[1]), GREEN)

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
                if key == "orbit_type" and self.params.orbit_type == "custom":
                    self.wizard[1:1] = ["inclination_deg"]
            except ValueError as e:
                self.console.write(f"Error: {e}  (try again)", RED)
                return
        self.wizard.pop(0)
        self.ask_next()

    # ---- physics helpers ----
    def cmd_props(self):
        p = self.params
        m = tether_modal_analysis(p.sat_mass, p.end_mass, p.length, p.diameter / 2.0,
                                  p.density, p.youngs, semi_major_axis_m(p), n_modes=5)
        c = self.console
        c.write(f"Tether: {p.material}, {p.length:g} m, {p.diameter * 1e3:g} mm diameter")
        c.write(f"  linear density mu      = {m['mu_kg_m']:.4g} kg/m")
        c.write(f"  tether mass            = {m['tether_mass_kg']:.4g} kg")
        c.write(f"  gravity-gradient T     = {m['tension_N']:.4g} N at the satellite (incl. tether mass), "
                f"{m['tension_end_N']:.4g} N at the end mass")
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
                           f"{p.end_mass:g} kg end mass, {p.altitude_km:g} km orbit at "
                           f"{effective_inclination_deg(p):.2f} deg ({p.orbit_type}), "
                           f"{p.duration_h:g} h in {p.step_s:g} s steps, "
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
        c.write(f"  driving current at the tether end is upward (positive) {100 * pos:.0f}% of the time "
                f"and downward (negative) {100 * (1 - pos):.0f}% (mean current at the end {v.I_mean_end * 1e3:+.3g} mA, + up)")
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
                f"({'oml_tether_current profile' if config.ATTENUATE_CURRENT else 'uniform = endpoint current'})")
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
        self.motion_tab().set_speed(float(args[0]))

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
            c.write("  mean force per metre (averaged over the bias sweep, + = along the reference bearing, the force direction for upward current):")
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
                    B_perp = np.hypot(scalar(pt.Bn), scalar(pt.Be)) * 1e-9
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
        path = os.path.join(OUTPUT_DIR, config.EXPORT_CSV)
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