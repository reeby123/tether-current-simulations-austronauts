import sys
import traceback
from datetime import datetime

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (QApplication, QColorDialog, QComboBox, QHBoxLayout, QLabel,
                               QMainWindow, QPushButton,
                               QSlider, QTabWidget, QVBoxLayout, QWidget)

import core
from console import DevConsole
from intro import Intro
from panel import SettingsPanel
from theme import THEMES, apply_theme, hud_palette
from tabs import TABS

HELP = ("Commands: run | set <name> <value> | show | theme <name> | update | help\n"
        "Themes: " + ", ".join(THEMES) + ", custom")


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TetherMissionOrbitInterface")
        self.resize(1500, 900)
        self.pool = self.result = None
        self.errors = 0
        self.tabs = []
        self.settings = QSettings("TetherLab", "TetherConsole")
        self.console = DevConsole()
        self.console.entered.connect(self.execute)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)

        left = QVBoxLayout()
        self.panel = SettingsPanel()
        left.addWidget(self.panel)
        run = QPushButton("Run")
        run.clicked.connect(self.run)
        left.addWidget(run)
        looks = QHBoxLayout()
        self.picker = QComboBox()
        self.picker.addItems(list(THEMES) + ["custom"])
        self.picker.currentTextChanged.connect(self.set_theme)
        hud = QPushButton("HUD colour")
        hud.clicked.connect(self.pick_hud)
        looks.addWidget(self.picker)
        looks.addWidget(hud)
        left.addLayout(looks)
        side = QWidget()
        side.setLayout(left)
        side.setFixedWidth(380)
        layout.addWidget(side)

        right = QVBoxLayout()
        self.time_label = QLabel("No results yet")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.set_index)
        right.addWidget(self.time_label)
        right.addWidget(self.slider)
        book = QTabWidget()
        self.tabs = [cls() for cls in TABS]
        for tab in self.tabs:
            book.addTab(tab, tab.title)
            if hasattr(tab, "seek"):
                tab.seek.connect(self.slider.setValue)
        right.addWidget(book)
        layout.addLayout(right)

        self.warning = QPushButton()
        self.warning.setStyleSheet("background: #f5b301; color: #1a1a1a;")
        self.warning.clicked.connect(self.show_console)
        self.warning.hide()
        opener = QPushButton("Dev console")
        opener.clicked.connect(self.show_console)
        self.statusBar().addPermanentWidget(self.warning)
        self.statusBar().addPermanentWidget(opener)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.log(HELP)
        name = self.settings.value("theme", "dark")
        self.picker.setCurrentText(name if name in THEMES or name == "custom" else "dark")
        self.set_theme(self.picker.currentText())

    def log(self, text):
        self.console.write(text)

    def error(self, error):
        self.errors += 1
        self.log(f"ERROR: {type(error).__name__}: {error}")
        message = str(error).splitlines()[0][:90] if str(error) else type(error).__name__
        self.warning.setText(f"\u26a0 {self.errors} error(s): {message}")
        self.warning.show()

    def clear_errors(self):
        self.errors = 0
        self.warning.hide()

    def show_console(self):
        self.console.show()
        self.console.raise_()
        self.console.activateWindow()

    def set_theme(self, name):
        if name == "custom":
            palette = hud_palette(self.settings.value("hud", "#22c55e"))
        else:
            palette = THEMES[name]
        self.settings.setValue("theme", name)
        apply_theme(palette)
        for tab in self.tabs:
            tab.apply_theme(palette)

    def pick_hud(self):
        colour = QColorDialog.getColor(parent=self)
        if colour.isValid():
            self.settings.setValue("hud", colour.name())
            self.picker.setCurrentText("custom")
            self.set_theme("custom")

    def execute(self, text):
        words = text.split(maxsplit=2)
        if not words:
            return
        self.log(f"> {text}")
        try:
            if words[0] == "run":
                self.run()
            elif words[0] == "set" and len(words) > 1:
                self.panel.set(words[1], words[2] if len(words) > 2 else "")
            elif words[0] == "show":
                for name, value in self.panel.values().items():
                    self.log(f"{name} = {value}")
            elif words[0] == "theme" and len(words) > 1:
                self.picker.setCurrentText(words[1])
            elif words[0] == "update":
                import iricore
                self.log("Updating IRI index files...")
                QApplication.processEvents()
                iricore.update()
                self.log("Updated.")
            else:
                self.log(HELP)
        except Exception as error:
            self.error(error)

    def run(self):
        if self.pool:
            self.log("Already running.")
            return
        try:
            v = self.panel.values()
            args = {k: float(v[k]) for k in ("altitude_km", "eccentricity", "raan_deg",
                    "arg_perigee_deg", "true_anomaly_deg", "num_orbits")}
            args.update(orbit_type=v["orbit_type"].lower(),
                        points_per_orbit=int(v["points_per_orbit"]),
                        include_j2=v["include_j2"].lower() == "yes",
                        inclination_deg=float(v["inclination_deg"]) if v["inclination_deg"] else None)
            self.epoch = datetime.fromisoformat(v["epoch"])
            self.sweep_hz = float(v["sweep_hz"])
            if self.sweep_hz <= 0:
                raise ValueError("sweep_hz must be positive")
            self.orbit, self.pool, self.futures = core.start(args, self.epoch, int(v["workers"]))
        except Exception as error:
            self.error(error)
            return
        self.clear_errors()
        self.log(f"Running {len(self.orbit['times'])} environment points...")
        self.timer.start(200)

    def poll(self):
        done = sum(f.done() for f in self.futures)
        self.statusBar().showMessage(f"{done}/{len(self.futures)} chunks done")
        if done < len(self.futures):
            return
        self.timer.stop()
        try:
            self.result = core.finish(self.orbit, self.futures, self.sweep_hz)
            for tab in self.tabs:
                tab.set_result(self.result, self.epoch)
            self.slider.setRange(0, len(self.result["t"]) - 1)
            self.slider.setValue(0)
            self.set_index(0)
            self.log(
                f"Finished: {len(self.result['t'])} time steps of {1 / self.sweep_hz:g} s.")
        except Exception as error:
            self.error(error)
        self.pool.shutdown()
        self.pool = None

    def set_index(self, i):
        if self.result is None:
            return
        t = self.result["t"][i]
        self.time_label.setText(f"time step {i + 1}/{len(self.result['t'])}   t = {t / 60:.2f} min")
        for tab in self.tabs:
            tab.set_index(i)

    def closeEvent(self, event):
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
        self.console.close()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = Main()
    window.show()

    def on_crash(kind, error, trace):
        window.log("".join(traceback.format_tb(trace)))
        window.error(error)

    sys.excepthook = on_crash
    Intro(window.picker.currentText(), window.picker.setCurrentText).exec()
    sys.exit(app.exec())