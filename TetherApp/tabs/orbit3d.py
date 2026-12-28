from datetime import timedelta

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PySide6.QtCore import QElapsedTimer, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from core import eci_to_ecef_dcm
from .earth import make_earth

RE = 6378137.0  # m; the scene is drawn in Earth radii
BASE_RATE = 60.0  # simulated seconds per real second at 1x
SPEEDS = ["0.25x", "0.5x", "1x", "1.5x", "2x", "5x", "10x"]


class OrbitTab(QWidget):
    title = "3D orbit"
    seek = Signal(int)  # asks the app to move the time slider

    def __init__(self):
        super().__init__()
        self.result, self.time, self.index = None, 0.0, 0
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        self.play = QPushButton("\u25b6 Play", checkable=True)
        self.play.toggled.connect(self.toggle)
        self.speed = QComboBox()
        self.speed.addItems(SPEEDS)
        self.speed.setCurrentText("1x")
        self.follow = QCheckBox("Follow satellite (close up)")
        self.follow.toggled.connect(self.set_follow)
        for widget in (self.play, QLabel("Speed"), self.speed, self.follow):
            bar.addWidget(widget)
        bar.addStretch()

        self.view = gl.GLViewWidget()
        self.view.setCameraPosition(distance=4, elevation=20)
        layout.addWidget(self.view, 1)
        self.earth = make_earth()
        self.path = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(1, 0.75, 0.2, 1),
                                      width=2, antialias=True)
        self.dot = gl.GLScatterPlotItem(pos=np.array([[1.1, 0, 0]]), size=12)
        for item in (self.earth, self.path, self.dot):
            self.view.addItem(item)

        # Simple satellite (body and two panels), drawn far larger than real size
        self.craft = []
        for size, shift, colour in [((1, 1, 1), 0, (0.85, 0.85, 0.9, 1)),
                                    ((0.1, 2, 0.8), 1.7, (0.15, 0.35, 0.9, 1)),
                                    ((0.1, 2, 0.8), -1.7, (0.15, 0.35, 0.9, 1))]:
            v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2.0
            f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
            part = (v * size + [0, shift, 0]) * 0.006
            item = gl.GLMeshItem(vertexes=part[f], smooth=False, shader="shaded", color=colour)
            item.setVisible(False)
            self.view.addItem(item)
            self.craft.append(item)

        self.clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)

    def toggle(self, playing):
        if self.result is None:
            self.play.setChecked(False)
            return
        self.play.setText("\u275a\u275a Pause" if playing else "\u25b6 Play")
        if playing:
            self.clock.start()
            self.timer.start(33)
        else:
            self.timer.stop()

    def tick(self):
        elapsed = self.clock.restart() / 1000.0
        t = self.result["t"]
        self.time += elapsed * BASE_RATE * float(self.speed.currentText()[:-1])
        if self.time > t[-1]:
            self.time = 0.0  # loop
        self.index = int(np.searchsorted(t, self.time))
        self.seek.emit(self.index)

    def set_follow(self, on):
        self.dot.setVisible(not on)
        for item in self.craft:
            item.setVisible(on)
        if not on:
            self.view.opts["center"] = pg.Vector(0, 0, 0)
        self.view.setCameraPosition(distance=0.35 if on else 4, elevation=20)
        if self.result is not None:
            self.set_index(self.index)

    def apply_theme(self, palette):
        self.view.setBackgroundColor(palette["bg"])
        self.dot.setData(color=pg.mkColor(palette["accent"]).getRgbF())

    def set_result(self, result, epoch):
        self.play.setChecked(False)
        self.result, self.epoch, self.time, self.index = result, epoch, 0.0, 0
        self.path.setData(pos=result["orbit_path"] / RE)

    def set_index(self, i):
        if i != self.index or not self.play.isChecked():
            self.time = float(self.result["t"][i])  # slider was moved by hand
        self.index = i
        pos = self.result["position"][i] / RE
        self.dot.setData(pos=pos[None, :])
        dcm = eci_to_ecef_dcm(self.epoch + timedelta(seconds=float(self.result["t"][i])))
        self.earth.resetTransform()
        self.earth.rotate(np.degrees(np.arctan2(dcm[0, 1], dcm[0, 0])), 0, 0, 1)
        lon = np.degrees(np.arctan2(pos[1], pos[0]))
        lat = np.degrees(np.arcsin(pos[2] / np.linalg.norm(pos)))
        for item in self.craft:  # one face towards Earth
            item.resetTransform()
            item.rotate(lat, 0, -1, 0)
            item.rotate(lon, 0, 0, 1)
            item.translate(*pos)
        if self.follow.isChecked():
            self.view.opts["center"] = pg.Vector(*pos)
            self.view.setCameraPosition(azimuth=lon + 35, elevation=lat * 0.6)