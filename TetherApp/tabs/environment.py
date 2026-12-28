from datetime import timedelta

import pyqtgraph as pg
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QHeaderView, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

ROWS = [("Latitude (deg)", "lat", ".2f"), ("Longitude (deg)", "lon", ".2f"),
        ("Altitude (km)", "alt", ".1f"), ("Orbital speed (m/s)", "speed", ".1f"),
        ("Electron density (m^-3)", "ne", ".3e"), ("Ion density (m^-3)", "ni", ".3e"),
        ("Te (K)", "Te", ".0f"), ("Ti (K)", "Ti", ".0f"), ("Tn (K)", "Tn", ".0f"),
        ("B north (nT)", "Bn", ".0f"), ("B east (nT)", "Be", ".0f"),
        ("B down (nT)", "Bd", ".0f"), ("|B| (nT)", "Bt", ".0f")]

PLOTS = [("Electron density (m^-3)", ["ne"]), ("Temperatures (K)", ["Te", "Ti", "Tn"]),
         ("Magnetic field (nT)", ["Bn", "Be", "Bd", "Bt"]), ("Altitude (km)", ["alt"]),
         ("Latitude (deg)", ["lat"]), ("Orbital speed (m/s)", ["speed"])]

COLORS = ["#4ea1ff", "#ff9e4a", "#5fd38d", "#e0e0e0"]


class EnvironmentTab(QWidget):
    title = "Environment"

    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        self.table = QTableWidget(len(ROWS) + 1, 2)
        self.table.setHorizontalHeaderLabels(["Variable", "Value"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for r, name in enumerate(["Time (UTC)"] + [row[0] for row in ROWS]):
            self.table.setItem(r, 0, QTableWidgetItem(name))
        self.table.setFixedWidth(360)
        layout.addWidget(self.table)
        side = QVBoxLayout()
        boxes = QHBoxLayout()
        side.addLayout(boxes)
        self.grid = pg.GraphicsLayoutWidget()
        side.addWidget(self.grid)
        layout.addLayout(side)
        self.result = None
        self.curves, self.cursors, self.plots, self.boxes = {}, [], [], []
        for n, (title, keys) in enumerate(PLOTS):
            plot = pg.PlotItem(title=title)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.setLabel("bottom", "time (min)")
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            if len(keys) > 1:
                plot.addLegend()
            for key, color in zip(keys, COLORS):
                self.curves[key] = plot.plot(pen=color, name=key)
            cursor = pg.InfiniteLine(angle=90, pen="#ff9e4a")
            plot.addItem(cursor)
            self.cursors.append(cursor)
            hover = pg.InfiniteLine(angle=90, pen=pg.mkPen("#888888", style=pg.QtCore.Qt.DashLine))
            note = pg.TextItem(fill=(30, 30, 40, 230), color="#ffffff")
            for item in (hover, note):
                item.hide()
                item.setZValue(10)
                plot.addItem(item, ignoreBounds=True)
            self.plots.append((plot, title, keys, hover, note))
            box = QCheckBox(title.split(" (")[0], checked=True)
            box.toggled.connect(self.arrange)
            boxes.addWidget(box)
            self.boxes.append(box)
        self.arrange()
        self.grid.scene().sigMouseMoved.connect(self.hover)

    def arrange(self):
        self.grid.clear()
        shown = [p[0] for p, box in zip(self.plots, self.boxes) if box.isChecked()]
        for n, plot in enumerate(shown):
            self.grid.addItem(plot, row=n // 2, col=n % 2)

    def hover(self, pos):
        for (plot, title, keys, line, note), box in zip(self.plots, self.boxes):
            inside = (self.result is not None and box.isChecked()
                      and plot.vb.sceneBoundingRect().contains(pos))
            line.setVisible(inside)
            note.setVisible(inside)
            if not inside:
                continue
            point = plot.vb.mapSceneToView(pos)
            t = self.result["t"] / 60.0
            i = min(int(t.searchsorted(point.x())), len(t) - 1)
            line.setValue(t[i])
            note.setText("\n".join([f"t = {t[i]:.2f} min"]
                                   + [f"{k} = {self.result[k][i]:.5g}" for k in keys]))
            left, right = plot.vb.viewRange()[0]
            note.setAnchor((1 if point.x() > (left + right) / 2 else 0, 0.5))
            note.setPos(point)

    def apply_theme(self, palette):
        self.grid.setBackground(palette["panel"])
        for plot, title, *_ in self.plots:
            plot.setTitle(title, color=palette["text"])
            for name in ("left", "bottom"):
                plot.getAxis(name).setPen(palette["text"])
                plot.getAxis(name).setTextPen(palette["text"])

    def set_result(self, result, epoch):
        self.result, self.epoch = result, epoch
        for key, curve in self.curves.items():
            curve.setData(result["t"] / 60.0, result[key])

    def set_index(self, i):
        t = float(self.result["t"][i])
        stamp = (self.epoch + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-4]
        values = [stamp] + [format(self.result[k][i], f) for _, k, f in ROWS]
        for r, value in enumerate(values):
            self.table.setItem(r, 1, QTableWidgetItem(value))
        for cursor in self.cursors:
            cursor.setValue(t / 60.0)
