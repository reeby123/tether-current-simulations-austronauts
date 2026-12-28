#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 21:41:43 2026

@author: areeb
"""

"""Textured globe. Lower ROWS if the 3D view is slow."""
from pathlib import Path

import numpy as np
import pyqtgraph.opengl as gl
from PySide6.QtGui import QImage

ROWS = 240
IMAGE = Path(__file__).resolve().parent.parent / "assets" / "earth.jpg"


def make_earth():
    image = QImage(str(IMAGE))
    if image.isNull():
        raise FileNotFoundError(f"Cannot load {IMAGE}")
    image = image.scaled(2 * ROWS, ROWS + 1).convertToFormat(QImage.Format_RGBA8888)
    colours = np.frombuffer(image.constBits(), np.uint8).reshape(ROWS + 1, 2 * ROWS, 4) / 255.0

    lat = np.linspace(np.pi / 2, -np.pi / 2, ROWS + 1)[:, None]
    lon = np.linspace(-np.pi, np.pi, 2 * ROWS, endpoint=False)[None, :]
    points = np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(lon),
                                          np.cos(lat) * np.sin(lon),
                                          np.sin(lat)), axis=-1)
    index = np.arange((ROWS + 1) * 2 * ROWS).reshape(ROWS + 1, 2 * ROWS)
    right = np.roll(index, -1, axis=1)
    a, b, c, d = index[:-1], index[1:], right[:-1], right[1:]
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                            np.stack([c, b, d], -1).reshape(-1, 3)])
    mesh = gl.MeshData(vertexes=points.reshape(-1, 3), faces=faces,
                       vertexColors=colours.reshape(-1, 4))
    return gl.GLMeshItem(meshdata=mesh, smooth=False, shader=None, computeNormals=False)