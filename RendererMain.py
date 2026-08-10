import os
from PyQt5 import QtWidgets
from Display import QtRenderer

# Help with compilation
os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = os.path.join(os.path.dirname(__file__), 'PyQt5', 'Qt', 'plugins', 'platforms')

# Define a circular, elliptical, and parabolic orbit using keplerian elements (a, e, i, raan, arg_periapsis, true_anomaly)
circular_orbit = ('Circular Orbit', [1.1, 0, 0, 0, 0, 0], 'red')
elliptical_orbit = ('Elliptical Orbit', [1.3, 0.25, 30, 45, 60, 180 ], 'blue')
sun_synchronous_orbit = ('Sun Synchronous Orbit', [1.2, 0, 98, 0, 0, 0], 'white')

initial_orbits = [circular_orbit, elliptical_orbit, sun_synchronous_orbit]

# Generate QtWindow and execute it
qt_app = QtWidgets.QApplication([])
window = QtRenderer.MainWindow(initial_orbits)
window.showMaximized()
qt_app.exec_()