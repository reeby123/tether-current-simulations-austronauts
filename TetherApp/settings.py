"""Left-panel options. Add a row, or a whole group, and the panel builds itself.

Each field is (name, label, default) or (name, label, default, [choices]).
Read the value in app.py with values["name"].
"""
import os

GROUPS = {
    "Orbit shape": [
        ("orbit_type", "Orbit type", "sso", ["sso", "custom"]),
        ("altitude_km", "Altitude (km)", "628"),
        ("inclination_deg", "Inclination (deg)", ""),
        ("eccentricity", "Eccentricity", "0"),
    ],
    "Orientation": [
        ("raan_deg", "RAAN (deg)", "0"),
        ("arg_perigee_deg", "Argument of perigee (deg)", "0"),
        ("true_anomaly_deg", "True anomaly (deg)", "0"),
    ],
    "Time": [
        ("epoch", "Start (UTC)", "2026-01-01 01:00:00"),
        ("num_orbits", "Number of orbits", "1"),
        ("points_per_orbit", "Points per orbit", "180"),
        ("sweep_hz", "Sweep frequency (Hz)", "1"),
    ],
    "Model and performance": [
        ("include_j2", "J2 drift", "yes", ["yes", "no"]),
        ("workers", "Worker processes", str(max(1, (os.cpu_count() or 2) - 1))),
    ],
}
