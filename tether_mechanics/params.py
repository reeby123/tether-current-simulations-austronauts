"""
Filename: params.py
Author: Areeb Nokhez
Date: 2026-12-

Version 1.0 
Updated Author:
Updated: 

Inputs for the solver are intialised here. 

Additional inputs can also be defined here in the format defined below, however 
to be reflected in Visualiser tool. This can be done by moving to Tether_Visualiser.py
and adding under section "Console Widget". 

Current config is all necessary inputs needed for solver, where additional variables
can be added, however should have an associated solver alongside it to make 
sure they are useful (delete useless ones).
    
"""

from dataclasses import dataclass

from Tether_Data_Sim import MATERIALS

from .orbit_elements import ORBIT_TYPES, check_altitude, sso_inclination_deg


@dataclass
class Params:
    length: float = 100.0        # LENGTH OF TETHER (m) TO BE DEPLOYED
    diameter: float = 1e-3       # TETHER DIAMETER (M) 
    sat_mass: float = 3.0        # MAIN SATELLITE MASS (kg) 
    end_mass: float = 0.1        # END-MASS MASS (kg) 
    material: str = "aluminium"  # MATERIAL CHOICE (LIMITED TO ALUMINIUM AND COPPER -> DONT REALLY NEED MORE TBH)
    density: float = 2700.0      # DENSITY OF TETHER MATERIAL (kg m^(-3))
    youngs: float = 69e9         # TETHER YOUNGS MODULI (Pa) 
    altitude_km: float = 628.0   # CIRCULAR ORBIT ALTITUDE (km), 100 to 1000 
    orbit_type: str = "sso"      # SSO = SUN-SYNCHRNOUS ORBIT (inclination follows from the altitude) or custom 
    inclination_deg: float = 97.9    # ORBIT INCLINATION 
    duration_h: float = 1.0      # DURATION TO BE SIMULATED (h)
    step_s: float = 10           # ORBIT TIME STEP (s)
    prop_s: float = 10.0         # ORBIT PROPAGATION STEP (s), INTERPOLATED TO STEP
    lookup_s: float = 100.0      # TIME BETWEEN IRI/WMM LOOK UP (s); POINTS ARE TO BE INTERPOLATED
    vmin: float = -34.0          # BIAS SWEEP MINIMUM (V)
    vmax: float = 30.0           # BIAS SWEEP MAXIMUM (V)
    vsteps: int = 50             # NUMBER OF BIAS SWEEP POINTS ACROSS BIAS RANGE (VARY TO CONCENTRATE BETWEEN Vf and Vp)
    points: int = 10             # NUMBER OF FORCE POINTS ALONG TETHER LENGTH
    damping: float = 0.02        # DAMPING RATIO OF TETHER (1 / step_s)
    anim_sweeps: int = 5         # NUMBER OF ORBIT POINTS (= TO NUMBER OF BIAS SWEEPS) to simulate IN ANIMATION
    waveform: str = "sawtooth"   # BIAS WAVEFORM (KEEP SAWTOOTH)
    mean_force: str = "no"       # INCLUDE THE CYCLE MEAN FORCE (KEEP NO)
    attach_offset: float = 0.15  # TETHER ATTACHMENT BELOW SATELLITES CoM (m)
    
    def __post_init__(self):
        if self.orbit_type == "sso":
            self.inclination_deg = sso_inclination_deg(self.altitude_km)

# PARAMETER KEY CODES (label, unit, cast, minimum allowable)
PARAM_INFO = {
    "length":     ("Tether length",        "m",      float, 0.0),
    "diameter":   ("Tether diameter",      "m",      float, 0.0),
    "sat_mass":   ("Main satellite mass",  "kg",     float, 0.0),
    "end_mass":   ("End mass (nadir)",     "kg",     float, 0.0),
    "material":   ("Material",             "",       str,   None),
    "density":    ("Density",              "kg/m^3", float, 0.0),
    "youngs":     ("Young's modulus",      "Pa",     float, 0.0),
    "altitude_km": ("Orbit altitude",      "km",     float, None),
    "orbit_type": ("Orbit type",           "",       str,   None),
    "inclination_deg": ("Orbit inclination", "deg",  float, None),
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

SETUP_ORDER = ["length", "sat_mass", "end_mass", "material", "altitude_km", "orbit_type", "duration_h",
               "step_s", "lookup_s", "vmin", "vmax", "vsteps"]


def apply_param(p, key, raw):
    """
    Takes parameters entered in console widget and then applies to the simulation
    software 
    """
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
    if key == "orbit_type":
        name = raw.strip().lower()
        if name not in ORBIT_TYPES:
            raise ValueError(f"orbit_type must be one of: {', '.join(ORBIT_TYPES)}")
        p.orbit_type = name
        if name == "sso":
            p.inclination_deg = sso_inclination_deg(p.altitude_km)
            return f"orbit_type = sso (inclination {p.inclination_deg:.2f} deg at {p.altitude_km:g} km)"
        return f"orbit_type = custom (inclination {p.inclination_deg:.2f} deg; change it with 'set inclination_deg <deg>')"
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
    if key == "altitude_km":
        check_altitude(value)
        p.altitude_km = value
        if p.orbit_type == "sso":
            p.inclination_deg = sso_inclination_deg(value)
            return f"altitude = {value:g} km (sun-synchronous inclination {p.inclination_deg:.2f} deg)"
        return f"altitude = {value:g} km"
    if key == "inclination_deg":
        if not 0.0 <= value <= 180.0:
            raise ValueError("inclination_deg must be between 0 and 180")
        p.inclination_deg = value
        switched = p.orbit_type == "sso"
        p.orbit_type = "custom"
        return f"inclination = {value:g} deg" + (" (orbit type switched from sso to custom)" if switched else "")
    setattr(p, key, value)
    return f"{label} = {value:g} {unit}".rstrip()
