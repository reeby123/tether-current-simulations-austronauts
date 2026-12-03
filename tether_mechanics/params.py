"""Run parameters (the editable inputs) and the validated setter used by the GUI and the console."""

from dataclasses import dataclass

from Tether_Data_Sim import MATERIALS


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
