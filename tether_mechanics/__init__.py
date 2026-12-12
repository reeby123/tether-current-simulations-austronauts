"""
tether_mechanics: the physics of the tether, with no GUI code.

    config        mission setup and model switches
    params        Params dataclass and apply_param
    orbit_elements  altitude / inclination / orbit type -> orbital elements (incl. sun-synchronous inclination)
    orbit         orbit propagation, plasma and magnetic field along it
    forces        Lorentz force per metre, current profile, along/cross-track components
    integration   force-point quadrature, vector totals, bias-sweep averages
    torque        tether-induced torque and the ADCS restoring torque
    vibration     transverse deflection of the tether under the time-varying bias
    simulation    run_engine, which ties orbit, forces and totals together
"""

from . import config
from .params import Params, PARAM_INFO, SETUP_ORDER, apply_param
from .utils import scalar, trapezoid
from .orbit_elements import (
    sso_inclination_deg, effective_inclination_deg, semi_major_axis_m, initial_orbit_elements, ORBIT_TYPES,
)
from .orbit import build_orbit_cache
from .forces import (
    current_profile, tether_current_profiles, point_forces, iv_limits,
    travel_bearings, along_cross_components, mean_force_per_metre, end_mass_force_per_metre,
)
from .integration import force_point_weights, integrate_force_vectors, bias_average, sweep_mean
from .torque import tether_lever_arm, adcs_restoring_torque, adcs_summary_lines
from .vibration import (
    bias_waveform, simulate_string, run_vibration,
    string_discretisation, current_table, current_row_interpolator, cycle_mean_current,
    drive_force_function, force_axis_split, drive_resonance,
)
from .simulation import run_engine
