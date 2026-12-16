"""
Filename: __init__.py
Author: Areeb Nokhez
Date: 2026-12-

Version 1.0 
Updated Author:
Updated: 

tether_mechanics:   this directory explains the mechanical behaviour of the tether
                    due to the electrodynamic forces the tether is subject to
                    throughout the orbit as well as an approximate model of the
                    tether during deployment
                    
    config          simulation configuration and initialisation
    
    params          simulation parameter definition 
    
    orbit_elements  solves for key orbital elements based on orbit inputs
    
    orbit           orbit propagator based on orbital elements determining positional and environmental data
                    throughout orbit
                    
    forces          determines the current profile along tether length and solves for forces per metre
 
    integration     integrates the distributed tether forces to determine resultant forces and moments, 
                    and averages results across the bias-voltage sweep
                    
    torque          determines torque satellite is subject to due to tether

    vibration       transverse deflection of the tether under the time-varying bias
    
    
    simulation      run_engine, which ties orbit, forces and totals together
    
    deployment    barber-pole deployment of the tether (launch energy, pole tension, friction), self-contained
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
from .deployment import (
    DeployParams, DEPLOY_PARAM_INFO, DEPLOY_CHOICES, apply_deploy_param, run_deployment, simulate_deployment,
    deployment_summary_lines, deployment_rows, parse_wraps_schedule, spring_deploy_velocity, helix_angle, barberpole_tension,
    gravity_gradient_tension,
)
