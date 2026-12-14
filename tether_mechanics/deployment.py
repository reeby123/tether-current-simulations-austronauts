"""
Deployment of the tether along the local vertical, paid out below the satellite through a barber pole.

Model (one dimension, tether hanging straight down from the satellite, l = deployed length):

    launch          v0 either entered directly or from the springs, v0 = sqrt(k (x_final^2 - x_initial^2) / m_ballast)
                    (eq. 13.20 - 13.22; the number of springs cancels)
    drive           the gravity-gradient pull of the end mass and the tether, T0(l) = 3 Omega^2 (m_e l + lambda l^2 / 2),
                    which is also the tension the tether has "naturally" at deployed length l (T0 can instead be a constant)
    barber pole     tension T = (T0 - lambda v^2) exp(2 pi mu n cos(theta)) + lambda v^2,  tan(theta) = h / (2 pi n R)
                    (mu friction coefficient, n wraps, R pole radius, h pole height, lambda tether linear density)
    friction        a constant F_friction acting over the whole deployed length (spool and guides)
    equation of motion   m_e l'' = T0(l) - T_pole(l, v) - F_friction

The pole acts only from l = brake_start onwards, friction over 0 -> l, as in the retarding-force profile of 13.23.
Energy over the deployment (13.24, with the gravity-gradient work shown as its own term):

    KE_end = KE_launch + W_gravity_gradient - integral(T_pole dl) - integral(F_friction dl)

Simplifications: the end ballast is the only inertia (the moving tether's mass is neglected), and if the tether
moves faster than sqrt(T0 / lambda) the term (T0 - lambda v^2) would go negative, so it is held at zero: the pole then
gives only the lambda v^2 term and no exponential amplification (flagged in the results).
When the end mass stops, the pole holds it: the holding capacity T0 exp(...) exceeds the pull T0.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.integrate import solve_ivp

from .orbit_elements import MU, semi_major_axis_m

L_START = 0.05                   # deployed length at release (m)
MAX_EXPONENT = 60.0              # caps exp(2 pi mu n cos theta) so absurd wrap counts cannot overflow
N_FRAMES = 1500                  # samples of the result (and animation frames)


@dataclass
class DeployParams:
    velocity_source: str = "direct"    # direct = deploy_speed, springs = from the spring inputs (13.22)
    deploy_speed: float = 0.2          # launch speed of the end ballast (m/s)
    spring_k: float = 1000.0           # spring stiffness (N/m)
    spring_x_initial: float = 0.0      # spring displacement at release (m)
    spring_x_final: float = 0.03       # spring displacement at the start (m)
    wraps: float = 2.0                 # turns of tether round the barber pole
    friction_mu: float = 0.2           # friction coefficient, tether on pole
    pole_radius: float = 0.02          # barber pole radius R (m)
    pole_height: float = 0.05          # barber pole height h (m), sets the helix angle
    spool_friction: float = 1e-5       # constant friction force over the deployed length (N)
    brake_start: float = 0.0           # deployed length at which the pole starts to act (m)
    t0_source: str = "gravity"         # gravity = T0(l) from the gravity gradient, constant = t0_constant
    t0_constant: float = 3e-4          # constant natural tension (N), used when t0_source = constant
    include_drive: str = "yes"         # include the gravity-gradient work driving the end mass outward
    sim_time: float = 1800.0           # longest time simulated (s)


# key -> (label, unit, cast, minimum allowed, zero allowed)
DEPLOY_PARAM_INFO = {
    "velocity_source": ("Launch velocity from", "", str, None, True),
    "deploy_speed":    ("Deployment velocity", "m/s", float, 0.0, False),
    "spring_k":        ("Spring stiffness k", "N/m", float, 0.0, False),
    "spring_x_initial": ("Spring displacement, initial", "m", float, 0.0, True),
    "spring_x_final":  ("Spring displacement, final", "m", float, 0.0, False),
    "wraps":           ("Wraps around the barber pole", "turns", float, 0.0, True),
    "friction_mu":     ("Pole friction coefficient", "", float, 0.0, True),
    "pole_radius":     ("Pole radius R", "m", float, 0.0, False),
    "pole_height":     ("Pole height h", "m", float, 0.0, False),
    "spool_friction":  ("Friction force along the tether", "N", float, 0.0, True),
    "brake_start":     ("Pole acts from length", "m", float, 0.0, True),
    "t0_source":       ("Natural tension T0 from", "", str, None, True),
    "t0_constant":     ("Constant T0", "N", float, 0.0, True),
    "include_drive":   ("Include gravity-gradient drive", "yes/no", str, None, True),
    "sim_time":        ("Longest simulated time", "s", float, 0.0, False),
}
DEPLOY_CHOICES = {"velocity_source": ("direct", "springs"), "t0_source": ("gravity", "constant"),
                  "include_drive": ("yes", "no")}


def apply_deploy_param(dp, key, raw):
    """Set one deployment input from text. Returns a message; raises ValueError."""
    if key not in DEPLOY_PARAM_INFO:
        raise ValueError(f"unknown deployment input '{key}'")
    label, unit, cast, minimum, zero_ok = DEPLOY_PARAM_INFO[key]
    if key in DEPLOY_CHOICES:
        name = str(raw).strip().lower()
        if name not in DEPLOY_CHOICES[key]:
            raise ValueError(f"{key} must be one of: {', '.join(DEPLOY_CHOICES[key])}")
        setattr(dp, key, name)
        return f"{key} = {name}"
    value = cast(raw)
    if minimum is not None and (value < minimum or (value == minimum and not zero_ok)):
        raise ValueError(f"{key} must be {'at least' if zero_ok else 'greater than'} {minimum:g}")
    setattr(dp, key, value)
    return f"{label} = {value:g} {unit}".rstrip()


# ----------------------------------------------------------------------------
# Formulas
# ----------------------------------------------------------------------------
def spring_deploy_velocity(k, x_initial, x_final, m_ballast, n_springs=1):
    """Launch speed from springs (13.20 - 13.22): n (1/2 k (x_f^2 - x_i^2)) = n (1/2 m v^2), so n cancels."""
    energy = n_springs * 0.5 * k * (x_final ** 2 - x_initial ** 2)
    if energy <= 0:
        raise ValueError("the springs must be displaced further at the start than at release (x_final > x_initial)")
    return math.sqrt(2.0 * energy / (n_springs * m_ballast))


def helix_angle(n, radius, height):
    """Helix angle of the tether on the pole, tan(theta) = h / (2 pi n R) (radians; pi/2 for no wraps)."""
    return math.atan2(height, 2.0 * math.pi * n * radius)


def gravity_gradient_tension(l, m_end, lam, omega):
    """Natural tension at deployed length l: 3 Omega^2 (m_e l + lambda l^2 / 2)."""
    l = np.asarray(l, dtype=float)
    return 3.0 * omega ** 2 * (m_end * l + lam * l ** 2 / 2.0)


def pole_amplification(mu, n, theta):
    """exp(2 pi mu n cos(theta)), capped."""
    return math.exp(min(2.0 * math.pi * mu * n * math.cos(theta), MAX_EXPONENT))


def barberpole_tension(T0, v, lam, mu, n, theta):
    """T = (T0 - lambda v^2) exp(2 pi mu n cos(theta)) + lambda v^2, with (T0 - lambda v^2) held at zero or above."""
    T0, v = np.asarray(T0, dtype=float), np.asarray(v, dtype=float)
    return np.maximum(T0 - lam * v ** 2, 0.0) * pole_amplification(mu, n, theta) + lam * v ** 2


def launch_speed(dp, m_end):
    return spring_deploy_velocity(dp.spring_k, dp.spring_x_initial, dp.spring_x_final, m_end) \
        if dp.velocity_source == "springs" else dp.deploy_speed


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------
def simulate_deployment(L, m_end, lam, omega, dp, EA=None):
    """Deploy a tether of length L (m) with end mass m_end (kg), linear density lam (kg/m) in a circular orbit of
    angular rate omega (rad/s), through the barber pole described by dp. EA (N) is the tether's axial stiffness, used
    for the snap tension if the end is reached. Returns a SimpleNamespace of time series and a summary."""
    if L <= L_START:
        raise ValueError(f"tether length must be more than {L_START:g} m")
    v0 = launch_speed(dp, m_end)
    if v0 <= 0:
        raise ValueError("deployment velocity must be greater than zero")
    mu, n = dp.friction_mu, dp.wraps
    theta = helix_angle(n, dp.pole_radius, dp.pole_height)
    amp = pole_amplification(mu, n, theta)
    drive_on = dp.include_drive == "yes"
    F_fric = dp.spool_friction

    if dp.t0_source == "constant":
        def T0f(l):
            return np.full_like(np.asarray(l, dtype=float), dp.t0_constant)
    else:
        def T0f(l):
            return gravity_gradient_tension(l, m_end, lam, omega)

    def rhs(t, y):
        l, v = y[0], max(y[1], 0.0)
        T0 = float(T0f(l))
        drive = T0 if drive_on else 0.0
        Tp = float(barberpole_tension(T0, v, lam, mu, n, theta)) if l >= dp.brake_start else 0.0
        return [v, (drive - Tp - F_fric) / m_end, drive * v, Tp * v, F_fric * v]

    def ev_stop(t, y):
        return y[1]
    ev_stop.terminal, ev_stop.direction = True, -1

    def ev_end(t, y):
        return y[0] - L
    ev_end.terminal, ev_end.direction = True, 1

    sol = solve_ivp(rhs, (0.0, dp.sim_time), [L_START, v0, 0.0, 0.0, 0.0], method="LSODA", events=[ev_stop, ev_end],
                    dense_output=True, rtol=1e-8, atol=[1e-9, 1e-9, 1e-15, 1e-15, 1e-15],
                    max_step=max(dp.sim_time / 400.0, 0.05))
    t_motion = float(sol.t[-1])
    y_last = sol.y[:, -1]
    reached_end = sol.t_events[1].size > 0
    stopped = sol.t_events[0].size > 0 and not reached_end
    t_end = t_motion if not (reached_end or stopped) else t_motion + max(2.0, 0.15 * t_motion)

    t = np.linspace(0.0, t_end, N_FRAMES)
    moving = t <= t_motion
    Y = np.empty((5, t.size))
    Y[:, moving] = sol.sol(t[moving])
    Y[:, ~moving] = y_last[:, None]
    Y[1, ~moving] = 0.0                                              # at rest after the stop / abrupt end
    l, v = Y[0], np.maximum(Y[1], 0.0)
    if reached_end:
        l = np.minimum(l, L)
    W_gg, W_brake, W_fric = Y[2], Y[3], Y[4]

    T0 = T0f(l)
    drive = T0 if drive_on else np.zeros_like(T0)
    engaged = l >= dp.brake_start
    T_pole = np.where(engaged, barberpole_tension(T0, v, lam, mu, n, theta), 0.0)
    resist = np.where(moving, T_pole + F_fric, drive)               # tension in the tether: brake + friction while
    pole_active = engaged & (T0 > lam * v ** 2)                      # moving, just the pull once it has stopped
    KE = 0.5 * m_end * v ** 2
    KE0 = 0.5 * m_end * v0 ** 2
    l_final, v_final = float(y_last[0]), max(float(y_last[1]), 0.0)
    KE_final = 0.5 * m_end * v_final ** 2
    T0_final = float(T0f(l_final))
    capacity = T0_final * amp if l_final >= dp.brake_start else 0.0
    mv = moving & (v > 0)
    inactive_len = float(np.max(l[mv & engaged & ~pole_active]) - np.min(l[mv & engaged & ~pole_active])) \
        if np.any(mv & engaged & ~pole_active) else 0.0
    k_teth = EA / L if EA else None
    return SimpleNamespace(
        t=t, dt_store=float(t[1] - t[0]), l=l, v=v, T0=T0, drive=drive, T_pole=T_pole, tension=resist,
        pole_active=pole_active, KE=KE, W_gravity_gradient=W_gg, W_brake=W_brake, W_friction=W_fric,
        L=L, m_end=m_end, lam=lam, omega=omega, dp=dp, v0=v0, KE0=KE0, theta_deg=math.degrees(theta),
        amplification=amp, moving=moving, t_motion=t_motion, reached_end=reached_end, stopped=stopped,
        running=not (reached_end or stopped), l_final=l_final, v_end=v_final, KE_end=KE_final,
        W_gg_total=float(y_last[2]), W_brake_total=float(y_last[3]), W_fric_total=float(y_last[4]),
        energy_residual=float(KE0 + y_last[2] - y_last[3] - y_last[4] - KE_final),
        holding_capacity=capacity, pull_at_stop=float(T0_final if drive_on else 0.0),
        T_snap=(v_final * math.sqrt(k_teth * m_end) if (reached_end and k_teth) else math.nan),
        brake_start=dp.brake_start, spool_friction=F_fric, pole_ineffective_length=inactive_len,
    )


def run_deployment(p, dp):
    """Deployment for the main inputs p (tether length, diameter, density, Young's modulus, end mass, orbit altitude)
    and the deployment inputs dp."""
    radius = p.diameter / 2.0
    area = math.pi * radius ** 2
    lam = p.density * area                               # tether linear density (kg/m)
    a = semi_major_axis_m(p)
    omega = math.sqrt(MU / a ** 3)
    return simulate_deployment(p.length, p.end_mass, lam, omega, dp, EA=p.youngs * area)


def deployment_summary_lines(d):
    """Plain-text summary of a deployment run."""
    dp = d.dp
    lines = [f"Launch {d.v0:.3g} m/s ({d.KE0:.3g} J)  |  {dp.wraps:g} wraps, mu = {dp.friction_mu:g}, helix angle "
             f"{d.theta_deg:.1f} deg -> pole multiplies tension by {d.amplification:.3g}  |  "
             f"{'gravity-gradient' if dp.t0_source == 'gravity' else 'constant'} T0, "
             f"drive {'on' if dp.include_drive == 'yes' else 'off'}"]
    if d.reached_end:
        lines.append(f"Reached the end ({d.L:g} m) after {d.t_motion:.1f} s at {d.v_end:.3g} m/s; arrival energy "
                     f"{d.KE_end:.3g} J" + (f", snap tension about {d.T_snap:.3g} N" if np.isfinite(d.T_snap) else ""))
    elif d.stopped:
        lines.append(f"Stopped at {d.l_final:.2f} m ({100 * d.l_final / d.L:.0f}% of {d.L:g} m) after {d.t_motion:.1f} s. "
                     f"The pole holds it: capacity {d.holding_capacity:.3g} N against a pull of {d.pull_at_stop:.3g} N")
    else:
        lines.append(f"Still deploying after {d.t_motion:.0f} s at {d.l_final:.2f} m, {d.v_end:.3g} m/s (increase the simulated time)")
    lines.append(f"Energy: launch {d.KE0:.3g} J + gravity gradient {d.W_gg_total:.3g} J - pole {d.W_brake_total:.3g} J "
                 f"- friction {d.W_fric_total:.3g} J = {d.KE_end:.3g} J remaining (balance error {d.energy_residual:.1e} J)")
    if d.pole_ineffective_length > 0:
        lines.append(f"Note: over {d.pole_ineffective_length:.1f} m the tether moved faster than sqrt(T0/lambda), where the "
                     f"pole's exponential multiplier does not apply (only the lambda v^2 term).")
    return lines


def deployment_rows(d):
    """Header and rows for a CSV of the time series."""
    head = ["time (s)", "deployed length (m)", "speed (m/s)", "tension in tether (N)", "natural tension T0 (N)",
            "pole tension (N)", "kinetic energy (J)", "gravity-gradient work (J)", "pole work (J)", "friction work (J)"]
    rows = zip(d.t, d.l, d.v, d.tension, d.T0, d.T_pole, d.KE, d.W_gravity_gradient, d.W_brake, d.W_friction)
    return head, rows
