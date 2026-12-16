# Tether Mechanics: Calculations

This document walks through every calculation in the `tether_mechanics` package as well as the 'Physics' package, describing how the simulations uses them. Equations are given in the form used in the code, with the file each one lives in.

## Contents

1. [Conventions](#1-conventions)
2. [Pipeline overview](#2-pipeline-overview)
3. [Orbit](#3-orbit)
4. [Environment lookups](#4-environment-lookups)
5. [Motional EMF](#5-motional-emf-external)
6. [Current along the tether](#6-current-along-the-tether-external)
7. [Lorentz force per metre](#7-lorentz-force-per-metre)
8. [Integrating the force along the tether](#8-integrating-the-force-along-the-tether)
9. [Torque on the satellite (ADCS)](#9-torque-on-the-satellite-adcs)
10. [Tether tension and natural frequencies](#10-tether-tension-and-natural-frequencies-external)
11. [Transverse vibration](#11-transverse-vibration)
12. [Deployment](#12-deployment)
13. [Assumptions and limitations](#13-assumptions-and-limitations)
14. [Data simulation script and the `Physics` package](#14-data-simulation-script-and-the-physics-package)

---

## 1. Conventions

| Item | Convention |
|---|---|
| Along-track, $x$ | positive in the direction of travel |
| Cross-track, $y$ | positive to the left of travel ($y = z \times x$) |
| Vertical, $z$ | positive up, away from the Earth |
| Tether | hangs straight down from the satellite, so the end mass is at $z = -l$ |
| Position along the tether, $s$ | $0 \le s \le L$ (see the note on `TETHER_SATELLITE_END` in `config.py`) |
| Tether current | **positive up the tether** (towards the satellite), negative down |
| Bearings | degrees clockwise from true north |
| Magnetic field | north, east, down components $(B_N, B_E, B_D)$ in nT |
| Ionosphere | electron/ion temperature and densities |

The reference bearing used for "signed force" is the direction of the force produced by positive (upward) current.

---

## 2. Pipeline overview

### 2.1 Core pipeline (`tether_mechanics`)

```
Params ──► orbit_elements ──► orbit (positions, velocity, plasma, B-field)
  |                                   │
  ▼                                   ▼
deployment forces (current profile ► force per metre)
                                      │
                    ┌─────────────────┼──────────────────┐
                    ▼                 ▼                  ▼
              integration         vibration           torque
          (total force, bias    (string model of     (ADCS restoring
              averages)         the tether)           torque)

deployment is largely self-contained: where it takes a number of inputs from params, but this largely revolves around the tether properties, end mass and orbit altitude.
```

For every orbit point simulated, `simulation.run_engine` is the function that culminates the core functionalities, sweeping the bias voltage, finds the current profile, converts it to force per meter length of tether and integrates/interpolating where necessary across the length of tether. The orbit and environment depend on neither tether properties or bias, and hence are reused unless the orbit or time grid changes. Orbit points are independent, so they are evaluated in parallel worker processes when `USE_PARALLEL` is on.

### 2.2 How the external files plug in

Some of the external files, namely 'Tether_Data_Sim.py' are remnants of the previous iterations of the software, where key functions within it are utilised by the Tether Visualiser solver, and hence is basically just a library (its `tether_modal_analysis` and `lorentz_force` are used by `vibration.py` and `forces.py`). If run by itself it outputs directly IV curve sweeps of tether current across a bias into csv files, however updated Tether Visualiser software does the same already and hence future iterations aim to essentially get rid of this code while keeping essential functionalities.

Can be run on its own of course, however a little bit less clear on how to use with limited parameters to vary, as well as poor computational capabilities (takes forever to solve and append into CSV data).

```
                         ┌──────────────────────────────────────────────┐
                         │  Tether_Data_Sim.py  (library + driver)      │
                         │  tether_modal_analysis · lorentz_force       │
                         │  preamp model · analyze_iv_curve · main()    │
                         └───────┬───────────────┬──────────────┬───────┘
                 orbit points    │ env lookups   │ EMF, current │ tension, force
                                 ▼               ▼              ▼
 Physics/TetherSim.py      iri_wmm_determination.py   tether_current_determination.py
 (orbit propagation)       (IRI: ne, Te, Ti           (get_motional_emf,
   │        │               WMM: Bn, Be, Bd)           oml_tether_current,
   │        │                       ▲                  equivalent_ion_mass)
   │        │                       │                          ▲
   │        └─► MagFieldCalc.py ──► wmm                        │
   │                                                           │
   └─► FinalTetherCurrentModels/CurrentCalc.py ────────────────┘
        (wraps IRI + WMM + EMF + OML into one call;
         zeroed by Tether_Data_Sim.py so the orbit stays two-body)

 Physics/analysis.py: stand-alone orbit-element conversion checks (not in the chain)

 Library use by the core package:
   tether_current_determination.oml_tether_current ──► forces.py, vibration.py   (§6)
   Tether_Data_Sim.lorentz_force                   ──► forces.py                 (§7)
   Tether_Data_Sim.tether_modal_analysis           ──► vibration.py              (§10)

 Driver use (Tether_Data_Sim.main):
   TetherSim orbit ► per point: IRI/WMM ► V_emf ► sweep V_bias: OML current ► preamp
        ► lorentz_force ► CSVs ► analyze_iv_curve ► recovered plasma parameters
```

| File | Role | Used by |
|---|---|---|
| `Tether_Data_Sim.py` | Driver and library: modal analysis, Lorentz force, preamp model, I-V analysis, CSV output | run directly; `forces.py`, `vibration.py` |
| `Physics/TetherSim.py` | Orbit propagation using modified equinoctial elements, with lat/lon/alt, velocity and direction at each step | `Tether_Data_Sim.main` |
| `Physics/MagFieldCalc.py` | Thin wrapper around the WMM model, called once per `TetherSim` step | `TetherSim` |
| `Physics/FinalTetherCurrentModels/CurrentCalc.py` | Bundles IRI, WMM, EMF and OML into one `calculate()` call | `TetherSim` (disabled by `Tether_Data_Sim`) |
| `.../iri_wmm_determination.py` | `get_iri_parameters` ($n_e$, $T_e$, $T_i$, $T_n$) and `get_wmm_parameters` ($B_N$, $B_E$, $B_D$, $B_T$) | `CurrentCalc`, `Tether_Data_Sim.main` |
| `.../tether_current_determination.py` | `get_motional_emf`, `oml_tether_current`, `equivalent_ion_mass` (sections 5 and 6) | `CurrentCalc`, `Tether_Data_Sim.main`, core package |
| `.../trajectory.py` | Loads a lat/lon CSV and computes velocity components from consecutive points | not used by the chain above |
| `Physics/analysis.py` | Keplerian and equinoctial to Cartesian conversions and position comparison | not used by the chain above |

Note some files are useless, however future iterations should focus on clearing up confusion with the files. Has been largely sorted with the tether_mechanics directory however, it is clear some more needs to be done.

---

## 3. Orbit

Files: `orbit_elements.py`, `orbit.py`

### 3.1 Circular orbit

Orbit is taken as circular in Low Earth Orbit (LEO) with eccentricity of $e = 0$, with RAAN, argument of perigee and true anomaly set to zero.

$$
a = R_E + h
$$

$$
v = \sqrt{\frac{\mu}{a}}
$$

$$
\Omega = \sqrt{\frac{\mu}{a^{3}}}
$$

Here $a$ is the semi-major axis (equivalent to the orbital radius), $v$ is the orbital velocity of the satellite and $\Omega$ is the angular velocity of the satellite.

Note $h$ is the altitude, limited to 100 to 1000 km to reflect the LEO restriction, $R_E$ is the radius of the Earth at the equator (6378137 m) and $\mu = G M_E$ is the Earth constant as I call it, where the gravitational constant and the mass of the Earth are

$$
G = 6.67430 \times 10^{-11} \mathrm{m}^{3} \mathrm{kg}^{-1} \mathrm{s}^{-2}
$$

$$
M_E = 5.9722 \times 10^{24} \mathrm{kg}
$$

### 3.2 Sun-synchronous inclination

The orbit type used in simulation can be set using software. Ideally a sso orbit is chosen, where the inclination is chosen so orbit plane's J2 precession matches the Sun's apparent motion. This inclination is solved automatically in the following manner based on the altitude input.

$$
\dot{\Omega}_{J2} = -\frac{3}{2} \Omega J_2 \left( \frac{R_{eq}}{a} \right)^{2} \cos(i)
$$

$$
\dot{\Omega}_{\mathrm{Sun}} = \frac{2\pi}{365.2421897 \times 86400 \mathrm{s}}
$$

Setting them equal and solving for $i$:

$$
\cos(i) = \frac{-\dot{\Omega}_{\mathrm{Sun}}}{\frac{3}{2} \Omega J_2 \left( \frac{R_{eq}}{a} \right)^{2}}
$$

with $J_2 = 1.08263 \times 10^{-3}$ and $R_{eq} = 6378137$ m. If $\lvert\cos i\rvert > 1$ no sun-synchronous orbit exists at that altitude. For `custom`, the entered inclination is used, however is checked whether the inputted inclination is possible for given altitude.

### 3.3 Propagation and interpolation

The orbit is propagated as two-body motion, where the tether's force on the satellite is switched off. This is done to simplify the orbit propagation step, and is not necessary to observe the data collection by tether or even dynamic behaviour as this model is intended to be a rough engineering model for future designs. However, this assumption should be neglected once integrated into Basilisk.

The propagation step is interpolated onto the grid defined by

$$
\Delta t_{\mathrm{prop}} = \max\left( \mathrm{step}_s, \mathrm{prop}_s \right)
$$

If the inputted propagation grid is coarser than step size, the latitude, longitude, altitude, direction and speed are linearly interpolated onto the `step_s` grid (longitude is unwrapped first so there is no jump at the $\pm 180^\circ$ wrap).

### 3.4 Direction of travel

At each orbit point the velocity components are

$$
v_N = v \frac{d_{lat}}{\lvert\mathbf{d}\rvert}
$$

$$
v_E = v \frac{d_{lon}}{\lvert\mathbf{d}\rvert}
$$

where $\mathbf{d}$ is the direction of motion in latitude and longitude. Each direction is checked against the actual motion to the next point (the dot product with $(\Delta lat, \Delta lon)$ must be positive) and reversed if it points backwards, because the direction of travel sets the sign of the motional EMF.

The bearing of travel used later is

$$
\theta_v = \arctan\left( \frac{v_E}{v_N} \right)
$$

where this is measured relative to true north.

---

## 4. Environment lookups

File: `orbit.py`

At each looked-up orbit point the code retrieves:

- from **IRI**: electron/ion density $n_e, n_i$ and their respective temperatures $T_e, T_i$
- from **WMM**: the magnetic field components $B_N$, $B_E$, $B_D$.

In the `Physics` package these two lookups are `get_iri_parameters` and `get_wmm_parameters` in `iri_wmm_determination.py`.

Lookups are slow, so they are done every `lookup_s` seconds (every `stride = round(lookup_s / step_s)` orbit points, plus the last point) and interpolated in between:

- $n_e$ is interpolated **in log space**, because it varies over orders of magnitude:

$$
n_e(k) = \exp\left( \mathrm{interp}\left(k, \ln n_e\right) \right)
$$

- all other quantities are interpolated linearly.

---

## 5. Motional EMF (external)

File: `tether_current_determination.py`, `get_motional_emf`

With the field converted to tesla ($B = B_{nT} \times 10^{-9}$):

$$
V_{emf} = L \left( -v_E B_N + v_N B_E \right)
$$

This is the EMF along the downward direction, $L (\mathbf{v} \times \mathbf{B})_D$. Its sign decides which end of the tether is the anode. If $V_{emf} = 0$ there is no current and the orbit point is skipped.

---

## 6. Current along the tether (external)

File: `tether_current_determination.py`, `oml_tether_current`. Called from `forces.py` and `vibration.py`.

This is the orbital-motion-limited (OML) current collected by a thin cylinder of radius $r$ and length $L$, with the tether divided into 100 points $s \in [0, L]$.

### 6.1 Floating potential

The floating potential (zero net current, no EMF) satisfies

$$
\exp(\chi_f) = 2\sqrt{\frac{\lvert\chi_f\rvert m_e}{\pi m_{i,eq}}}
$$

where

$$
\chi = \frac{e (V - V_{plasma})}{k_B T_e}
$$

It is solved by iterating

$$
\chi \leftarrow \ln\left( 2\sqrt{\frac{\lvert\chi\rvert m_e}{\pi m_{i,eq}}} \right)
$$

30 times from $\chi = -3.7$, giving

$$
V_{float} = V_{plasma} + \chi_f \frac{k_B T_e}{e}
$$

### 6.2 Local tether potential

`V_bias` is the potential of the satellite end relative to the plasma. The EMF drops linearly along the tether, so the local potential is

$$
\Delta V(s) = V_{bias} - \lvert V_{emf}\rvert \phi(s)
$$

with

$$
\phi(s) =
\begin{cases}
1 - \dfrac{s}{L} & V_{emf} > 0 \\[2ex]
\dfrac{s}{L} & V_{emf} < 0
\end{cases}
$$

and

$$
\chi(s) = \frac{\Delta V(s)}{T_{e,eV}}
$$

where

$$
T_{e,eV} = \frac{k_B T_e}{e}
$$

### 6.3 Electron current per metre

$$
j_e(s) = e n_e r \sqrt{\frac{2\pi k_B T_e}{m_e}} f_e(\chi)
$$

with

$$
f_e(\chi) =
\begin{cases}
\mathrm{erfcx}\left( \sqrt{\chi} \right) + 2\sqrt{\dfrac{\chi}{\pi}} & \chi \ge 0 \\[2ex]
e^{\chi} & \chi < 0
\end{cases}
$$

For $\chi \ge 0$ this is the full cylindrical OML law (it tends to the $\sqrt{\Delta V}$ law at large $\chi$). For $\chi < 0$ it is thermal retardation.

### 6.4 Ion current per metre

Where the tether is below plasma potential ($\Delta V < 0$):

$$
j_i(s) = e n_e (2r) \sqrt{\frac{2e \lvert\Delta V\rvert}{m_{i,eq}}}
$$

and zero elsewhere.

### 6.5 Current profile

The current builds up by accumulating the collected current along the tether, with the sign chosen so positive is up:

$$
I(s) = \sigma \left[ \int_0^s j_e ds' - \int_0^s j_i ds' \right]
$$

with

$$
\sigma = -\mathrm{sgn}(V_{emf})
$$

The endpoint current is $I_{end} = I(L)$ (where the bias is applied and the current is measured). The function also returns the mean current along the tether:

$$
\bar{I} = \frac{1}{L} \int_0^L I ds
$$

`config.ATTENUATE_CURRENT = True` uses this full profile. If `False`, the profile is replaced by a uniform current equal to $I_{end}$.

### 6.6 Equivalent ion mass

The ion composition (O⁺, H⁺, He⁺, O₂⁺, NO⁺) is interpolated from a table of percentages against altitude (100 to 1000 km, clipped at the ends) and normalised to fractions $f_k$. The equivalent mass is

$$
m_{i,eq} = \left[ \sum_k f_k \sqrt{\frac{q_k^{3}}{m_k}} \right]^{-2}
$$

with all ions singly charged and masses $16, 1, 4, 32, 30$ times the proton mass.

### 6.7 I-V sweep and the preamp (optional)

For each orbit point, $V_{bias}$ is swept linearly from `vmin` to `vmax` in `vsteps` steps; the endpoint current at each bias is the I-V curve.

If `PREAMP_CLIPPING` is on, the current also passes through a linear preamp model that clamps it to the electronics' supply rails:

$$
V_{meas} = \mathrm{clip}\left( V_{off} + G I, V_{min}, V_{max} \right)
$$

$$
I_{meas} = \frac{V_{meas} - V_{off}}{G}
$$

The preamp is defined for current positive **down**, so the code negates the current going in and out. The corresponding current limits (positive up) run from

$$
I_{lower} = -\frac{V_{max} - V_{off}}{G}
$$

to

$$
I_{upper} = -\frac{V_{min} - V_{off}}{G}
$$

---

## 7. Lorentz force per metre

Files: `forces.py`, and `lorentz_force` in `Tether_Data_Sim.py` **(external)**

### 7.1 Force on a vertical wire

For a vertical tether with $\hat{l}$ pointing up, the force per metre is

$$
\mathbf{f}(s) = I(s) \left( \hat{l} \times \mathbf{B} \right)
$$

In north-east-down axes with $\hat{l} = (0, 0, -1)$:

$$
\hat{l} \times \mathbf{B} = (B_E, -B_N, 0)
$$

So only the horizontal field matters:

$$
B_\perp = \sqrt{B_N^2 + B_E^2} \times 10^{-9} \mathrm{T}
$$

$$
\lvert\mathbf{f}\rvert = \lvert I\rvert B_\perp
$$

The bearing of the force for $I > 0$ is

$$
\mathrm{atan2}(-B_N, B_E)
$$

Because the tether is vertical, the force is always horizontal. The vertical field component $B_D$ plays no part.

### 7.2 How the code evaluates it

`point_forces` handles one orbit point:

1. `lorentz_force` is called **once** with unit current to get the force per metre per ampere $g$ (N/m/A) and the bearing $\psi_+$ for positive current. This bearing is stored as the orbit point's `ref_bearing`.
2. For each bias, the current profile is interpolated (linearly) onto $N$ force points at the midpoints of $N$ equal tether segments:

$$
s_k = \left( k + \frac{1}{2} \right) \frac{L}{N} \qquad k = 0, \dots, N-1
$$

3. The force at each point is

$$
f_k = \lvert I(s_k)\rvert g
$$

and its bearing is

$$
\psi_k =
\begin{cases}
\psi_+ & I(s_k) \ge 0 \\
\psi_+ + 180^\circ & I(s_k) < 0
\end{cases}
$$

`lorentz_force` also checks that its own prediction of $L (\mathbf{v} \times \mathbf{B}) \cdot \hat{l}$ matches $\lvert V_{emf}\rvert$ within `EMF_CHECK_TOL`, and warns once if not (this catches wrong field units or tether direction).

### 7.3 Along-track and cross-track components

With the travel bearing $\theta_v$ and the force bearing $\psi$, let $\alpha = \psi - \theta_v$. Then

$$
F_x = F \cos\alpha \qquad \text{(along-track)}
$$

$$
F_y = -F \sin\alpha \qquad \text{(cross-track, positive left)}
$$

(`along_cross_components`). A zero force gives exactly zero components.

### 7.4 Averages and end-mass force

- **Signed force per metre** along the reference bearing (`mean_force_per_metre`):

$$
f_{signed} = f \cos(\psi - \psi_{ref})
$$

- **Bias average** of any quantity $x(V)$ by the trapezoid rule:

$$
\langle x \rangle = \frac{1}{V_{max} - V_{min}} \int x dV
$$

- **Force per metre at the end-mass end** (`end_mass_force_per_metre`), used to look at the deflection of the end mass:

$$
f_{end} = B_\perp I_{end}
$$

---

## 8. Integrating the force along the tether

File: `integration.py`

### 8.1 Resultant force (vector sum)

Each force point is resolved into north and east components and summed along the tether, with

$$
ds = \frac{L}{N}
$$

$$
F_N = \sum_k f_k \cos\psi_k ds
$$

$$
F_E = \sum_k f_k \sin\psi_k ds
$$

$$
F_{total} = \sqrt{F_N^2 + F_E^2}
$$

$$
\psi_F = \mathrm{atan2}(F_E, F_N) \bmod 360^\circ
$$

$$
F_{signed} = F_N \cos\psi_{ref} + F_E \sin\psi_{ref}
$$

$F_{signed}$ is positive when the resultant acts along the reference bearing.

### 8.2 Integration weights (spline and quadrature)

To integrate more accurately than the midpoint rule, `force_point_weights` rebuilds a continuous force distribution $q(s)$ from the force points and integrates it:

1. Fit a **cubic spline** through the force points (linear interpolation if there are fewer than 4 points or SciPy is missing), extrapolated to cover the whole tether, $0$ to $L$.
2. Use **64-point Gauss-Legendre quadrature**. The nodes $x_j \in [-1, 1]$ and weights $w_j$ are mapped to the tether:

$$
s_j = \frac{L}{2} (x_j + 1)
$$

$$
W_j = \frac{L}{2} w_j
$$

3. Because the spline is linear in the force-point values, the integral reduces to fixed weights on those values:

$$
\int_0^L q ds \approx \sum_k w^{net}_k q_k
$$

with

$$
w^{net} = W \cdot \mathrm{basis}
$$

and similarly for a moment with a lever arm $\ell(s)$:

$$
w^{mom} = (W \ell) \cdot \mathrm{basis}
$$

4. A plain **midpoint rule** is also returned for comparison:

$$
w^{mid}_k = \ell(s_k) \frac{L}{N}
$$

---

## 9. Torque on the satellite (ADCS)

File: `torque.py`

The tether is treated as flexible and hinged at its attachment point, which is `attach_offset` $= d$ below the satellite's centre of mass. The tether's resultant force therefore acts at the attachment point, and the lever arm about the centre of mass is just $d$.

1. Resolve every force point into $q_x, q_y$ (section 7.3).
2. Integrate along the tether using the spline weights (section 8.2 with unit lever):

$$
F_x = \sum_k w^{net}_k q_{x,k}
$$

$$
F_y = \sum_k w^{net}_k q_{y,k}
$$

3. The tether-induced torque is

$$
\tau_{roll} = d F_y
$$

$$
\tau_{pitch} = -d F_x
$$

$$
\lvert\tau\rvert = \sqrt{\tau_{roll}^2 + \tau_{pitch}^2}
$$

4. The ADCS must supply the equal and opposite restoring torque:

$$
\tau^{ADCS}_{roll} = -\tau_{roll}
$$

$$
\tau^{ADCS}_{pitch} = -\tau_{pitch}
$$

$$
\tau_{yaw} = 0
$$

The same torque is also computed with the midpoint rule so the two can be compared. If $d = 0$ (tether attached through the centre of mass) the torque is zero.

`tether_lever_arm` returns a lever arm for each point along the tether, $d + (L - s)$ or $d + s$ depending on which end the satellite is at (`TETHER_SATELLITE_END`). It is available for moment integrals but is not used in the current torque calculation.

---

## 10. Tether tension and natural frequencies (external)

File: `Tether_Data_Sim.py`, `tether_modal_analysis`. Used by `vibration.py`.

### 10.1 Gravity-gradient tension (including the tether's mass)

For a vertical tether with the satellite at the system's centre of mass, orbital rate $\Omega$ (from the altitude of the orbit point) and linear density $\lambda = \rho \pi r^2$:

$$
\Omega^2 = \frac{\mu}{a^3}
$$

$$
T_{sat} = 3 \Omega^2 \left( m_e L + \frac{\lambda L^2}{2} \right)
$$

$$
T_{end} = 3 \Omega^2 m_e L
$$

$T_{sat}$ is the tension at the satellite attachment (the largest) and $T_{end}$ at the end mass. The same form, with $L \to l$, gives the natural tension $T_0(l)$ during deployment.

With `com_correction=True` the centre-of-mass offset is included. The centre of mass sits $x_c$ below the satellite:

$$
x_c = \frac{m_e L + \dfrac{\lambda L^2}{2}}{m_{sat} + \lambda L + m_e}
$$

$$
T_{sat} = 3 \Omega^2 m_{sat} x_c
$$

$$
T_{end} = 3 \Omega^2 m_e (L - x_c)
$$

### 10.2 Frequencies

$$
c = \sqrt{\frac{T_{sat}}{\lambda}}
$$

$$
f_n = \frac{n c}{2L} \qquad n = 1, 2, \dots
$$

$$
f_{long} = \frac{1}{2\pi} \sqrt{\frac{\dfrac{EA}{L}}{m_{red}}}
$$

$$
m_{red} = \frac{m_{sat} m_e}{m_{sat} + m_e}
$$

The transverse modes treat the tether as a string of uniform tension $T_{sat}$ (the largest value along it).

---

## 11. Transverse vibration

File: `vibration.py`

This models how the tether moves sideways when the bias voltage is swept, using the Lorentz force at each instant as the driving force.

### 11.1 Equation of motion

A taut string with damping and a distributed force:

$$
\lambda \frac{\partial^2 y}{\partial t^2} = T \frac{\partial^2 y}{\partial s^2} - \lambda \gamma \frac{\partial y}{\partial t} + f(s,t)
$$

with the satellite end fixed, $y(0,t) = 0$, and a lumped end mass at $s = L$:

$$
\left( m_e + \frac{\lambda dx}{2} \right) \ddot{y}_N = -T \frac{y_N - y_{N-1}}{dx} + f_N \frac{dx}{2}
$$

Here $T = T_{sat}$ (section 10.1) and $\gamma = 2\zeta (2\pi f_{mod})$, where $\zeta$ is the damping ratio at the modulation frequency.

### 11.2 Numerical scheme

The string is discretised into $N$ nodes with spacing

$$
dx = \frac{L}{N - 1}
$$

and stepped with a symplectic (semi-implicit) Euler method. At each step, for the interior nodes:

$$
v_i \leftarrow v_i + \Delta t \left[ \frac{T}{\lambda} \frac{y_{i+1} - 2y_i + y_{i-1}}{dx^2} + \frac{f_i}{\lambda} - \gamma v_i \right]
$$

$$
y_i \leftarrow y_i + \Delta t v_i
$$

The grid and time step are chosen from the drive frequency (`string_discretisation`):

$$
N = \mathrm{clip}\left( \left\lceil \frac{10 f_{mod} L}{c} \right\rceil + 1, 101, 20000 \right)
$$

$$
\Delta t = \min\left( \frac{0.5 dx}{c}, \frac{1}{40 f_{mod}} \right)
$$

That is at least 10 nodes per wavelength, a CFL number of at most 0.5 for stability, and at least 40 steps per drive cycle. The run warns if

$$
dx > \frac{c}{6 f_{mod}}
$$

(wavelength under-resolved). The number of stored frames is thinned (stride) to keep memory manageable.

### 11.3 Bias waveform

One full bias sweep is applied per orbit time step, so

$$
f_{mod} = \frac{1}{\Delta t_{step}}
$$

where $\Delta t_{step}$ is the orbit time step (`step_s`). With phase

$$
\varphi = (f_{mod} t) \bmod 1
$$

and

$$
V_{mid} = \frac{V_{max} + V_{min}}{2}
$$

$$
V_{amp} = \frac{V_{max} - V_{min}}{2}
$$

the three waveforms are:

**Sawtooth**

$$
V(t) = V_{min} + (V_{max} - V_{min}) \varphi
$$

**Sine**

$$
V(t) = V_{mid} - V_{amp} \cos(2\pi \varphi)
$$

**Triangle**

$$
V(t) = V_{mid} + V_{amp} w(\varphi)
$$

where $w(\varphi)$ rises from $-1$ to $1$ over the first half of the cycle and falls back to $-1$ over the second half.

### 11.4 Driving force

The current is taken to follow the bias instantly (quasi-static sheath). The current profile $I(s, V)$ is tabulated at 201 bias values on the string grid using the OML model, then linearly interpolated in $V$, so the OML model is not called inside the time loop.

$$
f(s,t) = B_\perp \left[ I\left(s, V(t)\right) - \bar{I}(s) \right]
$$

where

$$
B_\perp = \sqrt{B_N^2 + B_E^2} \times 10^{-9}
$$

and $\bar{I}(s)$ is the mean current over one cycle (400 samples). The steady part $\bar{I}$ drives slow drift and libration rather than vibration, so it is removed unless `mean_force = yes`.

### 11.5 Resolving the motion into along-track and cross-track

The force is horizontal along bearing $\psi_{ref}$ (for positive current). Compared with the travel bearing $\theta_v$:

$$
\delta = \Big( (\psi_{ref} - \theta_v + 180^\circ) \bmod 360^\circ \Big) - 180^\circ
$$

$$
c_a = \cos\delta
$$

$$
c_l = -\sin\delta
$$

and the displacement vector is $y(s,t) (c_a, c_l)$ in the along-track and cross-track (left) directions. The sign of the end current sets whether the force points along or against this direction.

### 11.6 Resonance check

$$
n_{harm} = \frac{f_{mod}}{f_1}
$$

$$
\mathrm{off} = \frac{\lvert f_{mod} - \mathrm{round}(n_{harm}) f_1 \rvert}{f_1}
$$

A small $\mathrm{off}$ means the drive is close to a transverse resonance.

---

## 12. Deployment

File: `deployment.py` (self-contained)

The tether is paid out straight down through a barber pole (a friction brake). The end ballast is launched, then braked by the pole and by friction.

### 12.1 Launch velocity

Either entered directly, or from the stored spring energy (the number of springs cancels):

$$
\frac{1}{2} k \left( x_{final}^2 - x_{initial}^2 \right) = \frac{1}{2} m_e v_0^2
$$

which gives

$$
v_0 = \sqrt{\frac{k \left( x_{final}^2 - x_{initial}^2 \right)}{m_e}}
$$

### 12.2 Natural tension

$$
T_0(l) = 3 \Omega^2 \left( m_e l + \frac{\lambda l^2}{2} \right)
$$

This is both the pull driving the end mass outward and the "natural" tension in the tether at deployed length $l$. It can instead be a constant.

### 12.3 Barber-pole tension

The tether is wrapped $n$ times around a pole of radius $R$ and height $h$. The helix angle and the pole's tension multiplier are

$$
\tan\theta = \frac{h}{2\pi n R}
$$

$$
A = \exp\left( 2\pi \mu n \cos\theta \right)
$$

where $\mu$ is the friction coefficient between tether and pole (the exponent is capped at 60 to avoid overflow). The tension after the pole is

$$
T_{pole} = \max\left( T_0 - \lambda v^2, 0 \right) A + \lambda v^2
$$

The $\lambda v^2$ term is the moving-tether contribution. If the tether moves faster than the speed

$$
v_c = \sqrt{\frac{T_0}{\lambda}}
$$

the first bracket would go negative, so it is held at zero: the pole then gives only $\lambda v^2$ and no exponential multiplication. The pole only acts once the deployed length reaches `brake_start`.

### 12.4 Equation of motion

With only the end ballast carrying inertia:

$$
m_e \ddot{l} = T_0(l) - T_{pole}(l, v) - F_{friction}
$$

where $F_{friction}$ is a constant resistance along the deployed length (spool and guides). The drive term $T_0$ can be switched off (`include_drive = no`). The release starts at $l = 0.05$ m.

It is integrated with an adaptive stiff solver (LSODA) with events for: the end mass stopping ($v = 0$), reaching the end of the tether ($l = L$), the pole engaging, and each wraps-schedule trigger. The integration restarts at each of these because the force changes abruptly there.

### 12.5 Wraps schedule

The number of wraps can change during deployment: `trigger:wraps` pairs (for example `10:1, 20:2`) set the wraps to the given value once the **deployed length** (m) or the **time since release** (s) reaches the trigger. `wraps` is the number before the first trigger. Triggers must be increasing, and length triggers must be shorter than the tether. The helix angle and multiplier $A$ are recomputed for each wrap count.

### 12.6 Energy balance

The work done is tracked along the way, with $dW = F v dt$:

$$
W_{gg} = \int T_0 dl
$$

$$
W_{brake} = \int T_{pole} dl
$$

$$
W_{fric} = \int F_{friction} dl
$$

and the energy at the end is

$$
KE_{end} = KE_{launch} + W_{gg} - W_{brake} - W_{fric}
$$

with

$$
KE_{launch} = \frac{1}{2} m_e v_0^2
$$

The code reports the residual of this balance as a check on the integration.

### 12.7 After the motion ends

- **Stopped by the brake** ($v$ reaches zero before the end): the pole holds the tether. The holding capacity is $T_0 A$, against a pull of $T_0$, so it holds whenever $A \ge 1$. The tension in the tether is then just $T_0$.
- **Reached the end**: the tether stops the end mass abruptly. The arrival kinetic energy is reported, along with an elastic estimate of the snap tension:

$$
T_{snap} = v_{end} \sqrt{k_{teth} m_e}
$$

$$
k_{teth} = \frac{EA}{L}
$$

- While moving, the tension in the tether is $T_{pole} + F_{friction}$.

---

## 13. Assumptions and limitations

- **Orbit:** circular, two-body only. The tether's force on the satellite does not feed back into the orbit.
- **Tether geometry:** straight and vertical, so the Lorentz force is purely horizontal and only $B_N$ and $B_E$ matter.
- **Current:** OML theory, with the full attenuating profile used by default. The current follows the bias instantly (quasi-static sheath).
- **Preamp:** a placeholder linear model, off by default.
- **Tension:** a static gravity-gradient value, taken as uniform along the tether in the vibration model. It does not include the Lorentz force or libration.
- **Torque:** the tether acts as a hinged force at the attachment point, with only the attachment offset as lever arm. It does not include the tether's reaction through its own dynamics.
- **Vibration:** the cycle-mean force is removed by default, so only the oscillating response is modelled, not the slow drift.
- **Deployment:** one-dimensional (no libration), with only the end ballast as inertia (deployed tether mass neglected). The pole formula is only meaningful while $T_0 > \lambda v^2$.
- **Altitude:** limited to 100 to 1000 km by the ion composition table.
- **`CurrentCalc.py` call signature:** `CurrentCalc.calculate` calls `oml_tether_current` without the `alt` argument that the function now requires, so `TetherSim` would fail if run with the real `CurrentCalc`. `Tether_Data_Sim.py` avoids this by replacing `calculate` with a stub.
- **Redundant lookups in `TetherSim.step`:** it still calls the WMM model every step even when `CurrentCalc` is stubbed, and `Tether_Data_Sim.main` then repeats the IRI and WMM lookups per orbit point.
- **Plasma potential:** fixed at $V_{plasma} = 0$ in both `CurrentCalc` and `Tether_Data_Sim.main`.

---

## 14. Data simulation script and the `Physics` package

Files: `Tether_Data_Sim.py`, `Physics/` (see the table in section 2.2)

`Tether_Data_Sim.py` is a command-line driver that reuses the models above to produce I-V sweeps and then tests whether the plasma parameters can be recovered from them.

### 14.1 Run sequence

1. **Prompts:** tether length, satellite mass, end mass, material (aluminium, copper or custom density $\rho$ and Young's modulus $E$), duration, time step, and the bias sweep (`vmin`, `vmax`, number of points). The orbit is fixed in the script (628 km, inclination 97.9°, circular, 1 Jan 2026).
2. **Tether properties:** `tether_modal_analysis` (section 10) gives the tension, wave speed and transverse and longitudinal frequencies. Written to `tether_properties.csv` and `tether_modes.csv`.
3. **Orbit:** `TetherSim` propagates the orbit (section 3.3). `CurrentCalc.calculate` is replaced with a stub returning zeros, so there is no tether force on the orbit and every orbit point is independent of the bias.
4. **Direction check:** `orbit_velocity_directions` reverses any velocity direction that points against the motion to the next point (section 3.4).
5. **Per orbit point:** IRI and WMM lookups, then $V_{emf}$ (section 5) and the equivalent ion mass $m_{i,eq}$ at that altitude (section 6.6).
6. **Per bias value:** `oml_tether_current` gives the current profile $I(s)$ (section 6), the endpoint current goes through the preamp model (section 6.7), and `lorentz_force` gives the force per metre at 10 points along the tether (section 7).
7. **Outputs:** one `voltage_sweep_point_*.csv` per orbit point, plus `Simulated_Current_Telemetry.csv`, `Tether_Force_Telemetry.csv` and `plasma_parameters.csv` in `data_handling_tether/`.

### 14.2 Plasma parameter recovery (`analyze_iv_curve`)

Each orbit point's measured I-V curve (clipped samples masked out) is analysed in stages. The collecting area is

$$
A = 2\pi r L
$$

**Floating potential.** $V_{float}$ is the first negative-to-positive zero crossing of the curve, linearly interpolated.

**Ion branch.** For $V \le V_{float} - 2$ V, fit $I_i^2 = s (V_{int} - V)$. The ion density is then

$$
n_i = \frac{\pi}{A} \sqrt{\frac{s m_{i,eq}}{2e^3}}
$$

**Plasma potential.** $V_{plasma}$ is the midpoint of the steepest step in $\frac{dI_e}{dV}$ above $V_{float}$, where the electron current is $I_e = I - I_i$.

**Electron temperature.** In the retardation region, fit $\ln I_e$ against $V$ with slope $p_T$. Then

$$
T_{e,eV} = \frac{1}{p_T}
$$

**Electron density.** For $V \ge V_{plasma} + 1$ V, fit $I_e^2 = p V + q$. Then

$$
n_e = \frac{\pi}{A} \sqrt{\frac{p m_e}{2e^3}}
$$

**Debye length.** Using $n_e$ (or $n_i$ if the $n_e$ fit failed):

$$
\lambda_D = \sqrt{\frac{\epsilon_0 T_{e,eV}}{n e}}
$$

Failed steps leave NaN and add a flag to the `status` column. The same row also stores the IRI "true" $n_e$, $T_e$ and $V_{emf}$ used to generate the curve, so recovered values can be compared against the inputs.
