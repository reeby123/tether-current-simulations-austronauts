import numpy as np
import pandas as pd
from tether_deflection import simulate_deflection
from openpyxl import load_workbook
from scipy import constants
from traj import get_trajectory_angle
from iri_wmm_determination import sim_time, get_mag_field, get_iri
from tether_current_potential import get_motional_emf, oml_tether_current

tether_length = 1000   # m
tether_radius = 0.0005 # m

ion_mass_av = 12.4 * constants.atomic_mass   # 75% O+, 20% H+, 5% He+

BIAS_V = 80.0                      # only bias evaluated
BIAS_COL = f"I_avg_{BIAS_V:+.0f}V" # 'I_avg_+80V'
NEW_SHEET = 'I_80V'

file = 'simulation-debris.xlsx'
SRC_SHEET = 'Orbit Design'
FIRST_ROW = 11                     # first data row (t = 0)


def get_floating_potential(Te, V_plasma=0.0):
    Te_eV = constants.k * Te / constants.e
    return V_plasma - Te_eV * np.log(np.sqrt(ion_mass_av / (2 * np.pi * constants.m_e)))


# ---- Tether-system parameters for the deflection model ----
M_MAIN = 50.0      # kg, deployment-end satellite
M_END = 1.0        # kg, end mass
ZETA = 0.1         # libration damping ratio (0 = undamped); see damping_sweep.py


def load_positions(path):
    """Position/velocity inputs for EVERY row of the sheet.

    The workbook only stores cached (pre-calculated) values for the first ~1265
    rows of columns P..T and AK/AL, even though the formulas run to the last
    row.  Reading those columns with pandas and calling .dropna() therefore
    silently truncated the run.  Here the same formulas the sheet uses are
    evaluated directly, so all rows are covered.  Only the constants in
    B2:B22 are read from the sheet.
    """
    # Formulas (not cached values) are read on purpose: if the workbook was last
    # saved by openpyxl, Excel's cached results are gone and data_only=True
    # returns None for every formula cell.
    wb = load_workbook(path, read_only=True)
    ws = wb[SRC_SHEET]

    B = {}
    for r_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=24, min_col=1, max_col=2), start=1):
        B[r_idx] = row[1].value

    # Hard-coded inputs in column B
    pi, mu, alt_km = B[2], B[3], B[4]          # p, m, Altitude
    dt, w_earth = B[19], B[21]                 # calc step, Earth rotation rate
    assert dt == 20.0, f"Expected 20 s timestep in B19, found {dt}"

    # Derived constants: same formulas as B5..B22 on the sheet
    r_orbit = 6378000 + alt_km * 1000                          # B5
    omega_req = 360 / 365                                      # B6
    period = 2 * pi * np.sqrt(r_orbit**3 / mu)                 # B7
    rev_per_day = 24 * 3600 / period                           # B8
    j2 = -9.97 * (6378000 / r_orbit) ** 3.5                    # B10
    moon = -0.00338 / rev_per_day                              # B11
    sun = -0.00154 / rev_per_day                               # B12
    cos_i = omega_req / (j2 + moon + sun)                      # B15 (= B6/B13)
    inc = np.arccos(cos_i)                                     # B16
    w_orb = -2 * pi / period                                   # B20
    v_orb = w_orb * r_orbit                                    # B22

    # last row that has a time formula/value in column X
    last = FIRST_ROW
    for r_idx, row in enumerate(ws.iter_rows(min_row=FIRST_ROW, min_col=24, max_col=24),
                                start=FIRST_ROW):
        if row[0].value is not None:
            last = r_idx
    wb.close()
    n = last - FIRST_ROW + 1

    t = np.arange(n) * dt                       # col X (and E): 0, 20, 40, ...
    F = t * w_orb                               # col F: orbit angle
    # orbital plane -> ECI (rotation about X by inclination)
    J = np.cos(F)
    K = np.sin(F) * np.cos(inc)
    L = np.sin(F) * np.sin(inc)
    M = np.arctan2(K, J)                        # col M
    N = M - t * w_earth                         # col N (Earth rotation removed)
    O = np.arctan2(L, np.hypot(J, K))           # col O

    lon_deg = N * 180 / pi
    lon_deg = lon_deg - 360 * np.floor(lon_deg / 360)   # col P
    lat_deg = O * 180 / pi                              # col Q

    return pd.DataFrame({
        'lon_deg': lon_deg,
        'lat_deg': lat_deg,
        'lon': lon_deg * pi / 180,                      # col R
        'lat': lat_deg * pi / 180,                      # col S
        'r': np.full(n, float(r_orbit)),                # col T
        't': t,                                         # col X
        'vx': -v_orb * np.sin(F),                       # col AK
        'vy': v_orb * np.cos(F),                        # col AL
    })


df = load_positions(file)
N_ROWS = len(df)
print(f"Rows to process: {N_ROWS}  (t = {df['t'].iloc[0]:.0f} .. {df['t'].iloc[-1]:.0f} s, step 20 s)")

theta = get_trajectory_angle(df['lon'].values, df['lat'].values)

rows = []
for i in range(N_ROWS):
    t = float(df['t'].iloc[i])
    r = df['r'].iloc[i]
    T = sim_time(t)

    Bx, By, Bz = get_mag_field(df['lon_deg'].iloc[i], df['lat_deg'].iloc[i], r, T, theta[i])
    ne, Te = get_iri(df['lon_deg'].iloc[i], df['lat_deg'].iloc[i], r, T)

    vx, vy = float(df['vx'].iloc[i]), float(df['vy'].iloc[i])
    V_emf = get_motional_emf(vx, vy, Bx, By, tether_length)

    I_80 = oml_tether_current(BIAS_V, np.array([ne]), np.array([Te]), 0,
                              V_emf, tether_length, tether_radius)

    rows.append([T, t, df['lon_deg'].iloc[i], df['lat_deg'].iloc[i], r,
                 np.degrees(theta[i]), vx, vy, Bx, By, Bz,
                 V_emf, float(ne), float(Te), float(np.ravel(I_80)[0])])

    if (i + 1) % 5000 == 0:
        print(f"  {i + 1}/{N_ROWS}")

columns = ['datetime', 't_sec', 'lon_deg', 'lat_deg', 'r_m', 'theta_deg', 'vx', 'vy',
           'Bx', 'By', 'Bz', 'V_emf', 'ne', 'Te', BIAS_COL]

out = pd.DataFrame(rows, columns=columns)

# ---- Lorentz force on the tether: F = I (L x B) ----
# L = <0, 0, L> (tether along z), B = <Bx, By, Bz>, I = tether current at the
# +80 V bias for that timestep.
#   L x B = < Ly*Bz - Lz*By,  Lz*Bx - Lx*Bz,  Lx*By - Ly*Bx >
#         = < -L*By,           L*Bx,           0 >
L_vec = np.array([0.0, 0.0, tether_length])
B_vec = out[['Bx', 'By', 'Bz']].to_numpy(dtype=float)
F_vec = out[BIAS_COL].to_numpy(dtype=float)[:, None] * np.cross(L_vec, B_vec)   # (N, 3)
out['Fx'], out['Fy'], out['Fz'] = F_vec[:, 0], F_vec[:, 1], F_vec[:, 2]
out['F_mag'] = np.linalg.norm(F_vec, axis=1)

# ---- End-mass deflection (relative to its undeflected spot, tether straight along +z) ----
U = simulate_deflection(out['t_sec'].to_numpy(float), B_vec,
                        out[BIAS_COL].to_numpy(float), tether_length,
                        M_MAIN, M_END, float(df['r'].iloc[0]), zeta=ZETA)
out['defl_x'] = tether_length * U[:, 0]            # +x of the orbital frame
out['defl_y'] = tether_length * U[:, 1]            # +y of the orbital frame
out['defl_z'] = tether_length * (U[:, 2] - 1.0)    # toward/away from main sat along tether (shortening)
out['defl_lateral'] = np.hypot(out['defl_x'], out['defl_y'])
out['defl_mag'] = np.sqrt(out['defl_x']**2 + out['defl_y']**2 + out['defl_z']**2)
out['tilt_deg'] = np.degrees(np.arccos(np.clip(U[:, 2], -1, 1)))
out['defl_dir_deg'] = np.degrees(np.arctan2(U[:, 1], U[:, 0]))   # 0 = +x, 90 = +y

columns = list(out.columns)
units   = ['', '(s)', '(deg)', '(deg)', '(m)', '(deg)', '(m/s)', '(m/s)',
           '(T)', '(T)', '(T)', '(V)', '(m^-3)', '(K)', '(A)',
           '(N)', '(N)', '(N)', '(N)',
           '(m)', '(m)', '(m)', '(m)', '(m)', '(deg)', '(deg from +x toward +y)']


def save_csv(df_, name):
    """Write CSV; if the file is locked (open in Excel / OneDrive syncing), use a timestamped name."""
    import time
    try:
        df_.to_csv(name, index=False)
        return name
    except PermissionError:
        alt = name.replace('.csv', f'_{time.strftime("%Y%m%d_%H%M%S")}.csv')
        df_.to_csv(alt, index=False)
        print(f"WARNING: {name} is locked (close it in Excel); saved as {alt} instead")
        return alt


save_csv(out, 'current_calcs_80V.csv')

# ---- Write to one new sheet (the 'Orbit Design' sheet is not modified) ----
wb = load_workbook(file)
if NEW_SHEET in wb.sheetnames:
    del wb[NEW_SHEET]
ws_new = wb.create_sheet(NEW_SHEET)

ws_new['A1'] = f'Tether current (OML) and Lorentz force F = I (L x B), constant bias {BIAS_V:+.0f} V, every 20 s timestep'
ws_new.append([])
ws_new.append(columns)      # row 3
ws_new.append(units)        # row 4
for rec in out.itertuples(index=False):
    ws_new.append([x.to_pydatetime() if hasattr(x, 'to_pydatetime') else x for x in rec])

try:
    wb.save(file)
    saved_as = file
except PermissionError:
    import time
    saved_as = file.replace('.xlsx', f'_{time.strftime("%Y%m%d_%H%M%S")}.xlsx')
    wb.save(saved_as)
    print(f"WARNING: {file} is locked (close it in Excel); saved as {saved_as} instead")
print("Done:", saved_as, "-> sheet", NEW_SHEET, f"({N_ROWS} rows)")