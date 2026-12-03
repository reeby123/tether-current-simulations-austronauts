
import numpy as np
from wmm import wmm_calc
import iricore

from datetime import datetime, timedelta

def sim_time(t_sec): 
    # t_sec is time since epoch in seconds
    T0 = datetime(2026, 1, 1, 12)      # start time
    T = T0 + timedelta(seconds=t_sec)
    return T

def get_mag_field(lon, lat, r, T, theta):
    R_earth = 6371.0e3
    alt = (r - R_earth) / 1000

    model = wmm_calc()
    model.setup_time([T.year], [T.month], [T.day])
    model.setup_env([lat], [lon], [alt])
    mag = model.get_all()

    Bn, Be, Bd = mag['x'][0], mag['y'][0], mag['z'][0]

    Bx = (Bn * np.cos(theta) + Be * np.sin(theta)) * 1e-9
    By = (-Bn * np.sin(theta) + Be * np.cos(theta)) * 1e-9
    Bz = Bd * 1e-9

    return Bx, By, Bz

def get_iri(lon, lat, r, T, version=20):
    # lon, lat in degrees, r in m, T is a datetime
    R_earth = 6371.0e3
    alt = (r - R_earth) / 1000

    res = iricore.iri(T, [alt, alt + 1, 1], lat, lon, version=version)
    ne, Te = res.edens[0], res.etemp[0]

    return ne, Te

