"""
Filename: iri_wmm_determination.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0
Updated Author:
Updated:
"""

import numpy as np
from datetime import datetime
import iricore
import numpy as np
import PyIRI.sh_library as sh
from datetime import datetime
import iricore
import astropy.units as u
from wmm import wmm_calc

def get_iri_parameters(dt, alt, lat_traj, lon_traj, version=20):
    N = 1
    keys = ['ne', 'Te', 'Ti', 'Tn']
    out = {k: np.zeros(N) for k in keys}
    r = iricore.iri(dt, [alt, alt + 1, 1], lat_traj, lon_traj, version=version)
    out['ne'][0] = r.edens[0]
    out['Te'][0] = r.etemp[0]
    out['Ti'][0] = r.itemp[0]
    out['Tn'][0] = r.ntemp[0]
    return out

def get_wmm_parameters(dt, alt_km, lat_traj, lon_traj):
    lat_traj = np.clip(lat_traj, -90, 90)
    model = wmm_calc()
    model.setup_time(year=dt.year, month=dt.month, day=dt.day)
    model.setup_env(lat_traj, lon_traj, alt_km)  # alt in km by default

    return {
        'Bn': np.array(model.get_Bx()),   # northward (nT)
        'Be': np.array(model.get_By()),   # eastward (nT)
        'Bd': np.array(model.get_Bz()),   # downward (nT)
        'Bt': np.array(model.get_Bf())    # total (nT)
    }
