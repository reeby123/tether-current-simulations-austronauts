"""
Mission setup and model switches shared by every module in the package.

Functions read these as config.NAME at call time, so a switch can be changed from
the outside before a run, e.g.  config.ATTENUATE_CURRENT = False
"""

import os
from datetime import datetime

from Tether_Data_Sim import OUTPUT_DIR

# ----------------------------------------------------------------------------
# Mission setup. The orbit itself (altitude, inclination, type) is set by the run parameters; see orbit_elements.py
# ----------------------------------------------------------------------------
ALT_MIN_KM = 100.0           # altitude range covered by the ion composition table and the plasma models
ALT_MAX_KM = 1000.0
INIT_TIME = datetime(2026, 1, 1, 0, 0, 0)
DEPLOY_CSV = "Visualiser_Deployment.csv"   # deployment time series, written into OUTPUT_DIR
EXPORT_CSV = "Visualiser_Force_Export.csv"
IV_EXPORT_DIR = os.path.join(OUTPUT_DIR, "iv_curves")      # one iv_curve_point_*.csv per orbit point

# True:  the force model uses the current profile returned by oml_tether_current (the original behaviour).
# False: the current is uniform along the tether and equal to the endpoint current.
ATTENUATE_CURRENT = True

# False: the measured I-V current is the endpoint current itself (no preamp clamp, nothing cut off).
# True:  pass it through the preamp model of Tether_Data_Sim.py, which clamps it to the rails
#        (about -5 to +6 mA in the instrument's own sign convention, positive DOWN the tether), so the top of
#        each sweep is flattened. The package's current convention is positive UP the tether; forces.py
#        converts at the preamp.
PREAMP_CLIPPING = False

# Which end of the model's current profile the satellite is at. 'L': the s = L end, where the current model
# applies the bias and the endpoint current is measured (the current is zero at s = 0). 's0': the s = 0 end.
# This sets the lever arm of each force point in the ADCS torque calculation.
TETHER_SATELLITE_END = "L"

# Run the orbit points in parallel worker processes (set False to debug or profile serially).
USE_PARALLEL = True
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)
