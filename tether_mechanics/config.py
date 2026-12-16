"""
Filename: config.py
Author: Areeb Nokhez
Date: 2026-12-

Version 1.0 
Updated Author:
Updated: 

Mission setup and model switches shared by every module in the package.

This is quite important, particularly in the future of the project as we 
take a closer look at IV Curve determination as right now the assumption is
we receive the full IV curve shape. However, due to electronic limitations,
often times that is not the case.

Any additional model limits/config tools can be added here too in future developments.

Functions read these as config.NAME at call time, so a switch can be changed from
the outside before a run, e.g.  config.ATTENUATE_CURRENT = False
"""

import os
from datetime import datetime

from Tether_Data_Sim import OUTPUT_DIR


ALT_MIN_KM = 100.0           # likely altitude range for the actual satellite
ALT_MAX_KM = 1000.0          # ionosphere fades beyond this and ion composition data 
                             # falls apart too
                                                         
INIT_TIME = datetime(2026, 1, 1, 0, 0, 0)   # time where orbit starts. Can change 
                                            # this as environmental data changes throughout the year
                                            
DEPLOY_CSV = "Visualiser_Deployment.csv"    # deployment time series, written into OUTPUT_DIR
EXPORT_CSV = "Visualiser_Force_Export.csv"  # force tether is subject too
IV_EXPORT_DIR = os.path.join(OUTPUT_DIR, "iv_curves")      # one iv_curve_point_*.csv per orbit point


ATTENUATE_CURRENT = True    # True:  the force model uses the current profile returned by oml_tether_current (the original behaviour --> USE THIS ONLY).
                            # False: the current is uniform along the tether and equal to the endpoint current.

PREAMP_CLIPPING = False     # False: the measured I-V current is the observed endpoint current itself. 
                            #        Ideal behaviour but does not reflect reality
                            # True:  pass it through the preamp model of Tether_Data_Sim.py, 
                            #        which clamps it to the rails of electronics. For future use.
                         
TETHER_SATELLITE_END = "L"  # Which end of the model's current profile the satellite is at. 'L': the s = L end, where the current model
                            # applies the bias and the endpoint current is measured (the current is zero at s = 0). 's0': the s = 0 end.
                            # This sets the lever arm of each force point in the ADCS torque calculation.

N_WORKERS = max(1, (os.cpu_count() or 2) - 1)
USE_PARALLEL = True         # Run the orbit points in parallel worker processes, 
                            # depending on number of cpu cores available. Solves fast,
                            # (set False to debug or profile serially). Solves slow.

