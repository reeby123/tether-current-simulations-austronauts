"""
Filename: CurrentCalc.py
Author: Areeb Nokhez
Date: 2026-12-16

Version 1.0
Updated Author:
Updated:
"""

from wmm import wmm_calc
from datetime import datetime

class MagFieldCalc:
    def __init__(self):
        self.model = wmm_calc()

    """
    Calculate the magnetic field at a given latitude, longitude, altitude, and time.
    Inputs:
    - lat: The latitude in degrees.
    - lon: The longitude in degrees.
    - alt: The altitude in kilometers.
    - curr_time: The current time as a datetime object.

    Outputs:
    - The calculated magnetic field values in nano Teslas as a dictionary
    """
    def calculate(self, lat, lon, alt, curr_time):
        year = curr_time.year
        month = curr_time.month
        day = curr_time.day
        
        # set date properly
        self.model.setup_time([year], [month], [day])
        # set up the coordinates
        self.model.setup_env([lat], [lon], [alt])

        return self.model.get_all()