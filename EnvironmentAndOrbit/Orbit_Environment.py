"""
Filename: Orbit_Environment.py
Author: Areeb Nokhez
Date: 2026-12-21

Version 1.0 
Updated Author:
Updated: 
    
Description:    Uses constructed orbit trajectory to then derive key environmental
                data used by tether simulations to derive current generated
"""
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pymap3d  
import iricore

from Basilisk.architecture import messaging
from Basilisk.simulation import magneticFieldWMM
from Basilisk.utilities.supportDataTools.dataFetcher import DataFile, get_path

# Environmental objects are defined throughout orbit designed using Orbit_Constructor.py
from Orbit_Constructor import create_orbit


def eci_to_ecef_dcm(dt):
    """
    Orbit using Orbit_Constructor.py is quantified using inertial frame of reference
    (the axes don't rotate with Earth'). However, IRI and WMM and other environmental
    parameters are measured where over the Earth the satellite is, while Earth
    rotates underneath its orbit.
    
    This function figures out how much Earth has rotated at some time dt, converting
    inertial (ECI) coordinates used by Orbit_Constructor.py into Earth-fixed (ECEF)
    coordinates. Basically, ECI axes stay still relative to the stars, while ECEF
    turns with the Earth. ECEF coordinates are calculated using,
    
    x_ECEF = x*cos(theta) + y*sin(theta)
    y_ECEF = -x*sin(theta) + y*cos(theta)
    z_ECEF = z
    
    Here x,y and z are the inertial coordinates and theta is the angle Earth has turned. 
    Using ECEF coordinates we can get longitude and latitudinal data. Output is in a matrix
    """
    days = (dt - datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    theta = np.radians((280.46061837 + 360.98564736629 * days) % 360.0)     # angle Earth has turned
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def get_iri_parameters(dt, alt_km, lat, lon, version=20):
    """
    Uses IRICORE to receive key ionospheric parameters based on key positional
    inputs throughout an orbit. Note uses ECEF coordinates.
    Outputs,
        - ne - electron density
        - ni - ion density (equivalent to electron density due to quasi-neutrality of ionosphere)
        - Te - electron temperatures
        - Ti - ion temperatures
        - Tn - neutral particle temperatures
    """
    r = iricore.iri(dt, [alt_km, alt_km + 1, 1], lat, lon, version=version)
    return {"ne": r.edens[0], "ni": r.edens[0],  # quasi-neutrality
            "Te": r.etemp[0], "Ti": r.itemp[0], "Tn": r.ntemp[0]}


class BasiliskWMM:
    """
    Evaluates Basilisk's World Magnetic Model (WMM) module. Note it uses ECI frame 
    of reference, where the key parameters are to be calculated through a defined orbit.
    Outputs, 
        - The Magnetic Field Vector [Bx, By, Bz] where Bx points in the equitorial plane
        towards the vernal equinox, By points in the equitorial plane, 90 degrees east 
        of Bx, and Bz points along Earth's spin axis towards the North Pole
    """

    def __init__(self):
        self.model = magneticFieldWMM.MagneticFieldWMM()
        self.model.configureWMMFile(str(get_path(DataFile.MagneticFieldData.WMM)))
        self.sc_msg = messaging.SCStatesMsg()
        self.planet_msg = messaging.SpicePlanetStateMsg()
        self.epoch_msg = messaging.EpochMsg()
        self.model.addSpacecraftToModel(self.sc_msg)
        self.model.planetPosInMsg.subscribeTo(self.planet_msg)
        self.model.epochInMsg.subscribeTo(self.epoch_msg)

    def field(self, dt, r_eci, dcm):
        epoch = messaging.EpochMsgPayload()
        epoch.year, epoch.month, epoch.day = dt.year, dt.month, dt.day
        epoch.hours, epoch.minutes = dt.hour, dt.minute
        epoch.seconds = dt.second + dt.microsecond * 1e-6
        self.epoch_msg.write(epoch)

        planet = messaging.SpicePlanetStateMsgPayload()
        planet.J20002Pfix = dcm.tolist()
        self.planet_msg.write(planet)

        state = messaging.SCStatesMsgPayload()
        state.r_BN_N = r_eci.tolist()
        self.sc_msg.write(state)

        self.model.Reset(0)
        self.model.UpdateState(0)
        return np.array(self.model.envOutMsgs[0].read().magField_N)


def environment_along_orbit(orbit, epoch, iri_version=20):
    """
    Steps throughout the orbit and records plasma and magnetic conditions for each 
    point. These are then appended into a big list.
    """
    wmm = BasiliskWMM()
    keys = ["lat", "lon", "alt", "ne", "ni", "Te", "Ti", "Tn",
            "Bn", "Be", "Bd", "Bt"]
    out = {k: [] for k in keys}
    B_eci = []

    for t, r_eci in zip(orbit["times"], orbit["positions"]):
        dt = epoch + timedelta(seconds=float(t))                        # finds actual date and time: epoch + t
        dcm = eci_to_ecef_dcm(dt)                                       # calculates Earth's rotation matrix for that moment
        lat, lon, alt = pymap3d.ecef2geodetic(*(dcm @ r_eci))           # Rotates coordinates into ECEF for lat, lon and altitude
        lat, lon, alt_km = float(lat), float(lon), float(alt) / 1000.0

        values = get_iri_parameters(dt, alt_km, lat, lon, iri_version)  # parses ionosphere using ECEF coords

        B_N = wmm.field(dt, r_eci, dcm)                                 # parses magnetic field in ECI coords
        B_eci.append(B_N)
        sl, cl = np.sin(np.radians(lat)), np.cos(np.radians(lat))
        so, co = np.sin(np.radians(lon)), np.cos(np.radians(lon))
        ecef_to_ned = np.array([[-sl * co, -sl * so, cl],               # resolves magnetic field into North, East and Down (nT) 
                                [-so, co, 0.0],
                                [-cl * co, -cl * so, -sl]])
        B_ned = ecef_to_ned @ dcm @ B_N * 1e9  # Teslas

        values.update(lat=lat, lon=lon, alt=alt_km, Bn=B_ned[0], Be=B_ned[1],
                      Bd=B_ned[2], Bt=np.linalg.norm(B_ned))
        for k in keys:
            out[k].append(values[k])

    result = {k: np.array(v) for k, v in out.items()}
    result["t"] = orbit["times"]
    result["B_eci"] = np.array(B_eci)  
    return result


def plot_environment(env):
    t = env["t"] / 60.0
    panels = [("Position [deg]", ["lat", "lon"]),
              ("Geodetic altitude [km]", ["alt"]),
              ("Plasma density [m$^{-3}$]", ["ne", "ni"]),
              ("Temperature [K]", ["Te", "Ti", "Tn"]),
              ("Magnetic field [nT]", ["Bn", "Be", "Bd", "Bt"])]
    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(10, 13))
    for ax, (label, keys) in zip(axes, panels):
        for k in keys:
            ax.plot(t, env[k], label=k, linestyle="--" if k == "ni" else "-")
        ax.set_ylabel(label)
        ax.legend(loc="upper right")
        ax.grid(True)
    axes[-1].set_xlabel("Time since epoch [min]")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    epoch = datetime(2026, 1, 1, 1, 0, 0)  # UTC
    orbit = create_orbit(num_orbits=1, points_per_orbit=180)
    env = environment_along_orbit(orbit, epoch)
    plot_environment(env)