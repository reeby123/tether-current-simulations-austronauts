

import numpy as np

def get_trajectory_angle(lon, lat):
    dlon = np.diff(lon)
    dlon = (dlon + np.pi) % (2 * np.pi) - np.pi
    dlat = np.diff(lat)
    lat_mid = (lat[:-1] + lat[1:]) / 2

    theta = np.arctan2(dlon * np.cos(lat_mid), dlat) % (2 * np.pi)
    theta = np.append(theta, theta[-1])

    return theta