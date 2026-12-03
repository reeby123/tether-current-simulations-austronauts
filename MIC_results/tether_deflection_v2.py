#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 19:46:08 2026

@author: areeb
"""

import numpy as np

MU_EARTH = 3.986e14   # m^3/s^2 (B3 on the sheet)


def simulate_deflection(t, B, I, L, m_main, m_end, r_orbit, mu=MU_EARTH, zeta=0.0):
    """Libration of a rigid, massless tether (point masses at both ends) driven by the
    Lorentz force at the tether midpoint, restored by gravity gradient.

    zeta : damping ratio of the libration (0 = undamped).  Adds a viscous torque
           -c * (rate of tether relative to the orbital frame), with
           c / Izz = 2 * zeta * sqrt(3) * n   (sqrt(3) n = in-plane libration frequency).

    Frame = the sheet's orbital frame (orbital rate vector -n*y_hat, gravity gradient on z,
    tether along +z).  u = unit vector main satellite -> end mass, starts as +z, at rest.
    Returns U (N,3): the tether unit vector at every row.
    """
    t = np.asarray(t, float); B = np.asarray(B, float); I = np.asarray(I, float)
    n = np.sqrt(mu / r_orbit**3)
    Om = np.array([0.0, -n, 0.0])
    zhat = np.array([0.0, 0.0, 1.0])
    Mtot = m_main + m_end
    Izz = m_main * m_end / Mtot * L**2
    r_arm = L * (m_main - m_end) / (2.0 * Mtot)
    k_damp = 2.0 * zeta * np.sqrt(3.0) * n               # c / Izz  [1/s]

    def acc(u, w, Bk, Ik):
        F = Ik * L * np.cross(u, Bk)
        tau = np.cross(r_arm * u, F)
        a_L = np.cross(tau, u) / Izz
        a_g = 3 * n**2 * u[2] * (zhat - u * u[2])
        wi = w + np.cross(Om, u)
        return (a_L + a_g - k_damp * w
                - wi.dot(wi) * u - 2 * np.cross(Om, w) - np.cross(Om, np.cross(Om, u)))

    N = len(t)
    U = np.zeros((N, 3)); U[0] = zhat
    u = zhat.copy(); w = np.zeros(3)
    for i in range(N - 1):
        h = t[i + 1] - t[i]
        Bk = 0.5 * (B[i] + B[i + 1]); Ik = 0.5 * (I[i] + I[i + 1])
        k1u, k1w = w, acc(u, w, Bk, Ik)
        k2u, k2w = w + 0.5*h*k1w, acc(u + 0.5*h*k1u, w + 0.5*h*k1w, Bk, Ik)
        k3u, k3w = w + 0.5*h*k2w, acc(u + 0.5*h*k2u, w + 0.5*h*k2w, Bk, Ik)
        k4u, k4w = w + h*k3w, acc(u + h*k3u, w + h*k3w, Bk, Ik)
        u = u + h/6*(k1u + 2*k2u + 2*k3u + k4u)
        w = w + h/6*(k1w + 2*k2w + 2*k3w + k4w)
        u /= np.linalg.norm(u); w -= u * u.dot(w)
        U[i + 1] = u
    return U


def simulate_deflection_from_force(t, F, L, m_main, m_end, r_orbit, mu=MU_EARTH, zeta=0.0):
    """Same tether model as simulate_deflection(), but driven directly by a given force.

    F : (N, 3) Lorentz force on the tether in the orbital frame [N] (x = along-track,
        y = normal / cross-track, z = radial = tether direction).  It is applied at the
        tether midpoint as a fixed vector in that frame; only the part perpendicular to
        the tether makes a torque.
    Returns U (N,3): the tether unit vector (main satellite -> end mass) at every row.
    """
    t = np.asarray(t, float); F = np.asarray(F, float)
    n = np.sqrt(mu / r_orbit**3)
    Om = np.array([0.0, -n, 0.0])
    zhat = np.array([0.0, 0.0, 1.0])
    Mtot = m_main + m_end
    Izz = m_main * m_end / Mtot * L**2
    r_arm = L * (m_main - m_end) / (2.0 * Mtot)
    k_damp = 2.0 * zeta * np.sqrt(3.0) * n

    def acc(u, w, Fk):
        tau = np.cross(r_arm * u, Fk)
        a_L = np.cross(tau, u) / Izz
        a_g = 3 * n**2 * u[2] * (zhat - u * u[2])
        wi = w + np.cross(Om, u)
        return (a_L + a_g - k_damp * w
                - wi.dot(wi) * u - 2 * np.cross(Om, w) - np.cross(Om, np.cross(Om, u)))

    N = len(t)
    U = np.zeros((N, 3)); U[0] = zhat
    u = zhat.copy(); w = np.zeros(3)
    for i in range(N - 1):
        h = t[i + 1] - t[i]
        Fk = 0.5 * (F[i] + F[i + 1])
        k1u, k1w = w, acc(u, w, Fk)
        k2u, k2w = w + 0.5*h*k1w, acc(u + 0.5*h*k1u, w + 0.5*h*k1w, Fk)
        k3u, k3w = w + 0.5*h*k2w, acc(u + 0.5*h*k2u, w + 0.5*h*k2w, Fk)
        k4u, k4w = w + h*k3w, acc(u + h*k3u, w + h*k3w, Fk)
        u = u + h/6*(k1u + 2*k2u + 2*k3u + k4u)
        w = w + h/6*(k1w + 2*k2w + 2*k3w + k4w)
        u /= np.linalg.norm(u); w -= u * u.dot(w)
        U[i + 1] = u
    return U