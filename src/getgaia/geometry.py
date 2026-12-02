"""Small spherical geometry helpers (all angles in degrees)."""

from __future__ import annotations

import numpy as np

DEG2RAD = np.pi / 180.0
RAD2DEG = 180.0 / np.pi


def tangent_plane(ra, dec, ra0, dec0):
    """
    Gnomonic (tangent plane) projection of ``(ra, dec)`` around ``(ra0, dec0)``.

    Returns the standard coordinates ``x`` (towards East) and ``y`` (towards
    North) in degrees. For the small fields used here (< ~5 deg) the
    projection is essentially linear.
    """
    ra = np.asarray(ra, dtype=float) * DEG2RAD
    dec = np.asarray(dec, dtype=float) * DEG2RAD
    ra0 = ra0 * DEG2RAD
    dec0 = dec0 * DEG2RAD

    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / cos_c
    y = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cos_c
    return x * RAD2DEG, y * RAD2DEG


def inverse_tangent_plane(x, y, ra0, dec0):
    """
    Sky coordinates ``(ra, dec)`` in degrees of the standard coordinates
    ``(x, y)`` (degrees) of a gnomonic projection around ``(ra0, dec0)``:
    the inverse of :func:`tangent_plane`.
    """
    x = np.asarray(x, dtype=float) * DEG2RAD
    y = np.asarray(y, dtype=float) * DEG2RAD
    a0, d0 = ra0 * DEG2RAD, dec0 * DEG2RAD
    centre = np.array([np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)])
    east = np.array([-np.sin(a0), np.cos(a0), 0.0])
    north = np.array([-np.sin(d0) * np.cos(a0), -np.sin(d0) * np.sin(a0), np.cos(d0)])
    p = centre + x[..., None] * east + y[..., None] * north
    p = p / np.linalg.norm(p, axis=-1, keepdims=True)
    return np.mod(np.arctan2(p[..., 1], p[..., 0]) * RAD2DEG, 360.0), np.arcsin(np.clip(p[..., 2], -1, 1)) * RAD2DEG


def angular_separation(ra1, dec1, ra2, dec2):
    """Great-circle distance in degrees (Vincenty formula, numerically stable)."""
    ra1 = np.asarray(ra1, dtype=float) * DEG2RAD
    dec1 = np.asarray(dec1, dtype=float) * DEG2RAD
    ra2 = np.asarray(ra2, dtype=float) * DEG2RAD
    dec2 = np.asarray(dec2, dtype=float) * DEG2RAD
    dra = ra2 - ra1
    num = np.hypot(np.cos(dec2) * np.sin(dra),
                   np.cos(dec1) * np.sin(dec2) - np.sin(dec1) * np.cos(dec2) * np.cos(dra))
    den = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(dra)
    return np.arctan2(num, den) * RAD2DEG


def cone_area(radius):
    """Exact area (deg^2) of a spherical cap of angular radius ``radius`` (deg)."""
    return 2.0 * np.pi * (1.0 - np.cos(radius * DEG2RAD)) * RAD2DEG ** 2


def annulus_area(inner, outer):
    """Area (deg^2) between two concentric cones."""
    return cone_area(outer) - cone_area(inner)
