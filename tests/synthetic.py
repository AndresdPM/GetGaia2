"""Synthetic object + field catalogue used by the tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_catalogue(n_object: int = 3000, n_field: int = 6000, search_radius: float = 1.0,
                   field_radius: float = 1.5, pm_object=(0.4, -0.4), seed: int = 0,
                   max_gmag: float = 20.5, velocity_fraction: float = 0.0, velocity_error: float = 2.0,
                   v_object: float = 55.0, sigma_object: float = 10.0, v_field: float = -20.0,
                   sigma_field: float = 90.0) -> pd.DataFrame:
    """
    Build a catalogue with the columns the membership model needs.

    The object follows a circular exponential profile with a narrow proper
    motion, zero parallax and a red-giant-branch-like CMD sequence; the field
    is uniform on the sky, broad in proper motion and parallax and spread in
    the CMD. Measurement errors grow with magnitude and include correlation
    coefficients.
    """
    rng = np.random.default_rng(seed)
    n = n_object + n_field
    is_object = np.zeros(n, dtype=bool)
    is_object[:n_object] = True

    # Sky positions (tangent plane, deg).
    r_obj = -0.12 * (np.log(rng.random(n_object)) + np.log(rng.random(n_object)))
    theta = rng.random(n_object) * 2 * np.pi
    x_obj, y_obj = r_obj * np.cos(theta), r_obj * np.sin(theta)
    r_field = field_radius * np.sqrt(rng.random(n_field))
    theta = rng.random(n_field) * 2 * np.pi
    x = np.concatenate([x_obj, r_field * np.cos(theta)])
    y = np.concatenate([y_obj, r_field * np.sin(theta)])

    # Photometry: object on a tilted sequence, field spread out.
    gmag = np.concatenate([rng.uniform(16.5, max_gmag, n_object), rng.uniform(14.0, max_gmag, n_field)])
    bp_rp_true = np.where(is_object, 2.2 - 0.07 * (gmag - 16.5), rng.uniform(0.3, 2.5, n))
    gmag_error = 0.002 + 0.02 * np.exp(0.9 * (gmag - 20.0))
    bp_rp_error = 0.004 + 0.08 * np.exp(0.9 * (gmag - 20.0))
    bp_rp = bp_rp_true + rng.normal(0, 1, n) * bp_rp_error

    # Astrometry: narrow object, broad field; errors grow with magnitude.
    true = np.empty((n, 3))
    true[is_object] = np.array(pm_object + (0.0,)) + rng.normal(0, 0.02, (n_object, 3))
    true[~is_object] = np.column_stack([rng.normal(1.0, 2.5, n_field), rng.normal(-2.0, 2.5, n_field),
                                        np.abs(rng.normal(0.5, 0.6, n_field))])
    err = (0.03 + 0.5 * np.exp(0.8 * (gmag - 20.0)))[:, None] * np.array([1.0, 1.0, 1.2])
    corr = rng.uniform(-0.3, 0.3, (n, 3))      # pmra-pmdec, plx-pmra, plx-pmdec
    observed = np.empty_like(true)
    for i in range(n):
        C = np.array([[1, corr[i, 0], corr[i, 1]], [corr[i, 0], 1, corr[i, 2]], [corr[i, 1], corr[i, 2], 1]])
        C = C * np.outer(err[i], err[i])
        observed[i] = rng.multivariate_normal(true[i], C)

    # Optional line-of-sight velocities for a random fraction of the stars.
    v_true = np.where(is_object, rng.normal(v_object, sigma_object, n), rng.normal(v_field, sigma_field, n))
    has_v = rng.random(n) < velocity_fraction
    vlos = np.where(has_v, v_true + rng.normal(0, velocity_error, n), np.nan)
    vlos_error = np.where(has_v, velocity_error, np.nan)
    return pd.DataFrame({
        "source_id": np.arange(n), "x": x, "y": y,
        "pmra": observed[:, 0], "pmdec": observed[:, 1], "parallax": observed[:, 2],
        "pmra_error": err[:, 0], "pmdec_error": err[:, 1], "parallax_error": err[:, 2],
        "pmra_pmdec_corr": corr[:, 0], "parallax_pmra_corr": corr[:, 1], "parallax_pmdec_corr": corr[:, 2],
        "gmag": gmag, "gmag_error": gmag_error, "bp_rp": bp_rp, "bp_rp_error": bp_rp_error,
        "vlos": vlos, "vlos_error": vlos_error, "true_vlos": v_true,
        "is_object": is_object,
    })
