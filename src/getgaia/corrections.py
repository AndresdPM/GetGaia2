"""
Release-dependent corrections applied to the downloaded catalogue.

Each function is a no-op (with a log message) when the release does not
define the corresponding calibration, so the same pipeline runs unchanged on
DR3 and on DR4 once its calibration is filled in :mod:`getgaia.releases`.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .releases import GaiaRelease

log = logging.getLogger(__name__)

# Conversion from relative flux error to magnitude error: 2.5 / ln(10).
FLUX_TO_MAG = 2.5 / np.log(10.0)


def add_magnitude_errors(table: pd.DataFrame) -> pd.DataFrame:
    """
    Add ``gmag``, ``bpmag``, ``rpmag`` aliases and their errors (mag), plus the
    ``bp_rp_error`` colour error, computed from the flux signal-to-noise.
    """
    table = table.copy()
    table["gmag"] = table["phot_g_mean_mag"]
    table["bpmag"] = table["phot_bp_mean_mag"]
    table["rpmag"] = table["phot_rp_mean_mag"]
    table["gmag_error"] = FLUX_TO_MAG / table["phot_g_mean_flux_over_error"]
    table["bpmag_error"] = FLUX_TO_MAG / table["phot_bp_mean_flux_over_error"]
    table["rpmag_error"] = FLUX_TO_MAG / table["phot_rp_mean_flux_over_error"]
    table["bp_rp_error"] = np.hypot(table["bpmag_error"], table["rpmag_error"])
    return table


def apply_parallax_zero_point(table: pd.DataFrame, release: GaiaRelease) -> pd.DataFrame:
    """
    Subtract the parallax zero point. The original value is kept in
    ``parallax_raw`` and the zero point in ``parallax_zero_point``.
    """
    table = table.copy()
    table["parallax_raw"] = table["parallax"]
    if release.parallax_zero_point is None:
        log.info("No parallax zero-point calibration for %s; parallaxes left as listed.", release.name)
        table["parallax_zero_point"] = 0.0
        return table
    zero_point = release.parallax_zero_point(table)
    applied = np.isfinite(zero_point)
    table["parallax_zero_point"] = np.where(applied, zero_point, 0.0)
    table["parallax"] = table["parallax_raw"] - table["parallax_zero_point"]
    log.info("Parallax zero point applied to %d of %d sources (median %.4f mas).",
             applied.sum(), len(table), np.nanmedian(zero_point) if applied.any() else np.nan)
    return table


def inflate_astrometric_errors(table: pd.DataFrame, release: GaiaRelease) -> pd.DataFrame:
    """
    Multiply the parallax and proper-motion errors by the release's
    inflation factors (5- and 6-parameter solutions). The factor used is
    stored in ``error_inflation``.
    """
    table = table.copy()
    if release.error_inflation_5p is None and release.error_inflation_6p is None:
        log.info("No error inflation factors for %s; errors left as listed.", release.name)
        table["error_inflation"] = 1.0
        return table
    solved = table["astrometric_params_solved"].to_numpy()
    factor = np.ones(len(table))
    if release.error_inflation_5p is not None:
        factor[solved == 31] = release.error_inflation_5p
    if release.error_inflation_6p is not None:
        factor[solved == 95] = release.error_inflation_6p
    for column in ("parallax_error", "pmra_error", "pmdec_error"):
        table[column] = table[column] * factor
    table["error_inflation"] = factor
    return table


def add_flux_excess(table: pd.DataFrame, release: GaiaRelease) -> pd.DataFrame:
    """Add the colour-corrected flux excess factor ``corrected_flux_excess_factor`` (C*)."""
    table = table.copy()
    if release.flux_excess_correction is None:
        log.info("No flux-excess calibration for %s.", release.name)
        table["corrected_flux_excess_factor"] = np.nan
        return table
    table["corrected_flux_excess_factor"] = release.flux_excess_correction(
        table["bp_rp"].to_numpy(), table["phot_bp_rp_excess_factor"].to_numpy())
    return table


def apply_corrections(table: pd.DataFrame, release: GaiaRelease, zero_point: bool = True,
                      inflate_errors: bool = True) -> pd.DataFrame:
    """Apply every correction in the recommended order."""
    table = add_magnitude_errors(table)
    table = add_flux_excess(table, release)
    if zero_point:
        table = apply_parallax_zero_point(table, release)
    if inflate_errors:
        table = inflate_astrometric_errors(table, release)
    return table
