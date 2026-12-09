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
    inflation factors (5- and 6-parameter solutions). The factor of the
    proper motions is stored in ``error_inflation`` and that of the
    parallaxes in ``error_inflation_parallax``; they are the same unless
    the release gives its own factors for the parallaxes
    (``error_inflation_parallax_5p``, ``error_inflation_parallax_6p``).
    """
    table = table.copy()
    factors = {31: (release.error_inflation_5p, release.error_inflation_parallax_5p),
               95: (release.error_inflation_6p, release.error_inflation_parallax_6p)}
    if all(f is None for pair in factors.values() for f in pair):
        log.info("No error inflation factors for %s; errors left as listed.", release.name)
        table["error_inflation"] = 1.0
        table["error_inflation_parallax"] = 1.0
        return table
    solved = table["astrometric_params_solved"].to_numpy()
    factor, factor_parallax = np.ones(len(table)), np.ones(len(table))
    for code, (pm, parallax) in factors.items():
        if pm is not None:
            factor[solved == code] = pm
        if parallax is not None or pm is not None:
            factor_parallax[solved == code] = parallax if parallax is not None else pm
    table["parallax_error"] = table["parallax_error"] * factor_parallax
    for column in ("pmra_error", "pmdec_error"):
        table[column] = table[column] * factor
    table["error_inflation"] = factor
    table["error_inflation_parallax"] = factor_parallax
    return table


def solar_acceleration_pattern(ra, dec, release: GaiaRelease) -> tuple[np.ndarray, np.ndarray]:
    """
    Proper motion (mas/yr, in right ascension and declination) that the
    acceleration of the Solar System barycentre adds to a source at
    ``(ra, dec)`` (degrees): ``mu = g - (g . u) u``, with ``g`` the vector of
    ``release.solar_acceleration`` and ``u`` the direction of the source. It
    does not depend on the distance of the source. Zeros when the release
    does not give the pattern.
    """
    ra, dec = np.asarray(ra, dtype=float), np.asarray(dec, dtype=float)
    if release.solar_acceleration is None:
        return np.zeros_like(ra), np.zeros_like(dec)
    amplitude, ra_g, dec_g = release.solar_acceleration
    a0, d0 = np.deg2rad(ra_g), np.deg2rad(dec_g)
    gx, gy, gz = amplitude * np.cos(d0) * np.cos(a0), amplitude * np.cos(d0) * np.sin(a0), amplitude * np.sin(d0)
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    pmra = -gx * np.sin(a) + gy * np.cos(a)
    pmdec = -gx * np.cos(a) * np.sin(d) - gy * np.sin(a) * np.sin(d) + gz * np.cos(d)
    return pmra, pmdec


def add_flux_excess(table: pd.DataFrame, release: GaiaRelease) -> pd.DataFrame:
    """
    Add the colour-corrected flux excess factor ``corrected_flux_excess_factor``
    (C*). In Gaia DR4 the values are those that the table brings from the
    archive (``GaiaRelease.computed_columns``), and a source without one
    stays without C*. In Gaia DR3 they are computed with the function of the
    release (Riello et al. 2021). ``flux_excess_origin`` tells where each
    value comes from (``archive``, ``getgaia`` or empty).
    """
    table = table.copy()
    n = len(table)
    listed = (pd.to_numeric(table["corrected_flux_excess_factor"], errors="coerce").to_numpy(dtype=float)
              if "corrected_flux_excess_factor" in table else np.full(n, np.nan))
    origin = np.where(np.isfinite(listed), "archive", "")
    if release.flux_excess_correction is None or "phot_bp_rp_excess_factor" not in table:
        if not np.isfinite(listed).any():
            if release.computed_columns:
                log.warning("The table brings no C*: in %s it comes from the archive, with the rest of the columns.", release.name)
            else:
                log.info("No flux-excess calibration for %s.", release.name)
    else:
        computed = np.asarray(release.flux_excess_correction(
            table["bp_rp"].to_numpy(), table["phot_bp_rp_excess_factor"].to_numpy()), dtype=float)
        fill = ~np.isfinite(listed) & np.isfinite(computed)
        if "corrected_flux_excess_factor" in table and np.isfinite(listed).any() and np.isfinite(computed).any():
            both = np.isfinite(listed) & np.isfinite(computed)
            worst = float(np.max(np.abs(listed[both] - computed[both]))) if both.any() else 0.0
            if worst > 1e-4:
                log.warning("C* of the archive and of GetGaia differ by up to %.2e; the values of the archive are kept.", worst)
        if release.computed_columns and fill.any():
            log.warning("%d sources have no C* from the archive: computed with the function of GetGaia.", int(fill.sum()))
        listed = np.where(fill, computed, listed)
        origin = np.where(fill, "getgaia", origin)
    table["corrected_flux_excess_factor"] = listed
    table["flux_excess_origin"] = origin
    return table


def harmonise_columns(table: pd.DataFrame) -> pd.DataFrame:
    """
    Give the columns that a release names differently, or does not list, the
    names used by the rest of the package. In Gaia DR4 the code of the
    astrometric solution is ``astrometric_params`` (copied to
    ``astrometric_params_solved``) and the BP/RP flux excess factor is not
    in ``gaia_source``: it is recomputed from its definition,
    ``(phot_bp_mean_flux + phot_rp_mean_flux) / phot_g_mean_flux``.
    """
    table = table.copy()
    if "astrometric_params_solved" not in table and "astrometric_params" in table:
        table["astrometric_params_solved"] = table["astrometric_params"]
    fluxes = ("phot_bp_mean_flux", "phot_rp_mean_flux", "phot_g_mean_flux")
    if "phot_bp_rp_excess_factor" not in table and all(c in table for c in fluxes):
        bp, rp, g = (pd.to_numeric(table[c], errors="coerce").to_numpy(dtype=float) for c in fluxes)
        with np.errstate(divide="ignore", invalid="ignore"):
            table["phot_bp_rp_excess_factor"] = np.where(g > 0, (bp + rp) / g, np.nan)
    return table


def apply_corrections(table: pd.DataFrame, release: GaiaRelease, zero_point: bool = True,
                      inflate_errors: bool = True) -> pd.DataFrame:
    """Apply every correction in the recommended order."""
    table = harmonise_columns(table)
    table = add_magnitude_errors(table)
    table = add_flux_excess(table, release)
    if zero_point:
        table = apply_parallax_zero_point(table, release)
    if inflate_errors:
        table = inflate_astrometric_errors(table, release)
    return table
