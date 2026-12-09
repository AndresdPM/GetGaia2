"""Screening of poorly measured sources."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from .releases import GaiaRelease, QualityThresholds

log = logging.getLogger(__name__)


def astrometric_quality(table: pd.DataFrame, thresholds: QualityThresholds,
                        require_5p: bool = False) -> np.ndarray:
    """
    Boolean mask of sources with reliable astrometry.

    Criteria (Lindegren et al. 2021a; Fabricius et al. 2021):
    RUWE, image-parameter-determination harmonic amplitude (blends),
    number of visibility periods and significance of the excess noise.
    """
    good = pd.Series(True, index=table.index)
    # Each criterion is applied when its field is in the table and its
    # threshold is set: the fields differ between releases (for instance,
    # astrometric_excess_noise_sig does not exist in DR4).
    # astrometric_gof_al, when requested and available, replaces RUWE (both are functions of the same chi-square)
    use_gof = thresholds.astrometric_gof_al_max is not None and "astrometric_gof_al" in table
    criteria = (("ruwe", None if use_gof else thresholds.ruwe_max, "le"),
                ("ipd_gof_harmonic_amplitude", thresholds.ipd_gof_harmonic_amplitude_max, "le"),
                ("visibility_periods_used", thresholds.visibility_periods_min, "ge"),
                ("astrometric_excess_noise_sig", thresholds.astrometric_excess_noise_sig_max, "le"),
                ("astrometric_gof_al", thresholds.astrometric_gof_al_max, "le"))
    for column, limit, sense in criteria:
        if limit is None:
            continue
        if column not in table:
            log.warning("%s is not in the table; that quality criterion is skipped.", column)
            continue
        good &= (table[column] <= limit) if sense == "le" else (table[column] >= limit)
    if thresholds.reject_unreliable_astrometry and "unreliable_astrometry" in table:
        # true / false / empty (not assessed): only the sources flagged as unreliable are rejected
        flagged = table["unreliable_astrometry"].astype(str).str.strip().str.lower().isin(("true", "1", "t"))
        good &= ~flagged
    if getattr(thresholds, "reject_unreliable_photometry", False) and "unreliable_g_photometry" in table:
        flagged = table["unreliable_g_photometry"].astype(str).str.strip().str.lower().isin(("true", "1", "t"))
        good &= ~flagged
    if require_5p:
        if "astrometric_params" in table:
            # Gaia DR4: the global solution has no five-parameter solutions (code 31 marks there the
            # solutions of another pipeline), so the request has no meaning and is ignored.
            log.warning("require_5p ignored: the release has no five-parameter solutions of the global solution.")
        else:
            good &= table["astrometric_params_solved"] == 31
    return good.fillna(False).to_numpy(dtype=bool)


def photometric_quality(table: pd.DataFrame, release: GaiaRelease,
                        n_sigma: Optional[float] = None) -> np.ndarray:
    """
    Boolean mask of sources whose corrected flux excess factor C* lies
    within ``n_sigma`` times the expected scatter (Riello et al. 2021).
    Sources without C* (no colour) are flagged as bad. If the release has no
    flux excess calibration, or the screening is switched off (``n_sigma``
    and the default of the release ``None``, or a value that is not
    positive), every source passes.
    """
    if release.flux_excess_scatter is None or "corrected_flux_excess_factor" not in table:
        log.warning("No flux-excess calibration for %s; skipping the photometric quality cut.", release.name)
        return np.ones(len(table), dtype=bool)
    n_sigma = release.quality.flux_excess_sigma if n_sigma is None else n_sigma
    if n_sigma is None or not n_sigma > 0:
        log.info("Photometric screening on the flux excess switched off for %s.", release.name)
        return np.ones(len(table), dtype=bool)
    scatter = release.flux_excess_scatter(table["phot_g_mean_mag"].to_numpy())
    excess = table["corrected_flux_excess_factor"].to_numpy()
    with np.errstate(invalid="ignore"):
        return np.abs(excess) <= n_sigma * scatter


def extragalactic(table: pd.DataFrame, thresholds: QualityThresholds) -> np.ndarray:
    """
    Boolean mask of sources classified as extragalactic by the Discrete
    Source Classifier: summed DSC-Combmod probability of being a quasar or a
    galaxy at or above ``thresholds.extragalactic_prob_max`` (all False when
    the threshold is ``None``, the default). Use with care: DSC-Combmod uses
    the astrometry, and most faint members of distant systems (zero
    parallax, small proper motion) receive a high quasar probability.
    """
    columns = ("classprob_dsc_combmod_quasar", "classprob_dsc_combmod_galaxy")
    if thresholds.extragalactic_prob_max is None:
        return np.zeros(len(table), dtype=bool)
    if not all(c in table for c in columns):
        log.warning("DSC class probabilities not in the table; extragalactic screening skipped.")
        return np.zeros(len(table), dtype=bool)
    probability = sum(table[c].fillna(0.0).to_numpy(dtype=float) for c in columns)
    return probability >= thresholds.extragalactic_prob_max


def quality_flags(table: pd.DataFrame, release: GaiaRelease, thresholds: Optional[QualityThresholds] = None,
                  require_5p: bool = False, n_sigma: Optional[float] = None) -> pd.DataFrame:
    """
    Add ``clean_astrometry``, ``clean_photometry``, ``clean_classification``
    (not extragalactic) and ``clean`` boolean columns.
    """
    thresholds = thresholds or release.quality
    table = table.copy()
    table["clean_astrometry"] = astrometric_quality(table, thresholds, require_5p)
    # the limit of the thresholds in use (they may differ from those of the release), unless one is given;
    # 0 stands for "off", so that it does not fall back on the default of the release
    if n_sigma is None:
        n_sigma = thresholds.flux_excess_sigma if thresholds.flux_excess_sigma is not None else 0.0
    table["clean_photometry"] = photometric_quality(table, release, n_sigma)
    table["clean_classification"] = ~extragalactic(table, thresholds)
    table["clean"] = table["clean_astrometry"] & table["clean_photometry"] & table["clean_classification"]
    log.info("Quality screening: %d/%d sources clean (astrometry %d, photometry %d, stellar %d).",
             table["clean"].sum(), len(table), table["clean_astrometry"].sum(),
             table["clean_photometry"].sum(), table["clean_classification"].sum())
    return table
