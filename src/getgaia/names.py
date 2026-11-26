"""
Names of the outputs, and the upgrade of files written before the renaming of November 2026.

Before November 2026 the code wrote the summary and the catalogue with the names on the left
of the tables below; the current names (right) follow one scheme:

* a measured quantity is ``<quantity>_<what>``: ``pmra_systemic``,
  ``pmra_systemic_error_statistical``, ``pmra_systemic_error_systematic``,
  ``pmra_systemic_error_total``, ``pmra_intrinsic_dispersion``, for
  ``pmra``, ``pmdec``, ``parallax`` and ``vlos``;
* the matrices carry the same words: ``systemic_covariance_statistical``,
  ``systemic_covariance_systematic``, ``systemic_covariance_total``, in the
  order of ``systemic_covariance_labels``; with velocities, the same with
  ``with_vlos`` inserted;
* the descriptive statistics of the member list are ``<quantity>_members_<statistic>``;
* the profile of the model is ``profile_<parameter>`` and the preliminary one
  ``preliminary_profile_<parameter>``;
* the catalogue columns of the terms are ``membership_prob_<term>`` and
  ``log_likelihood_ratio_<term>`` with the terms ``astrometry``, ``cmd``,
  ``sky`` and ``vlos``.

:func:`upgrade_summary` and :func:`upgrade_catalogue` translate a summary or
a catalogue written before the renaming (or after it: they are
idempotent), so that files produced before the renaming can be read with the
current names.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

QUANTITIES = ("pmra", "pmdec", "parallax", "vlos")
TERMS = {"astrometry": "astrometry", "cmd": "cmd", "sky": "sky", "rv": "vlos"}   # model term -> output name

# --- summary -----------------------------------------------------------------------------------------
TOP_LEVEL = {
    "table": "archive_table",
    "converged": "em_converged",
    "n_iter": "em_iterations",
    "n_effective": "n_members_effective",
    "n_field_expected": "n_field_in_aperture_expected",
    "systematics_source": "systematic_error_source",
    "quasar_offset_applied": "quasar_offset_subtracted",
    "systemic_cov_statistical": "systemic_covariance_statistical",
    "systemic_cov_systematic": "systemic_covariance_systematic",
    "systemic_cov_total": "systemic_covariance_total",
    "systemic_labels_4d": "systemic_covariance_with_vlos_labels",
    "systemic_cov_statistical_4d": "systemic_covariance_with_vlos_statistical",
    "systemic_cov_total_4d": "systemic_covariance_with_vlos_total",
    "vlos_sources": "vlos_members_by_source",
    "vlos_field_sigma": "vlos_field_dispersion",
    "n_rv": "n_vlos_fitted",
    "n_rv_members_expected": "n_vlos_members_expected",
    "sky_profile": "profile_kind",
    "sky_x0": "profile_center_x",
    "sky_y0": "profile_center_y",
    "sky_ellipticity": "profile_ellipticity",
    "sky_position_angle": "profile_position_angle",
    "sky_scale_radius": "profile_scale_radius",
    "sky_half_light_radius": "profile_half_light_radius",
    "sky_at_size_bound": "profile_at_size_bound",
    "sky_source": "profile_source",
    "detector": "finder",                       # names used before the 2.0.0 release
    "detector_consistent": "finder_consistent",
}
for _q in QUANTITIES:
    TOP_LEVEL[f"{_q}_systemic_error"] = f"{_q}_systemic_error_statistical"
    TOP_LEVEL[f"{_q}_dispersion"] = f"{_q}_intrinsic_dispersion"
    TOP_LEVEL[f"{_q}_dispersion_error"] = f"{_q}_intrinsic_dispersion_error"
    TOP_LEVEL[f"{_q}_systemic_model"] = f"{_q}_systemic_unconstrained"
for _q in ("pmra", "pmdec", "parallax", "radial_velocity"):
    _new = "vlos" if _q == "radial_velocity" else _q
    TOP_LEVEL[f"{_q}_wmean"] = f"{_new}_members_weighted_mean"
    TOP_LEVEL[f"{_q}_wmean_error"] = f"{_new}_members_weighted_mean_error"
    for _stat in ("mean", "mean_error", "median", "median_error", "std"):
        TOP_LEVEL[f"{_q}_{_stat}"] = f"{_new}_members_{_stat}"

FINDER = {"aperture": "aperture_radius", "members_minus_finder": "pm_members_minus_finder",
          "consistency_chi": "pm_members_minus_finder_sigma"}
DISTANCE_ESTIMATE = {"radius": "aperture_radius", "n_inner": "n_in_aperture",
                     "n_field_expected": "n_field_in_aperture_expected", "parallax": "parallax_excess",
                     "parallax_error": "parallax_excess_error", "trgb_g": "trgb_gmag", "n_tip": "n_tip_stars"}
REGIONS = {"annulus_inner_radius": "object_boundary_radius", "shape_source": "preliminary_profile_source",
           "passes": "n_passes", "light_outside": "profile_light_in_annulus",
           "preliminary_profile": "preliminary_profile_kind", "preliminary_x0": "preliminary_profile_center_x",
           "preliminary_y0": "preliminary_profile_center_y", "preliminary_ellipticity": "preliminary_profile_ellipticity",
           "preliminary_position_angle": "preliminary_profile_position_angle",
           "preliminary_scale_radius": "preliminary_profile_scale_radius",
           "preliminary_half_light_radius": "preliminary_profile_half_light_radius",
           "preliminary_at_size_bound": "preliminary_profile_at_size_bound"}
QUASARS = {"local_cov": "offset_local_covariance"}
QUASARS_DROPPED = {"systematic_cov"}             # the budget is reported at the top level only
for _q in ("pmra", "pmdec", "parallax"):
    QUASARS.update({f"{_q}_offset": f"{_q}_offset_field", f"{_q}_offset_error": f"{_q}_offset_field_error",
                    f"{_q}_dispersion": f"{_q}_scatter_field", f"{_q}_local_offset": f"{_q}_offset_local",
                    f"{_q}_local_offset_error": f"{_q}_offset_local_error",
                    f"{_q}_prior_floor": f"{_q}_offset_local_prior_error"})
    QUASARS_DROPPED.add(f"{_q}_systematic")
TARGET = {"source": "position_source"}
CONFIG = {"pm_peak": "run_finder"}
SOURCE_VALUES = {"pm-peak": "finder"}      # the finder used to be called the proper-motion peak


def _rename(block: dict, mapping: dict) -> dict:
    return {mapping.get(k, k): v for k, v in block.items()}


def upgrade_summary(summary: dict) -> dict:
    """
    Return ``summary`` with the current names (a new dictionary; the input
    is not modified). Summaries already written with the current names come
    back unchanged.
    """
    s = _rename(summary, TOP_LEVEL)
    s.pop("pm_peak_radius", None)                       # duplicate of finder.half_radius
    if isinstance(s.get("target"), dict):
        s["target"] = _rename(s["target"], TARGET)
    if isinstance(s.get("config"), dict):
        s["config"] = _rename(s["config"], CONFIG)
    if isinstance(s.get("finder"), dict):
        f = _rename(s["finder"], FINDER)
        f.pop("distance_estimate", None)                # duplicate of the top-level block
        if isinstance(f.get("candidates"), list):
            f["candidates"] = [_rename(c, FINDER) for c in f["candidates"]]
        s["finder"] = f
    if isinstance(s.get("distance_estimate"), dict):
        s["distance_estimate"] = _rename(s["distance_estimate"], DISTANCE_ESTIMATE)
    if isinstance(s.get("regions"), dict):
        r = _rename(s["regions"], REGIONS)
        if r.get("preliminary_profile_source") in SOURCE_VALUES:
            r["preliminary_profile_source"] = SOURCE_VALUES[r["preliminary_profile_source"]]
        s["regions"] = r
    if isinstance(s.get("quasars"), dict):
        q = _rename({k: v for k, v in s["quasars"].items() if k not in QUASARS_DROPPED}, QUASARS)
        s["quasars"] = q
    if s.get("profile_source") in SOURCE_VALUES:
        s["profile_source"] = SOURCE_VALUES[s["profile_source"]]
    if s.get("pm_guess_source") in SOURCE_VALUES:
        s["pm_guess_source"] = SOURCE_VALUES[s["pm_guess_source"]]
    if "profile_at_size_bound" in s and s["profile_at_size_bound"] is not None:
        s["profile_at_size_bound"] = bool(s["profile_at_size_bound"])
    if isinstance(s.get("vlos_members_by_source"), dict):
        s["vlos_members_by_source"] = {("none" if k == "" else k): v for k, v in s["vlos_members_by_source"].items()}
    # The matrices are in the order of the astrometric dimensions of the model.
    if "systemic_covariance_labels" not in s and "systemic_covariance_statistical" in s:
        n = len(s["systemic_covariance_statistical"])
        s["systemic_covariance_labels"] = ["pmra", "pmdec", "parallax"][:n]
    if isinstance(s.get("quasars"), dict) and s["quasars"].get("covariance_labels") is None:
        n = len(s["quasars"].get("offset_local_covariance") or s["quasars"].get("offset_field_covariance") or [])
        s["quasars"]["covariance_labels"] = (s.get("systemic_covariance_labels") or ["pmra", "pmdec", "parallax"])[:n or None]
    if ("systemic_covariance_with_vlos_total" in s and "systemic_covariance_with_vlos_systematic" not in s
            and "systemic_covariance_with_vlos_statistical" in s):
        total, stat = s["systemic_covariance_with_vlos_total"], s["systemic_covariance_with_vlos_statistical"]
        s["systemic_covariance_with_vlos_systematic"] = [[t - c for t, c in zip(rt, rs)] for rt, rs in zip(total, stat)]
    # A corrected systemic motion is now the reported one; the uncorrected value is kept next to it.
    for q in QUANTITIES:
        corrected = s.pop(f"{q}_systemic_corrected", None)
        if corrected is not None:
            s[f"{q}_systemic_before_quasar_correction"] = s.get(f"{q}_systemic")
            s[f"{q}_systemic"] = corrected
    if isinstance(s.get("error_budget_previous"), dict):
        s["error_budget_previous"] = upgrade_summary(s["error_budget_previous"])
    return s


def load_summary(path: str | Path) -> dict:
    """Read a ``<label>_summary.json`` file, whatever version wrote it."""
    return upgrade_summary(json.loads(Path(path).read_text()))


# --- catalogue ---------------------------------------------------------------------------------------
COLUMNS = {"r": "separation"}
for _term, _name in TERMS.items():
    COLUMNS[f"prob_{_term}"] = f"membership_prob_{_name}"
    COLUMNS[f"log_ratio_{_term}"] = f"log_likelihood_ratio_{_name}"


def upgrade_catalogue(table: pd.DataFrame) -> pd.DataFrame:
    """Return ``table`` (a catalogue or member list) with the current column names."""
    out = table.rename(columns=COLUMNS)
    if "vlos_source" in out:
        out["vlos_source"] = out["vlos_source"].fillna("none").replace("", "none")
    return out


def describe(value: Any) -> str:   # pragma: no cover - convenience for interactive use
    return json.dumps(value, indent=2, default=str)
