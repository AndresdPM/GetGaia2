"""Upgrade of the summaries and catalogues written before the renaming of November 2026 to the current names."""
import numpy as np
import pandas as pd

from getgaia.names import upgrade_catalogue, upgrade_summary

OLD = {
    "getgaia_version": "2.0.0", "table": "gaiadr3.gaia_source",
    "target": {"name": "X", "ra": 1.0, "dec": 2.0, "source": "simbad"},
    "config": {"pm_peak": True, "membership": {"use_parallax": True}},
    "pm_guess_source": "pm-peak", "pm_peak_radius": 0.2,
    "finder": {"pmra": 0.1, "aperture": 0.5, "half_radius": 0.2, "members_minus_finder": [0.0, 0.0], "consistency_chi": 0.3,
               "distance_estimate": {"method": "trgb"}, "candidates": [{"pmra": 0.1, "aperture": 0.5}]},
    "distance_estimate": {"radius": 0.2, "n_inner": 10, "n_field_expected": 1.0, "parallax": 0.01, "parallax_error": 0.005,
                          "trgb_g": 17.2, "n_tip": 30.0, "method": "trgb", "distance_kpc": 138.0},
    "regions": {"annulus_inner_radius": 1.4, "shape_source": "pm-peak", "passes": 1, "light_outside": 0.002,
                "preliminary_profile": "exponential", "preliminary_x0": 0.01, "preliminary_at_size_bound": False},
    "n_members": 10, "n_effective": 9.5, "n_field_expected": 2.0, "converged": True, "n_iter": 4,
    "pmra_systemic": 0.38, "pmra_systemic_error": 0.001, "pmra_dispersion": 0.04,
    "pmra_wmean": 0.381, "pmra_wmean_error": 0.001, "pmra_mean": 0.37, "pmra_mean_error": 0.004, "pmra_median": 0.38,
    "pmra_median_error": 0.005, "pmra_std": 0.6,
    "radial_velocity_wmean": 54.0, "radial_velocity_std": 12.0,
    "sky_profile": "exponential", "sky_x0": -0.02, "sky_half_light_radius": 0.29, "sky_at_size_bound": 0.0, "sky_source": "pm-peak",
    "vlos_systemic": 54.6, "vlos_systemic_error": 0.27, "vlos_dispersion": 12.1, "vlos_dispersion_error": 0.19,
    "vlos_field_sigma": 42.0, "n_rv": 3692, "n_rv_members_expected": 2155.0,
    "systemic_cov_statistical": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "systemic_cov_systematic": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
    "systemic_cov_total": [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
    "quasars": {"method": "gaussian process", "pmra_offset": -0.005, "pmra_offset_error": 0.005, "pmra_dispersion": 0.027,
                "pmra_local_offset": -0.003, "pmra_local_offset_error": 0.01, "pmra_prior_floor": 0.019, "pmra_systematic": 0.0105,
                "systematic_cov": [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], "local_cov": [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]]},
    "systematics_source": "quasars (gaussian process)", "quasar_offset_applied": False,
    "vlos_sources": {"": 17809, "external": 2154},
    "systemic_labels_4d": ["pmra", "pmdec", "parallax", "vlos"],
    "systemic_cov_statistical_4d": [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 0.07]],
    "systemic_cov_total_4d": [[3.0, 0, 0, 0], [0, 3.0, 0, 0], [0, 0, 3.0, 0], [0, 0, 0, 0.16]],
}


def test_upgrade_summary_renames_every_block():
    s = upgrade_summary(OLD)
    assert s["archive_table"] == "gaiadr3.gaia_source" and "table" not in s
    assert s["target"]["position_source"] == "simbad" and s["config"]["run_finder"] is True
    assert s["pm_guess_source"] == "finder" and "pm_peak_radius" not in s
    f = s["finder"]
    assert f["aperture_radius"] == 0.5 and f["pm_members_minus_finder_sigma"] == 0.3 and "distance_estimate" not in f
    assert f["candidates"][0]["aperture_radius"] == 0.5
    d = s["distance_estimate"]
    assert d["aperture_radius"] == 0.2 and d["n_in_aperture"] == 10 and d["parallax_excess"] == 0.01 and d["trgb_gmag"] == 17.2
    r = s["regions"]
    assert r["object_boundary_radius"] == 1.4 and r["preliminary_profile_source"] == "finder" and r["n_passes"] == 1
    assert r["preliminary_profile_kind"] == "exponential" and r["preliminary_profile_center_x"] == 0.01
    assert s["n_members_effective"] == 9.5 and s["n_field_in_aperture_expected"] == 2.0
    assert s["em_converged"] is True and s["em_iterations"] == 4
    assert s["pmra_systemic_error_statistical"] == 0.001 and s["pmra_intrinsic_dispersion"] == 0.04
    assert s["pmra_members_weighted_mean"] == 0.381 and s["pmra_members_std"] == 0.6 and s["vlos_members_weighted_mean"] == 54.0
    assert s["profile_kind"] == "exponential" and s["profile_center_x"] == -0.02 and s["profile_half_light_radius"] == 0.29
    assert s["profile_at_size_bound"] is False and s["profile_source"] == "finder"
    assert s["vlos_systemic_error_statistical"] == 0.27 and s["vlos_intrinsic_dispersion"] == 12.1
    assert s["vlos_field_dispersion"] == 42.0 and s["n_vlos_fitted"] == 3692 and s["n_vlos_members_expected"] == 2155.0
    assert s["systemic_covariance_labels"] == ["pmra", "pmdec", "parallax"]
    assert s["systemic_covariance_total"][2][2] == 3.0
    q = s["quasars"]
    assert q["pmra_offset_field"] == -0.005 and q["pmra_scatter_field"] == 0.027 and q["pmra_offset_local"] == -0.003
    assert q["pmra_offset_local_prior_error"] == 0.019 and q["offset_local_covariance"][0][0] == 0.5
    assert "pmra_systematic" not in q and "systematic_cov" not in q and q["covariance_labels"] == ["pmra", "pmdec", "parallax"]
    assert s["systematic_error_source"].startswith("quasars") and s["quasar_offset_subtracted"] is False
    assert s["vlos_members_by_source"] == {"none": 17809, "external": 2154}
    assert s["systemic_covariance_with_vlos_labels"][-1] == "vlos"
    assert np.isclose(s["systemic_covariance_with_vlos_systematic"][3][3], 0.09)
    assert s["systemic_covariance_with_vlos_total"][0][0] == 3.0


def test_upgrade_summary_is_idempotent_and_keeps_the_input():
    once = upgrade_summary(OLD)
    assert upgrade_summary(once) == once
    assert "table" in OLD and "archive_table" not in OLD


def test_upgrade_summary_moves_a_corrected_motion_to_the_reported_value():
    s = upgrade_summary({"pmra_systemic": 0.38, "pmra_systemic_corrected": 0.383, "quasar_offset_applied": True})
    assert s["pmra_systemic"] == 0.383 and s["pmra_systemic_before_quasar_correction"] == 0.38
    assert s["quasar_offset_subtracted"] is True


def test_upgrade_catalogue_renames_columns_and_fills_the_velocity_source():
    old = pd.DataFrame({"r": [0.1], "prob_astrometry": [0.9], "log_ratio_rv": [0.0], "vlos_source": [np.nan], "membership_prob": [0.9]})
    new = upgrade_catalogue(old)
    assert list(new.columns) == ["separation", "membership_prob_astrometry", "log_likelihood_ratio_vlos", "vlos_source", "membership_prob"]
    assert new.loc[0, "vlos_source"] == "none"
    assert upgrade_catalogue(new).equals(new)
