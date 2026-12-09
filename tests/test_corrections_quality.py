import numpy as np
import pandas as pd
import pytest

from getgaia.corrections import (add_flux_excess, add_magnitude_errors, apply_parallax_zero_point, harmonise_columns,
                                 inflate_astrometric_errors)
from getgaia.quality import astrometric_quality, photometric_quality, quality_flags
from getgaia.releases import (DR3, DR4, QualityThresholds, dr3_flux_excess_correction,
                              dr4_flux_excess_scatter, get_release, register_release)


def make_table():
    return pd.DataFrame({
        "phot_g_mean_mag": [15.0, 18.0, 20.5],
        "phot_bp_mean_mag": [15.5, 18.6, 21.2],
        "phot_rp_mean_mag": [14.3, 17.2, 19.6],
        "phot_g_mean_flux_over_error": [1000.0, 200.0, 20.0],
        "phot_bp_mean_flux_over_error": [500.0, 50.0, 5.0],
        "phot_rp_mean_flux_over_error": [500.0, 50.0, 5.0],
        "bp_rp": [1.2, 1.4, np.nan],
        "phot_bp_rp_excess_factor": [1.27, 1.30, 1.5],
        "parallax": [0.5, 0.1, 0.0], "parallax_error": [0.02, 0.1, 0.5],
        "pmra_error": [0.02, 0.1, 0.5], "pmdec_error": [0.02, 0.1, 0.5],
        "astrometric_params_solved": [31, 95, 31],
        "nu_eff_used_in_astrometry": [1.5, np.nan, 1.4], "pseudocolour": [np.nan, 1.5, np.nan],
        "ecl_lat": [-50.0, -50.0, -50.0],
        "ruwe": [1.0, 1.5, 1.2], "ipd_gof_harmonic_amplitude": [0.05, 0.1, 0.3],
        "visibility_periods_used": [15, 12, 8], "astrometric_excess_noise_sig": [0.5, 1.0, 3.0],
        "classprob_dsc_combmod_star": [0.99, np.nan, 0.1],
        "classprob_dsc_combmod_quasar": [0.005, np.nan, 0.7],
        "classprob_dsc_combmod_galaxy": [0.005, np.nan, 0.2],
    })


def test_magnitude_errors():
    table = add_magnitude_errors(make_table())
    assert np.isclose(table["gmag_error"][0], 1.0857 / 1000, rtol=1e-3)
    assert np.isclose(table["bp_rp_error"][0], np.hypot(1.0857 / 500, 1.0857 / 500), rtol=1e-3)
    assert (table["gmag"] == table["phot_g_mean_mag"]).all()


def test_flux_excess_correction_is_small_for_normal_stars():
    # A typical well-behaved star of colour 1.0 has an excess factor ~1.22.
    cstar = dr3_flux_excess_correction(np.array([1.0]), np.array([1.2228]))
    assert abs(cstar[0]) < 0.01
    assert np.isnan(dr3_flux_excess_correction(np.array([np.nan]), np.array([1.2]))[0])


def test_error_inflation_by_solution_type():
    table = inflate_astrometric_errors(make_table(), DR3)
    assert np.isclose(table["pmra_error"][0], 0.02 * 1.05)
    assert np.isclose(table["pmra_error"][1], 0.1 * 1.22)
    # DR4: the six-parameter solutions (code 95) are inflated, with their own factor for the parallaxes; code 31
    # (source environment analysis) is not
    table_dr4 = inflate_astrometric_errors(make_table(), DR4)
    assert table_dr4["error_inflation"].tolist() == [1.0, DR4.error_inflation_6p, 1.0]
    assert table_dr4["error_inflation_parallax"].tolist() == [1.0, DR4.error_inflation_parallax_6p, 1.0]
    assert 1.04 < DR4.error_inflation_parallax_6p < DR4.error_inflation_6p < 1.08 and DR4.error_inflation_5p is None


def test_zero_point_skipped_without_the_dr4_bias_column():
    table = apply_parallax_zero_point(make_table(), DR4)
    assert (table["parallax_zero_point"] == 0).all()
    assert (table["parallax"] == table["parallax_raw"]).all()


def test_zero_point_dr3():
    pytest.importorskip("zero_point")
    table = apply_parallax_zero_point(make_table(), DR3)
    assert table["parallax_zero_point"][0] < 0          # DR3 zero point is negative
    assert np.isclose(table["parallax"][0], table["parallax_raw"][0] - table["parallax_zero_point"][0])


def test_astrometric_quality():
    good = astrometric_quality(make_table(), QualityThresholds())
    assert good.tolist() == [True, False, False]
    assert astrometric_quality(make_table(), QualityThresholds(), require_5p=True).tolist() == [True, False, False]


def test_photometric_quality_and_flags():
    table = add_flux_excess(make_table(), DR3)
    good = photometric_quality(table, DR3)
    assert good[0] and not good[2]           # no colour -> rejected
    flagged = quality_flags(table, DR3)
    assert flagged["clean"].tolist() == [True, False, False]
    # Extragalactic screening is off by default; with a threshold a QSO-like source is flagged.
    assert flagged["clean_classification"].all()
    strict = quality_flags(table, DR3, thresholds=QualityThresholds(extragalactic_prob_max=0.5))
    assert strict["clean_classification"].tolist() == [True, True, False]
    # DR4: C* comes with the table, from the archive; the screening on it is off unless it is asked for.
    from_archive = make_table()
    from_archive["corrected_flux_excess_factor"] = [0.01, 0.02, np.nan]
    dr4 = add_flux_excess(from_archive, DR4)
    assert np.isfinite(dr4["corrected_flux_excess_factor"][:2]).all() and np.isnan(dr4["corrected_flux_excess_factor"][2])
    assert dr4["flux_excess_origin"].tolist() == ["archive", "archive", ""]
    # a table that does not bring it gets no C* in DR4: GetGaia does not compute it
    assert np.isnan(add_flux_excess(make_table(), DR4)["corrected_flux_excess_factor"]).all()
    assert photometric_quality(dr4, DR4).all()
    assert photometric_quality(dr4, DR4, n_sigma=0).all()
    asked = photometric_quality(dr4, DR4, n_sigma=3.0)
    assert not asked[2]                      # no colour -> rejected, as in DR3
    assert quality_flags(dr4, DR4)["clean_photometry"].all()
    on = quality_flags(dr4, DR4, thresholds=QualityThresholds(**{**DR4.quality.__dict__, "flux_excess_sigma": 3.0}))
    assert on["clean_photometry"].tolist() == asked.tolist()
    # the limit of the thresholds in use is the one applied, also when it is not that of the release
    off = quality_flags(add_flux_excess(make_table(), DR3), DR3, thresholds=QualityThresholds(flux_excess_sigma=None))
    assert off["clean_photometry"].all()


def test_dr4_takes_the_flux_excess_from_the_archive():
    from getgaia.archive import ConeRegion, build_query
    from getgaia.quasars import build_quasar_query
    region = ConeRegion(ra=40.0, dec=-34.4, radius=0.5)
    call = ("GAIA_PHOT_BP_RP_EXCESS_FACTOR_CORR(phot_g_mean_flux, phot_bp_mean_flux, phot_rp_mean_flux, bp_rp, 'DR4') "
            "AS corrected_flux_excess_factor")
    assert call in build_query("dr4", region)
    assert call.replace("phot_", "g.phot_").replace(" bp_rp", " g.bp_rp") in build_quasar_query("dr4", region)
    assert "EXCESS_FACTOR_CORR" not in build_query("dr3", region)
    # the values of the archive are kept; a source without one stays without C* (no function of the package in DR4)
    assert DR4.flux_excess_correction is None
    table = make_table().drop(columns=["phot_bp_rp_excess_factor"])
    table["phot_g_mean_flux"], table["phot_bp_mean_flux"], table["phot_rp_mean_flux"] = [100.0] * 3, [60.0] * 3, [70.0] * 3
    table["corrected_flux_excess_factor"] = [0.0123, np.nan, np.nan]
    out = add_flux_excess(harmonise_columns(table), DR4)
    assert out["corrected_flux_excess_factor"][0] == 0.0123 and out["flux_excess_origin"].tolist() == ["archive", "", ""]
    assert np.isnan(out["corrected_flux_excess_factor"][1]) and np.isnan(out["corrected_flux_excess_factor"][2])


def test_dr4_flux_excess_scatter():
    # scatter: that of de Bruijne et al. (2026) for bright stars (0.0018 at G = 10; 0.0506 at G = 20), larger for
    # the faint ones, never below the published one, and constant beyond G = 21
    from getgaia.releases import dr4_flux_excess_scatter_published
    assert np.allclose(dr4_flux_excess_scatter_published(np.array([10.0, 20.0])), [0.00183986, 0.05058799], rtol=1e-5)
    g = np.linspace(8.0, 22.0, 141)
    assert np.all(dr4_flux_excess_scatter(g) >= dr4_flux_excess_scatter_published(g) - 1e-15)
    assert np.allclose(dr4_flux_excess_scatter(g[g < 18.9]), dr4_flux_excess_scatter_published(g[g < 18.9]))
    assert 1.2 < dr4_flux_excess_scatter(20.0) / dr4_flux_excess_scatter_published(20.0) < 1.6
    assert dr4_flux_excess_scatter(21.5) == dr4_flux_excess_scatter(21.0) and np.all(np.diff(dr4_flux_excess_scatter(g)) >= 0)


def test_release_registry():
    assert get_release("DR3") is DR3 and get_release("gaiadr4") is DR4
    custom = DR4.with_changes(name="dr4test", error_inflation_5p=1.1)
    register_release(custom)
    assert get_release("dr4test").error_inflation_5p == 1.1
    with pytest.raises(ValueError):
        register_release(custom)
    with pytest.raises(KeyError):
        get_release("dr9")


def test_dr4_parallax_bias_is_subtracted():
    table = make_table()
    table["tentative_parallax_bias"] = [-0.046, np.nan, -0.050]
    out = apply_parallax_zero_point(table, DR4)
    assert np.isclose(out["parallax"].iloc[0], table["parallax"].iloc[0] + 0.046)
    assert np.isclose(out["parallax"].iloc[1], table["parallax"].iloc[1])           # no value: left as listed
    assert np.isclose(out["parallax_zero_point"].iloc[2], -0.050)


def test_dr4_quality_without_excess_noise_significance():
    """DR4 has no astrometric_excess_noise_sig: the screening must not need it, and must use the DR4 fields."""
    table = make_table().drop(columns=["astrometric_excess_noise_sig"])
    table["ruwe"] = [1.0, 1.2, 1.0]
    table["visibility_periods_used"] = [15, 15, 15]
    table["unreliable_astrometry"] = ["False", "False", "True"]
    table["astrometric_gof_al"] = [0.4, 6.0, 2.0]
    table["ipd_gof_harmonic_amplitude"] = [0.05, 0.1, 0.1]
    # astrometric_gof_al > 3 is rejected; RUWE (1.2 in the second row) is not used; the flag is only a warning
    assert astrometric_quality(table, DR4.quality).tolist() == [True, False, True]
    strict = DR4.quality.__class__(ruwe_max=1.15, astrometric_excess_noise_sig_max=None, astrometric_gof_al_max=3.0,
                                   reject_unreliable_astrometry=True)
    assert astrometric_quality(table, strict).tolist() == [True, False, False]
    # without astrometric_gof_al in the table, the RUWE limit of the release applies
    assert astrometric_quality(table.drop(columns=["astrometric_gof_al"]), DR4.quality).tolist() == [True, False, True]
    assert astrometric_quality(table.assign(ruwe=[1.0, 1.0, 1.2]).drop(columns=["astrometric_gof_al"]), DR4.quality).tolist() == [True, True, False]
    # DR3 keeps its own corrections and thresholds
    assert DR3.quality.ruwe_max == 1.4 and DR3.quality.astrometric_excess_noise_sig_max == 2.0 and DR3.error_inflation_6p == 1.22
    assert DR3.quality.ipd_gof_harmonic_amplitude_max == 0.2 and DR3.quality.visibility_periods_min == 9
    # calibration on the DR4 data: a large-scale and a small-scale term in each covariance, far below those of DR3
    for kind in ("pm", "parallax"):
        terms = getattr(DR4.angular_covariance, kind)
        assert len(terms) == 2 and terms[0][1] > 1.0 > terms[1][1]
        assert DR4.angular_covariance.zero(kind) < 0.1 * DR3.angular_covariance.zero(kind)
    assert DR4.systematics.pmra == DR4.systematics.pmdec and 0.002 < DR4.systematics.pmra < 0.01
    assert np.isclose(DR4.systematics.parallax, np.sqrt(DR4.angular_covariance.zero("parallax")), atol=5e-4)
    # the pattern of the acceleration of the solar system is given for DR4 only (DR3 keeps its behaviour)
    assert DR3.solar_acceleration is None and DR4.solar_acceleration == (0.00583, 268.5, -32.2)
    assert DR4.quality.ipd_gof_harmonic_amplitude_max == 2.0 and DR4.quality.visibility_periods_min == 8
    assert "astrometric_excess_noise_sig" not in DR4.columns and "tentative_parallax_bias" in DR4.columns
    assert DR4.quasar_table == "gaiadr4.qso_candidates"


def test_dr4_columns_follow_the_archive_data_model():
    """gaiadr4.gaia_source (2 December 2026): astrometric_params, no excess noise significance, no flux excess factor."""
    from getgaia.corrections import harmonise_columns
    for absent in ("astrometric_params_solved", "astrometric_excess_noise_sig", "phot_bp_rp_excess_factor"):
        assert absent not in DR4.columns and absent in DR3.columns
    for present in ("astrometric_params", "astrometry_origin", "phot_g_mean_flux", "phot_bp_mean_flux", "phot_rp_mean_flux"):
        assert present in DR4.columns
    table = make_table().drop(columns=["astrometric_params_solved", "phot_bp_rp_excess_factor"])
    table["astrometric_params"] = [95, 95, 31]
    table["phot_g_mean_flux"], table["phot_bp_mean_flux"], table["phot_rp_mean_flux"] = [100.0, 200.0, 0.0], [40.0, 90.0, 1.0], [80.0, 170.0, 1.0]
    out = harmonise_columns(table)
    assert out["astrometric_params_solved"].tolist() == [95, 95, 31]
    assert np.allclose(out["phot_bp_rp_excess_factor"][:2], [1.2, 1.3]) and np.isnan(out["phot_bp_rp_excess_factor"][2])
    # the six-parameter factor of a release applies to the DR4 code 95, and require_5p does not empty the sample
    inflated = inflate_astrometric_errors(out, DR4.with_changes(name="dr4inflated", error_inflation_6p=1.2))
    assert inflated["error_inflation"].tolist() == [1.2, 1.2, 1.0]
    assert astrometric_quality(out, QualityThresholds(), require_5p=True).sum() == astrometric_quality(out, QualityThresholds()).sum()
    # a DR3 table is left as it is
    assert harmonise_columns(make_table()).equals(make_table())


def test_parallax_errors_can_have_their_own_inflation():
    """A release may give one factor for the proper motions and another for the parallaxes."""
    release = DR3.with_changes(name="dr3two", error_inflation_parallax_5p=1.02, error_inflation_parallax_6p=1.10)
    raw, out = make_table(), inflate_astrometric_errors(make_table(), release)
    assert np.allclose(out["pmra_error"] / raw["pmra_error"], [1.05, 1.22, 1.05])
    assert np.allclose(out["parallax_error"] / raw["parallax_error"], [1.02, 1.10, 1.02])
    assert out["error_inflation"].tolist() == [1.05, 1.22, 1.05] and out["error_inflation_parallax"].tolist() == [1.02, 1.10, 1.02]
    # without them the parallaxes take the factor of the proper motions, as before
    same = inflate_astrometric_errors(make_table(), DR3)
    assert np.allclose(same["error_inflation_parallax"], same["error_inflation"])
    assert np.allclose(same["parallax_error"] / raw["parallax_error"], [1.05, 1.22, 1.05])


def test_solar_acceleration_pattern():
    """mu = g - (g.u) u: zero towards the acceleration and away from it, the full amplitude at 90 degrees."""
    from getgaia.corrections import solar_acceleration_pattern
    release = DR3.with_changes(name="dr3glide", solar_acceleration=(0.006, 268.5, -32.2))
    for ra, dec in ((268.5, -32.2), (88.5, 32.2)):
        assert np.allclose(np.hypot(*solar_acceleration_pattern(ra, dec, release)), 0.0, atol=1e-12)
    rng = np.random.default_rng(0)
    ra, dec = rng.uniform(0, 360, 500), np.rad2deg(np.arcsin(rng.uniform(-1, 1, 500)))
    pmra, pmdec = solar_acceleration_pattern(ra, dec, release)
    u = np.column_stack([np.cos(np.deg2rad(dec)) * np.cos(np.deg2rad(ra)), np.cos(np.deg2rad(dec)) * np.sin(np.deg2rad(ra)), np.sin(np.deg2rad(dec))])
    g = 0.006 * np.array([np.cos(np.deg2rad(-32.2)) * np.cos(np.deg2rad(268.5)), np.cos(np.deg2rad(-32.2)) * np.sin(np.deg2rad(268.5)), np.sin(np.deg2rad(-32.2))])
    assert np.allclose(np.hypot(pmra, pmdec), 0.006 * np.sqrt(1 - (u @ g / 0.006) ** 2))          # g sin(angle to the apex)
    assert np.isclose(np.hypot(pmra, pmdec).max(), 0.006, rtol=2e-3)
    # sources move towards the direction of the acceleration: positive pmra just west of it (smaller ra) on its parallel
    assert solar_acceleration_pattern(258.5, -32.2, release)[0] > 0 > solar_acceleration_pattern(278.5, -32.2, release)[0]
    assert np.all(np.array(solar_acceleration_pattern(ra, dec, DR3)) == 0)                       # no pattern given: nothing


def test_inverse_tangent_plane():
    from getgaia.geometry import inverse_tangent_plane, tangent_plane
    rng = np.random.default_rng(1)
    for ra0, dec0 in ((10.0, 20.0), (359.5, -70.0), (120.0, 89.0)):
        x, y = rng.uniform(-4, 4, 200), rng.uniform(-4, 4, 200)
        ra, dec = inverse_tangent_plane(x, y, ra0, dec0)
        xx, yy = tangent_plane(ra, dec, ra0, dec0)
        assert np.allclose(xx, x, atol=1e-9) and np.allclose(yy, y, atol=1e-9)


def test_reject_unreliable_is_a_pipeline_option():
    """--reject-unreliable is registered in PipelineConfig: it can be set from Python, it reaches the thresholds
    of the screening without touching the others, and the command line sets it."""
    from dataclasses import replace
    from getgaia.cli import build_parser, config_from_args
    from getgaia.pipeline import PipelineConfig
    from getgaia.releases import get_release
    dr4 = get_release("dr4")
    off = PipelineConfig(name="x", release="dr4")
    assert off.reject_unreliable is False
    assert off.quality_thresholds() == dr4.quality
    on = PipelineConfig(name="x", release="dr4", reject_unreliable=True)
    th = on.quality_thresholds()
    assert th.reject_unreliable_astrometry and th.reject_unreliable_photometry
    assert th.astrometric_gof_al_max == dr4.quality.astrometric_gof_al_max and th.ruwe_max == dr4.quality.ruwe_max
    # on top of thresholds given by the user
    custom = PipelineConfig(name="x", release="dr4", reject_unreliable=True, quality=replace(dr4.quality, ruwe_max=1.1))
    assert custom.quality_thresholds().ruwe_max == 1.1 and custom.quality_thresholds().reject_unreliable_astrometry
    # the command line
    parser = build_parser()
    assert config_from_args(parser.parse_args(["--name", "x", "--release", "dr4", "--reject-unreliable"])).reject_unreliable is True
    assert config_from_args(parser.parse_args(["--name", "x", "--release", "dr4"])).reject_unreliable is False
    # the flag reaches the screening
    table = make_table()
    table["ruwe"] = [1.0, 1.0, 1.0]
    table["visibility_periods_used"] = [15, 15, 15]
    table["unreliable_astrometry"] = ["False", "False", "True"]
    table["astrometric_gof_al"] = [0.4, 0.5, 2.0]
    table["ipd_gof_harmonic_amplitude"] = [0.05, 0.1, 0.1]
    assert astrometric_quality(table, off.quality_thresholds()).tolist() == [True, True, True]
    assert astrometric_quality(table, th).tolist() == [True, True, False]
