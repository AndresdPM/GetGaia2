import numpy as np
import pandas as pd
import pytest

from getgaia.corrections import add_flux_excess, add_magnitude_errors, apply_parallax_zero_point, inflate_astrometric_errors
from getgaia.quality import astrometric_quality, photometric_quality, quality_flags
from getgaia.releases import DR3, DR4, QualityThresholds, dr3_flux_excess_correction, get_release, register_release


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
    table_dr4 = inflate_astrometric_errors(make_table(), DR4)
    assert (table_dr4["error_inflation"] == 1.0).all()


def test_zero_point_skipped_for_dr4():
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
    # DR4 has no calibration yet: everything passes the photometric cut.
    assert photometric_quality(add_flux_excess(make_table(), DR4), DR4).all()


def test_release_registry():
    assert get_release("DR3") is DR3 and get_release("gaiadr4") is DR4
    custom = DR4.with_changes(name="dr4test", error_inflation_5p=1.1)
    register_release(custom)
    assert get_release("dr4test").error_inflation_5p == 1.1
    with pytest.raises(ValueError):
        register_release(custom)
    with pytest.raises(KeyError):
        get_release("dr9")
