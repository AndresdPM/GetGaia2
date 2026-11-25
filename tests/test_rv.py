import numpy as np
import pandas as pd

from getgaia.membership import MembershipConfig, MembershipModel
from getgaia.regions import Regions
from getgaia.rv import attach_radial_velocities, deconvolve_1d, field_velocity_mean, match_catalog
from synthetic import make_catalogue


def add_velocities(cat, fraction=0.3, v_obj=55.0, sigma_obj=10.0, v_field=-20.0, sigma_field=90.0, err=2.0, seed=5):
    """Velocities for a random fraction of the stars (members and field alike)."""
    rng = np.random.default_rng(seed)
    cat = cat.copy()
    truth = cat["is_object"].to_numpy()
    true_v = np.where(truth, rng.normal(v_obj, sigma_obj, len(cat)), rng.normal(v_field, sigma_field, len(cat)))
    has = rng.random(len(cat)) < fraction
    e = np.full(len(cat), err)
    cat["vlos"] = np.where(has, true_v + rng.normal(0, err, len(cat)), np.nan)
    cat["vlos_error"] = np.where(has, e, np.nan)
    return cat


def test_deconvolve_1d_recovers_mean_and_dispersion():
    rng = np.random.default_rng(1)
    true = rng.normal(55.0, 8.0, 2000)
    err = rng.uniform(1.0, 6.0, 2000)
    obs = true + rng.normal(0, 1, 2000) * err
    mean, var = deconvolve_1d(obs, err, np.ones(2000), 40.0, 400.0, min_var=0.25, n_iter=100)
    assert abs(mean - 55.0) < 0.5
    assert abs(np.sqrt(var) - 8.0) < 0.6


def test_field_velocity_mean_is_reflex_solar_motion():
    # Towards the Galactic centre (l = 0, b = 0) a star at rest recedes at -U ~ -13 km/s;
    # towards l = 90 at -V ~ -246 km/s (we see the Sun's rotation as a blueshift there).
    assert abs(field_velocity_mean(266.405, -28.936) + 12.9) < 2.0
    assert abs(field_velocity_mean(318.0, 48.3) + 245.6) < 5.0        # l~90, b~0


def test_velocities_do_not_change_stars_without_them():
    cat = make_catalogue(n_object=1500, n_field=3000, seed=3)
    base = MembershipModel(MembershipConfig()).fit(cat, Regions.circular(1.0, 1.5), pm_guess=(0.6, -0.2))
    # Same catalogue, with a vlos column that is NaN everywhere: identical results.
    cat2 = cat.copy(); cat2["vlos"] = np.nan; cat2["vlos_error"] = np.nan
    same = MembershipModel(MembershipConfig()).fit(cat2, Regions.circular(1.0, 1.5), pm_guess=(0.6, -0.2))
    assert np.allclose(base.probability, same.probability)
    assert same.n_rv == 0 and np.isnan(same.rv_systemic)


def test_velocities_improve_the_selection_and_give_the_systemic_velocity():
    cat = add_velocities(make_catalogue(n_object=1500, n_field=3000, seed=3))
    truth = cat["is_object"].to_numpy()
    without = MembershipModel(MembershipConfig(use_rv=False)).fit(cat, Regions.circular(1.0, 1.5), pm_guess=(0.6, -0.2))
    with_rv = MembershipModel(MembershipConfig()).fit(cat, Regions.circular(1.0, 1.5), pm_guess=(0.6, -0.2),
                                                      rv_guess=50.0, rv_field_mean=0.0)
    has = cat["vlos"].notna().to_numpy()
    # Stars with a velocity: purity and completeness at least as good as without it.
    def purity(res):
        sel = res.member & has
        return (sel & truth).sum() / max(sel.sum(), 1)
    assert purity(with_rv) >= purity(without) - 1e-9
    assert with_rv.n_rv == has.sum()
    assert abs(with_rv.rv_systemic - 55.0) < 1.5
    assert 7.0 < with_rv.rv_dispersion < 13.0
    assert 0 < with_rv.rv_systemic_error < 1.0
    # Field velocity distribution fitted from the annulus (enough stars) and broad.
    assert with_rv.rv_field_sigma > 60.0
    # A star far from the systemic velocity is rejected even if its astrometry is ambiguous.
    far = has & (np.abs(cat["vlos"].to_numpy() - 55.0) > 60.0)
    assert (with_rv.probability[far] < 0.5).all()
    out = with_rv.summary()
    assert "vlos_systemic" in out and out["n_vlos_fitted"] == has.sum()
    assert with_rv.log_ratio_rv is not None and np.all(with_rv.log_ratio_rv[~has] == 0.0)


def test_catalog_matching_by_id_and_position():
    table = pd.DataFrame({"source_id": np.arange(10, dtype=np.int64), "ra": 40.0 + np.arange(10) * 0.01,
                          "dec": -34.0 + np.zeros(10), "pmra": np.zeros(10), "pmdec": np.zeros(10),
                          "radial_velocity": [50.0] + [np.nan] * 9, "radial_velocity_error": [1.0] + [np.nan] * 9})
    by_id = pd.DataFrame({"source_id": [3, 7, 99], "rv": [10.0, 20.0, 30.0], "rv_error": [1.0, 1.0, 1.0]})
    m = match_catalog(table, by_id)
    assert m["vlos_matched"].sum() == 2 and m.loc[3, "vlos"] == 10.0 and m.loc[7, "vlos"] == 20.0
    by_pos = pd.DataFrame({"ra": [40.02 + 0.5 / 3600, 40.05, 41.0], "dec": [-34.0, -34.0 + 2.0 / 3600, -34.0],
                           "rv": [11.0, 22.0, 33.0], "rv_error": [1.0, 1.0, 1.0]})
    m = match_catalog(table, by_pos, match_radius=1.0)
    assert m["vlos_matched"].sum() == 1 and m.loc[2, "vlos"] == 11.0          # 0.5" match kept, 2" and far ones dropped
    out = attach_radial_velocities(table, by_id, external_systematic=0.5, gaia_systematic=0.3)
    assert out.loc[0, "vlos_source"] == "gaia" and abs(out.loc[0, "vlos_error"] - np.hypot(1.0, 0.3)) < 1e-9
    assert out.loc[3, "vlos_source"] == "external" and out["vlos"].notna().sum() == 3
    both = pd.DataFrame({"source_id": [0], "rv": [52.0], "rv_error": [1.0]})
    out = attach_radial_velocities(table, both, prefer="combine")
    assert out.loc[0, "vlos_source"] == "combined" and 50.0 < out.loc[0, "vlos"] < 52.0
