"""Pipeline pieces that run without network: statistics, summary, plots, target handling."""

import json

import numpy as np
import matplotlib

matplotlib.use("Agg")

from getgaia.membership import MembershipConfig, MembershipModel
from getgaia.regions import Regions
from getgaia.pipeline import PipelineConfig, _json_ready, summarise
from getgaia.plotting import plot_diagnostics, plot_selection
from getgaia.statistics import round_to_error, weighted_statistics
from getgaia.targets import Target, default_radii, resolve_target


def test_round_to_error():
    assert round_to_error(0.38174, 0.0123) == (0.38, 0.01)
    assert round_to_error(1.0, np.nan) == (1.0, np.nan)


def test_weighted_statistics(catalogue):
    members = catalogue[catalogue["is_object"]]
    stats = weighted_statistics(members, ["pmra", "pmdec"])
    assert abs(stats["pmra_members_weighted_mean"] - 0.4) < 0.01
    assert stats["pmra_members_weighted_mean_error"] < stats["pmra_members_mean_error"] < stats["pmra_members_std"]
    assert abs(stats["pmdec_members_median"] + 0.4) < 0.02
    assert stats["n_members_effective"] == len(members)


def test_summary_and_plots(catalogue, tmp_path):
    result = MembershipModel(MembershipConfig(use_sky=False)).fit(catalogue, Regions.circular(1.0, 1.5), pm_guess=(0.4, -0.4))
    table = catalogue.copy()
    table["membership_prob"] = result.probability
    summary = summarise(table, result, result.member)
    assert summary["n_members"] == result.member.sum()
    text = json.dumps(_json_ready({"summary": summary, "config": PipelineConfig(name="x")}))
    assert "pmra_systemic" in text and '"release": "dr3"' in text

    plot_selection(table, result.probability, result.member, "test", str(tmp_path / "sel.png"),
                   pm_center=(0.4, -0.4), sky=result.sky, field_radius=1.5, regions=Regions.circular(1.0, 1.5))
    plot_diagnostics(table, result.probability, result.member, result.labels, result.object_mean,
                     "test", str(tmp_path / "diag.png"), result.log_likelihood)
    assert (tmp_path / "sel.png").exists() and (tmp_path / "diag.png").exists()


def test_target_without_simbad():
    target = resolve_target("Foo", ra=10.0, dec=-20.0, pmra=1.0, pmdec=2.0, use_simbad=False)
    assert target.position_source == "user" and target.pm_known
    search, field = default_radii(target)
    assert search == 0.5 and np.isclose(field, 1.5)
    assert default_radii(Target("x", 0, 0, major_axis=0.45), None, None)[0] == 0.9
    assert default_radii(target, 1.0, 2.0) == (1.0, 2.0)


def test_interactive_falls_back_without_display(catalogue):
    """With a non-interactive backend the refinement keeps the default threshold."""
    from getgaia.interactive import refine_selection
    probability = catalogue["is_object"].to_numpy(dtype=float)
    threshold, member = refine_selection(catalogue, probability, 0.5, "test", ask_lasso=True)
    assert threshold == 0.5
    assert (member == (probability >= 0.5)).all()


def test_subsample_fit_set_keeps_the_object_region():
    from getgaia.pipeline import subsample_fit_set
    usable = np.ones(1000, dtype=bool)
    usable[:10] = False
    in_object = np.zeros(1000, dtype=bool)
    in_object[:200] = True
    mask, fraction = subsample_fit_set(usable, in_object, max_fit_stars=500, min_field_stars=0)
    assert mask[10:200].all() and not mask[:10].any()
    assert mask.sum() == 500 and abs(fraction - 310 / 800) < 1e-9
    full, one = subsample_fit_set(usable, in_object, max_fit_stars=5000)
    assert one == 1.0 and (full == usable).all()
