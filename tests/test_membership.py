import numpy as np
import pytest

from getgaia.membership import MembershipConfig, MembershipModel, astrometric_covariances
from getgaia.regions import Regions, define_regions, preselect_proper_motion
from getgaia.releases import Systematics


def test_astrometric_covariances_use_correlations_and_floors(catalogue):
    x, S, labels = astrometric_covariances(catalogue.head(3), use_parallax=True,
                                           systematics=Systematics(pmra=0.1, pmdec=0.1, parallax=0.05))
    assert labels == ["pmra", "pmdec", "parallax"]
    row = catalogue.iloc[0]
    assert np.isclose(S[0, 0, 0], row.pmra_error ** 2 + 0.1 ** 2)
    assert np.isclose(S[0, 0, 1], row.pmra_pmdec_corr * row.pmra_error * row.pmdec_error)
    assert np.isclose(S[0, 2, 2], row.parallax_error ** 2 + 0.05 ** 2)
    x2, S2, labels2 = astrometric_covariances(catalogue.head(3), use_parallax=False)
    assert S2.shape == (3, 2, 2) and labels2 == ["pmra", "pmdec"]


@pytest.mark.parametrize("config", [
    MembershipConfig(),
    MembershipConfig(use_sky=False),
    MembershipConfig(use_cmd=False, use_sky=False),
    MembershipConfig(use_parallax=False, use_sky=False),
])
def test_membership_recovers_synthetic_object(catalogue, config):
    model = MembershipModel(config)
    result = model.fit(catalogue, Regions.circular(1.0, 1.5), pm_guess=(0.6, -0.2))
    truth = catalogue["is_object"].to_numpy()
    completeness = (result.member & truth).sum() / truth.sum()
    purity = (result.member & truth).sum() / result.member.sum()
    assert result.converged
    assert completeness > 0.97 and purity > 0.95
    assert abs(result.n_members_expected - truth.sum()) / truth.sum() < 0.05
    assert np.allclose(result.object_mean[:2], [0.4, -0.4], atol=0.02)
    assert (result.object_mean_error > 0).all()
    assert len(result.probability) == len(catalogue)


def test_membership_without_guess_and_summary(catalogue):
    result = MembershipModel(MembershipConfig(use_sky=False)).fit(catalogue, Regions.circular(1.0, 1.5))
    assert np.allclose(result.object_mean[:2], [0.4, -0.4], atol=0.03)
    summary = result.summary()
    assert summary["n_members"] == result.member.sum()
    assert "pmra_systemic" in summary and "pmra_systemic_error_statistical" in summary


def test_membership_sky_profile_recovers_scale(catalogue):
    result = MembershipModel(MembershipConfig()).fit(catalogue, Regions.circular(1.0, 1.5), pm_guess=(0.4, -0.4))
    assert result.sky is not None
    assert abs(result.sky.scale - 0.12) < 0.02
    assert "profile_half_light_radius" in result.summary()


def test_predict_matches_fit_for_fitted_stars_and_scores_new_ones(catalogue):
    model = MembershipModel(MembershipConfig(use_sky=False))
    result = model.fit(catalogue, Regions.circular(1.0, 1.5), pm_guess=(0.4, -0.4))
    # Without the leave-one-out correction the probabilities differ slightly
    # but the classification must be the same for almost every star.
    predicted = model.predict(catalogue)
    agreement = ((predicted["probability"] >= 0.5) == result.member).mean()
    assert agreement > 0.98
    # Shifted copies of the members must be rejected, unshifted accepted.
    members = catalogue[catalogue["is_object"]].head(200).copy()
    shifted = members.copy()
    shifted["pmra"] += 3.0
    assert (model.predict(members)["probability"] > 0.5).mean() > 0.95
    assert (model.predict(shifted)["probability"] < 0.5).mean() > 0.95


def test_preselection_and_regions(catalogue):
    keep = preselect_proper_motion(catalogue, (0.4, -0.4), tolerance=1.0)
    truth = catalogue["is_object"].to_numpy()
    assert keep[truth].mean() > 0.99          # members survive the loose cut
    assert keep[~truth].mean() < 0.6          # a good part of the field is removed

    regions = define_regions(catalogue, 1.5, (0.5, -0.3))
    assert regions.profile is not None
    assert abs(regions.profile.scale - 0.12) < 0.03
    inside = regions.object_mask(catalogue["x"], catalogue["y"])
    assert inside[truth].mean() > 0.99
    assert (~inside & truth).sum() < 20       # the annulus is essentially free of members
    assert regions.area_object + regions.area_field == regions.area_total
    assert 0 < regions.area_object < regions.area_total

    # Explicit boundary and circular fallback.
    fixed = define_regions(catalogue, 1.5, (0.5, -0.3), inner_radius=0.8)
    assert fixed.inner_radius == 0.8
    circle = Regions.circular(1.0, 1.5)
    assert circle.object_mask([0.5], [0.5])[0] and not circle.object_mask([1.0], [1.0])[0]


def test_membership_with_elliptical_regions(catalogue):
    regions = define_regions(catalogue, 1.5, (0.5, -0.3))
    result = MembershipModel(MembershipConfig()).fit(catalogue, regions, pm_guess=(0.5, -0.3))
    truth = catalogue["is_object"].to_numpy()
    assert (result.member & truth).sum() / truth.sum() > 0.97
    assert np.allclose(result.object_mean[:2], [0.4, -0.4], atol=0.02)
    # Without the sky term the object is confined to the ellipse.
    result2 = MembershipModel(MembershipConfig(use_sky=False)).fit(catalogue, regions, pm_guess=(0.5, -0.3))
    assert (result2.member & truth).sum() / truth.sum() > 0.97
