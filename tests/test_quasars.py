import numpy as np
import pandas as pd

from getgaia.archive import ConeRegion
from getgaia.quasars import build_quasar_query, estimate_quasar_systematics
from getgaia.releases import DR3


def make_quasars(n=600, offset=(0.02, -0.03, -0.017), scatter=(0.025, 0.025, 0.015), seed=0, n_outliers=15):
    rng = np.random.default_rng(seed)
    err = rng.uniform(0.1, 0.8, (n, 3)) * np.array([1.0, 1.0, 1.2])
    corr = rng.uniform(-0.2, 0.2, (n, 3))
    true = np.array(offset) + rng.normal(size=(n, 3)) * np.array(scatter)
    obs = np.empty((n, 3))
    for i in range(n):
        C = np.array([[1, corr[i, 0], corr[i, 1]], [corr[i, 0], 1, corr[i, 2]], [corr[i, 1], corr[i, 2], 1]])
        obs[i] = rng.multivariate_normal(true[i], C * np.outer(err[i], err[i]))
    obs[:n_outliers] += rng.normal(0, 8.0, (n_outliers, 3))   # misclassified stars
    return pd.DataFrame({
        "pmra": obs[:, 0], "pmdec": obs[:, 1], "parallax": obs[:, 2],
        "pmra_error": err[:, 0], "pmdec_error": err[:, 1], "parallax_error": err[:, 2],
        "pmra_pmdec_corr": corr[:, 0], "parallax_pmra_corr": corr[:, 1], "parallax_pmdec_corr": corr[:, 2],
    })


def test_quasar_query():
    query = build_quasar_query(DR3, ConeRegion(40.0, -34.45, 2.0), max_gmag=20.5)
    assert "JOIN gaiadr3.qso_candidates AS q USING (source_id)" in query
    assert "q.gaia_crf_source = 'True'" in query
    assert "g.phot_g_mean_mag < 20.5000" in query
    assert "g.pmra_pmdec_corr" in query


def test_quasar_systematics_recover_offset_and_clip_outliers():
    quasars = make_quasars()
    result = estimate_quasar_systematics(quasars, use_parallax=True)
    assert result.labels == ["pmra", "pmdec", "parallax"]
    assert result.n_total == 600 and 570 <= result.n_used <= 590   # outliers clipped
    assert np.allclose(result.offset, [0.02, -0.03, -0.017], atol=3.5 * result.offset_error)
    assert (result.offset_error < 0.03).all()
    assert result.systematic_cov.shape == (3, 3)
    assert np.all(np.diagonal(result.systematic_cov) >= np.diagonal(result.offset_cov))
    assert 0.5 < result.chi2_reduced < 1.5
    summary = result.to_dict()
    assert "pmra_offset_field" in summary and len(summary["offset_field_covariance"]) == 3

    two_d = estimate_quasar_systematics(quasars, use_parallax=False)
    assert two_d.labels == ["pmra", "pmdec"] and two_d.systematic_cov.shape == (2, 2)


def test_systematic_field_recovers_local_offset():
    """A smooth frame offset over a 3-deg field is recovered at the centre, with a posterior below the prior."""
    from getgaia.quasars import systematic_field
    from getgaia.releases import DR3
    rng = np.random.default_rng(3)
    n = 900
    r = 3.0 * np.sqrt(rng.random(n))
    phi = rng.random(n) * 2 * np.pi
    xq, yq = r * np.cos(phi), r * np.sin(phi)
    # Systematic field: a constant offset plus a gentle gradient (large scale)
    # and white small-scale noise at the all-sky level.
    offset = np.array([0.030, -0.020, 0.010])
    gradient = np.array([0.004, -0.003, 0.0])            # mas/yr per deg
    small = np.sqrt(np.array([258e-6, 258e-6, 558e-6]))
    truth = offset[None, :] + gradient[None, :] * xq[:, None] + rng.normal(size=(n, 3)) * small
    err = rng.uniform(0.15, 0.7, (n, 3))
    obs = truth + rng.normal(size=(n, 3)) * err
    obs[:10] += rng.normal(0, 8.0, (10, 3))              # outliers
    quasars = pd.DataFrame({"pmra": obs[:, 0], "pmdec": obs[:, 1], "parallax": obs[:, 2],
                            "pmra_error": err[:, 0], "pmdec_error": err[:, 1], "parallax_error": err[:, 2],
                            "pmra_pmdec_corr": 0.0, "parallax_pmra_corr": 0.0, "parallax_pmdec_corr": 0.0})
    # Footprint: a compact system of 300 stars at the centre.
    xo, yo = rng.normal(0, 0.05, 300), rng.normal(0, 0.05, 300)
    result = systematic_field(quasars, xq, yq, DR3.angular_covariance, xo, yo, np.ones(300), radius=3.0)
    assert result.method == "gaussian process" and result.n_used < n
    assert np.allclose(result.local_offset, offset, atol=3.0 * result.local_offset_error)
    assert (result.local_offset_error < np.sqrt(np.diagonal(result.prior_cov))).all()
    assert (result.local_offset_error[:2] < 0.02).all()
    assert 0.7 < result.chi2_reduced < 1.4
    cov = result.systematic_covariance(corrected=False)
    assert np.all(np.diagonal(cov) >= np.diagonal(result.local_cov))
    assert np.allclose(result.systematic_covariance(corrected=True), result.local_cov)
    summary = result.to_dict()
    assert summary["method"] == "gaussian process" and "pmra_offset_local" in summary
