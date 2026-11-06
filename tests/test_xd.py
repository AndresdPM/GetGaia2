import numpy as np

from getgaia.xd import extreme_deconvolution, log_gaussian, m_step


def test_log_gaussian_matches_scipy():
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 3))
    cov = np.array([[1.0, 0.2, 0.0], [0.2, 0.5, 0.1], [0.0, 0.1, 0.8]])
    expected = multivariate_normal(np.zeros(3), cov).logpdf(x)
    assert np.allclose(log_gaussian(x, np.zeros(3), cov), expected)


def test_xd_recovers_two_components_with_noise():
    rng = np.random.default_rng(2)
    n = 6000
    member = rng.random(n) < 0.3
    true = np.where(member[:, None], [0.4, -0.4], [1.0, -2.0])
    intrinsic = np.where(member[:, None], 0.02, 1.5)
    x = true + rng.normal(size=(n, 2)) * intrinsic
    err = rng.uniform(0.05, 0.4, (n, 2))
    S = np.zeros((n, 2, 2))
    S[:, 0, 0], S[:, 1, 1] = err[:, 0] ** 2, err[:, 1] ** 2
    x += rng.normal(size=(n, 2)) * err

    result = extreme_deconvolution(x, S, 2, min_variance=1e-6, random_state=1)
    narrow = np.argmin(result.covs[:, 0, 0])
    assert np.allclose(result.means[narrow], [0.4, -0.4], atol=0.02)
    assert np.allclose(result.means[1 - narrow], [1.0, -2.0], atol=0.15)
    assert abs(result.amplitudes[narrow] - 0.3) < 0.03
    # The deconvolved dispersion of the narrow component is well below the errors.
    assert np.sqrt(result.covs[narrow, 0, 0]) < 0.06


def test_m_step_with_zero_weights_keeps_parameters():
    x = np.zeros((4, 2))
    S = np.repeat(np.eye(2)[None], 4, axis=0)
    means = np.array([[1.0, 1.0]])
    covs = np.array([np.eye(2)])
    new_means, new_covs, amps = m_step(x, S, means, covs, np.ones((4, 1)), weights=np.zeros(4))
    assert np.allclose(new_means, means) and np.allclose(new_covs, covs)
