"""
Extreme deconvolution (Bovy, Hogg & Roweis 2011, Ann. Appl. Stat. 5, 1657).

A Gaussian mixture is fitted to data points that each carry their own
(heteroscedastic, possibly correlated) measurement covariance ``S_i``. The
mixture describes the *intrinsic* distribution: the likelihood of point ``i``
under component ``k`` is a Gaussian with covariance ``V_k + S_i``. All
operations are vectorised over the points, so the cost is linear in the
number of sources and this works comfortably for 10^5-10^6 stars.

The functions here are generic; :mod:`getgaia.membership` uses them for the
astrometric (proper motion + parallax) part of the membership model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

LOG_2PI = np.log(2.0 * np.pi)


def log_gaussian(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """
    Log of the multivariate normal density evaluated at each row of ``x``.

    Parameters
    ----------
    x : (N, d) array
    mean : (d,) array
    cov : (N, d, d) or (d, d) array
        One covariance per point (or a shared one).
    """
    x = np.atleast_2d(x)
    d = x.shape[1]
    cov = np.broadcast_to(cov, (x.shape[0], d, d))
    diff = x - mean
    chol = np.linalg.cholesky(cov)                            # (N, d, d)
    z = np.linalg.solve(chol, diff[..., None])[..., 0]        # L z = diff
    mahalanobis = np.einsum("ni,ni->n", z, z)
    log_det = 2.0 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
    return -0.5 * (mahalanobis + log_det + d * LOG_2PI)


def component_log_likelihoods(x: np.ndarray, S: np.ndarray, means: np.ndarray,
                              covs: np.ndarray) -> np.ndarray:
    """
    ``log N(x_i | mu_k, V_k + S_i)`` for every point ``i`` and component ``k``.

    Returns an ``(N, K)`` array.
    """
    return np.stack([log_gaussian(x, means[k], covs[k] + S) for k in range(len(means))], axis=1)


def m_step(x: np.ndarray, S: np.ndarray, means: np.ndarray, covs: np.ndarray,
           responsibilities: np.ndarray, weights: np.ndarray | None = None,
           min_variance: float = 0.0, fixed_means: np.ndarray | None = None,
           fixed_covs: np.ndarray | None = None):
    """
    One extreme-deconvolution M-step.

    Parameters
    ----------
    x : (N, d)
        Observed values.
    S : (N, d, d)
        Measurement covariances.
    means : (K, d), covs : (K, d, d)
        Current mixture parameters.
    responsibilities : (N, K)
        Probability that point ``i`` belongs to component ``k``.
    weights : (N,), optional
        Extra per-point weights (e.g. membership probabilities).
    min_variance
        Floor applied to the eigenvalues of the updated covariances (a
        scalar or one value per component).
    fixed_means, fixed_covs : (K,) bool, optional
        Components whose mean / covariance must not be updated.

    Returns
    -------
    means, covs, amplitudes
    """
    n_points, d = x.shape
    n_comp = len(means)
    weights = np.ones(n_points) if weights is None else weights
    new_means = means.copy()
    new_covs = covs.copy()
    amplitudes = np.empty(n_comp)
    total_weight = max(weights.sum(), 1e-300)

    for k in range(n_comp):
        V = covs[k]
        T_inv = np.linalg.inv(V + S)                                        # (N, d, d)
        diff = x - means[k]                                                 # (N, d)
        # Posterior mean and covariance of the true (noise-free) value of each
        # point given the component: Eqs. (16)-(17) of Bovy et al. (2011).
        b = means[k] + np.einsum("ij,njk,nk->ni", V, T_inv, diff)
        B = V - np.einsum("ij,njk,kl->nil", V, T_inv, V)

        w = weights * responsibilities[:, k]
        w_sum = w.sum()
        amplitudes[k] = w_sum / total_weight
        if w_sum <= 0:
            continue
        mean_k = means[k] if (fixed_means is not None and fixed_means[k]) else (w[:, None] * b).sum(0) / w_sum
        resid = mean_k - b
        cov_k = (w[:, None, None] * (resid[:, :, None] * resid[:, None, :] + B)).sum(0) / w_sum
        new_means[k] = mean_k
        if not (fixed_covs is not None and fixed_covs[k]):
            floor = min_variance[k] if np.ndim(min_variance) else min_variance
            new_covs[k] = regularise_covariance(cov_k, floor)

    amplitudes = amplitudes / amplitudes.sum() if amplitudes.sum() > 0 else np.full(n_comp, 1.0 / n_comp)
    return new_means, new_covs, amplitudes


def regularise_covariance(cov: np.ndarray, min_variance: float) -> np.ndarray:
    """Symmetrise ``cov`` and clip its eigenvalues to at least ``min_variance``."""
    cov = 0.5 * (cov + cov.T)
    if min_variance <= 0:
        return cov
    values, vectors = np.linalg.eigh(cov)
    values = np.maximum(values, min_variance)
    return (vectors * values) @ vectors.T


@dataclass
class XDResult:
    """Result of :func:`extreme_deconvolution`."""

    means: np.ndarray          # (K, d)
    covs: np.ndarray           # (K, d, d)
    amplitudes: np.ndarray     # (K,)
    responsibilities: np.ndarray  # (N, K)
    log_likelihood: float
    n_iter: int
    converged: bool

    def log_likelihoods(self, x: np.ndarray, S: np.ndarray) -> np.ndarray:
        """Log mixture density of new points ``x`` with covariances ``S``."""
        ll = component_log_likelihoods(x, S, self.means, self.covs)
        return logsumexp(ll + np.log(self.amplitudes), axis=1)


def initialise_mixture(x: np.ndarray, n_components: int, rng: np.random.Generator):
    """
    Starting point: means drawn from the data, covariances equal to the data
    covariance scaled down, equal amplitudes.
    """
    n_points, d = x.shape
    picks = rng.choice(n_points, size=n_components, replace=n_points < n_components)
    means = x[picks].astype(float)
    data_cov = np.atleast_2d(np.cov(x, rowvar=False)) + 1e-6 * np.eye(d)
    covs = np.repeat((data_cov / max(n_components, 1))[None], n_components, axis=0)
    amplitudes = np.full(n_components, 1.0 / n_components)
    return means, covs, amplitudes


def extreme_deconvolution(x: np.ndarray, S: np.ndarray, n_components: int = 1,
                          weights: np.ndarray | None = None, means_init=None, covs_init=None,
                          amplitudes_init=None, max_iter: int = 300, tol: float = 1e-6,
                          min_variance: float = 0.0, random_state: int = 0) -> XDResult:
    """
    Fit a ``n_components`` Gaussian mixture to noisy data by expectation
    maximisation (extreme deconvolution).

    Parameters
    ----------
    x : (N, d)
        Observed values.
    S : (N, d, d)
        Measurement covariance of each observation.
    n_components
        Number of Gaussian components.
    weights : (N,), optional
        Per-point weights (soft membership of the points to this mixture).
    means_init, covs_init, amplitudes_init
        Optional starting values.
    max_iter, tol
        Stop when the relative change of the log-likelihood is below ``tol``.
    min_variance
        Eigenvalue floor for the component covariances (same units as ``x``
        squared); prevents components from collapsing onto single points.
    """
    x = np.asarray(x, dtype=float)
    S = np.asarray(S, dtype=float)
    n_points, d = x.shape
    weights = np.ones(n_points) if weights is None else np.asarray(weights, dtype=float)
    rng = np.random.default_rng(random_state)

    means, covs, amplitudes = initialise_mixture(x, n_components, rng)
    if means_init is not None:
        means = np.array(means_init, dtype=float).reshape(n_components, d)
    if covs_init is not None:
        covs = np.array(covs_init, dtype=float).reshape(n_components, d, d)
    if amplitudes_init is not None:
        amplitudes = np.array(amplitudes_init, dtype=float)

    previous = -np.inf
    converged = False
    for iteration in range(1, max_iter + 1):
        log_resp = component_log_likelihoods(x, S, means, covs) + np.log(amplitudes)
        log_norm = logsumexp(log_resp, axis=1)
        responsibilities = np.exp(log_resp - log_norm[:, None])
        log_likelihood = float((weights * log_norm).sum())

        means, covs, amplitudes = m_step(x, S, means, covs, responsibilities, weights, min_variance)

        if abs(log_likelihood - previous) <= tol * max(1.0, abs(log_likelihood)):
            converged = True
            break
        previous = log_likelihood

    return XDResult(means, covs, amplitudes, responsibilities, log_likelihood, iteration, converged)
