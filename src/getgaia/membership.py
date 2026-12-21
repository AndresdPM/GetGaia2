"""
Probabilistic membership model.

Every star in the downloaded region is described as a draw from either the
*object* (the stellar system) or the *field* (everything else). Each
population has three factors:

* **Astrometry** (proper motions and, optionally, parallax): the object is a
  single Gaussian with free mean and intrinsic covariance; the field is a
  Gaussian mixture. Both are fitted by extreme deconvolution, i.e. every
  star enters with its own covariance matrix built from the Gaia errors and
  correlation coefficients (plus optional systematic floors).
* **Colour-magnitude diagram**: non-parametric densities built from the
  stars themselves, weighted by their membership probabilities, using
  per-star photometric errors as kernel widths (:class:`~getgaia.cmd.CMDDensity`).
* **Sky position**: an elliptical exponential/Plummer profile for the object
  (:class:`~getgaia.sky.SkyProfile`) and a uniform density for the field.
  Without the sky term the object density is uniform over the cone too, so
  that the position of a star carries no information.

By default the field is fitted on the stars of the control annulus and then
held fixed (``field_from_region``); otherwise it is fitted together with the
object on the whole cone.

The parameters and the membership probabilities are obtained together by
expectation maximisation. The output probability is the posterior
probability that each star belongs to the object.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import chi2

from . import xd
from .rv import deconvolve_1d, log_gaussian_1d
from .cmd import CMDDensity
from .regions import Regions
from .releases import Systematics
from .sky import SkyProfile

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration and result containers
# ---------------------------------------------------------------------------
@dataclass
class MembershipConfig:
    """
    Options of the membership model.

    Parameters
    ----------
    use_parallax
        Include the parallax in the astrometric likelihood (3-D instead of 2-D).
    use_cmd
        Include the colour-magnitude likelihood.
    use_sky
        Fit a spatial profile to the object. If false, the position of a
        star carries no information (object and field are both uniform over
        the cone), so members can be found anywhere in the field; the
        object/field regions then only define the control field.
    sky_profile
        ``"exponential"`` or ``"plummer"``.
    max_scale_fraction
        Upper bound of the profile scale radius as a fraction of the field
        radius. It prevents the object from degenerating into a uniform
        population when the field is dense and the object sparse.
    field_components
        Number of free Gaussian components describing the field astrometry.
    extragalactic_component
        Add a field component with zero proper motion and parallax (fixed)
        representing the quasars and compact galaxies of the field. Their
        astrometric signature is the same as that of a distant stellar
        system, and at high latitude they form a narrow clump that the
        object component would otherwise absorb. Its amplitude and
        dispersion are fitted; the dispersion floor is
        ``extragalactic_dispersion`` instead of ``min_field_dispersion``.
    extragalactic_dispersion
        Minimum intrinsic dispersion (mas/yr, mas) of that component.
    use_systematics
        Add the release systematic floors in quadrature to the errors.
    systematics
        Explicit floors overriding the release defaults.
    cmd_floor, cmd_pixel
        Minimum kernel width and grid step of the CMD densities (colour, magnitude).
    cmd_adaptive
        Widen the kernel of the object's CMD density with Scott's rule,
        ``sigma * N_eff^(-1/5)`` per dimension, where ``sigma`` is the
        weighted dispersion of the members in colour and magnitude and
        ``N_eff`` their effective number. With few members a fixed narrow
        kernel leaves gaps along the sequence and rejects genuine members
        that fall between the others (the leave-one-out evaluation removes
        their own contribution).
    field_from_region
        Fit the field models (astrometric mixture and CMD density) once, on
        the stars of the field region only, and keep them fixed; the
        expected number of field stars follows from the area ratio. This
        control-field approach (default) avoids the feedback between the
        membership probabilities and the field model, which makes the
        probabilities over-confident, and is faster. If false, the field
        models are refitted at every EM step on all stars weighted by
        ``1 - P`` (useful when the field region is empty or contaminated).
    min_field_dispersion
        Lower limit of the field components' dispersion (mas/yr, mas); it
        prevents a field component from collapsing onto the object.
    initial_dispersion
        Starting intrinsic dispersion of the object (mas/yr, mas).
    max_object_dispersion
        Upper limit (mas/yr, mas) of the intrinsic dispersion of the object
        component. Without it, a sparse system lets its component broaden
        into a second field component. The pipeline sets it from the
        distance of the system (``sigma_v_max / 4.74 D``); ``None`` disables it.
    min_sky_members
        Minimum number of expected members for the spatial profile to be
        refitted during the EM. When the preliminary free fit of the regions
        failed and the profile was taken from the literature (or is a
        circle), the probability-weighted refit is tried anyway with this
        many expected members and adopted if it passes the validation of the
        preliminary fit (``Regions.profile_problem``) and, when a literature
        shape exists, keeps its half-light radius within
        ``refit_max_size_ratio`` of the literature one; otherwise the fixed
        shape is kept and only its normalisation enters the fit.
    refit_max_rejections, refit_max_reversals
        The free profile is tried at every step of the EM while the shape is
        fixed. It is given up, and the fixed shape kept for the rest of the
        EM, after this many rejections in a row or after it has been adopted
        and then rejected this many times: a profile that the data do not
        constrain would otherwise be refitted up to the last iteration and
        keep the EM from converging.
    refit_max_size_ratio
        Largest ratio allowed between the half-light radius of a profile
        freed in the EM and the literature value (the preliminary fit allows
        a factor of three; a free fit on a sparse system that strays further
        than this is absorbing field stars).
significance_radii
        Semi-major axis of the aperture of the detection test, in
        half-light radii of the profile (bounded by the object region): the
        excess of stars with the object's astrometry is counted where the
        object dominates rather than over the whole region.
    pm_prior_sigma
        Width (mas/yr) of a Gaussian prior on the systemic proper motion
        centred on the guess given to :meth:`MembershipModel.fit`. It keeps
        the object component from drifting to an unrelated clump of field
        stars when the system has few members (sparse ultra-faint dwarfs,
        distant Local Group galaxies). ``None`` disables the prior; it is
        never applied without a guess.
    max_iter, tol
        EM stops when the change of the systemic astrometry (mas/yr, mas) is
        below ``tol`` and either the mean absolute change of the
        probabilities is below ``tol`` or the log-likelihood is flat
        (relative change below ``tol_loglike``).
    tol_loglike
        Relative log-likelihood tolerance of the second criterion.
    inner_iter
        Number of extreme-deconvolution iterations run on the astrometric
        parameters at every EM step (partial maximisation, accelerates the
        slow convergence of the intrinsic dispersions).
    membership_threshold
        Probability above which a star is flagged as member.
    use_rv
        Use the line-of-sight velocities (columns ``vlos``, ``vlos_error``,
        km/s) of the stars that have one. The object is a Gaussian in
        velocity (systemic velocity, intrinsic dispersion) and the field a
        broad Gaussian along the line of sight; stars without a velocity are
        evaluated without this term, so the results are identical to a run
        without velocities for them.
    rv_field_sigma, rv_field_min_sigma, rv_field_min_stars
        Default dispersion (km/s) of the field velocity distribution, its
        lower bound when it is fitted, and the number of control-annulus
        stars with velocities needed to fit it (otherwise the default is
        kept). The field distribution is never fitted on the object region,
        where an external catalogue is usually targeted at members.
    rv_min_dispersion, rv_max_dispersion
        Floor and optional cap (km/s) of the intrinsic velocity dispersion
        of the object.
    rv_min_members
        Minimum expected number of members with a velocity for the systemic
        velocity to be reported (otherwise it is NaN, as it would rest on
        no star).
    """

    use_parallax: bool = True
    use_cmd: bool = True
    use_sky: bool = True
    sky_profile: str = "exponential"
    max_scale_fraction: float = 0.15
    field_components: int = 4
    field_from_region: bool = True
    extragalactic_component: bool = True
    extragalactic_dispersion: float = 0.03
    use_systematics: bool = True
    systematics: Optional[Systematics] = None
    cmd_floor: tuple[float, float] = (0.02, 0.02)
    cmd_pixel: tuple[float, float] = (0.01, 0.02)
    cmd_adaptive: bool = True
    min_field_dispersion: float = 0.2
    initial_dispersion: float = 0.1
    pm_prior_sigma: Optional[float] = 0.5
    max_object_dispersion: Optional[float] = 1.0
    min_sky_members: float = 30.0          # refit the profile only with this many expected members
    refit_max_size_ratio: float = 1.5      # a profile freed in the EM must stay within this factor of the literature size
    refit_max_rejections: int = 20         # consecutive rejections of the free profile after which it is not tried again
    refit_max_reversals: int = 3           # times the free profile may be adopted and then rejected before it is given up
    significance_radii: float = 2.5        # aperture of the excess test, in half-light radii of the profile
    max_iter: int = 200
    tol: float = 1e-4
    tol_loglike: float = 1e-5
    inner_iter: int = 10
    membership_threshold: float = 0.5
    random_state: int = 0
    use_rv: bool = True
    rv_field_sigma: float = 100.0
    rv_field_min_sigma: float = 30.0
    rv_field_min_stars: int = 30
    rv_min_dispersion: float = 0.5
    rv_max_dispersion: Optional[float] = None
    rv_min_members: float = 3.0            # expected members with a velocity below which no systemic velocity is reported


@dataclass
class MembershipResult:
    """Output of :meth:`MembershipModel.fit`."""

    probability: np.ndarray            # posterior membership probability of each star
    member: np.ndarray                 # probability >= threshold
    labels: list[str]                  # names of the astrometric dimensions
    object_mean: np.ndarray            # systemic (pmra, pmdec[, parallax])
    object_mean_error: np.ndarray      # its statistical uncertainty
    object_mean_cov: np.ndarray        # full statistical covariance of the mean
    object_cov: np.ndarray             # intrinsic covariance of the object
    field_means: np.ndarray
    field_covs: np.ndarray
    field_amplitudes: np.ndarray
    sky: Optional[SkyProfile]
    n_members_expected: float          # sum of the probabilities
    n_field_expected: float = np.nan   # members the model would select among field stars inside the test aperture
    significance: float = np.nan       # excess of the members found in the aperture over that prediction, in sigma
    n_field_members_expected: float = np.nan   # field stars expected above the threshold inside the aperture
    log_likelihood: list[float] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False
    # Per-star log likelihood ratios (object / field) of each term, useful
    # to understand why a star is accepted or rejected.
    log_ratio_astrometry: Optional[np.ndarray] = None
    log_ratio_cmd: Optional[np.ndarray] = None
    log_ratio_sky: Optional[np.ndarray] = None
    log_ratio_rv: Optional[np.ndarray] = None
    # Line-of-sight velocity (km/s), when velocities were available.
    rv_systemic: float = np.nan
    rv_systemic_error: float = np.nan
    rv_dispersion: float = np.nan
    rv_dispersion_error: float = np.nan   # from the Fisher information of the variance
    # How the spatial profile reported in ``sky`` was obtained: "fit" (free preliminary fit, refitted in the EM),
    # "em-fit" (free fit recovered in the EM after a failed preliminary fit), or the fixed shape kept
    # ("literature", "fixed-centre", "circle").
    sky_source: str = "fit"
    rv_field_mean: float = np.nan
    rv_field_sigma: float = np.nan
    n_rv: int = 0                      # stars with a velocity in the fit
    n_rv_members_expected: float = np.nan   # sum of the probabilities of those stars

    @property
    def object_dispersion(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diagonal(self.object_cov), 0, None))

    def summary(self) -> dict:
        """Flat dictionary with the main numbers (JSON friendly)."""
        out = {
            "n_members": int(self.member.sum()),
            "n_members_expected": float(self.n_members_expected),
            "n_field_in_aperture_expected": float(self.n_field_expected),
            "n_field_members_expected": float(self.n_field_members_expected),
            "detection_significance": float(self.significance),
            "em_converged": bool(self.converged),
            "em_iterations": int(self.n_iter),
        }
        for i, name in enumerate(self.labels):
            out[f"{name}_systemic"] = float(self.object_mean[i])
            out[f"{name}_systemic_error_statistical"] = float(self.object_mean_error[i])
            out[f"{name}_intrinsic_dispersion"] = float(self.object_dispersion[i])
        if self.sky is not None:
            out.update({f"profile_{k}": v for k, v in self.sky.to_dict().items()})
            out["profile_source"] = self.sky_source
        if self.n_rv > 0:
            out.update({"vlos_systemic": float(self.rv_systemic),
                        "vlos_systemic_error_statistical": float(self.rv_systemic_error),
                        "vlos_intrinsic_dispersion": float(self.rv_dispersion),
                        "vlos_intrinsic_dispersion_error": float(self.rv_dispersion_error),
                        "vlos_field_mean": float(self.rv_field_mean),
                        "vlos_field_dispersion": float(self.rv_field_sigma),
                        "n_vlos_fitted": int(self.n_rv),
                        "n_vlos_members_expected": float(self.n_rv_members_expected)})
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def astrometric_covariances(table: pd.DataFrame, use_parallax: bool = True,
                            systematics: Optional[Systematics] = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Build the data vector ``x`` (N, d) and the covariance matrices ``S``
    (N, d, d) of the proper motions (and parallax) from the Gaia errors and
    correlation coefficients. Systematic floors are added in quadrature to
    the diagonal.
    """
    labels = ["pmra", "pmdec"] + (["parallax"] if use_parallax else [])
    x = table[labels].to_numpy(dtype=float)
    errors = table[[f"{name}_error" for name in labels]].to_numpy(dtype=float)
    n, d = x.shape

    corr = np.zeros((n, d, d))
    corr[:, 0, 1] = corr[:, 1, 0] = table["pmra_pmdec_corr"].to_numpy(dtype=float)
    if use_parallax:
        corr[:, 0, 2] = corr[:, 2, 0] = table["parallax_pmra_corr"].to_numpy(dtype=float)
        corr[:, 1, 2] = corr[:, 2, 1] = table["parallax_pmdec_corr"].to_numpy(dtype=float)
    corr = np.nan_to_num(corr)
    S = corr * errors[:, :, None] * errors[:, None, :]
    idx = np.arange(d)
    S[:, idx, idx] = errors ** 2
    if systematics is not None:
        floors = np.array([getattr(systematics, name) for name in labels], dtype=float)
        S[:, idx, idx] += floors ** 2
    return x, S, labels


def adaptive_floor(color, mag, weights, floor: tuple[float, float]) -> tuple[float, float]:
    """
    Scott's-rule kernel width for a weighted sample, never below ``floor``:
    ``sigma * N_eff^(-1/5)`` in colour and magnitude.
    """
    w = np.nan_to_num(np.asarray(weights, dtype=float))
    ok = w > 0
    total = w[ok].sum()
    if total <= 0:
        return floor
    n_eff = total ** 2 / (w[ok] ** 2).sum()
    out = []
    for values, base in ((color, floor[0]), (mag, floor[1])):
        v = np.asarray(values, dtype=float)[ok]
        mean = (w[ok] * v).sum() / total
        sigma = np.sqrt((w[ok] * (v - mean) ** 2).sum() / total)
        out.append(max(base, sigma * n_eff ** (-0.2)))
    return out[0], out[1]


def cap_covariance(cov: np.ndarray, max_variance: float) -> np.ndarray:
    """Clip the eigenvalues of ``cov`` to at most ``max_variance``."""
    values, vectors = np.linalg.eigh(0.5 * (cov + cov.T))
    values = np.minimum(values, max_variance)
    return (vectors * values) @ vectors.T


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class MembershipModel:
    """
    Object/field mixture model fitted by expectation maximisation.

    Parameters
    ----------
    config
        :class:`MembershipConfig` options.
    release_systematics
        Systematic floors of the data release (used when
        ``config.use_systematics`` is true and ``config.systematics`` is not set).
    """

    def __init__(self, config: Optional[MembershipConfig] = None,
                 release_systematics: Optional[Systematics] = None):
        self.config = config or MembershipConfig()
        if not self.config.use_systematics:
            self.systematics = None
        elif self.config.systematics is not None:
            self.systematics = self.config.systematics
        else:
            self.systematics = release_systematics
            if release_systematics is None:
                log.warning("Systematic floors requested but unknown for this release; none applied.")

    # ------------------------------------------------------------------
    def fit(self, table: pd.DataFrame, regions: Regions,
            pm_guess: Optional[tuple[float, float]] = None,
            parallax_guess: float = 0.0, rv_guess: Optional[float] = None,
            rv_field_mean: Optional[float] = None) -> MembershipResult:
        """
        Fit the model to ``table`` and return the membership probabilities.

        Parameters
        ----------
        table
            Stars in the whole downloaded region. Needs tangent-plane
            coordinates ``x``, ``y`` (deg), astrometry with errors and
            correlations, ``gmag``, ``bp_rp`` and their errors.
        regions
            Object/field split of the cone (:class:`~getgaia.regions.Regions`).
            The field mixture is initialised on the field region; without
            the sky term the object is confined to the object region. If
            the regions carry a preliminary profile, the sky term starts
            from it.
        pm_guess
            Initial systemic proper motion ``(pmra, pmdec)``; if ``None`` the
            median of the stars inside the search radius is used.
        parallax_guess
            Initial systemic parallax (mas).
        rv_guess, rv_field_mean
            Initial systemic line-of-sight velocity and centre of the field
            velocity distribution (km/s), used when the table has velocities.
            Initial parallax of the object (mas).
        """
        cfg = self.config
        n = len(table)
        if n < 10:
            raise ValueError("Too few stars to fit the membership model.")

        # --- Astrometry -------------------------------------------------
        x, S, labels = astrometric_covariances(table, cfg.use_parallax, self.systematics)
        d = x.shape[1]

        # --- Geometry ---------------------------------------------------
        px = table["x"].to_numpy(dtype=float)
        py = table["y"].to_numpy(dtype=float)
        inner = regions.object_mask(px, py)
        field_radius = regions.field_radius

        # --- Photometry -------------------------------------------------
        color, mag, color_err, mag_err, has_cmd = self._photometry(table)
        cmd_floor = cfg.cmd_floor
        if self.systematics is not None:
            cmd_floor = (np.hypot(cmd_floor[0], self.systematics.bp_rp), np.hypot(cmd_floor[1], self.systematics.gmag))
        if cfg.use_cmd and has_cmd.any():
            color_range = (np.nanmin(color[has_cmd]) - 0.5, np.nanmax(color[has_cmd]) + 0.5)
            mag_range = (np.nanmin(mag[has_cmd]) - 0.5, np.nanmax(mag[has_cmd]) + 0.5)
            kde_object = CMDDensity(color_range, mag_range, cfg.cmd_pixel, cmd_floor)
            kde_field = CMDDensity(color_range, mag_range, cfg.cmd_pixel, cmd_floor)
        else:
            kde_object = kde_field = None

        # --- Initialisation --------------------------------------------
        min_var = cfg.min_field_dispersion ** 2
        outer = ~inner
        field_sample = outer if outer.sum() >= 10 * cfg.field_components else np.ones(n, dtype=bool)
        if not outer.any():
            log.warning("No control annulus (field_radius == search_radius); the field is initialised on all stars.")
        log.info("Initialising the field mixture (%d components) on %d stars...",
                 cfg.field_components, field_sample.sum())
        field_init = xd.extreme_deconvolution(x[field_sample], S[field_sample], cfg.field_components,
                                              max_iter=200, tol=1e-5, min_variance=min_var,
                                              random_state=cfg.random_state)
        field_means, field_covs, field_amps = field_init.means, field_init.covs, field_init.amplitudes
        fixed_means = np.zeros(len(field_means), dtype=bool)
        field_floors = np.full(len(field_means), min_var)
        if cfg.extragalactic_component:
            # Zero proper motion and parallax (fixed mean): quasars and galaxies.
            field_means = np.vstack([field_means, np.zeros(d)])
            field_covs = np.concatenate([field_covs, (cfg.extragalactic_dispersion ** 2 * np.eye(d))[None]])
            field_amps = np.append(field_amps * 0.95, 0.05)
            fixed_means = np.append(fixed_means, True)
            field_floors = np.append(field_floors, cfg.extragalactic_dispersion ** 2)

        if cfg.field_from_region and outer.any():
            # Control-field approach: refine the field mixture (including the
            # extragalactic component) on the annulus stars and freeze it.
            for _ in range(50):
                terms = xd.component_log_likelihoods(x[outer], S[outer], field_means, field_covs) + np.log(field_amps)
                resp = np.exp(terms - logsumexp(terms, axis=1)[:, None])
                field_means, field_covs, field_amps = xd.m_step(
                    x[outer], S[outer], field_means, field_covs, resp, min_variance=field_floors,
                    fixed_means=fixed_means)
            field_scale = regions.area_total / max(regions.area_field, 1e-12)
            n_field_fixed = outer.sum() * field_scale

        # --- Line-of-sight velocities (present for a fraction of the stars) ---
        rv_state = None
        if cfg.use_rv and "vlos" in table:
            v_los = table["vlos"].to_numpy(dtype=float)
            v_err = table["vlos_error"].to_numpy(dtype=float) if "vlos_error" in table else np.zeros(n)
            has_rv = np.isfinite(v_los) & np.isfinite(v_err)
            if has_rv.any():
                v_los = np.where(has_rv, v_los, 0.0)
                v_err = np.where(has_rv, v_err, 1.0)
                # Field: the Milky Way along the line of sight. Default broad
                # Gaussian, refined on the control-annulus stars with a
                # velocity when there are enough; never on the object region.
                in_annulus = has_rv & outer
                f_mean = rv_field_mean if rv_field_mean is not None else (float(np.median(v_los[in_annulus])) if in_annulus.any() else 0.0)
                f_var, field_fitted = cfg.rv_field_sigma ** 2, False
                if in_annulus.sum() >= cfg.rv_field_min_stars:
                    f_mean, f_var = deconvolve_1d(v_los[in_annulus], v_err[in_annulus], np.ones(in_annulus.sum()),
                                                  f_mean, f_var, min_var=cfg.rv_field_min_sigma ** 2)
                    field_fitted = True
                in_object = has_rv & inner
                o_var = 10.0 ** 2
                if rv_guess is not None:
                    o_mean = float(rv_guess)
                else:
                    # No literature velocity: start from the stars of the object region that share the
                    # proper-motion guess, if there are enough, else from the whole object region, with
                    # a broad initial dispersion so that the first M-step can move the mean to the
                    # system (a tight start at the field velocity would exclude a fast system outright).
                    o_var = max(o_var, f_var)
                    sel = in_object
                    if pm_guess is not None:
                        from .regions import preselect_proper_motion
                        sel = in_object & preselect_proper_motion(table, pm_guess)
                        if sel.sum() < 3:
                            sel = in_object
                    o_mean = float(np.median(v_los[sel])) if sel.any() else f_mean
                rv_state = {"mean": o_mean, "var": o_var, "field_mean": f_mean, "field_var": f_var,
                            "field_fitted": field_fitted}
                log.info("Line-of-sight velocities for %d stars (%d in the control annulus): field %.1f +- %.1f km/s (%s), "
                         "object initial %.1f km/s.", has_rv.sum(), in_annulus.sum(), f_mean, np.sqrt(f_var),
                         "fitted" if field_fitted else "default", o_mean)
        rv_data = (v_los, v_err, has_rv) if rv_state is not None else None

        if pm_guess is not None:
            object_mean = np.array(list(pm_guess) + ([parallax_guess] if cfg.use_parallax else []), dtype=float)
        else:
            object_mean = np.median(x[inner], axis=0) if inner.any() else np.median(x, axis=0)
        object_cov = np.eye(d) * cfg.initial_dispersion ** 2
        log.info("Initial object astrometry: %s", dict(zip(labels, np.round(object_mean, 3))))

        # Initial probabilities: stars inside the object region, with more
        # weight for those compatible with the proper-motion guess, so that
        # the first maximisation steps start from the system rather than
        # from the whole inner population.
        # Gaussian prior on the systemic proper motion: a pseudo-observation
        # at the guess with covariance pm_prior_sigma^2 (parallax left free),
        # appended to the data of the object's M-step only.
        x_prior, S_prior, prior_weight = x, S, np.zeros(0)
        if pm_guess is not None and cfg.pm_prior_sigma is not None:
            pseudo = np.array(list(pm_guess) + ([parallax_guess] if cfg.use_parallax else []), dtype=float)
            pseudo_cov = np.eye(d) * cfg.pm_prior_sigma ** 2
            if cfg.use_parallax:
                pseudo_cov[2, 2] = 1e6     # no constraint on the parallax
            x_prior = np.vstack([x, pseudo])
            S_prior = np.concatenate([S, pseudo_cov[None]])
            prior_weight = np.ones(1)

        probability = np.where(inner, 0.5, 0.0)
        if pm_guess is not None:
            from .regions import preselect_proper_motion
            compatible = preselect_proper_motion(table, pm_guess)
            probability = np.where(inner, np.where(compatible, 0.9, 0.1), 0.0)
        sky = None
        if cfg.use_sky:
            if regions.profile is not None and regions.profile.kind == cfg.sky_profile:
                sky = regions.profile.copy()        # warm start from the preliminary fit
            else:
                sky = SkyProfile(kind=cfg.sky_profile, region_radius=field_radius,
                                 scale=0.3 * regions.inner_radius)
            sky.max_scale_fraction = cfg.max_scale_fraction
        # Origin of the profile, and the fixed shape to fall back on when a refit is rejected.
        sky_source = regions.source if sky is not None else "disabled"
        fixed_sky = sky.copy() if (sky is not None and regions.source != "fit") else None

        # The fitted state lives in this dictionary (also used by predict()).
        self.state_ = {
            "labels": labels, "regions": regions,
            "kde_object": kde_object, "kde_field": kde_field,
            "sky": sky if (sky is not None and sky.fitted) else None,
            "rv": rv_state,
        }

        # --- EM iterations ---------------------------------------------
        history: list[float] = []
        previous_mean = object_mean.copy()
        converged = False
        iteration = 0
        # The free profile is tried at every step while the shape is fixed (see below). In a system that the data
        # do not constrain it is rejected again and again, or adopted and rejected in turn, which keeps the EM
        # from converging and costs one fit per step up to the last iteration. It is given up after
        # ``refit_max_rejections`` rejections in a row or ``refit_max_reversals`` adoptions followed by a rejection.
        free_rejections, free_reversals, free_given_up = 0, 0, False
        for iteration in range(1, cfg.max_iter + 1):
            # Maximisation: CMD densities and sky profile from current weights.
            if kde_object is not None:
                if cfg.cmd_adaptive:
                    kde_object.floor = adaptive_floor(color, mag, probability * has_cmd, cmd_floor)
                kde_object.fit(color, mag, color_err, mag_err, weights=probability * has_cmd)
                if cfg.field_from_region and outer.any():
                    if iteration == 1:
                        kde_field.fit(color, mag, color_err, mag_err, weights=outer * has_cmd)
                else:
                    kde_field.fit(color, mag, color_err, mag_err, weights=(1.0 - probability) * has_cmd)
            if sky is not None and iteration > 1:
                if probability.sum() >= cfg.min_sky_members:
                    if regions.source == "fit":
                        sky.fit(px, py, weights=probability)
                    elif free_given_up:
                        sky, sky_source = fixed_sky.copy(), regions.source
                    else:
                        # The preliminary free fit failed and the profile was taken from the literature (or is a
                        # circle). The probability-weighted fit is far better conditioned than the one on the
                        # pre-selected stars, so the free profile is tried again at every step and adopted
                        # while it passes the same validation; otherwise the fixed shape is kept.
                        trial = (sky if sky_source == "em-fit" else fixed_sky).copy()
                        trial.fit(px, py, weights=probability)
                        problem = regions.profile_problem(trial)
                        if problem is None and regions.literature_shape is not None:
                            ratio = trial.half_light_radius / max(float(regions.literature_shape[0]), 1e-6)
                            if ratio > cfg.refit_max_size_ratio or ratio < 1.0 / cfg.refit_max_size_ratio:
                                problem = (f"half-light radius {trial.half_light_radius:.3f} deg vs "
                                           f"{float(regions.literature_shape[0]):.3f} deg in the literature "
                                           f"(refit limit x{cfg.refit_max_size_ratio:g})")
                        if problem is None:
                            if sky_source != "em-fit":
                                log.info("Spatial profile freed in the EM (%.0f expected members): r_h %.3f deg, "
                                         "e %.2f, PA %.0f deg.", probability.sum(), trial.half_light_radius,
                                         trial.ellipticity, trial.position_angle)
                            sky, sky_source = trial, "em-fit"
                            free_rejections = 0
                        else:
                            free_rejections += 1
                            if sky_source == "em-fit":
                                free_reversals += 1
                                log.info("Free spatial profile rejected in the EM (%s): back to the %s shape.",
                                         problem, regions.source)
                            elif iteration == 2:
                                log.info("Spatial profile kept fixed (%s shape, %.0f expected members): "
                                         "free fit rejected (%s).", regions.source, probability.sum(), problem)
                            sky, sky_source = fixed_sky.copy(), regions.source
                            if free_rejections >= cfg.refit_max_rejections or free_reversals >= cfg.refit_max_reversals:
                                free_given_up = True
                                log.info("Free spatial profile given up after %d rejections in a row and %d adoptions "
                                         "followed by a rejection: the %s shape is kept for the rest of the EM.",
                                         free_rejections, free_reversals, regions.source)
                else:
                    if sky_source == "em-fit":        # too few expected members now: back to the fixed shape
                        sky, sky_source = fixed_sky.copy(), regions.source
                    if iteration == 2:
                        log.info("Spatial profile kept fixed (%s shape, %.0f expected members).",
                                 regions.source, probability.sum())
                self.state_["sky"] = sky
            n_field_now = n_field_fixed if (cfg.field_from_region and outer.any()) else n - probability.sum()
            self.state_.update(object_mean=object_mean, object_cov=object_cov, field_means=field_means,
                               field_covs=field_covs, field_amps=field_amps,
                               n_object=probability.sum(), n_field=n_field_now)

            # Expectation: log likelihood of every star under each population.
            field_loo = outer.astype(float) if (cfg.field_from_region and outer.any()) else 1.0 - probability
            terms = self._log_terms(x, S, color, mag, color_err, mag_err, has_cmd, px, py,
                                    loo_weights=(probability, field_loo), rv=rv_data)
            log_object = (np.log(max(self.state_["n_object"], 1e-12)) + terms["sky_object"] + terms["astro_object"]
                          + terms["cmd_object"] + terms["rv_object"])
            log_field = (np.log(max(self.state_["n_field"], 1e-12)) + terms["sky_field"] + terms["astro_field"]
                         + terms["cmd_field"] + terms["rv_field"])
            log_total = np.logaddexp(log_object, log_field)
            new_probability = np.exp(log_object - log_total)
            history.append(float(log_total.sum() - n))
            field_resp = terms["field_resp"]

            # Maximisation: astrometric parameters from the new responsibilities.
            # A few inner extreme-deconvolution iterations with the
            # probabilities held fixed (generalised EM).
            for _ in range(cfg.inner_iter):
                object_mean, object_cov, _ = xd.m_step(
                    x_prior, S_prior, object_mean[None], object_cov[None], np.ones((len(x_prior), 1)),
                    weights=np.append(new_probability, prior_weight), min_variance=1e-8)
                object_mean, object_cov = object_mean[0], object_cov[0]
                if cfg.max_object_dispersion is not None:
                    object_cov = cap_covariance(object_cov, cfg.max_object_dispersion ** 2)
                if not (cfg.field_from_region and outer.any()):
                    field_means, field_covs, field_amps = xd.m_step(
                        x, S, field_means, field_covs, field_resp, weights=1.0 - new_probability,
                        min_variance=field_floors, fixed_means=fixed_means)
                    field_terms = xd.component_log_likelihoods(x, S, field_means, field_covs) + np.log(field_amps)
                    field_resp = np.exp(field_terms - logsumexp(field_terms, axis=1)[:, None])

            if rv_state is not None:
                rv_state["mean"], rv_state["var"] = deconvolve_1d(
                    v_los, v_err, new_probability * has_rv, rv_state["mean"], rv_state["var"],
                    min_var=cfg.rv_min_dispersion ** 2,
                    max_var=None if cfg.rv_max_dispersion is None else cfg.rv_max_dispersion ** 2, n_iter=5)

            change = np.abs(new_probability - probability).mean()
            shift = np.abs(object_mean - previous_mean).max()
            probability, previous_mean = new_probability, object_mean.copy()
            log.debug("Iteration %d: logL=%.3f, <|dp|>=%.2e, |dmean|=%.2e, N_obj=%.1f, mean=%s", iteration,
                      history[-1], change, shift, probability.sum(), np.round(object_mean, 4))
            flat = abs(history[-1] - history[-2]) < cfg.tol_loglike * max(1.0, abs(history[-1])) if iteration > 1 else False
            if iteration > 2 and shift < cfg.tol and (change < cfg.tol or flat):
                converged = True
                break

        self.state_.update(object_mean=object_mean, object_cov=object_cov, field_means=field_means,
                           field_covs=field_covs, field_amps=field_amps,
                           n_object=probability.sum(),
                           n_field=n_field_fixed if (cfg.field_from_region and outer.any()) else n - probability.sum())
        if not converged:
            log.warning("Membership EM did not converge in %d iterations.", cfg.max_iter)
        log.info("Membership EM: %d iterations, %.1f expected members, systemic %s",
                 iteration, probability.sum(), dict(zip(labels, np.round(object_mean, 4))))

        # Detection significance: an excess test independent of the EM
        # assignment. Count the stars inside the object region whose
        # astrometry lies within the 3-sigma ellipse of the object component,
        # and compare with the number predicted there by the control annulus
        # (same astrometric cut, scaled by the area ratio).
        maha = np.einsum("ni,nij,nj->n", x - object_mean, np.linalg.inv(object_cov + S), x - object_mean)
        within = maha < chi2.isf(0.0027, d)
        # Aperture: where the object dominates (a few half-light radii of
        # the profile), never beyond the object region.
        aperture_radius = regions.inner_radius
        aperture_area = regions.area_object
        if regions.profile is not None and cfg.significance_radii is not None:
            candidate = cfg.significance_radii * regions.profile.half_light_radius
            if candidate < regions.inner_radius:
                aperture_radius = candidate
                aperture_area = regions.profile.area_inside(candidate)
        aperture = inner & (regions.radius(px, py) <= aperture_radius)
        # The members found inside the aperture are compared with the number
        # the model would find among the control-annulus stars, had they
        # been inside the aperture (same astrometric and CMD likelihoods,
        # the spatial ratio of the aperture, scaled by the area ratio). This
        # uses the full likelihood rather than a cut and estimates the
        # contamination with the same model that selects the members.
        n_look = float(probability[aperture].sum())
        if outer.any() and regions.area_field > 0:
            with np.errstate(divide="ignore"):
                log_prior = np.log(max(self.state_["n_object"], 1e-12)) - np.log(max(self.state_["n_field"], 1e-12))
                mass_fraction = 0.9 if aperture_radius < regions.inner_radius else 1.0
                sky_ratio = np.log(mass_fraction * regions.area_total / max(aperture_area, 1e-12))
                logit = (log_prior + sky_ratio + terms["astro_object"] - terms["astro_field"]
                         + terms["cmd_object"] - terms["cmd_field"] + terms["rv_object"] - terms["rv_field"])
                would_be = 1.0 / (1.0 + np.exp(-np.clip(logit[outer], -50, 50)))
            n_pred = float(would_be.sum()) * aperture_area / regions.area_field
            n_hard = float((outer & within).sum()) * aperture_area / regions.area_field
            n_pred_members = float((would_be >= cfg.membership_threshold).sum()) * aperture_area / regions.area_field
        else:
            n_pred = float((1.0 - probability)[aperture & within].sum())
            n_hard = n_pred
            n_pred_members = n_pred
        significance = (n_look - n_pred) / np.sqrt(n_pred + 1.0)
        n_field_look = n_pred
        log.info("Detection test within %.3f deg: %.1f members, %.2f expected from the field (%.0f stars share the "
                 "object's astrometry, %.1f expected); significance %.1f. Field stars expected above the threshold: %.2f.",
                 aperture_radius, n_look, n_pred, float((aperture & within).sum()), n_hard, significance, n_pred_members)
        if significance < 3.0:
            log.warning("Low detection significance (%.1f): %d stars share the object's astrometry in its "
                        "region, %.0f expected from the field. The members are not reliable.",
                        significance, round(n_look), n_pred)

        # Statistical uncertainty of the systemic motion: inverse Fisher
        # information of the mean, sum_i p_i (V + S_i)^-1.
        information = np.einsum("n,nij->ij", probability, np.linalg.inv(object_cov + S))
        try:
            mean_cov = np.linalg.inv(information)
        except np.linalg.LinAlgError:   # no star with a non-zero probability
            log.warning("No members found: the systemic motion is undetermined.")
            mean_cov = np.full((d, d), np.nan)
        mean_error = np.sqrt(np.diagonal(mean_cov))

        # Line-of-sight velocity: inverse Fisher information of the mean.
        rv_out = {}
        if rv_state is not None:
            w_rv = probability * has_rv
            info_rv = float((w_rv / (rv_state["var"] + v_err ** 2)).sum())
            # Statistical error of the intrinsic dispersion: Fisher information of the variance,
            # sum_i p_i / (2 (sigma_v^2 + e_i^2)^2), propagated to sigma_v.
            info_var = float((w_rv / (2.0 * (rv_state["var"] + v_err ** 2) ** 2)).sum())
            sigma_rv = float(np.sqrt(rv_state["var"]))
            sigma_rv_error = (1.0 / np.sqrt(info_var) / (2.0 * sigma_rv)) if info_var > 0 and sigma_rv > 0 else np.nan
            rv_out = dict(rv_systemic=rv_state["mean"], rv_systemic_error=(1.0 / np.sqrt(info_rv) if info_rv > 0 else np.nan),
                          rv_dispersion=sigma_rv, rv_dispersion_error=sigma_rv_error, rv_field_mean=rv_state["field_mean"],
                          rv_field_sigma=float(np.sqrt(rv_state["field_var"])), n_rv=int(has_rv.sum()),
                          n_rv_members_expected=float(w_rv.sum()), log_ratio_rv=terms["rv_object"] - terms["rv_field"])
            if w_rv.sum() < cfg.rv_min_members:
                # Fewer than a few members with a velocity: the velocity component stays on its
                # initial value and is not a measurement.
                rv_out.update(rv_systemic=np.nan, rv_systemic_error=np.nan, rv_dispersion=np.nan, rv_dispersion_error=np.nan)
                log.info("Only %.1f expected members with a velocity (of %d stars): no systemic velocity reported.",
                         w_rv.sum(), int(has_rv.sum()))
            else:
                log.info("Systemic line-of-sight velocity %.2f +- %.2f km/s, intrinsic dispersion %.2f +- %.2f km/s "
                         "(%.1f expected members with a velocity).", rv_out["rv_systemic"], rv_out["rv_systemic_error"],
                         rv_out["rv_dispersion"], rv_out["rv_dispersion_error"], rv_out["n_rv_members_expected"])

        return MembershipResult(
            probability=probability,
            member=probability >= cfg.membership_threshold,
            labels=labels,
            object_mean=object_mean,
            object_mean_error=mean_error,
            object_mean_cov=mean_cov,
            object_cov=object_cov,
            field_means=field_means,
            field_covs=field_covs,
            field_amplitudes=field_amps,
            sky=sky,
            sky_source=sky_source,
            n_members_expected=float(probability.sum()),
            n_field_expected=n_field_look,
            n_field_members_expected=n_pred_members,
            significance=float(significance),
            log_likelihood=history,
            n_iter=iteration,
            converged=converged,
            log_ratio_astrometry=terms["astro_object"] - terms["astro_field"],
            log_ratio_cmd=terms["cmd_object"] - terms["cmd_field"],
            log_ratio_sky=terms["sky_object"] - terms["sky_field"],
            **rv_out,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _photometry(table: pd.DataFrame):
        """Colour, magnitude, their errors and a validity mask."""
        n = len(table)
        color = table["bp_rp"].to_numpy(dtype=float)
        mag = table["gmag"].to_numpy(dtype=float)
        color_err = table["bp_rp_error"].to_numpy(dtype=float) if "bp_rp_error" in table else np.zeros(n)
        mag_err = table["gmag_error"].to_numpy(dtype=float) if "gmag_error" in table else np.zeros(n)
        has_cmd = np.isfinite(color) & np.isfinite(mag)
        return color, mag, color_err, mag_err, has_cmd

    def _log_terms(self, x, S, color, mag, color_err, mag_err, has_cmd, px, py, loo_weights=None, rv=None) -> dict:
        """
        Log-likelihood of every star under the object and the field for the
        three terms, using the current fitted state. ``loo_weights`` are the
        (object, field) weights the same stars had when the CMD densities
        were built (leave-one-out correction); ``None`` for new stars.
        """
        st = self.state_
        n = len(x)
        out = {}
        out["astro_object"] = xd.log_gaussian(x, st["object_mean"], st["object_cov"] + S)
        field_terms = xd.component_log_likelihoods(x, S, st["field_means"], st["field_covs"]) + np.log(st["field_amps"])
        out["astro_field"] = logsumexp(field_terms, axis=1)
        out["field_resp"] = np.exp(field_terms - out["astro_field"][:, None])

        if st["kde_object"] is not None and st["kde_object"].grid is not None:
            w_obj = None if loo_weights is None else loo_weights[0] * has_cmd
            w_field = None if loo_weights is None else loo_weights[1] * has_cmd
            dens_object = st["kde_object"].evaluate(color, mag, color_err, mag_err, fit_weights=w_obj)
            dens_field = st["kde_field"].evaluate(color, mag, color_err, mag_err, fit_weights=w_field)
            out["cmd_object"] = np.where(has_cmd, np.log(np.where(has_cmd, dens_object, 1.0)), 0.0)
            out["cmd_field"] = np.where(has_cmd, np.log(np.where(has_cmd, dens_field, 1.0)), 0.0)
        else:
            out["cmd_object"] = out["cmd_field"] = np.zeros(n)

        regions = st["regions"]
        if st["sky"] is not None:
            out["sky_object"] = st["sky"].log_pdf(px, py)
        else:
            # Spatial term disabled: the object density is uniform over the
            # whole cone, like the field's, so that the position of a star
            # carries no information and members can be found anywhere
            # (e.g. extended, low-surface-brightness structures around the
            # system). The regions then only define the control field.
            out["sky_object"] = np.full(n, -np.log(regions.area_total))
        out["sky_field"] = np.full(n, -np.log(regions.area_total))

        rvs = st.get("rv")
        if rvs is not None and rv is not None:
            v, ve, has = rv
            out["rv_object"] = np.where(has, log_gaussian_1d(v, ve, rvs["mean"], rvs["var"]), 0.0)
            out["rv_field"] = np.where(has, log_gaussian_1d(v, ve, rvs["field_mean"], rvs["field_var"]), 0.0)
        else:
            out["rv_object"] = out["rv_field"] = np.zeros(n)
        return out

    def predict(self, table: pd.DataFrame) -> dict[str, np.ndarray]:
        """
        Membership probability of stars that were not used in the fit (for
        instance stars failing the quality cuts), under the fitted model.

        Returns a dictionary with ``probability`` and the three
        ``log_ratio_*`` arrays (object over field).
        """
        if not hasattr(self, "state_"):
            raise RuntimeError("Call fit() before predict().")
        st = self.state_
        x, S, _ = astrometric_covariances(table, self.config.use_parallax, self.systematics)
        color, mag, color_err, mag_err, has_cmd = self._photometry(table)
        px = table["x"].to_numpy(dtype=float)
        py = table["y"].to_numpy(dtype=float)
        rv = None
        if st.get("rv") is not None and "vlos" in table:
            v = table["vlos"].to_numpy(dtype=float)
            ve = table["vlos_error"].to_numpy(dtype=float) if "vlos_error" in table else np.zeros(len(table))
            has = np.isfinite(v) & np.isfinite(ve)
            rv = (np.where(has, v, 0.0), np.where(has, ve, 1.0), has)
        terms = self._log_terms(x, S, color, mag, color_err, mag_err, has_cmd, px, py, rv=rv)
        log_object = (np.log(max(st["n_object"], 1e-12)) + terms["sky_object"] + terms["astro_object"]
                      + terms["cmd_object"] + terms["rv_object"])
        log_field = (np.log(max(st["n_field"], 1e-12)) + terms["sky_field"] + terms["astro_field"]
                     + terms["cmd_field"] + terms["rv_field"])
        return {
            "probability": np.exp(log_object - np.logaddexp(log_object, log_field)),
            "log_ratio_astrometry": terms["astro_object"] - terms["astro_field"],
            "log_ratio_cmd": terms["cmd_object"] - terms["cmd_field"],
            "log_ratio_sky": terms["sky_object"] - terms["sky_field"],
            "log_ratio_rv": terms["rv_object"] - terms["rv_field"],
        }
