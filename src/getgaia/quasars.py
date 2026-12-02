"""
Local astrometric systematics from background quasars.

Quasars have no measurable proper motion or parallax, so their Gaia
astrometry in the field directly samples the local systematic errors: the
mean offset of the reference frame and the small-scale scatter that is not
included in the catalogue errors. Both are estimated with a one-component
extreme deconvolution (the quasars' errors and correlations are taken into
account), with iterative clipping of outliers (misclassified sources, bad
solutions).

Two estimators are provided. :func:`estimate_quasar_systematics` fits the
quasars of the cone with a single Gaussian: the mean is the frame offset and
the deconvolved covariance the scatter. :func:`systematic_field` goes one
step further and interpolates the quasar astrometry to the footprint of the
stellar system with a Gaussian process whose prior is the angular
covariance function of the release (Lindegren et al. 2021a): the posterior
mean is the local offset of the frame, and the posterior covariance the
systematic uncertainty that the quasars leave, which tends to the all-sky
floor when no quasar is close to the system. The small-scale scatter is
taken from the prior, because it cannot be measured with the few hundred
faint quasars of a field.

The resulting systematic covariance can be added to the statistical
covariance of the systemic motion of the object, and the offset can
optionally be removed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence, Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .archive import ConeRegion, cache_key, healpix_ranges, ranges_adql, run_query
from .membership import astrometric_covariances
from .releases import AngularCovariance, GaiaRelease, get_release
from . import xd

log = logging.getLogger(__name__)


QUASAR_PAGE = 20_000        # rows per query: without TOP the synchronous interface returns 2000 rows at most


def build_quasar_query(release: GaiaRelease | str, region: ConeRegion, max_gmag: Optional[float] = 21.0,
                       ranges: Sequence[tuple[int, int]] | None = None, top: Optional[int] = None,
                       after: Optional[int] = None) -> str:
    """
    ADQL query returning the Gaia astrometry of the quasars in ``region``.
    ``ranges`` are optional ``source_id`` intervals (see
    :func:`getgaia.archive.healpix_ranges`) that keep the join on the
    primary-key index in dense fields. ``top`` and ``after`` page the result
    (``TOP top`` rows ordered by ``source_id``, after the given identifier).
    """
    release = get_release(release)
    if release.quasar_table is None:
        raise ValueError(f"No quasar table defined for release {release.name}.")
    columns = ", ".join(f"g.{name}" for name in release.columns)
    conditions = [c.replace("source_id", "g.source_id") for c in ranges_adql(ranges)] + [
        f"CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {region.ra:.8f}, {region.dec:.8f}, {region.radius:.8f})) = 1",
        "g.pmra IS NOT NULL", "g.parallax IS NOT NULL",
    ]
    if max_gmag is not None:
        conditions.append(f"g.phot_g_mean_mag < {max_gmag:.4f}")
    if release.quasar_condition:
        conditions.append(release.quasar_condition)
    if after is not None:
        conditions.append(f"g.source_id > {int(after)}")
    select = "SELECT" if top is None else f"SELECT TOP {int(top)}"
    return (f"{select} {columns}\nFROM {release.table} AS g\nJOIN {release.quasar_table} AS q USING (source_id)\n"
            "WHERE " + "\n  AND ".join(conditions) + ("\nORDER BY g.source_id" if top is not None else ""))


def download_quasars(release: GaiaRelease | str, region: ConeRegion, max_gmag: Optional[float] = 21.0,
                     cache_dir: str | Path | None = None, resume: bool = True) -> pd.DataFrame:
    """Download (or load from cache) the quasars of the region."""
    query = build_quasar_query(release, region, max_gmag)
    path = Path(cache_dir) / f"quasars_{cache_key(query)}.csv" if cache_dir is not None else None
    if path is not None and resume and path.exists():
        cached = pd.read_csv(path)
        if len(cached) != 2000:
            log.info("Quasars loaded from cache (%s).", path.name)
            return cached
        # 2000 rows is where the archive cuts a synchronous query without TOP: a cache written before the
        # download was paged may be incomplete, so it is downloaded again.
        log.warning("Cached quasars (%s) have exactly 2000 rows, the limit of an unpaged query: downloading again.", path.name)
    log.info("Downloading the quasars within %.2f deg...", region.radius)
    try:
        ranges = healpix_ranges(release, region)
    except Exception as exc:
        log.warning("HEALPix pixel query failed (%s): querying the quasars without source_id intervals.", exc)
        ranges = None
    pages, after = [], None
    while True:                                     # keyset pagination, as in getgaia.archive.download
        page = run_query(build_quasar_query(release, region, max_gmag, ranges=ranges, top=QUASAR_PAGE, after=after),
                         synchronous=True)
        pages.append(page)
        if len(page) < QUASAR_PAGE:
            break
        after = int(page["source_id"].max())
    table = pd.concat(pages, ignore_index=True) if len(pages) > 1 else pages[0]
    log.info("%d quasars with astrometry.", len(table))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
    return table


@dataclass
class QuasarSystematics:
    """
    Local astrometric systematics measured on quasars.

    All arrays follow ``labels`` (``pmra``, ``pmdec`` and optionally
    ``parallax``); units are mas/yr and mas.
    """

    labels: list[str]
    offset: np.ndarray            # mean quasar astrometry = local frame offset
    offset_cov: np.ndarray        # statistical covariance of the offset
    dispersion_cov: np.ndarray    # intrinsic (deconvolved) covariance = small-scale systematics
    n_used: int
    n_total: int
    chi2_reduced: float = field(default=np.nan)
    # Gaussian-process interpolation to the footprint of the system
    # (:func:`systematic_field`); ``None`` when only the cone mean was fitted.
    local_offset: Optional[np.ndarray] = None    # posterior mean of the systematic at the system
    local_cov: Optional[np.ndarray] = None       # posterior covariance (what the quasars leave)
    prior_cov: Optional[np.ndarray] = None       # prior covariance over the footprint (all-sky floor)
    radius: float = field(default=np.nan)        # radius (deg) of the quasar field
    # Pattern of the acceleration of the solar system at the system (follows ``labels``), when the release gives
    # it: it was removed from the quasars before the fit and is included in ``offset`` and ``local_offset``.
    acceleration: Optional[np.ndarray] = None
    used: Optional[np.ndarray] = field(default=None, repr=False)   # mask of the quasars kept

    @property
    def method(self) -> str:
        return "gaussian process" if self.local_offset is not None else "cone mean"

    @property
    def offset_error(self) -> np.ndarray:
        return np.sqrt(np.diagonal(self.offset_cov))

    @property
    def local_offset_error(self) -> Optional[np.ndarray]:
        return None if self.local_cov is None else np.sqrt(np.diagonal(self.local_cov))

    @property
    def dispersion(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diagonal(self.dispersion_cov), 0, None))

    def systematic_covariance(self, corrected: bool = False) -> np.ndarray:
        """
        Covariance to add to the statistical covariance of a systemic motion.

        With the Gaussian process, it is the posterior covariance of the
        systematic at the system; when the offset is *not* subtracted
        (``corrected`` false) the offset itself is added in quadrature, so
        that the error budget covers the expected squared error. With the
        cone-mean estimator it is the uncertainty of the offset plus the
        deconvolved scatter (the offset is then only an option).
        """
        if self.local_offset is not None:
            cov = self.local_cov.copy()
            if not corrected:
                cov += np.outer(self.local_offset, self.local_offset)
            return cov
        return self.offset_cov + self.dispersion_cov

    @property
    def systematic_cov(self) -> np.ndarray:
        """Systematic covariance for an uncorrected systemic motion."""
        return self.systematic_covariance(corrected=False)

    @property
    def correction(self) -> np.ndarray:
        """Offset to subtract from the systemic motion."""
        return self.local_offset if self.local_offset is not None else self.offset

    def to_dict(self) -> dict:
        """
        The quasar measurement: for each component, the offset of the frame
        averaged over the whole quasar field and its error (cone mean),
        the deconvolved scatter of the quasars, and, with the Gaussian
        process, the local offset at the system with its posterior error
        and the prior (all-sky) floor; the matrices are in the order of
        ``covariance_labels``. The error budget built from it is reported
        at the top level of the summary.
        """
        out = {"method": self.method, "radius": float(self.radius),
               "n_quasars_used": int(self.n_used), "n_quasars_total": int(self.n_total),
               "chi2_reduced": float(self.chi2_reduced), "covariance_labels": list(self.labels)}
        for i, name in enumerate(self.labels):
            out[f"{name}_offset_field"] = float(self.offset[i])
            out[f"{name}_offset_field_error"] = float(self.offset_error[i])
            out[f"{name}_scatter_field"] = float(self.dispersion[i])
            if self.local_offset is not None:
                out[f"{name}_offset_local"] = float(self.local_offset[i])
                out[f"{name}_offset_local_error"] = float(self.local_offset_error[i])
                out[f"{name}_offset_local_prior_error"] = float(np.sqrt(self.prior_cov[i, i]))
            if self.acceleration is not None:
                out[f"{name}_solar_acceleration"] = float(self.acceleration[i])
        out["offset_field_covariance"] = self.offset_cov.tolist()
        out["scatter_field_covariance"] = self.dispersion_cov.tolist()
        if self.local_offset is not None:
            out["offset_local_covariance"] = self.local_cov.tolist()
        return out


def estimate_quasar_systematics(quasars: pd.DataFrame, use_parallax: bool = True, clip_sigma: float = 5.0,
                                max_iter: int = 10) -> QuasarSystematics:
    """
    Fit the quasar astrometry with a single Gaussian by extreme deconvolution.

    Parameters
    ----------
    quasars
        Quasar table with the Gaia astrometric columns (errors and
        correlation coefficients included). Apply the same corrections
        (parallax zero point, error inflation) as to the science sample
        before calling this.
    use_parallax
        Include the parallax (3-D) or only the proper motions (2-D).
    clip_sigma
        Sources farther than this (Mahalanobis distance converted to a
        Gaussian sigma level) from the fitted Gaussian are dropped and the
        fit repeated until the sample is stable.
    """
    x, S, labels = astrometric_covariances(quasars, use_parallax=use_parallax, systematics=None)
    d = x.shape[1]
    keep = np.isfinite(x).all(axis=1)
    threshold = chi2.isf(2.0 * (1.0 - 0.5 * (1.0 + _erf(clip_sigma / np.sqrt(2.0)))), d)

    for _ in range(max_iter):
        fit = xd.extreme_deconvolution(x[keep], S[keep], 1, min_variance=0.0, max_iter=500, tol=1e-8)
        mean, cov = fit.means[0], fit.covs[0]
        diff = x - mean
        total = cov + S
        mahalanobis = np.einsum("ni,nij,nj->n", diff, np.linalg.inv(total), diff)
        new_keep = np.isfinite(x).all(axis=1) & (mahalanobis < threshold)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    information = np.linalg.inv(cov + S[keep]).sum(axis=0)
    offset_cov = np.linalg.inv(information)
    chi2_reduced = float(mahalanobis[keep].sum() / max(d * keep.sum() - d, 1))
    result = QuasarSystematics(labels=labels, offset=mean, offset_cov=offset_cov, dispersion_cov=cov,
                               n_used=int(keep.sum()), n_total=int(len(x)), chi2_reduced=chi2_reduced, used=keep)
    log.info("Quasars: %d of %d used; offset %s +- %s; dispersion %s", result.n_used, result.n_total,
             dict(zip(labels, np.round(result.offset, 4))), np.round(result.offset_error, 4),
             np.round(result.dispersion, 4))
    return result


def systematic_field(quasars: pd.DataFrame, x_q, y_q, kernel: AngularCovariance, x_obj, y_obj, weights=None,
                     use_parallax: bool = True, clip_sigma: float = 5.0, radius: float = np.nan,
                     max_footprint: int = 1500, seed: int = 0) -> QuasarSystematics:
    """
    Interpolate the quasar astrometry to the footprint of a stellar system.

    The systematic error of the reference frame is modelled, component by
    component, as a zero-mean Gaussian random field with the angular
    covariance ``kernel`` of the release. Each quasar measures that field at
    its position with its own (correlated) error; the quantity of interest
    is the field averaged over the footprint of the system with the weights
    of its systemic-motion estimator. Its posterior mean is the local offset
    and its posterior covariance the systematic uncertainty left after the
    quasars; when no quasar constrains the footprint, the latter tends to
    the prior, i.e. to the all-sky floor of the release.

    The quasars are first fitted with :func:`estimate_quasar_systematics`
    to clip the outliers. If the residuals of the Gaussian process exceed
    the errors (reduced chi-square above one), the quasar errors are scaled
    up accordingly before the final solution, so that an underestimate of
    the faint-source errors does not translate into an overconfident offset.

    Parameters
    ----------
    quasars
        Corrected and screened quasar table.
    x_q, y_q
        Tangent-plane positions (deg) of the quasars.
    kernel
        :class:`~getgaia.releases.AngularCovariance` of the release.
    x_obj, y_obj, weights
        Tangent-plane positions of the members and their weights in the
        systemic-motion estimator (e.g. probability over error variance).
        A single position gives the field at a point.
    use_parallax
        Include the parallax (3-D) or only the proper motions (2-D).
    radius
        Radius of the quasar field (deg), stored for the record.
    max_footprint
        The footprint is represented by at most this many (weight-sampled)
        member positions, to bound the cost of the footprint integrals.
    """
    rng = np.random.default_rng(seed)
    cone = estimate_quasar_systematics(quasars, use_parallax=use_parallax, clip_sigma=clip_sigma)
    x, S, labels = astrometric_covariances(quasars, use_parallax=use_parallax, systematics=None)
    keep = cone.used
    x, S = x[keep], S[keep]
    xq, yq = np.asarray(x_q, dtype=float)[keep], np.asarray(y_q, dtype=float)[keep]
    n, d = x.shape

    # Footprint of the system: weighted member positions, subsampled.
    xo, yo = np.atleast_1d(np.asarray(x_obj, dtype=float)), np.atleast_1d(np.asarray(y_obj, dtype=float))
    w = np.ones(len(xo)) if weights is None else np.asarray(weights, dtype=float)
    good = np.isfinite(xo) & np.isfinite(yo) & np.isfinite(w) & (w > 0)
    xo, yo, w = xo[good], yo[good], w[good]
    if len(xo) == 0:
        xo, yo, w = np.zeros(1), np.zeros(1), np.ones(1)
    if len(xo) > max_footprint:
        pick = rng.choice(len(xo), size=max_footprint, replace=False, p=w / w.sum())
        xo, yo, w = xo[pick], yo[pick], np.ones(max_footprint)
    w = w / w.sum()

    sep_qq = np.hypot(xq[:, None] - xq[None, :], yq[:, None] - yq[None, :])
    sep_qo = np.hypot(xq[:, None] - xo[None, :], yq[:, None] - yo[None, :])
    sep_oo = np.hypot(xo[:, None] - xo[None, :], yo[:, None] - yo[None, :])

    local_offset = np.zeros(d)
    local_cov = np.zeros((d, d))
    prior_cov = np.zeros((d, d))
    chi2 = np.zeros(d)
    scale = np.ones(d)
    for a, name in enumerate(labels):
        kind = "parallax" if name == "parallax" else "pm"
        K = kernel.evaluate(sep_qq, kind)                       # prior covariance between quasars
        k_bar = kernel.evaluate(sep_qo, kind) @ w               # ... between quasars and the footprint
        v_bar = float(w @ kernel.evaluate(sep_oo, kind) @ w)    # ... of the footprint average
        err2 = S[:, a, a]
        for attempt in range(2):                                # second pass with rescaled errors if needed
            C = K + np.diag(scale[a] * err2)
            L = np.linalg.cholesky(C)
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, x[:, a]))
            value = float(x[:, a] @ alpha) / max(n - 1, 1)
            if attempt == 0:
                chi2[a] = value                                 # diagnostic: with the catalogue errors
                if value <= 1.0:
                    break
                scale[a] = value
        beta = np.linalg.solve(L.T, np.linalg.solve(L, k_bar))
        local_offset[a] = float(k_bar @ alpha)
        local_cov[a, a] = max(v_bar - float(k_bar @ beta), 0.0)
        prior_cov[a, a] = v_bar

    result = QuasarSystematics(labels=labels, offset=cone.offset, offset_cov=cone.offset_cov,
                               dispersion_cov=cone.dispersion_cov, n_used=cone.n_used, n_total=cone.n_total,
                               chi2_reduced=float(np.mean(chi2)), local_offset=local_offset, local_cov=local_cov,
                               prior_cov=prior_cov, radius=float(radius), used=keep)
    log.info("Quasar field (%d quasars within %.1f deg): local offset %s +- %s; prior floor %s; "
             "reduced chi2 %s%s", n, radius, dict(zip(labels, np.round(local_offset, 4))),
             np.round(result.local_offset_error, 4), np.round(np.sqrt(np.diagonal(prior_cov)), 4),
             np.round(chi2, 2), " (quasar errors rescaled)" if (scale > 1).any() else "")
    return result


def _erf(value: float) -> float:
    from math import erf
    return erf(value)
