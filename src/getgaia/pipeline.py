"""
End-to-end pipeline: resolve the target, download the Gaia data, apply the
calibration corrections and quality screening, fit the membership model,
and write the catalogues, summary and figures.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd

from . import __version__
from .archive import ConeRegion, QueryFilters, build_query, download, login, logout
from .names import TERMS, upgrade_catalogue, upgrade_summary
from .corrections import apply_corrections, solar_acceleration_pattern
from .geometry import angular_separation, inverse_tangent_plane, tangent_plane
from .membership import MembershipConfig, MembershipModel, MembershipResult
from .quality import quality_flags
from .quasars import QuasarSystematics, download_quasars, estimate_quasar_systematics, systematic_field
from .regions import Regions, define_regions, estimate_distance, proper_motion_candidates
from .rv import attach_radial_velocities, field_velocity_mean, read_catalog
from .releases import GaiaRelease, QualityThresholds, Systematics, get_release
from .statistics import round_to_error, weighted_statistics
from .targets import Target, default_radii, resolve_target

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    """
    All the options of a GetGaia run.

    Target
    ------
    name
        Object name (resolved with Simbad) and label of the output files.
    ra, dec, pmra, pmdec, parallax
        Override (or supply, if Simbad does not know the object) the central
        coordinates (deg), systemic proper motion (mas/yr) and parallax (mas).
    distance_kpc, sigma_v_max
        Distance of the system (kpc) and the largest plausible internal
        velocity dispersion (km/s); together they cap the intrinsic
        proper-motion dispersion of the object component at
        ``sigma_v_max / (4.74 distance_kpc)``. Without a distance the cap of
        the membership configuration applies.
    search_radius, field_radius
        Characteristic radius (deg) of the system (sets the default size of
        the downloaded cone, ``field_radius = 3 * search_radius``) and the
        radius of the downloaded cone.

    Regions
    -------
    preselect, pm_tolerance
        Pre-select stars within ``pm_tolerance`` (+3 sigma) mas/yr of the
        systemic proper motion before the preliminary sky fit.
    annulus_contrast, annulus_inner
        The object region is the ellipse where the preliminary profile
        exceeds ``annulus_contrast`` times the field density; the rest of the
        cone is the field annulus. ``annulus_inner`` fixes the semi-major
        axis (deg) of that ellipse instead.

    Download
    --------
    release
        Gaia release name (``"dr3"``, ``"dr4"``) or :class:`GaiaRelease`.
    min_gmag, max_gmag
        G magnitude range.
    pm_halfwidth
        Half-width (mas/yr) of the proper-motion box around the systemic
        value sent to the archive; ``None`` downloads everything.
    parallax_range
        Parallax interval (mas) sent to the archive; ``None`` for no cut.
    max_pm_error, max_parallax_error
        Optional caps on the listed errors (server side).
    max_rows, workers, resume
        Download chunking, concurrency and cache reuse.
    archive_login
        Log in to the archive (larger quotas).

    Quasars
    -------
    flag_quasars
        Download the Gaia-CRF quasars of the field (release attribute) and
        exclude them from the fit and from the members (they keep a
        probability). Essentially free of real stars, unlike the broader
        DSC-based quasar candidates.
    quasars
        Measure the local astrometric systematics on the background quasars
        of the field and add them to the error budget of the systemic motion.
    quasar_radius
        Radius (deg) of the quasar field, never smaller than the field
        radius. The default (3 deg) holds about a thousand Gaia-CRF3 quasars,
        enough to measure the local offset of the reference frame to about
        0.01 mas/yr; the quasars are interpolated to the footprint of the
        system with a Gaussian process whose prior is the angular covariance
        function of the release (:func:`getgaia.quasars.systematic_field`).
        With ``None`` the quasars of the cone alone are used, with their
        mean and deconvolved scatter as the systematic term.
    quasar_correct
        Subtract the quasar offset from the systemic motion. Otherwise the
        offset is added in quadrature to the systematic uncertainty.
    quasar_floors
        Use the quasar dispersion as the systematic floors of the membership
        model instead of the release defaults.

    Radial velocities
    -----------------
    use_rv
        Use the line-of-sight velocities of the stars that have one (Gaia
        RVS and, optionally, an external catalogue) in the membership model
        and report the systemic velocity.
    rv_catalog
        Path of an external velocity catalogue (CSV, FITS or VOTable).
    rv_columns
        Column names of the catalogue: keys ``ra``, ``dec``, ``id``, ``rv``,
        ``err`` (defaults ``ra``, ``dec``, ``source_id``, ``rv``,
        ``rv_error``). With an ``id`` column the match is by Gaia
        ``source_id``; otherwise by position.
    rv_match_radius, rv_epoch
        Maximum separation (arcsec) of a positional match, and the epoch
        (year) of the catalogue positions, to which the Gaia positions are
        propagated with their proper motions.
    rv_prefer
        For stars with both a Gaia and an external velocity: ``"combine"``
        (inverse-variance mean), ``"external"`` or ``"gaia"``.
    rv_systematic
        Zero-point uncertainty (km/s) of the external catalogue, added in
        quadrature to its errors and to the error budget of the systemic
        velocity; the Gaia RVS floor comes from the release registry.

    Processing
    ----------
    parallax_zero_point, inflate_errors
        Apply the release calibrations (when defined).
    quality_cut, require_5p, quality
        The model is always fitted on the sources passing the quality
        screening, but probabilities are evaluated for every source with
        astrometry. With ``quality_cut`` true (default) a star must also pass
        the screening to be flagged as ``member``. ``quality`` overrides the
        release thresholds.
    reject_unreliable
        Gaia DR4: the sources flagged ``unreliable_astrometry`` or
        ``unreliable_g_photometry`` do not pass the screening (the option
        ``--reject-unreliable``). Both flags are warnings, so this is off by
        default. It is applied on top of ``quality`` (or of the thresholds of
        the release), whose own ``reject_unreliable_*`` fields are then true.
    membership
        :class:`~getgaia.membership.MembershipConfig`.
    interactive
        Refine the selection with the matplotlib widgets.
    plots
        Save the diagnostic figures.
    output_dir
        Parent directory; results go to ``output_dir/<name>/``.
    """

    name: str
    release: str | GaiaRelease = "dr3"
    ra: Optional[float] = None
    dec: Optional[float] = None
    pmra: Optional[float] = None
    pmdec: Optional[float] = None
    parallax: Optional[float] = None
    distance_kpc: Optional[float] = None
    sigma_v_max: float = 30.0
    search_radius: Optional[float] = None
    field_radius: Optional[float] = None
    use_simbad: bool = True

    min_gmag: Optional[float] = None
    max_gmag: Optional[float] = 21.0
    pm_halfwidth: Optional[float] = 5.0
    parallax_range: Optional[tuple[float, float]] = (-5.0, 2.0)
    max_pm_error: Optional[float] = None
    max_parallax_error: Optional[float] = None
    max_rows: int = 20_000
    workers: int = 4
    resume: bool = True
    archive_login: bool = False

    preselect: bool = True
    run_finder: bool = True                     # without a PM guess, run the finder (PM excess of the inner region)
    pm_fallback: Optional[tuple[float, float]] = None   # PM guess used only when Simbad (or the user) gives none
    ask_pm: bool = True                         # on a terminal, ask for a guess when Simbad lists no proper motion
    blind: bool = False                         # use only the position of the target: no proper motion, parallax, size,
                                                # distance or structural parameters from Simbad or from the user
    blind_max_search_radius: float = 1.0        # the blind search radius grows from the default up to this (deg)
    finder_threshold: float = 3.0               # significance of the proper-motion excess needed for a candidate
    detection_threshold: float = 3.0            # significance of the field-based test needed for a detection
    max_velocity: float = 1000.0                # km/s: candidates faster than this at a known distance are rejected
    max_contamination: float = 0.10             # a membership with a larger expected contamination fraction is class C, not M
    lock_dispersion: Optional[float] = None     # two-stage fit from a proper-motion peak: first with the object
                                                # dispersion capped at this value [mas/yr], then released
    pm_tolerance: float = 1.0
    annulus_contrast: float = 0.1
    annulus_inner: Optional[float] = None
    iterate_regions: bool = True                # redraw the regions from the fitted profile and refit when needed
    iterate_regions_threshold: float = 0.02     # ... i.e. when this fraction of the fitted profile falls in the annulus
    iterate_regions_min_change: float = 0.1     # ... and the boundary drawn from the fitted profile moves by this fraction
    max_fit_stars: int = 300_000                # cap on the stars that train the model (annulus subsampled)
    min_annulus_stars: int = 500                # the cone is enlarged until the control annulus holds this many
    max_field_radius: float = 3.0               # ... but never beyond this radius (deg)
    max_object_fraction: float = 0.5            # the cone is enlarged when the object boundary exceeds this fraction of it
    max_enlarge_sources: int = 1_000_000        # ... unless the cone already holds this many clean stars (dense fields)
    half_light_radius: Optional[float] = None   # literature shape (deg, -, deg) used if the fit fails
    ellipticity: Optional[float] = None
    position_angle: Optional[float] = None

    flag_quasars: bool = True
    quasars: bool = False
    quasar_radius: Optional[float] = 3.0
    quasar_correct: bool = False
    quasar_floors: bool = False

    use_rv: bool = True
    rv_catalog: Optional[str] = None
    rv_columns: Optional[dict] = None
    rv_match_radius: float = 1.0
    rv_epoch: Optional[float] = None
    rv_prefer: str = "combine"
    rv_systematic: float = 0.0

    parallax_zero_point: bool = True
    inflate_errors: bool = True
    quality_cut: bool = True
    require_5p: bool = False
    reject_unreliable: bool = False
    quality: Optional[QualityThresholds] = None
    membership: MembershipConfig = field(default_factory=MembershipConfig)
    interactive: bool = False
    plots: bool = True
    output_dir: str = "."

    def quality_thresholds(self, release: Optional[GaiaRelease] = None) -> QualityThresholds:
        """The thresholds of the quality screening of this run: ``quality`` (or those of the release), with the
        sources flagged as unreliable rejected when ``reject_unreliable`` is set."""
        release = get_release(self.release) if release is None else release
        thresholds = self.quality or release.quality
        if self.reject_unreliable:
            thresholds = replace(thresholds, reject_unreliable_astrometry=True, reject_unreliable_photometry=True)
        return thresholds

    @property
    def label(self) -> str:
        return self.name.replace(" ", "_").replace("/", "_")

    @property
    def workdir(self) -> Path:
        return Path(self.output_dir) / self.label


@dataclass
class PipelineResult:
    """What :func:`run` returns."""

    config: PipelineConfig
    target: Target
    search_radius: float
    field_radius: float
    table: pd.DataFrame                 # every downloaded star with the derived columns
    regions: Regions
    membership: MembershipResult
    quasars: Optional[QuasarSystematics]
    summary: dict
    files: dict[str, str]

    @property
    def members(self) -> pd.DataFrame:
        return self.table[self.table["member"]]


# ---------------------------------------------------------------------------
def setup_logging(logfile: Optional[Path] = None, verbose: bool = False) -> None:
    """Console (and optional file) logging for the package."""
    level = logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger("getgaia")
    root.setLevel(level)
    root.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(logfile, mode="w")
        handler.setFormatter(fmt)
        root.addHandler(handler)


def _contamination_fraction(result, member) -> Optional[float]:
    """
    Field-based expected contaminants of the member list over the number of members, the ratio quoted in the
    summary (``n_field_members_expected`` / ``n_members``, the members among the fitted stars).
    """
    n_field = getattr(result, "n_field_members_expected", None)
    fitted = getattr(result, "member", None)
    n_members = int(np.sum(fitted)) if fitted is not None else int(np.sum(member))
    if n_field is None or n_members == 0:
        return None
    return float(n_field) / n_members


def _json_ready(value):
    """Convert numpy scalars/arrays and dataclasses for JSON output."""
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, GaiaRelease):
        return value.name
    if hasattr(value, "__dataclass_fields__"):
        return _json_ready(asdict(value))
    return value


# ---------------------------------------------------------------------------
def fetch_catalogue(config: PipelineConfig, target: Target, search_radius: float,
                    field_radius: float) -> tuple[pd.DataFrame, str]:
    """Download (or load from cache) the raw catalogue. Returns table and ADQL."""
    release = get_release(config.release)
    region = ConeRegion(target.ra, target.dec, field_radius)
    pm_box = None
    if config.pm_halfwidth is not None and target.pm_known:
        pm_box = ((target.pmra - config.pm_halfwidth, target.pmra + config.pm_halfwidth),
                  (target.pmdec - config.pm_halfwidth, target.pmdec + config.pm_halfwidth))
    filters = QueryFilters(
        min_gmag=config.min_gmag, max_gmag=config.max_gmag,
        pmra_range=pm_box[0] if pm_box else None, pmdec_range=pm_box[1] if pm_box else None,
        parallax_range=config.parallax_range, max_pm_error=config.max_pm_error,
        max_parallax_error=config.max_parallax_error,
    )
    query = build_query(release, region, filters)
    raw_path = config.workdir / f"{config.label}_raw.csv"
    query_path = config.workdir / f"{config.label}_query.adql"
    if config.resume and raw_path.exists() and query_path.exists() and query_path.read_text() == query:
        log.info("Loading cached raw catalogue %s", raw_path)
        return pd.read_csv(raw_path), query

    table = download(release, region, filters, cache_dir=config.workdir / "cache",
                     max_rows=config.max_rows, workers=config.workers, resume=config.resume)
    table.to_csv(raw_path, index=False)
    query_path.write_text(query)
    return table, query


def prepare_catalogue(table: pd.DataFrame, config: PipelineConfig, target: Target) -> pd.DataFrame:
    """Corrections, quality flags and tangent-plane coordinates."""
    release = get_release(config.release)
    table = apply_corrections(table, release, zero_point=config.parallax_zero_point,
                              inflate_errors=config.inflate_errors)
    table = quality_flags(table, release, thresholds=config.quality_thresholds(release), require_5p=config.require_5p)
    if config.use_rv:
        catalog = read_catalog(config.rv_catalog) if config.rv_catalog else None
        table = attach_radial_velocities(table, catalog, config.rv_columns, config.rv_match_radius, config.rv_epoch,
                                         config.rv_prefer, external_systematic=config.rv_systematic,
                                         gaia_systematic=(release.systematics.vlos if release.systematics else 0.0))
    table["x"], table["y"] = tangent_plane(table["ra"], table["dec"], target.ra, target.dec)
    table["separation"] = angular_separation(table["ra"], table["dec"], target.ra, target.dec)
    return table


def fetch_quasars(config: PipelineConfig, target: Target, field_radius: float) -> Optional[pd.DataFrame]:
    """The Gaia-CRF quasars of the cone (``None`` when the release has no quasar table)."""
    release = get_release(config.release)
    if release.quasar_table is None:
        log.warning("No quasar table known for %s; quasars are neither flagged nor used for the systematics.",
                    release.name)
        return None
    region = ConeRegion(target.ra, target.dec, max(config.quasar_radius or 0.0, field_radius))
    return download_quasars(release, region, config.max_gmag, cache_dir=config.workdir / "cache",
                            resume=config.resume)


def clean_quasars(config: PipelineConfig, quasars: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Apply the calibration corrections and the quality screening to the quasar sample."""
    release = get_release(config.release)
    if quasars is None:
        return None
    if len(quasars) < 10:
        log.warning("Only %d quasars in the field; the quasar systematics are skipped.", len(quasars))
        return None
    quasars = apply_corrections(quasars, release, zero_point=config.parallax_zero_point,
                                inflate_errors=config.inflate_errors)
    quasars = quality_flags(quasars, release, thresholds=config.quality_thresholds(release), require_5p=config.require_5p)
    quasars = quasars[quasars["clean_astrometry"]].reset_index(drop=True)
    quasars.to_csv(config.workdir / f"{config.label}_quasars.csv", index=False)
    return quasars if len(quasars) >= 10 else None


def analyse_quasars(config: PipelineConfig, quasars: Optional[pd.DataFrame]) -> Optional[QuasarSystematics]:
    """Mean offset and deconvolved scatter of the (cleaned) quasar sample."""
    if quasars is None:
        return None
    return estimate_quasar_systematics(quasars, use_parallax=config.membership.use_parallax)


def localise_quasars(config: PipelineConfig, quasars: Optional[pd.DataFrame], target: Target, x_obj, y_obj,
                     weights, radius: float) -> Optional[QuasarSystematics]:
    """
    Interpolate the quasar astrometry to the footprint of the system
    (:func:`getgaia.quasars.systematic_field`). Falls back to the cone
    estimator when the release has no angular covariance function.
    """
    release = get_release(config.release)
    if quasars is None:
        return None
    if release.angular_covariance is None:
        log.warning("No angular covariance function known for %s: the quasar systematics are the mean and "
                    "scatter of the cone.", release.name)
        return analyse_quasars(config, quasars)
    xq, yq = tangent_plane(quasars["ra"].to_numpy(), quasars["dec"].to_numpy(), target.ra, target.dec)
    if release.solar_acceleration is None:
        return systematic_field(quasars, xq, yq, release.angular_covariance, x_obj, y_obj, weights,
                                use_parallax=config.membership.use_parallax, radius=radius)
    # The acceleration of the solar system gives every source a known apparent motion, which changes across a
    # large field. It is removed from the quasars, so that the interpolation only has to follow the systematic
    # errors, and its value over the footprint of the system is part of the offset that is subtracted.
    quasars = quasars.copy()
    pattern = solar_acceleration_pattern(quasars["ra"].to_numpy(), quasars["dec"].to_numpy(), release)
    quasars["pmra"], quasars["pmdec"] = quasars["pmra"] - pattern[0], quasars["pmdec"] - pattern[1]
    result = systematic_field(quasars, xq, yq, release.angular_covariance, x_obj, y_obj, weights,
                              use_parallax=config.membership.use_parallax, radius=radius)
    ra_obj, dec_obj = inverse_tangent_plane(np.atleast_1d(x_obj), np.atleast_1d(y_obj), target.ra, target.dec)
    w = np.ones(len(ra_obj)) if weights is None else np.atleast_1d(np.asarray(weights, dtype=float))
    at_system = dict(zip(("pmra", "pmdec"), (float(np.sum(w * p) / np.sum(w))
                                             for p in solar_acceleration_pattern(ra_obj, dec_obj, release))))
    result.acceleration = np.array([at_system.get(name, 0.0) for name in result.labels])
    result.offset = result.offset + result.acceleration
    if result.local_offset is not None:
        result.local_offset = result.local_offset + result.acceleration
    log.info("Acceleration of the solar system at the system: pmra %+.4f, pmdec %+.4f mas/yr (included in the "
             "offset of the reference frame).", at_system["pmra"], at_system["pmdec"])
    return result


def footprint_weights(table: pd.DataFrame, result: MembershipResult, member: np.ndarray) -> tuple:
    """
    Positions and weights of the members in the systemic-motion estimator:
    probability over the trace of the star's covariance plus the intrinsic
    one, a scalar approximation of the matrix weights of the mean.
    """
    labels = result.labels
    errors = table.loc[member, [f"{name}_error" for name in labels]].to_numpy(dtype=float)
    variance = (errors ** 2).sum(axis=1) + float(np.trace(result.object_cov))
    prob = table.loc[member, "membership_prob"].to_numpy(dtype=float) if "membership_prob" in table else np.ones(member.sum())
    weights = np.nan_to_num(prob, nan=0.0) / np.where(variance > 0, variance, np.inf)
    return table.loc[member, "x"].to_numpy(dtype=float), table.loc[member, "y"].to_numpy(dtype=float), weights


def subsample_fit_set(usable: np.ndarray, in_object: np.ndarray, max_fit_stars: int,
                      min_field_stars: int = 20_000, seed: int = 0) -> tuple[np.ndarray, float]:
    """
    Stars that train the membership model. All the usable stars of the
    object region are kept; if the total exceeds ``max_fit_stars``, the
    control annulus is randomly subsampled (never below ``min_field_stars``
    if it has that many). Returns the mask and the fraction of annulus
    stars kept (1 when nothing is dropped).
    """
    usable = np.asarray(usable, dtype=bool)
    inner = usable & np.asarray(in_object, dtype=bool)
    outer = usable & ~inner
    n_keep = max_fit_stars - int(inner.sum())
    if max_fit_stars <= 0 or outer.sum() <= n_keep:
        return usable.copy(), 1.0
    n_keep = max(n_keep, min(int(outer.sum()), min_field_stars))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(np.flatnonzero(outer), size=n_keep, replace=False)
    mask = inner.copy()
    mask[chosen] = True
    return mask, n_keep / float(outer.sum())


def reselect(table: pd.DataFrame, threshold: float, quality_cut: bool = True) -> dict:
    """
    Re-apply a membership threshold to a saved catalogue (``*_catalogue.csv``)
    without refitting the model. The systemic motion of the mixture model
    does not depend on the threshold; only the member list does.

    Returns the member mask and the expected number of contaminants among
    the members (the sum of ``1 - p`` over them), with the proper-motion
    and parallax statistics of the new selection. Catalogues written
    before the renaming of November 2026 (old column names) are accepted.
    """
    table = upgrade_catalogue(table)
    probability = np.nan_to_num(table["membership_prob"].to_numpy(dtype=float), nan=0.0)
    member = probability >= threshold
    if quality_cut and "clean" in table:
        member &= table["clean"].to_numpy(dtype=bool)
    out = {
        "membership_threshold": float(threshold),
        "member": member,
        "n_members": int(member.sum()),
        "contamination_expected": float((1.0 - probability[member]).sum()),
    }
    out["purity_expected"] = 1.0 - out["contamination_expected"] / max(out["n_members"], 1)
    if member.any():
        columns = [c for c in ("pmra", "pmdec", "parallax") if c in table]
        out.update(weighted_statistics(table.loc[member], columns, weights=probability[member]))
    return out


def summarise(table: pd.DataFrame, result: MembershipResult, member: np.ndarray) -> dict:
    """
    Systemic motion statistics of the selected members. ``table`` must hold
    the ``membership_prob`` column (``NaN`` for stars outside the fit).
    """
    columns = ["pmra", "pmdec", "parallax"]
    if "vlos" in table and table.loc[member, "vlos"].notna().any():
        columns.append("vlos")
    probability = np.nan_to_num(table["membership_prob"].to_numpy(dtype=float), nan=0.0)
    stats = weighted_statistics(table.loc[member], columns, weights=probability[member])
    stats["n_members"] = int(member.sum())
    stats.update(result.summary())
    return stats


def run(config: PipelineConfig, verbose: bool = False) -> PipelineResult:
    """Run the complete GetGaia pipeline for ``config``."""
    if not config.archive_login:
        return _run(config, verbose)
    # One session for the whole run: the catalogue, its enlargements and the quasars are all queried with the
    # quotas of the user (an anonymous query shares the queue of every anonymous user of the archive).
    login()
    try:
        return _run(config, verbose)
    finally:
        logout()


def _run(config: PipelineConfig, verbose: bool = False) -> PipelineResult:
    """The pipeline of :func:`run`."""
    t_start = time.time()
    config.workdir.mkdir(parents=True, exist_ok=True)
    setup_logging(config.workdir / f"{config.label}.log", verbose)
    release = get_release(config.release)
    log.info("GetGaia %s – %s – release %s (%s)", __version__, config.name, release.name, release.table)
    if release.notes:
        log.info(release.notes)

    # 1. Target and geometry.
    target = resolve_target(config.name, config.ra, config.dec, config.pmra, config.pmdec,
                            config.parallax, use_simbad=config.use_simbad)
    if not target.pm_known and config.pm_fallback is not None:
        target.pmra, target.pmdec = float(config.pm_fallback[0]), float(config.pm_fallback[1])
        target.pm_source = "fallback"
        log.info("No proper motion from Simbad: using the fallback guess (%.3f, %.3f) mas/yr.", target.pmra, target.pmdec)
    if config.blind:
        given = [k for k in ("pmra", "pmdec", "parallax", "pm_fallback", "half_light_radius", "ellipticity",
                             "position_angle", "annulus_inner", "search_radius", "field_radius")
                 if getattr(config, k) is not None]
        if given:
            raise ValueError(f"A blind run uses only the position of the target (and optionally its distance); "
                             f"remove {given}.")
        target.pmra = target.pmdec = target.parallax = target.radial_velocity = None
        target.major_axis = None
        target.pm_source = None
        target.distance_kpc, target.distance_source, target.distance_n = None, None, None
        log.info("Blind run: only the position of the target is used; the proper motion, parallax, size and "
                 "regions are found from the data.")
    if not target.pm_known and config.ask_pm and not config.blind and sys.stdin is not None and sys.stdin.isatty():
        # Simbad is the only database the code queries; other compilations (McConnachie & Venn 2020,
        # Battaglia et al. 2022, the Local Volume Database) are left to the user, who is asked here.
        answer = input(f"Simbad lists no proper motion for {target.name}. Enter a guess 'pmra pmdec' in mas/yr "
                       "(e.g. from McConnachie & Venn 2020, Battaglia et al. 2022 or the Local Volume Database), "
                       "or press Enter to let the code search for it: ").strip()
        values = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", answer)
        if len(values) >= 2:
            target.pmra, target.pmdec = float(values[0]), float(values[1])
            target.pm_source = "prompt"
            log.info("Proper-motion guess entered by the user: (%.3f, %.3f) mas/yr.", target.pmra, target.pmdec)
        elif answer:
            log.warning("Could not read two numbers from '%s': no proper-motion guess.", answer)
    search_radius, field_radius = default_radii(target, config.search_radius, config.field_radius)
    log.info("Centre (%.5f, %.5f); search radius %.3f deg; field radius %.3f deg.",
             target.ra, target.dec, search_radius, field_radius)

    # 2. Data, and 3. object and field regions from a preliminary sky fit
    #    of the proper-motion pre-selected clean stars. A control annulus
    #    with too few stars cannot constrain the field model (the object
    #    component then absorbs the field), so the cone is enlarged and
    #    downloaded again until the annulus holds ``min_annulus_stars``.
    # The distance: the user's value first; else, outside blind mode, the median of the Simbad measurements.
    if config.distance_kpc is not None:
        target.distance_kpc, target.distance_source, target.distance_n = config.distance_kpc, "user", None
    elif not config.blind and target.distance_kpc is not None:
        config = replace(config, distance_kpc=target.distance_kpc)
        log.info("Distance of %.1f kpc from Simbad (median of %d measurements).", target.distance_kpc, target.distance_n or 0)
    pm_guess = (target.pmra, target.pmdec) if target.pm_known else None
    pm_guess_source = target.pm_source if target.pm_known else None
    peak_parallax = None
    peak_radius = None
    finder = None                # the finder-level measurement, when the run found the system itself
    literature_shape = None
    if config.half_light_radius is not None:
        literature_shape = (config.half_light_radius, config.ellipticity or 0.0, config.position_angle or 0.0)

    def build_regions(fit_table, pm_guess, peak_radius):
        # Without literature structural parameters, the radius that holds half of the proper-motion excess
        # is the size guess: a circle of that radius is the fallback shape, and a preliminary fit more than
        # twice larger or smaller than it is rejected.
        shape_kwargs = dict(literature_shape=literature_shape)
        if literature_shape is None and peak_radius is not None:
            shape_kwargs = dict(literature_shape=(peak_radius, 0.0, 0.0), max_size_ratio=2.0,
                                literature_label="finder")
        regions = define_regions(fit_table, field_radius, pm_guess if config.preselect else None,
                                 profile_kind=config.membership.sky_profile, pm_tolerance=config.pm_tolerance,
                                 contrast=config.annulus_contrast, inner_radius=config.annulus_inner,
                                 initial_scale=0.3 * search_radius, fallback_radius=min(0.15, search_radius),
                                 **shape_kwargs)
        table["elliptical_radius"] = regions.radius(table["x"], table["y"])
        table["in_object_region"] = regions.object_mask(table["x"], table["y"])
        return regions

    while True:
        raw, query = fetch_catalogue(config, target, search_radius, field_radius)
        table = prepare_catalogue(raw, config, target)
        has_astrometry = table[["pmra", "pmdec", "parallax", "pmra_error", "pmdec_error",
                                "parallax_error"]].notna().all(axis=1).to_numpy()
        usable = has_astrometry & table["clean"].to_numpy()
        others = has_astrometry & ~usable
        quasars = fetch_quasars(config, target, field_radius) if config.flag_quasars or config.quasars else None
        if quasars is not None and config.flag_quasars:
            is_quasar = table["source_id"].isin(quasars["source_id"]).to_numpy()
            table["clean_classification"] &= ~is_quasar
            table["clean"] &= ~is_quasar
            usable &= ~is_quasar
            others = has_astrometry & ~usable
            log.info("%d Gaia-CRF quasars in the field are excluded from the fit.", is_quasar.sum())
        fit_table = table.loc[usable].reset_index(drop=True)
        peak = None
        if pm_guess is None and config.run_finder:
            candidates = proper_motion_candidates(fit_table, search_radius, field_radius,
                                                  min_significance=config.finder_threshold)
            for c in candidates:
                c["allowed"], c["rejected_because"] = True, None
                if config.distance_kpc is not None:
                    # A candidate that cannot be the target at its distance: tangential velocity above the
                    # limit (allowing for its error), or a parallax incompatible with the distance.
                    mu = float(np.hypot(c["pmra"], c["pmdec"]))
                    e_mu = float(np.hypot(c["pmra_error"], c["pmdec_error"])) if np.isfinite(c["pmra_error"]) else 0.0
                    v_t = 4.740470 * config.distance_kpc * max(mu - 3.0 * e_mu, 0.0)
                    c["v_tangential"] = 4.740470 * config.distance_kpc * mu
                    plx = estimate_distance(fit_table, (c["pmra"], c["pmdec"]), search_radius, field_radius,
                                            radius=c["half_radius"], min_parallax_snr=1e9) or {}
                    c["parallax_excess"], c["parallax_excess_error"] = plx.get("parallax_excess"), plx.get("parallax_excess_error")
                    if v_t > config.max_velocity:
                        c["allowed"], c["rejected_because"] = False, f"{c['v_tangential']:.0f} km/s at {config.distance_kpc:.0f} kpc"
                    elif (c["parallax_excess"] is not None and c["parallax_excess_error"] is not None
                          and c["parallax_excess"] - 1.0 / config.distance_kpc > 3.0 * c["parallax_excess_error"] + 0.05):
                        c["allowed"], c["rejected_because"] = False, f"parallax {c['parallax_excess']:.3f} mas at {config.distance_kpc:.0f} kpc"
            allowed = [c for c in candidates if c["allowed"]]
            for k, c in enumerate(candidates, start=1):
                log.info("Candidate %d: (%.3f +- %.3f, %.3f +- %.3f) mas/yr at %.1f sigma, parallax %.3f mas, half of the "
                         "excess within %.3f deg, %d stars%s.", k, c["pmra"], c["pmra_error"], c["pmdec"], c["pmdec_error"],
                         c["significance"], c["parallax"], c["half_radius"], c["n_stars"],
                         "" if c["allowed"] else f" -- rejected: {c['rejected_because']}")
            chosen = None
            if len(allowed) > 1 and config.ask_pm and sys.stdin is not None and sys.stdin.isatty():
                answer = input(f"{len(allowed)} candidate systems (listed above). Which one? [1] ").strip()
                try:
                    k = int(answer) if answer else 1
                    chosen = allowed[k - 1] if 1 <= k <= len(allowed) else allowed[0]
                except ValueError:
                    chosen = allowed[0]
            elif allowed:
                chosen = allowed[0]
            if chosen is None:
                log.warning("No proper-motion guess and no %s candidate in proper-motion space: the preliminary sky "
                            "fit uses all stars.", "allowed" if candidates else "significant")
            else:
                peak = chosen
                pm_guess, peak_parallax, pm_guess_source = (chosen["pmra"], chosen["pmdec"]), chosen["parallax"], "finder"
                peak_radius = chosen["half_radius"]
                finder = dict(chosen, candidates=[{k: v for k, v in c.items()} for c in candidates],
                              chosen_index=candidates.index(chosen) + 1)
                log.info("No proper-motion guess: starting from candidate %d, (%.3f, %.3f) mas/yr at %.1f sigma "
                         "(median parallax %.3f mas); half of the excess lies within %.3f deg.",
                         finder["chosen_index"], chosen["pmra"], chosen["pmdec"], chosen["significance"],
                         chosen["parallax"], chosen["half_radius"])
        # Blind run: the search radius starts at the default and grows while no significant excess is
        # found, or while the excess extends to the search radius, up to ``blind_max_search_radius``.
        if (config.blind and search_radius < config.blind_max_search_radius
                and (peak is None or peak_radius > 0.5 * search_radius)):
            search_radius = min(2.0 * search_radius, config.blind_max_search_radius)
            field_radius = 3.0 * search_radius
            log.info("Blind run: %s; enlarging the search radius to %.2f deg (cone of %.2f deg).",
                     "no significant excess" if peak is None else "the excess extends to the search radius",
                     search_radius, field_radius)
            pm_guess, peak_parallax, peak_radius, pm_guess_source = None, None, None, None
            continue
        regions = build_regions(fit_table, pm_guess, peak_radius)
        # A system whose object region fills the cone leaves only a thin ring for the control annulus, which
        # still holds its outer stars: the cone (and the search radius with it) is enlarged and downloaded
        # again, keeping the guess, until the boundary drawn from the preliminary profile fit stays within
        # ``max_object_fraction`` of the cone radius. Not in a dense field (``max_enlarge_sources``), where the
        # ring is already well populated and a larger cone would hold millions of sources.
        if (config.field_radius is None and field_radius < config.max_field_radius
                and regions.inner_radius > config.max_object_fraction * field_radius
                and usable.sum() < config.max_enlarge_sources):
            field_radius = min(2.0 * field_radius, config.max_field_radius)
            search_radius = max(search_radius, field_radius / 3.0)
            log.info("The object boundary (%.2f deg) exceeds %.0f%% of the cone: enlarging the cone to %.2f deg "
                     "(search radius %.2f deg) and refitting the regions.", regions.inner_radius,
                     100 * config.max_object_fraction, field_radius, search_radius)
            continue
        n_annulus = int((usable & ~table["in_object_region"].to_numpy()).sum())
        if (n_annulus >= config.min_annulus_stars or config.field_radius is not None
                or field_radius >= config.max_field_radius):
            break
        field_radius = min(2.0 * field_radius, config.max_field_radius)
        log.warning("Only %d clean stars in the control annulus (fewer than %d): enlarging the cone to %.2f deg.",
                    n_annulus, config.min_annulus_stars, field_radius)

    # 4. Quasars of the field: the Gaia-CRF sources are excluded from the fit
    #    (they share the astrometry of a distant system and are the main
    #    contaminant of sparse, distant targets) and, optionally, used to
    #    measure the local systematics.
    quasars_clean = clean_quasars(config, quasars) if config.quasars else None
    quasar_result = analyse_quasars(config, quasars_clean)
    membership_config = config.membership
    if quasar_result is not None and config.quasar_floors:
        base = config.membership.systematics or release.systematics or Systematics()
        floors = dict(zip(quasar_result.labels, quasar_result.dispersion))
        membership_config = replace(config.membership, use_systematics=True, systematics=Systematics(
            pmra=floors["pmra"], pmdec=floors["pmdec"], parallax=floors.get("parallax", base.parallax),
            gmag=base.gmag, bp_rp=base.bp_rp))
        log.info("Systematic floors taken from the quasars: %s", floors)

    distance_kpc, distance_estimate = config.distance_kpc, None
    if distance_kpc is None and pm_guess is not None and pm_guess_source == "finder":
        # A run that found the system itself: its distance, from the parallax of the stars at the
        # proper-motion peak or from the tip of their giant branch, caps the intrinsic dispersion as a
        # literature distance would.
        distance_estimate = estimate_distance(fit_table, pm_guess, search_radius, field_radius, radius=peak_radius)
        if distance_estimate is not None:
            distance_kpc = distance_estimate["distance_kpc"]
            log.info("Distance from the data: %.1f kpc from the %s (%s).", distance_kpc, distance_estimate["method"],
                     "parallax %.3f +- %.3f mas" % (distance_estimate["parallax_excess"], distance_estimate["parallax_excess_error"])
                     if distance_estimate["method"] == "parallax" else
                     "giant branch onset at G = %.1f, %.0f stars in the next 1.5 mag" % (distance_estimate["trgb_gmag"],
                                                                                      distance_estimate["n_tip_stars"]))
        else:
            log.info("Distance from the data: no significant parallax and no giant-branch tip; the dispersion keeps "
                     "its default cap.")
    if distance_kpc is not None:
        cap = max(config.sigma_v_max / (4.740470 * distance_kpc), 0.005)
        membership_config = replace(membership_config, max_object_dispersion=cap)
        log.info("Intrinsic dispersion of the object capped at %.3f mas/yr (D = %.0f kpc, sigma_v <= %.0f km/s).",
                 cap, distance_kpc, config.sigma_v_max)

    # 5. Membership model: fitted on the clean stars, evaluated on every star
    #    with astrometry. In very dense fields the control annulus is
    #    subsampled to keep the fit tractable; the stars left out are
    #    evaluated afterwards like the unclean ones.
    membership_config = replace(membership_config, rv_max_dispersion=config.sigma_v_max, use_rv=config.use_rv)
    usable_all = usable.copy()

    def fit_membership(regions):
        usable = usable_all.copy()
        others = has_astrometry & ~usable
        fit_regions = regions
        in_object = np.asarray(regions.object_mask(table["x"], table["y"]))
        fit_mask, fraction = subsample_fit_set(usable, in_object, config.max_fit_stars)
        if fraction < 1.0:
            others = others | (usable & ~fit_mask)
            usable = fit_mask
            fit_regions = regions.with_field_fraction(fraction)
            log.info("Control annulus subsampled to %.1f%% of its stars (--max-fit-stars %d).",
                     100 * fraction, config.max_fit_stars)
        fit_table = table.loc[usable].reset_index(drop=True)
        log.info("Fitting the membership model on %d clean stars; evaluating %d more.", usable.sum(), others.sum())
        model = MembershipModel(membership_config, release_systematics=release.systematics)
        result = model.fit(fit_table, fit_regions, pm_guess=pm_guess, parallax_guess=target.parallax if target.parallax is not None else (peak_parallax or 0.0),
                           rv_guess=target.radial_velocity, rv_field_mean=field_velocity_mean(target.ra, target.dec))
        predicted = model.predict(table.loc[others].reset_index(drop=True)) if others.any() else None
        return result, predicted, usable, others

    def fit_and_iterate(regions):
        result, predicted, usable, others = fit_membership(regions)
        return second_pass(regions, result, predicted, usable, others)

    # 5b. Second pass: the regions were drawn from the preliminary profile, before any probability existed.
    #     If the profile fitted by the membership model leaves more than ``iterate_regions_threshold`` of
    #     its light in the control annulus, the regions are redrawn from that profile and the model is
    #     refitted, so that the field is learned from an annulus free of members. A boundary given by the
    #     user (--annulus-inner) is kept as a lower bound.
    def second_pass(regions, result, predicted, usable, others):
        if config.iterate_regions and result.sky is not None and result.sky_source in ("fit", "em-fit"):
            outside = regions.light_outside(result.sky)
            n_obj = float(result.n_members_expected)
            new_regions = regions.redefined(result.sky, n_obj, max(usable.sum() - n_obj, 1.0), contrast=config.annulus_contrast,
                                            min_inner=config.annulus_inner)
            change = abs(new_regions.inner_radius - regions.inner_radius) / max(regions.inner_radius, 1e-9)
            # The boundary is at least three half-light radii, where an exponential profile keeps 4% of its light
            # outside: a second pass is worth it only when the boundary drawn from the fitted profile moves.
            if outside > config.iterate_regions_threshold and change > config.iterate_regions_min_change:
                n_annulus_new = int((usable_all & ~np.asarray(new_regions.object_mask(table["x"], table["y"]))).sum())
                if n_annulus_new >= config.min_annulus_stars:
                    log.info("%.1f%% of the fitted profile falls in the control annulus (boundary %.3f deg): regions redrawn "
                             "from the fitted profile (boundary %.3f deg, %d annulus stars) and model refitted.",
                             100 * outside, regions.inner_radius, new_regions.inner_radius, n_annulus_new)
                    regions = new_regions
                    regions.passes = 2
                    table["elliptical_radius"] = regions.radius(table["x"], table["y"])
                    table["in_object_region"] = regions.object_mask(table["x"], table["y"])
                    result, predicted, usable, others = fit_membership(regions)
                else:
                    log.warning("%.1f%% of the fitted profile falls in the control annulus, but redrawing the regions would "
                                "leave only %d annulus stars: regions kept.", 100 * outside, n_annulus_new)
            else:
                log.info("%.1f%% of the fitted profile falls in the control annulus; the boundary drawn from it (%.3f deg) "
                         "differs from the current one (%.3f deg) by %.0f%%: regions kept.",
                         100 * outside, new_regions.inner_radius, regions.inner_radius, 100 * change)
            regions.light_outside_final = float(regions.light_outside(result.sky))
        return result, predicted, usable, others, regions

    if config.lock_dispersion is not None and pm_guess_source == "finder":
        # Two-stage fit: lock on the system with a tight cap on the object's dispersion, then release the cap
        # and refit from the solution found (its proper motion, parallax and regions).
        released = membership_config
        membership_config = replace(membership_config, max_object_dispersion=min(config.lock_dispersion,
                                                                                  membership_config.max_object_dispersion or 1e9))
        log.info("Stage 1 of 2: object dispersion capped at %.2f mas/yr to lock on the system.", config.lock_dispersion)
        result, predicted, usable, others, regions = fit_and_iterate(regions)
        locked = (float(result.object_mean[0]), float(result.object_mean[1]))
        log.info("Stage 1 result: %.1f expected members at (%.3f, %.3f) mas/yr, significance %.1f. Stage 2 of 2: cap "
                 "released (%.2f mas/yr), refitting from this solution.", result.n_members_expected, locked[0], locked[1],
                 result.significance, released.max_object_dispersion or float("nan"))
        membership_config = released
        pm_guess, peak_parallax = locked, float(result.object_mean[2]) if len(result.object_mean) > 2 else peak_parallax
        stage1 = (result, predicted, usable, others, regions)
        result, predicted, usable, others, regions = fit_and_iterate(regions)
        drift = float(np.hypot(result.object_mean[0] - locked[0], result.object_mean[1] - locked[1]))
        log.info("Stage 2 result: %.1f expected members at (%.3f, %.3f) mas/yr, significance %.1f; moved %.3f mas/yr "
                 "from the locked solution.", result.n_members_expected, result.object_mean[0], result.object_mean[1],
                 result.significance, drift)
        if not (result.significance >= config.detection_threshold and result.n_members_expected >= 5) and (stage1[0].significance >= config.detection_threshold and stage1[0].n_members_expected >= 5):
            log.warning("Stage 2 lost the detection: keeping the stage-1 (capped) solution.")
            result, predicted, usable, others, regions = stage1
            membership_config = replace(released, max_object_dispersion=config.lock_dispersion)
    else:
        result, predicted, usable, others, regions = fit_and_iterate(regions)

    probability = np.full(len(table), np.nan)
    probability[usable] = result.probability
    if predicted is not None:
        probability[others] = predicted["probability"]
    # Per-term probabilities: posterior using the global prior and one term only.
    log_prior = np.log(max(result.n_members_expected, 1e-12)) - np.log(max(usable.sum() - result.n_members_expected, 1e-12))
    for term, name in TERMS.items():
        if getattr(result, f"log_ratio_{term}") is None:
            continue
        values = np.full(len(table), np.nan)
        values[usable] = getattr(result, f"log_ratio_{term}")
        if predicted is not None:
            values[others] = predicted[f"log_ratio_{term}"]
        table[f"log_likelihood_ratio_{name}"] = values
        with np.errstate(over="ignore", invalid="ignore"):
            table[f"membership_prob_{name}"] = 1.0 / (1.0 + np.exp(-(log_prior + values)))
    table["membership_prob"] = probability
    threshold = config.membership.membership_threshold
    table["member"] = np.nan_to_num(probability, nan=0.0) >= threshold
    if config.quality_cut:
        n_unclean = int((table["member"] & ~table["clean"]).sum())
        table["member"] &= table["clean"]
        log.info("%d stars above the threshold fail the quality screening and are not flagged as members "
                 "(use --no-quality-cut to keep them).", n_unclean)

    # 6. Optional interactive refinement.
    if config.interactive:
        from .interactive import refine_selection
        threshold, refined = refine_selection(table, probability, threshold, config.name,
                                              pm_center=tuple(result.object_mean[:2]))
        table["member"] = refined & (table["clean"] if config.quality_cut else True)
        log.info("Interactive selection: threshold %.2f, %d members.", threshold, refined.sum())

    # 7. Statistics and outputs.
    member = table["member"].to_numpy()
    # The two layers of measurement: the finder (position only) and the members. When they disagree
    # the membership is suspect, and the finder value is the one to quote.
    finder_consistent = None
    if finder is not None and result.n_members_expected > 0:
        d_ra = float(result.object_mean[0] - finder["pmra"])
        d_dec = float(result.object_mean[1] - finder["pmdec"])
        e_ra = float(np.hypot(finder["pmra_error"], result.object_mean_error[0]))
        e_dec = float(np.hypot(finder["pmdec_error"], result.object_mean_error[1]))
        chi = float(np.hypot(d_ra / max(e_ra, 1e-6), d_dec / max(e_dec, 1e-6)))
        finder_consistent = bool(chi < 3.0 or float(np.hypot(d_ra, d_dec)) < 0.1)
        finder["pm_members_minus_finder"] = [d_ra, d_dec]
        finder["pm_members_minus_finder_sigma"] = chi
        if not finder_consistent:
            log.warning("The systemic proper motion of the members, (%.3f, %.3f) mas/yr, differs from the finder's "
                        "(%.3f +- %.3f, %.3f +- %.3f) by (%.3f, %.3f) mas/yr (%.1f sigma): the membership may be "
                        "contaminated; the finder value is kept in the summary under 'finder'.",
                        result.object_mean[0], result.object_mean[1], finder["pmra"], finder["pmra_error"],
                        finder["pmdec"], finder["pmdec_error"], d_ra, d_dec, chi)
        else:
            log.info("Finder and members agree: (%.3f, %.3f) vs (%.3f, %.3f) mas/yr (%.1f sigma).",
                     finder["pmra"], finder["pmdec"], result.object_mean[0], result.object_mean[1], chi)

    summary = {
        "getgaia_version": __version__,
        "release": release.name,
        "archive_table": release.table,
        "target": target.to_dict(),
        "search_radius": search_radius,
        "pm_guess": list(pm_guess) if pm_guess is not None else None,
        "pm_guess_source": pm_guess_source,
        "blind": config.blind,
        "lock_dispersion": config.lock_dispersion,
        "distance_estimate": distance_estimate,
        "finder": finder,
        "finder_consistent": finder_consistent,
        "finder_threshold": config.finder_threshold,
        "detection_threshold": config.detection_threshold,
        "detected": bool(result.significance >= config.detection_threshold and result.n_members_expected >= 5),
        "field_radius": field_radius,
        "regions": regions.to_dict(),
        "membership_threshold": threshold,
        "n_downloaded": int(len(table)),
        "n_clean": int(table["clean"].sum()),
        "n_fitted": int(usable.sum()),
        "n_above_threshold": int((np.nan_to_num(probability, nan=0.0) >= threshold).sum()),
        "config": _json_ready(config),
    }
    # Result class: M, members isolated (detected, and consistent with the finder when there is one; the
    # contamination is reported separately); F, finder-level measurement only; N, nothing. In blind mode
    # a membership without a finder candidate is not a result: the model has fitted whatever population
    # dominates the cone.
    contamination = _contamination_fraction(result, member)
    summary["contamination_fraction"] = contamination
    if summary["detected"] and (finder_consistent is True or (finder_consistent is None and not config.blind)):
        # C: the members are isolated, but more than ``max_contamination`` of them are expected to be field stars.
        summary["result_class"] = "C" if contamination is not None and contamination > config.max_contamination else "M"
        if summary["result_class"] == "C":
            log.warning("Expected contamination of the member list %.0f%% (above %.0f%%): the membership is reported as "
                        "contaminated (class C), not as a recovery.", 100 * contamination, 100 * config.max_contamination)
    elif finder is not None:
        summary["result_class"] = "F"
    else:
        summary["result_class"] = "N"
        if summary["detected"] and config.blind:
            log.warning("Blind run without a finder candidate: the %d members are not reported as a detection.",
                        int(member.sum()))
    # The velocity bound of the finder, applied to the systemic PM of the members when the distance is
    # known: a membership that drifted to a foreground population is discarded.
    summary["velocity_exceeded"] = None
    if config.distance_kpc is not None and np.all(np.isfinite(result.object_mean[:2])):
        mu = float(np.hypot(result.object_mean[0], result.object_mean[1]))
        e_mu = float(np.hypot(result.object_mean_error[0], result.object_mean_error[1]))
        v_t = 4.740470 * config.distance_kpc * max(mu - 3.0 * e_mu, 0.0)
        summary["velocity_exceeded"] = bool(v_t > config.max_velocity)
        if summary["velocity_exceeded"]:
            log.warning("The systemic proper motion of the members, %.2f mas/yr, implies more than %.0f km/s at %.0f kpc: "
                        "the membership is not the target and is not reported as a detection.", mu, v_t, config.distance_kpc)
            if summary["result_class"] in ("M", "C"):
                summary["result_class"] = "F" if finder is not None and finder.get("allowed", True) else "N"
    summary.update(summarise(table, result, member))
    if quasars_clean is not None and config.quasar_radius is not None:
        x_obj, y_obj, weights = footprint_weights(table, result, member)
        quasar_result = localise_quasars(config, quasars_clean, target, x_obj, y_obj, weights,
                                         radius=max(config.quasar_radius, field_radius))
    summary.update(error_budget(result, quasar_result, config.quasar_correct, fallback=release.systematics))
    if result.n_rv > 0 and np.isfinite(result.rv_systemic):
        summary.update(velocity_budget(result, summary, release.systematics.vlos if release.systematics else 0.0,
                                       config.rv_systematic, table))
    if member.sum() == 0:
        # The object component is then unconstrained (it sits on the prior):
        # keep its value under *_systemic_unconstrained but do not report it as a measurement.
        for name in result.labels:
            summary[f"{name}_systemic_unconstrained"] = summary[f"{name}_systemic"]
            summary[f"{name}_systemic"] = float("nan")
        log.warning("No members: the systemic motion is not a measurement (values kept under *_systemic_unconstrained).")

    files = {}
    files["catalogue"] = str(config.workdir / f"{config.label}_catalogue.csv")
    table.to_csv(files["catalogue"], index=False)
    files["members"] = str(config.workdir / f"{config.label}_members.csv")
    table[member].to_csv(files["members"], index=False)
    files["summary"] = str(config.workdir / f"{config.label}_summary.json")
    Path(files["summary"]).write_text(json.dumps(_json_ready(summary), indent=2))
    files["query"] = str(config.workdir / f"{config.label}_query.adql")

    if config.plots:
        from .plotting import plot_diagnostics, plot_selection
        files["selection_plot"] = str(config.workdir / f"{config.label}_selection.png")
        plot_selection(table, np.nan_to_num(probability, nan=0.0), member, config.name,
                       files["selection_plot"], pm_center=tuple(result.object_mean[:2]),
                       sky=result.sky, field_radius=field_radius,
                       pm_halfwidth=config.pm_halfwidth or 5.0,
                       quality_rejected=(np.nan_to_num(probability, nan=0.0) >= threshold) & ~member,
                       regions=regions)
        files["diagnostics_plot"] = str(config.workdir / f"{config.label}_diagnostics.png")
        plot_diagnostics(table, np.nan_to_num(probability, nan=0.0), member, result.labels,
                         result.object_mean, config.name, files["diagnostics_plot"],
                         result.log_likelihood)

    report(summary, result)
    log.info("Done in %.0f s. Outputs in %s", time.time() - t_start, config.workdir)
    return PipelineResult(config, target, search_radius, field_radius, table, regions, result, quasar_result,
                          summary, files)


def error_budget(result: MembershipResult, quasars: Optional[QuasarSystematics], correct: bool,
                 fallback: Optional[Systematics] = None) -> dict:
    """
    Combine the statistical covariance of the systemic motion with the
    systematic covariance measured on the quasars (full matrices). When no
    quasar measurement is available (too few quasars in the cone, or the
    option not used), the systematic floors of the release (``fallback``,
    e.g. the all-sky covariance of the DR3 reference frame) are used as a
    diagonal systematic covariance, so that the total error never lacks a
    systematic term; ``systematic_error_source`` records which was used.

    With ``correct`` the reported systemic motion (``<quantity>_systemic``)
    is the one with the quasar offset subtracted, and the value before the
    correction is kept under ``<quantity>_systemic_before_quasar_correction``.
    """
    out = {"systemic_covariance_labels": list(result.labels),
           "systemic_covariance_statistical": result.object_mean_cov.tolist()}
    if quasars is not None and quasars.labels != result.labels:
        log.warning("Quasar and membership astrometric dimensions differ; systematics not combined.")
        quasars = None
    if quasars is not None:
        systematic = quasars.systematic_covariance(corrected=correct)
        out["quasars"] = quasars.to_dict()
        out["systematic_error_source"] = f"quasars ({quasars.method})"
    elif fallback is not None:
        floors = {"pmra": fallback.pmra, "pmdec": fallback.pmdec, "parallax": fallback.parallax}
        systematic = np.diag([floors.get(name, 0.0) ** 2 for name in result.labels])
        out["systematic_error_source"] = "release floor"
        log.info("Systematic term of the systemic motion taken from the release floors (%s).",
                 ", ".join(f"{k} {v:.3f}" for k, v in floors.items() if k in result.labels))
    else:
        return out
    total = result.object_mean_cov + systematic
    out["systemic_covariance_systematic"] = systematic.tolist()
    out["systemic_covariance_total"] = total.tolist()
    for i, name in enumerate(result.labels):
        out[f"{name}_systemic_error_systematic"] = float(np.sqrt(systematic[i, i]))
        out[f"{name}_systemic_error_total"] = float(np.sqrt(total[i, i]))
        if correct and quasars is not None:
            out[f"{name}_systemic_before_quasar_correction"] = float(result.object_mean[i])
            out[f"{name}_systemic"] = float(result.object_mean[i] - quasars.correction[i])
    out["quasar_offset_subtracted"] = bool(correct and quasars is not None)
    return out


def velocity_budget(result: MembershipResult, summary: dict, gaia_floor: float, external_floor: float,
                    table: pd.DataFrame) -> dict:
    """
    Error budget of the systemic line-of-sight velocity and the joint
    (PM, parallax, velocity) covariance matrices. The velocity term of the
    model factorises from the astrometry (Gaia's velocities and astrometry
    come from different instruments, and no intrinsic PM-velocity
    covariance is fitted), so the joint matrices are block diagonal: the
    statistical correlation between the velocity and the PMs is zero by
    construction and is reported as such.
    """
    sources = table.loc[table["member"], "vlos_source"].value_counts().to_dict() if "vlos_source" in table else {}
    sources = {("none" if k in ("", None) or (isinstance(k, float) and np.isnan(k)) else str(k)): int(v)
               for k, v in sources.items()}
    # Systematic floor: the Gaia RVS zero point when all velocities are from Gaia, the external one
    # when all are external, the larger of the two otherwise.
    floors = [gaia_floor if any(k in ("gaia", "combined") for k in sources) else 0.0,
              external_floor if any(k in ("external", "combined") for k in sources) else 0.0]
    floor = max(floors)
    stat = np.array(summary.get("systemic_covariance_statistical", np.full((3, 3), np.nan)), dtype=float)
    total = np.array(summary.get("systemic_covariance_total", stat), dtype=float)
    d = stat.shape[0]
    stat4, total4 = np.zeros((d + 1, d + 1)), np.zeros((d + 1, d + 1))
    stat4[:d, :d], total4[:d, :d] = stat, total
    stat4[d, d] = result.rv_systemic_error ** 2
    total4[d, d] = result.rv_systemic_error ** 2 + floor ** 2
    return {
        "vlos_systemic_error_systematic": float(floor),
        "vlos_systemic_error_total": float(np.sqrt(total4[d, d])),
        "vlos_members_by_source": sources,
        "systemic_covariance_with_vlos_labels": list(result.labels) + ["vlos"],
        "systemic_covariance_with_vlos_statistical": stat4.tolist(),
        "systemic_covariance_with_vlos_systematic": (total4 - stat4).tolist(),
        "systemic_covariance_with_vlos_total": total4.tolist(),
    }


def report(summary: dict, result: MembershipResult) -> None:
    """Log a human-readable summary of the systemic motion."""
    lines = [" RESULTS ".center(70, "-"),
             f"Members: {summary['n_members']} ({summary['n_above_threshold']} above the threshold, "
             f"{summary['n_members_expected']:.1f} expected among the fitted stars)",
             f"Detection significance: {summary.get('detection_significance', float('nan')):.1f} "
             f"({summary.get('n_field_in_aperture_expected', float('nan')):.0f} stars predicted by the field in the object volume)"]
    for i, name in enumerate(result.labels):
        systemic = summary.get(f"{name}_systemic")
        systemic = result.object_mean[i] if systemic is None or not np.isfinite(systemic) else systemic
        value, error = round_to_error(systemic, result.object_mean_error[i])
        line = f"{name:>10s} (model) = {value} +- {error} (stat)"
        if f"{name}_systemic_error_systematic" in summary:
            line += f" +- {summary[name + '_systemic_error_systematic']:.3f} (sys)"
            if summary.get("quasar_offset_subtracted"):
                line += f" [quasar offset subtracted; before: {summary[name + '_systemic_before_quasar_correction']:.4f}]"
        lines.append(line + f"   intrinsic dispersion {result.object_dispersion[i]:.3f}")
    if result.n_rv > 0 and not np.isfinite(result.rv_systemic):
        lines.append(f"      vlos (model) = undefined ({result.n_rv_members_expected:.1f} expected members with a velocity "
                     f"of {result.n_rv} stars)")
    elif result.n_rv > 0:
        lines.append(f"      vlos (model) = {result.rv_systemic:.2f} +- {result.rv_systemic_error:.2f} (stat) "
                     f"+- {summary.get('vlos_systemic_error_systematic', 0.0):.2f} (sys) km/s   intrinsic dispersion "
                     f"{result.rv_dispersion:.2f} +- {result.rv_dispersion_error:.2f}   ({result.n_rv_members_expected:.1f} expected members with a velocity "
                     f"of {result.n_rv}; field {result.rv_field_mean:.0f} +- {result.rv_field_sigma:.0f})")
    if "quasars" in summary:
        q = summary["quasars"]
        offsets = ", ".join(f"{name} {q[name + '_offset_field']:+.4f} +- {q[name + '_offset_field_error']:.4f}"
                            f" (scatter {q[name + '_scatter_field']:.4f})" for name in result.labels)
        lines.append(f"   quasars: {q['n_quasars_used']}/{q['n_quasars_total']} used; field offsets {offsets}")
    for name in ("pmra", "pmdec", "parallax", "vlos"):
        key = f"{name}_members"
        if f"{key}_weighted_mean" in summary and np.isfinite(summary[f"{key}_weighted_mean"]):
            w = round_to_error(summary[f"{key}_weighted_mean"], summary[f"{key}_weighted_mean_error"])
            m = round_to_error(summary[f"{key}_mean"], summary[f"{key}_mean_error"])
            md = round_to_error(summary[f"{key}_median"], summary[f"{key}_median_error"])
            lines.append(f"{name:>10s} (members) weighted mean {w[0]} +- {w[1]}; mean {m[0]} +- {m[1]}; median {md[0]} +- {md[1]}")
    if result.sky is not None:
        s = result.sky
        lines.append(f"   profile: centre offset ({s.x0:.4f}, {s.y0:.4f}) deg, ellipticity {s.ellipticity:.3f}, "
                     f"PA {s.position_angle:.1f} deg, half-light radius {s.half_light_radius:.4f} deg")
    r = summary.get("regions", {})
    if r:
        lines.append(f"   regions: object ellipse semi-major {r['object_boundary_radius']:.3f} deg "
                     f"({r['area_object']:.2f} deg^2), field annulus {r['area_field']:.2f} deg^2")
    lines.append("-" * 70)
    log.info("\n" + "\n".join(lines))


def rebudget(run_dir: str | Path, quasar_radius: Optional[float] = 3.0, correct: bool = False,
             resume: bool = True, write: bool = True) -> dict:
    """
    Recompute the error budget of a finished run with the quasar field.

    Reads the summary and the member list of ``run_dir``, downloads (or
    loads from the run's cache) the quasars within ``quasar_radius`` of the
    target, interpolates them to the footprint of the members and combines
    the result with the stored statistical covariance. The membership fit is
    not repeated. The previous budget is kept under ``error_budget_previous``
    and the summary file is rewritten unless ``write`` is false.
    """
    run_dir = Path(run_dir)
    summary_file = next(run_dir.glob("*_summary.json"))
    label = summary_file.name[:-len("_summary.json")]
    summary = upgrade_summary(json.loads(summary_file.read_text()))
    release = get_release(summary["release"])
    cfg = summary["config"]
    use_parallax = cfg.get("membership", {}).get("use_parallax", True)
    labels = ["pmra", "pmdec"] + (["parallax"] if use_parallax else [])
    target = Target(**{k: v for k, v in summary["target"].items() if k in Target.__dataclass_fields__})
    field_radius = float(summary["field_radius"])
    radius = max(quasar_radius or 0.0, field_radius)

    config = PipelineConfig(name=summary["target"]["name"], release=release, ra=target.ra, dec=target.dec,
                            max_gmag=cfg.get("max_gmag", 21.0), quasars=True, quasar_radius=quasar_radius,
                            quasar_correct=correct, resume=resume, output_dir=str(run_dir.parent),
                            parallax_zero_point=cfg.get("parallax_zero_point", True),
                            inflate_errors=cfg.get("inflate_errors", True), require_5p=cfg.get("require_5p", False),
                            membership=MembershipConfig(use_parallax=use_parallax))
    if config.workdir.resolve() != run_dir.resolve():
        config = replace(config, name=label)         # keep the cache and the outputs inside the run directory
    assert config.workdir.resolve() == run_dir.resolve(), (config.workdir, run_dir)
    quasars = clean_quasars(config, fetch_quasars(config, target, field_radius))

    members = upgrade_catalogue(pd.read_csv(run_dir / f"{label}_members.csv"))
    # The model's mean: unconstrained when no member was found, and before any quasar correction.
    mean = np.array([summary.get(f"{name}_systemic_unconstrained",
                                 summary.get(f"{name}_systemic_before_quasar_correction",
                                             summary.get(f"{name}_systemic", np.nan))) for name in labels], dtype=float)
    stat_cov = np.array(summary["systemic_covariance_statistical"], dtype=float)
    dispersion = np.array([summary.get(f"{name}_intrinsic_dispersion", 0.0) for name in labels], dtype=float)
    result = SimpleNamespace(labels=labels, object_mean=mean, object_cov=np.diag(np.nan_to_num(dispersion) ** 2),
                             object_mean_cov=stat_cov)      # the parts of a MembershipResult the budget needs
    if len(members):
        members["member"] = True
        x_obj, y_obj, weights = footprint_weights(members, result, np.ones(len(members), dtype=bool))
    else:
        x_obj, y_obj, weights = np.zeros(1), np.zeros(1), np.ones(1)
    if quasars is not None and quasar_radius is not None:
        quasar_result = localise_quasars(config, quasars, target, x_obj, y_obj, weights, radius=radius)
    else:
        quasar_result = analyse_quasars(config, quasars)

    previous = {k: summary[k] for k in list(summary) if k in ("quasars", "systematic_error_source",
                "systemic_covariance_systematic", "systemic_covariance_total", "quasar_offset_subtracted")
                or k.endswith(("_systemic_error_systematic", "_systemic_error_total", "_systemic_before_quasar_correction"))}
    summary.setdefault("error_budget_previous", previous)
    for key in previous:
        summary.pop(key, None)
    for i, name in enumerate(labels):      # back to the uncorrected mean before the new budget decides
        if np.isfinite(summary.get(f"{name}_systemic") or np.nan):
            summary[f"{name}_systemic"] = float(mean[i])
    summary.update(error_budget(result, quasar_result, correct, fallback=release.systematics))
    if write:
        summary_file.write_text(json.dumps(_json_ready(summary), indent=2))
    return summary
