"""
Description of the Gaia data releases known to GetGaia.

Everything that depends on the specific data release (table name, reference
epoch, systematic uncertainty floors, recommended quality cuts, calibration
corrections) lives here. Supporting a new release, or tuning the values for
DR4 once its calibration papers are published, only requires editing or
registering a :class:`GaiaRelease` object; the rest of the code is release
agnostic.

References
----------
* Lindegren et al. (2021a), A&A 649, A2 – Gaia EDR3 astrometric solution.
* Lindegren et al. (2021b), A&A 649, A4 – parallax zero point.
* Fabricius et al. (2021), A&A 649, A5 – EDR3 validation (error inflation).
* Riello et al. (2021), A&A 649, A3 – EDR3 photometry (flux excess factor).
* Gaia Collaboration, Vallenari et al. (2023), A&A 674, A1 – DR3 summary.
* Vasiliev & Baumgardt (2021), MNRAS 505, 5978 – PM systematics for clusters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Systematics:
    """
    Systematic uncertainty floors added in quadrature to the listed errors.

    Units: proper motions in mas/yr, parallax in mas, photometry in mag.
    These represent the small-scale (< 1 deg) angular covariance of the
    astrometric solution, which is not included in the catalogue errors.
    """

    pmra: float = 0.0
    pmdec: float = 0.0
    parallax: float = 0.0
    gmag: float = 0.0
    bp_rp: float = 0.0
    vlos: float = 0.0        # zero-point uncertainty of the RVS radial velocities (km/s)


@dataclass(frozen=True)
class AngularCovariance:
    """
    Angular covariance function of the astrometric systematics of a release,
    ``V(theta) = sum_k a_k exp(-theta / theta_k)``, with ``theta`` in degrees.

    ``pm`` and ``parallax`` are tuples of ``(amplitude, scale)`` pairs; the
    amplitudes are in (mas/yr)^2 and mas^2. They describe how the systematic
    error of two sources separated by ``theta`` is correlated, and are the
    prior used to interpolate the quasar measurements of a field to the
    position of a stellar system (:func:`getgaia.quasars.systematic_field`).
    """

    pm: tuple[tuple[float, float], ...] = ()
    parallax: tuple[tuple[float, float], ...] = ()

    def evaluate(self, theta, kind: str = "pm") -> np.ndarray:
        """Covariance (mas^2 or (mas/yr)^2) at the separations ``theta`` (deg)."""
        theta = np.asarray(theta, dtype=float)
        terms = self.pm if kind.startswith("pm") else self.parallax
        value = np.zeros_like(theta)
        for amplitude, scale in terms:
            value += amplitude * np.exp(-theta / scale)
        return value

    def zero(self, kind: str = "pm") -> float:
        """Variance at zero separation: the systematic floor of a compact system."""
        return float(sum(a for a, _ in (self.pm if kind.startswith("pm") else self.parallax)))


@dataclass(frozen=True)
class QualityThresholds:
    """Thresholds used to flag well-measured sources."""

    ruwe_max: float = 1.4                       # Lindegren et al. (2021a)
    # Sources whose DSC-Combmod probability of being a quasar or a galaxy
    # (summed) reaches this value are flagged as extragalactic. Disabled by
    # default (None): DSC-Combmod uses the astrometry, and labels most faint
    # members of distant clusters and galaxies (zero parallax and small
    # proper motion) as quasars. The membership model handles quasars and
    # galaxies through a dedicated field component instead.
    extragalactic_prob_max: Optional[float] = None
    ipd_gof_harmonic_amplitude_max: float = 0.2  # Fabricius et al. (2021): blends
    visibility_periods_min: int = 9             # Lindegren et al. (2021a)
    astrometric_excess_noise_sig_max: float = 2.0
    flux_excess_sigma: float = 3.0              # Riello et al. (2021) C* cut


# Columns of gaia_source that GetGaia always downloads. They are the minimum
# needed for the membership model and the quality screening. All of them exist
# in DR3 and are expected to persist in DR4 (draft data model, June 2026).
BASE_COLUMNS: tuple[str, ...] = (
    "source_id",
    "ra", "ra_error", "dec", "dec_error",
    "l", "b", "ecl_lat",
    "parallax", "parallax_error",
    "pmra", "pmra_error", "pmdec", "pmdec_error",
    "ra_dec_corr", "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr",
    "dec_parallax_corr", "dec_pmra_corr", "dec_pmdec_corr",
    "parallax_pmra_corr", "parallax_pmdec_corr", "pmra_pmdec_corr",
    "astrometric_params_solved", "nu_eff_used_in_astrometry", "pseudocolour",
    "visibility_periods_used", "astrometric_excess_noise_sig",
    "ipd_gof_harmonic_amplitude", "ruwe",
    "phot_g_mean_mag", "phot_g_mean_flux_over_error",
    "phot_bp_mean_mag", "phot_bp_mean_flux_over_error",
    "phot_rp_mean_mag", "phot_rp_mean_flux_over_error",
    "bp_rp", "phot_bp_rp_excess_factor",
    "radial_velocity", "radial_velocity_error",
    # Discrete Source Classifier (DSC-Combmod) probabilities. Present in the
    # gaia_source table of DR3 and, according to the draft data model of
    # June 2026, of DR4 (the in_qso_candidates/in_galaxy_candidates flags of
    # DR3 move to all_source_flags in DR4, so they are not used).
    "classprob_dsc_combmod_star", "classprob_dsc_combmod_quasar", "classprob_dsc_combmod_galaxy",
)


@dataclass(frozen=True)
class GaiaRelease:
    """
    Everything GetGaia needs to know about a Gaia data release.

    Parameters
    ----------
    name
        Short identifier (``"dr3"``, ``"dr4"``).
    table
        Fully qualified name of the source table in the ESA archive.
    ref_epoch
        Reference epoch of the astrometry (Julian year).
    columns
        Columns downloaded from ``table``.
    systematics
        Systematic error floors, or ``None`` if unknown for this release.
    angular_covariance
        Angular covariance functions of the PM and parallax systematics
        (:class:`AngularCovariance`), or ``None`` if unknown.
    error_inflation_5p, error_inflation_6p
        Multiplicative factors applied to the parallax and proper-motion
        errors of 5- and 6-parameter solutions, or ``None`` to leave the
        catalogue errors untouched.
    flux_excess_correction
        Function ``f(bp_rp, phot_bp_rp_excess_factor) -> C*`` giving the
        colour-corrected flux excess factor, or ``None``.
    flux_excess_scatter
        Function ``f(gmag) -> sigma_C*`` giving the expected scatter of C* for
        well-behaved sources, or ``None``.
    parallax_zero_point
        Function ``f(dataframe) -> zero point array`` (mas) to subtract from
        the parallaxes, or ``None``.
    quality
        Default quality thresholds.
    quasar_table, quasar_condition
        Table of quasar candidates (joined to the source table on
        ``source_id``, aliased ``q``) and the ADQL condition selecting a pure
        sample, used to measure the local astrometric systematics.
    """

    name: str
    table: str
    ref_epoch: float
    columns: tuple[str, ...] = BASE_COLUMNS
    systematics: Optional[Systematics] = None
    angular_covariance: Optional[AngularCovariance] = None
    error_inflation_5p: Optional[float] = None
    error_inflation_6p: Optional[float] = None
    flux_excess_correction: Optional[Callable] = None
    flux_excess_scatter: Optional[Callable] = None
    parallax_zero_point: Optional[Callable] = None
    quality: QualityThresholds = field(default_factory=QualityThresholds)
    quasar_table: Optional[str] = None
    quasar_condition: Optional[str] = None
    notes: str = ""

    def with_changes(self, **changes) -> "GaiaRelease":
        """Return a copy with some attributes replaced."""
        return replace(self, **changes)


# ---------------------------------------------------------------------------
# DR3 calibration functions
# ---------------------------------------------------------------------------
def dr3_flux_excess_correction(bp_rp, phot_bp_rp_excess_factor):
    """
    Corrected flux excess factor C* of Riello et al. (2021), Eq. 6.

    C* is zero on average for well-behaved sources. Sources without a colour
    get ``NaN``.
    """
    bp_rp = np.asarray(bp_rp, dtype=float)
    excess = np.asarray(phot_bp_rp_excess_factor, dtype=float)

    blue = bp_rp < 0.5
    green = (bp_rp >= 0.5) & (bp_rp < 4.0)
    red = bp_rp >= 4.0

    expected = np.full_like(bp_rp, np.nan)
    expected[blue] = 1.154360 + 0.033772 * bp_rp[blue] + 0.032277 * bp_rp[blue] ** 2
    expected[green] = (1.162004 + 0.011464 * bp_rp[green] + 0.049255 * bp_rp[green] ** 2
                       - 0.005879 * bp_rp[green] ** 3)
    expected[red] = 1.057572 + 0.140537 * bp_rp[red]
    return excess - expected


def dr3_flux_excess_scatter(gmag):
    """Expected 1-sigma scatter of C* as a function of G (Riello et al. 2021, Eq. 18)."""
    gmag = np.asarray(gmag, dtype=float)
    return 0.0059898 + 8.817481e-12 * gmag ** 7.618399


def dr3_parallax_zero_point(table):
    """
    Parallax zero point of Lindegren et al. (2021b) via the ``gaiadr3-zeropoint``
    package. Returns an array of zero points (mas) to be *subtracted* from the
    listed parallaxes. Sources outside the validity range get ``NaN``.
    """
    try:
        from zero_point import zpt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "The DR3 parallax zero point needs the 'gaiadr3-zeropoint' package: "
            "pip install gaiadr3-zeropoint"
        ) from exc

    zpt.load_tables()
    gmag = np.asarray(table["phot_g_mean_mag"], dtype=float)
    nu_eff = np.asarray(table["nu_eff_used_in_astrometry"], dtype=float)
    pseudocolour = np.asarray(table["pseudocolour"], dtype=float)
    ecl_lat = np.asarray(table["ecl_lat"], dtype=float)
    solved = np.asarray(table["astrometric_params_solved"], dtype=float)

    # The package only accepts 5p (31) and 6p (95) solutions within
    # 6 < G < 21 and sensible colours; everything else gets NaN.
    valid = ((solved == 31) | (solved == 95)) & (gmag > 6) & (gmag < 21)
    valid &= np.where(solved == 31, (nu_eff > 1.1) & (nu_eff < 1.9),
                      (pseudocolour > 1.24) & (pseudocolour < 1.72))
    zero_point = np.full(len(gmag), np.nan)
    if valid.any():
        zero_point[valid] = zpt.get_zpt(gmag[valid], nu_eff[valid], pseudocolour[valid],
                                        ecl_lat[valid], solved[valid].astype(int),
                                        _warnings=False)
    return zero_point


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
DR3 = GaiaRelease(
    name="dr3",
    table="gaiadr3.gaia_source",
    ref_epoch=2016.0,
    # Small-scale systematic floors adopted in del Pino et al. (2021) and
    # Martínez-García et al. (2021), consistent with the angular covariance
    # functions of Lindegren et al. (2021a) and Vasiliev & Baumgardt (2021).
    # The RVS zero point is uncertain by a few tenths of a km/s (Katz et al. 2023).
    systematics=Systematics(pmra=0.034, pmdec=0.034, parallax=0.028, gmag=0.002, bp_rp=0.02, vlos=0.3),
    # Angular covariance of the quasar astrometry (Lindegren et al. 2021a,
    # Sect. 5.6): large-scale terms 292 (muas/yr)^2 exp(-theta/12 deg) and
    # 142 muas^2 exp(-theta/16 deg), plus a small-scale term of the kind
    # introduced by Vasiliev & Baumgardt (2021), here an exponential with a
    # 0.25 deg scale whose amplitude brings the zero-separation values to
    # V_mu(0) = 550 (muas/yr)^2 and V_plx(0) = 700 muas^2.
    angular_covariance=AngularCovariance(pm=((292e-6, 12.0), (258e-6, 0.25)),
                                         parallax=((142e-6, 16.0), (558e-6, 0.25))),
    # Fabricius et al. (2021): listed errors are underestimated by ~5 % (5p)
    # and ~22 % (6p) for faint sources.
    error_inflation_5p=1.05,
    error_inflation_6p=1.22,
    flux_excess_correction=dr3_flux_excess_correction,
    flux_excess_scatter=dr3_flux_excess_scatter,
    parallax_zero_point=dr3_parallax_zero_point,
    # Gaia-CRF3 sources (Gaia Collaboration, Klioner et al. 2022): the
    # purest quasar sample with full astrometry.
    quasar_table="gaiadr3.qso_candidates",
    quasar_condition="q.gaia_crf_source = 'True'",
    notes="Gaia DR3 (June 2022). Photometry already includes the 6p G-band correction.",
)

# Gaia DR4 is scheduled for 2 December 2026. The table name, reference epoch
# and the core column names follow the draft data model published in June
# 2026. The calibration quantities (systematics, error inflation, flux excess
# polynomials, parallax zero point) are NOT known yet: they are left as
# ``None`` so that the corresponding steps are skipped with a warning. Once the
# DR4 calibration papers are out, fill them in here or register a custom
# release with :func:`register_release`.
DR4 = GaiaRelease(
    name="dr4",
    table="gaiadr4.gaia_source",
    ref_epoch=2017.5,
    systematics=None,
    angular_covariance=None,
    error_inflation_5p=None,
    error_inflation_6p=None,
    flux_excess_correction=None,
    flux_excess_scatter=None,
    parallax_zero_point=None,
    quasar_table=None,          # fill in once the DR4 QSO/CRF table name is known
    quasar_condition=None,
    notes="Gaia DR4 (expected December 2026). Calibration values pending publication.",
)

RELEASES: dict[str, GaiaRelease] = {"dr3": DR3, "dr4": DR4}


def register_release(release: GaiaRelease, overwrite: bool = False) -> None:
    """Add (or replace) a release in the registry."""
    if release.name in RELEASES and not overwrite:
        raise ValueError(f"Release '{release.name}' already registered; use overwrite=True.")
    RELEASES[release.name] = release


def get_release(name: str | GaiaRelease) -> GaiaRelease:
    """Return the release object for a name such as ``"dr3"`` (case-insensitive)."""
    if isinstance(name, GaiaRelease):
        return name
    key = name.lower().replace("gaia", "").strip()
    if key not in RELEASES:
        raise KeyError(f"Unknown Gaia release '{name}'. Known: {sorted(RELEASES)}")
    return RELEASES[key]
