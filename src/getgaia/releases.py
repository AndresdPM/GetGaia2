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
* Gaia Collaboration, Brown et al. (2026) – Gaia DR4, content and properties.
* de Bruijne et al. (2026) – the Gaia ESA archive for DR4 (tables, quotas, queries).
* Fabricius et al. (2026) – DR4 catalogue validation.
* Sartoretti et al. (2026) – DR4 products of the Radial Velocity Spectrometer.
* Hernandez et al. (2026) – Gaia DR4 astrometric solution.
* Lindegren, Torra & Ramos-Lerate (2026) – DR4 parallax bias and its angular covariance.
* del Pino et al. (2026), arXiv:2612.13680 – the DR4 calibration used here (error
  inflation, angular covariance and floors of the reference frame, scatter of C*).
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

    ruwe_max: Optional[float] = 1.4             # Lindegren et al. (2021a)
    # Sources whose DSC-Combmod probability of being a quasar or a galaxy
    # (summed) reaches this value are flagged as extragalactic. Disabled by
    # default (None): DSC-Combmod uses the astrometry, and labels most faint
    # members of distant clusters and galaxies (zero parallax and small
    # proper motion) as quasars. The membership model handles quasars and
    # galaxies through a dedicated field component instead.
    extragalactic_prob_max: Optional[float] = None
    ipd_gof_harmonic_amplitude_max: float = 0.2  # Fabricius et al. (2021): blends
    visibility_periods_min: int = 9             # Lindegren et al. (2021a)
    # ``None`` disables the criterion (the field does not exist in DR4).
    astrometric_excess_noise_sig_max: Optional[float] = 2.0
    # Largest ``astrometric_gof_al`` accepted, or ``None`` to ignore it. In DR4
    # this statistic follows a unit normal distribution for sources that fit
    # the single-star model, and replaces RUWE as the goodness-of-fit measure
    # (Hernandez et al. 2026, Sect. 7.6 and Appendix C). When it is set and
    # the field is in the table, the RUWE criterion is not applied.
    astrometric_gof_al_max: Optional[float] = None
    # Reject the sources flagged with ``unreliable_astrometry`` (DR4). Off by
    # default: the flag is a warning, raised for 24% of the six-parameter
    # solutions (median G = 20.7) and for many good ones; it can be ignored
    # when other information supports the solution (Hernandez et al. 2026,
    # Sect. 4.5), as the membership model does.
    reject_unreliable_astrometry: bool = False
    # Reject the sources flagged with ``unreliable_g_photometry`` (DR4). Off by default, as the flag above.
    reject_unreliable_photometry: bool = False
    # Photometric screening: |C*| within this many times its expected scatter
    # at the G of the source (Riello et al. 2021). ``None`` or a value that is
    # not positive switches the screening off.
    flux_excess_sigma: Optional[float] = 3.0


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
    error_inflation_parallax_5p, error_inflation_parallax_6p
        Factors of the parallax errors when they differ from those of the
        proper motions; ``None`` (default) applies ``error_inflation_5p``
        and ``error_inflation_6p`` to the parallaxes as well.
    solar_acceleration
        Proper-motion pattern produced by the acceleration of the Solar
        System barycentre (secular aberration drift, "glide"): amplitude in
        mas/yr and the right ascension and declination (degrees) of the
        direction of the acceleration. Every source, at any distance, shows
        this apparent motion. When it is given, it is removed from the
        quasars before their systematics are interpolated to a system, and
        the correction of the systemic proper motion includes its value at
        the system (:func:`getgaia.corrections.solar_acceleration_pattern`).
        ``None``: the pattern is not modelled apart from the systematics.
    computed_columns
        Pairs ``(name, ADQL expression)`` of columns that the archive computes
        on request and that are downloaded with the rest (``{p}`` in the
        expression stands for the qualifier of the columns of the source
        table, empty or ``g.``). In Gaia DR4 the corrected flux excess factor
        is obtained in this way, from the function of the archive.
    flux_excess_correction
        Function ``f(bp_rp, phot_bp_rp_excess_factor) -> C*`` giving the
        colour-corrected flux excess factor, or ``None`` when C* comes from
        the archive (``computed_columns``).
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
    computed_columns: tuple[tuple[str, str], ...] = ()
    systematics: Optional[Systematics] = None
    angular_covariance: Optional[AngularCovariance] = None
    error_inflation_5p: Optional[float] = None
    error_inflation_6p: Optional[float] = None
    error_inflation_parallax_5p: Optional[float] = None
    error_inflation_parallax_6p: Optional[float] = None
    solar_acceleration: Optional[tuple[float, float, float]] = None
    flux_excess_correction: Optional[Callable] = None
    flux_excess_scatter: Optional[Callable] = None
    parallax_zero_point: Optional[Callable] = None
    quality: QualityThresholds = field(default_factory=QualityThresholds)
    quasar_table: Optional[str] = None
    quasar_condition: Optional[str] = None
    notes: str = ""

    def select_list(self, qualifier: str = "") -> list[str]:
        """The columns of a query: those of the table, then the computed ones (``expression AS name``)."""
        return ([f"{qualifier}{name}" for name in self.columns]
                + [f"{expression.format(p=qualifier)} AS {name}" for name, expression in self.computed_columns])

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

# ---------------------------------------------------------------------------
# Gaia DR4 (2 December 2026)
# ---------------------------------------------------------------------------
# The quality criteria, the parallax bias and the pattern of the acceleration of the solar system are taken from
# the papers that accompany the release. The inflation of the errors, the angular covariance and the floors were
# measured on the DR4 data on the day of the release (2 December 2026) with the quasars of Gaia-CRF4 (Gaia
# Collaboration, Klioner et al. 2026): the 2.40 million that pass the quality criteria below and lie
# outside crowded regions (fewer than 30 sources of gaia_source per square arcmin within 1 arcmin), and with the
# member stars of globular clusters under the same conditions. They hold for the astrometry of the global
# solution (astrometry_origin = 'all_source_astrometry') outside crowded regions. This calibration is described
# in del Pino et al. (2026, arXiv:2612.13680).
# The papers of the release (Gaia Collaboration, Brown et al. 2026, "Content and
# properties"; de Bruijne et al. 2026, "The Gaia ESA archive"; Fabricius et al.
# 2026, "Catalogue validation"; Sartoretti et al. 2026, "RVS data products")
# say the following. What neither they nor the calibration give is left as
# ``None``, so that the step is skipped with a warning instead of being run
# with an invented number.
#
# * ``gaiadr4.gaia_source`` is the curated table of two billion sources. It
#   is no longer homogeneous: the astrometry of a source may come from the
#   global solution (AGIS), the non-single-star, the crowded-field or the
#   source-environment pipelines (field ``astrometry_origin``). The complete,
#   homogeneous outputs are in ``gaiadr4.all_source_astrometry``,
#   ``all_source_photometry`` and ``all_source_rvs`` (Brown et al., Sect. 3.2;
#   de Bruijne et al., Appendix A).
# * All AGIS solutions have two or six parameters: there are no five-parameter
#   solutions (Brown et al., Sect. 5.1).
# * ``astrometric_excess_noise_sig`` no longer exists; ``ruwe``,
#   ``astrometric_excess_noise`` and ``astrometric_gof_al`` were rescaled
#   (Hernandez et al., Appendix C). The median RUWE is 1.01 at all magnitudes
#   (their Table 10). ``unreliable_astrometry`` is a warning flag (their
#   Sect. 4.5, Eq. 45), not a rejection criterion.
# * The parallax bias of each source is listed as ``tentative_parallax_bias``
#   and has to be subtracted from the parallax (Brown et al., Sect. 5.1;
#   Fabricius et al., Sect. 4.1.1). Its median is -46 muas.
# * The formal astrometric uncertainties are underestimated by factors of
#   1.05 to 1.3, and "it is not possible to give a general prescription"
#   (Hernandez et al., Sect. 7.4). Lindegren et al. (Table C.1) found 1.06
#   for the proper motions of Sculptor, 1.15 for Fornax and 1.30 for the
#   Magellanic Clouds. The factors used here were measured on the quasars
#   (see the entry below).
# * Systematic errors (Hernandez et al., Table 12, quasars brighter than
#   G = 20): the RMS of the proper motions is 4.1 muas/yr per component on
#   scales above 1 deg and 3.2 muas/yr above 10 deg; that of the parallaxes is
#   8.0 and 7.1 muas. Those papers give no value for the proper motions on
#   smaller scales; the floors used here were measured on the quasars (see
#   the entry below). For the parallaxes, Lindegren et al.
#   (Table 5) give 2.0-4.8 muas per source up to G = 17, 2.8-5.8 at G = 19 and
#   5.7-10.7 at G = 20 (the first value for |ecliptic latitude| > 45 deg).
# * Angular covariance: only that of the corrected parallaxes is published
#   (Lindegren et al., Appendix E): V = S_A^2 A(theta) + S_B^2 B(theta), with
#   A = 0.12 P_4 + 0.18 P_5 + 0.70 P_9 exp(-theta / 20 deg) and
#   B = J_0(6.37 theta) exp(-theta / 10 deg), and amplitudes that depend on
#   the magnitude and on the ecliptic latitude. There is no function for the
#   proper motions. The ``angular_covariance`` of the entry below was
#   measured on the DR4 data; before that calibration, these sums of
#   exponentials were fitted to the published numbers:
#   - Proper motions: 16.7 (muas/yr)^2 exp(-theta / 31.4 deg), which
#     reproduces the six RMS values of Hernandez et al. (Table 12) for maps
#     smoothed from 1 to 10 deg to within 0.13 muas/yr. It holds no
#     small-scale term: those values say nothing below 1 deg.
#   - Parallaxes: 25.8 muas^2 exp(-theta / 12.7 deg) + 34.6 muas^2
#     exp(-theta / 0.2 deg), which follows the model of Lindegren et al. for
#     G = 19.5 and ecliptic latitudes below 45 deg (the less favourable half
#     of the sky), whose value at zero separation is 56.6 muas^2.
# * Quasars: ``gaiadr4.qso_candidates`` flags the sources of Gaia-CRF4 with
#   ``gaia_crf_source`` (Brown et al., Sect. 9.5; de Bruijne et al., Sect. 8.3).
# * Radial velocities: only those flagged as valid are in ``gaia_source``
#   (85 million, to G_RVS ~ 16), with calibrated uncertainties in
#   ``radial_velocity_error`` (Sartoretti et al., Sect. 6.2; Fabricius et al.,
#   Sect. 8).
# Columns of gaiadr4.gaia_source, checked against the data model of the archive on the day of the release
# (2 December 2026). With respect to DR3: astrometric_excess_noise_sig and phot_bp_rp_excess_factor are not listed
# (the second one is recomputed from the fluxes, see getgaia.corrections.harmonise_columns) and
# astrometric_params_solved is called astrometric_params (95: six-parameter solution of the global astrometric
# solution; 3: position only; 31: five-parameter solution of the source environment analysis; larger codes:
# non-single-star solutions). astrometry_origin tells which pipeline provided the astrometry of each source.
DR4_COLUMNS: tuple[str, ...] = tuple(c for c in BASE_COLUMNS if c not in (
    "astrometric_excess_noise_sig", "astrometric_params_solved", "phot_bp_rp_excess_factor")) + (
    "astrometric_params", "astrometry_origin", "unreliable_astrometry", "unreliable_g_photometry",
    "tentative_parallax_bias", "astrometric_gof_al", "astrometric_excess_noise",
    "ipd_frac_multi_peak", "ipd_frac_odd_win", "ipd_frac_high_gof", "blended",
    "phot_g_mean_flux", "phot_bp_mean_flux", "phot_rp_mean_flux", "phot_proc_flag",
    "radial_velocity_origin", "rv_renormalised_gof", "rv_nb_transits",
)


def dr4_flux_excess_scatter_published(gmag):
    """
    Expected 1-sigma scatter of C* in Gaia DR4 as a function of G: the
    relation of Riello et al. (2021, Eq. 18) refitted to DR4 by de Bruijne
    et al. (2026, Sect. 8.1) on their sample of nearby stars with precise
    astrometry and photometry.
    """
    gmag = np.asarray(gmag, dtype=float)
    return 0.001827449 + 1.424312e-17 * gmag ** 11.940127


# Scatter of C* of faint stars: log10 of the 68.27th percentile of |C*| as a cubic of G - 20, fitted for G > 19
# to isolated stars with good astrometry of sparse fields at high Galactic latitude (C* from the archive function).
# Sample of 7 December 2026: 28 fields of 1.2 deg at b = +-45 and +-60 deg, 426 538 stars; the fit follows the
# measured values to 0.008 dex, and the rms between fields is 14% (they range from 0.7 to 1.3 times the common
# value). The first 16 fields (b > 0, 244 906 stars) gave the same relation within 2%.
DR4_FLUX_EXCESS_FAINT = (0.135561, 0.138691, 0.401251, -1.147784)
DR4_FLUX_EXCESS_FAINT_LIMIT = 21.0


def dr4_flux_excess_scatter(gmag):
    """
    Expected 1-sigma scatter of C* in Gaia DR4 as a function of G, for the
    photometric screening. Brighter than G = 19.0 it is the published
    relation (:func:`dr4_flux_excess_scatter_published`), which describes
    the stars of sparse fields well (their scatter is 10-25% smaller).
    Fainter stars scatter more than its extrapolation, by a factor of 1.4
    at G = 20 and of 3 at G = 21: there the relation is the one measured on
    faint isolated stars (``DR4_FLUX_EXCESS_FAINT``), kept constant beyond
    G = 21. The result is the larger of the two at every magnitude.
    """
    gmag = np.asarray(gmag, dtype=float)
    faint = 10.0 ** np.polyval(DR4_FLUX_EXCESS_FAINT, np.clip(gmag, None, DR4_FLUX_EXCESS_FAINT_LIMIT) - 20.0)
    return np.maximum(dr4_flux_excess_scatter_published(gmag), faint)


def dr4_parallax_zero_point(table):
    """
    Parallax bias of Gaia DR4 (Lindegren et al. 2026) as listed for each
    source in ``tentative_parallax_bias`` (mas), to be *subtracted* from the
    parallax. Sources without a value (astrometry that does not come from the
    global solution) get ``NaN``.
    """
    if "tentative_parallax_bias" not in table:
        log.warning("tentative_parallax_bias is not in the table; parallaxes left as listed.")
        return np.full(len(table), np.nan)
    return np.asarray(table["tentative_parallax_bias"], dtype=float)


DR4 = GaiaRelease(
    name="dr4",
    table="gaiadr4.gaia_source",
    ref_epoch=2017.5,                      # J2017.5 (Brown et al. 2026, Sect. 5.1)
    columns=DR4_COLUMNS,
    # Corrected flux excess factor C*, computed by the archive (de Bruijne et al. 2026, Sect. 3.5; Fabricius
    # et al. 2026, Sect. 5.4): DR4 lists neither the factor nor C*.
    computed_columns=(("corrected_flux_excess_factor",
                       "GAIA_PHOT_BP_RP_EXCESS_FACTOR_CORR({p}phot_g_mean_flux, {p}phot_bp_mean_flux, "
                       "{p}phot_rp_mean_flux, {p}bp_rp, 'DR4')"),),
    # Floors per source. Proper motions: once the pattern of the acceleration of the solar system is removed,
    # the errors of the quasars follow (k sigma)^2 + s^2 with s = 5.4 +- 0.6 muas/yr per component.
    # Parallax: square root of the covariance below at zero separation. Radial velocity: offset of the cluster
    # velocities against the literature (Fabricius et al. 2026, Sect. 8.1). No published value for the
    # photometric floors.
    systematics=Systematics(pmra=0.0054, pmdec=0.0054, parallax=0.0035, gmag=0.0, bp_rp=0.0, vlos=0.3),
    # Angular covariance of the quasars brighter than G = 20. Proper motions: two exponentials fitted to their
    # covariance once the pattern of the acceleration of the solar system (below) and a rotation are removed;
    # with that pattern left in, the fit is 18.8 (muas/yr)^2 exp(-theta / 141 deg) + 6.8 exp(-theta / 0.30 deg), in
    # line with the RMS of 4.1 muas/yr above 1 deg of Hernandez et al. (2026, Table 12). The small-scale term is
    # the fitted value; with the kernel of Vasiliev & Baumgardt (2021) the quasars give 1 +- 3 (muas/yr)^2 and the
    # pairs of member stars of eight dwarf galaxies 18 +- 5, or 4 +- 9 when a linear gradient is fitted in each
    # galaxy (400 in EDR3). Parallax (corrected for tentative_parallax_bias): exponential fitted to the covariance
    # of the quasars, plus the small-scale term of the pairs of members of globular clusters brighter than
    # G = 18 (3.5 +- 4.6 muas^2 with a 0.3 deg scale; 54 +- 40 in DR3 with the same procedure).
    angular_covariance=AngularCovariance(pm=((4.0e-6, 13.0), (6.6e-6, 0.24)),
                                         parallax=((8.6e-6, 5.0), (3.5e-6, 0.3))),
    # Code 31 in DR4 marks the five-parameter solutions of the source environment analysis (Harrison et al.
    # 2026), which have no calibration here: their errors are left as listed.
    error_inflation_5p=None,
    # Quasars with 18 < G < 21: 1.0575 +- 0.0005 for the proper motions and 1.0501 +- 0.0009 for the
    # parallaxes, flat in magnitude (Lindegren et al. 2026: "at least 5%"). The factors grow with crowding: the
    # parallaxes of the members of globular clusters give 1.01-1.05 below 30 sources per square arcmin, 1.11
    # at 100-200 and 1.34 above 400 (Lindegren et al. 2026 give 1.06 for Sculptor and 1.15 for Fornax). An
    # analysis that subtracts the errors, such as an internal velocity dispersion, must fit its own factor.
    error_inflation_6p=1.057,
    error_inflation_parallax_6p=1.05,
    # Acceleration of the Solar System barycentre: 5.83 +- 0.14 muas/yr towards (268.5, -32.2) deg (Gaia
    # Collaboration, Klioner et al. 2026; 6.08 muas/yr in the fit of this calibration). Every source shows
    # this apparent motion, whatever its distance, so it is part of the correction of a systemic proper motion.
    solar_acceleration=(0.00583, 268.5, -32.2),
    # Corrected flux excess C*: taken from the archive (computed_columns above). GetGaia has no function of its
    # own for it: the polynomial behind the archive function is to be given by Evans et al. (in prep.;
    # Fabricius et al. 2026, Sect. 5.4) and is not published. A source without a value from the archive has no C*.
    # The screening on it is off by default (flux_excess_sigma=None below; --flux-excess-sigma switches it on).
    # Its scatter is the published one, extended at the faint end, where good sources scatter more.
    flux_excess_correction=None,
    flux_excess_scatter=dr4_flux_excess_scatter,
    parallax_zero_point=dr4_parallax_zero_point,
    # Goodness of fit: astrometric_gof_al, as recommended by Hernandez et al.
    # (2026, Sect. 7.6), who call it large above "3 or 5". The limit is 3
    # because a large value "usually means that the astrometric uncertainties
    # are underestimated by a larger factor than typical", which is what
    # matters most when the uncertainties are subtracted to measure an
    # internal velocity dispersion. The RUWE limit of 1.15 (de Bruijne et al.
    # 2026, Sect. 8.1, after Guerriero, Penoyre & Brown 2026; about 5 in
    # astrometric_gof_al for a source with the typical number of observations)
    # is only used if astrometric_gof_al is not in the table.
    # The image statistic ipd_gof_harmonic_amplitude has another scale in DR4:
    # for well-behaved sources it is log-normal around 0.066 with 0.3 dex
    # (Hernandez et al. 2026, Sect. 7.3), so the DR3 limit of 0.2 would reject
    # good sources; 2 is the limit used for the primary sources of the
    # solution (their Table 7). Six-parameter solutions need at least eight
    # visibility periods (their Eq. 42).
    quality=QualityThresholds(ruwe_max=1.15, astrometric_gof_al_max=3.0, astrometric_excess_noise_sig_max=None,
                              ipd_gof_harmonic_amplitude_max=2.0, visibility_periods_min=8, flux_excess_sigma=None),
    quasar_table="gaiadr4.qso_candidates",
    quasar_condition="q.gaia_crf_source = 'True'",
    notes=("Gaia DR4 (December 2026). Quality criteria, parallax bias and acceleration of the solar system from the "
           "papers of the release; inflation of the errors, angular covariance and floors measured on the DR4 data "
           "with the quasars of Gaia-CRF4 and the members of globular clusters, outside crowded regions (see the "
           "comments of getgaia.releases). Corrected flux excess C* as computed by the archive function; the "
           "screening on it is optional (flux_excess_sigma)."),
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
