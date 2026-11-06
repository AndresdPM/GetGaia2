"""
Mock catalogues for testing the membership model under controlled conditions.

The object is drawn from a stellar isochrone (PARSEC format, Gaia bands)
with the initial mass function tabulated in the isochrone, placed at a
given distance modulus, with an elliptical exponential surface density and
a small intrinsic velocity dispersion. The field can be synthetic or, more
realistically, resampled from the stars of a real Gaia field (for instance
the control annulus of a GetGaia run). The Gaia DR3 astrometric and
photometric uncertainties as a function of magnitude come from the
``pygaia`` package (Gaia DR3 performance models).

Example
-------
>>> iso = load_parsec_isochrone("parsec_10Gyr_feh-1.5_gaiaEDR3.csv")
>>> field = empirical_field_sample(pd.read_csv("Fornax_dSph_catalogue.csv"))
>>> mock = make_mock(iso, field, distance_modulus=20.5, field_density=1000.0, n_bright=4000)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .geometry import cone_area

MAS_PER_KMS_KPC = 1.0 / 4.740470    # mas/yr per (km/s / kpc)


# ---------------------------------------------------------------------------
# Isochrone
# ---------------------------------------------------------------------------
def load_parsec_isochrone(path) -> pd.DataFrame:
    """
    Read a PARSEC isochrone (CMD 3.x output, Gaia EDR3/DR3 photometric
    system) and keep the columns used here: ``Gmag``, ``G_BPmag``,
    ``G_RPmag``, ``int_IMF`` (cumulative number of stars per solar mass
    formed) and ``label`` (evolutionary phase).
    """
    iso = pd.read_csv(path, comment="#", sep=None, engine="python")
    iso = iso[["Gmag", "G_BPmag", "G_RPmag", "int_IMF", "label"]].copy()
    iso = iso[iso["int_IMF"].diff().fillna(1e-12) >= 0].reset_index(drop=True)
    return iso


def sample_isochrone(iso: pd.DataFrame, mass_formed: float, rng: np.random.Generator,
                     brightest_only: Optional[float] = None) -> pd.DataFrame:
    """
    Draw stars from an isochrone. The number of stars between two points of
    the isochrone is ``mass_formed`` times the difference of ``int_IMF``;
    magnitudes are interpolated linearly in ``int_IMF``.

    ``brightest_only`` restricts the draw to stars with ``Gmag`` below that
    absolute magnitude (a huge saving when only the upper part is observable).
    """
    cumulative = iso["int_IMF"].to_numpy()
    if brightest_only is not None:
        keep = iso["Gmag"].to_numpy() < brightest_only
        # keep also the first point beyond the limit to close the last segment
        first_bad = np.flatnonzero(~keep)
        keep[first_bad[first_bad > np.flatnonzero(keep).min()]] = False if len(first_bad) else keep
    n_expected = mass_formed * (cumulative[-1] - cumulative[0])
    n_stars = rng.poisson(n_expected)
    u = rng.uniform(cumulative[0], cumulative[-1], n_stars)
    stars = pd.DataFrame({
        "M_G": np.interp(u, cumulative, iso["Gmag"]),
        "M_BP": np.interp(u, cumulative, iso["G_BPmag"]),
        "M_RP": np.interp(u, cumulative, iso["G_RPmag"]),
    })
    if brightest_only is not None:
        stars = stars[stars["M_G"] < brightest_only].reset_index(drop=True)
    return stars


# ---------------------------------------------------------------------------
# Gaia DR3 errors
# ---------------------------------------------------------------------------
def gaia_uncertainties(gmag: np.ndarray, release: str = "dr3") -> dict[str, np.ndarray]:
    """
    Gaia uncertainties as a function of G from ``pygaia`` (performance
    models for ``"dr3"``, ``"dr4"`` or ``"dr5"``): proper motions (mas/yr),
    parallax (mas) and G, BP, RP magnitudes (mag).
    """
    try:
        from pygaia.errors.astrometric import parallax_uncertainty, proper_motion_uncertainty
        from pygaia.errors.photometric import magnitude_uncertainty
    except ImportError as exc:  # pragma: no cover
        raise ImportError("The mock generator needs the 'PyGaia' package: pip install PyGaia") from exc
    gmag = np.clip(np.asarray(gmag, dtype=float), 3.0, 21.0)
    pm = proper_motion_uncertainty(gmag, release=release)
    return {
        "pmra_error": np.asarray(pm[0]) / 1000.0,
        "pmdec_error": np.asarray(pm[1]) / 1000.0,
        "parallax_error": parallax_uncertainty(gmag, release=release) / 1000.0,
        "gmag_error": magnitude_uncertainty("g", gmag, release=release) / 1000.0,
        "bpmag_error": magnitude_uncertainty("bp", gmag, release=release) / 1000.0,
        "rpmag_error": magnitude_uncertainty("rp", gmag, release=release) / 1000.0,
    }


def gaia_dr3_uncertainties(gmag: np.ndarray) -> dict[str, np.ndarray]:
    """Gaia DR3 uncertainties (kept for backwards compatibility)."""
    return gaia_uncertainties(gmag, "dr3")


def _observe_astrometry(true: np.ndarray, errors: np.ndarray, rng: np.random.Generator,
                        max_correlation: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Add correlated Gaussian noise to (pmra, pmdec, parallax); return observed values and correlations."""
    n = len(true)
    corr = rng.uniform(-max_correlation, max_correlation, (n, 3))
    observed = np.empty_like(true)
    for i in range(n):
        C = np.array([[1.0, corr[i, 0], corr[i, 1]], [corr[i, 0], 1.0, corr[i, 2]], [corr[i, 1], corr[i, 2], 1.0]])
        observed[i] = rng.multivariate_normal(true[i], C * np.outer(errors[i], errors[i]))
    return observed, corr


# ---------------------------------------------------------------------------
# Object and field
# ---------------------------------------------------------------------------
@dataclass
class ObjectParameters:
    """Physical parameters of the mock stellar system."""

    distance_modulus: float = 19.5
    mass_formed: float = 2.3e6          # solar masses formed (sets the number of stars)
    pm: tuple[float, float] = (0.38, -0.36)
    half_light_pc: float = 250.0        # physical half-light radius
    ellipticity: float = 0.3
    position_angle: float = 45.0
    sigma_v: float = 10.0               # intrinsic 1-D velocity dispersion [km/s]

    @property
    def distance_kpc(self) -> float:
        return 10.0 ** (self.distance_modulus / 5.0 - 2.0)

    @property
    def half_light_deg(self) -> float:
        return np.degrees(np.arctan(self.half_light_pc / 1000.0 / self.distance_kpc))

    @property
    def parallax(self) -> float:
        return 1.0 / self.distance_kpc

    @property
    def pm_dispersion(self) -> float:
        return self.sigma_v / self.distance_kpc * MAS_PER_KMS_KPC


def make_object(iso: pd.DataFrame, params: ObjectParameters, rng: np.random.Generator,
                max_gmag: float = 21.0, release: str = "dr3") -> pd.DataFrame:
    """Mock members of the system in the GetGaia column format (true values kept with ``true_`` prefix)."""
    stars = sample_isochrone(iso, params.mass_formed, rng, brightest_only=max_gmag + 0.5 - params.distance_modulus)
    n = len(stars)
    gmag_true = stars["M_G"].to_numpy() + params.distance_modulus
    bp_true = stars["M_BP"].to_numpy() + params.distance_modulus
    rp_true = stars["M_RP"].to_numpy() + params.distance_modulus
    err = gaia_uncertainties(gmag_true, release)

    # Positions: elliptical exponential profile (2-D exponential: Gamma(2) radii).
    scale = params.half_light_deg / 1.67835
    radius = -scale * (np.log(rng.random(n)) + np.log(rng.random(n)))
    theta = rng.random(n) * 2 * np.pi
    along, across = radius * np.cos(theta), radius * np.sin(theta) * (1.0 - params.ellipticity)
    pa = np.deg2rad(params.position_angle)
    x = along * np.sin(pa) + across * np.cos(pa)
    y = along * np.cos(pa) - across * np.sin(pa)

    true = np.column_stack([
        rng.normal(params.pm[0], params.pm_dispersion, n),
        rng.normal(params.pm[1], params.pm_dispersion, n),
        np.full(n, params.parallax),
    ])
    errors = np.column_stack([err["pmra_error"], err["pmdec_error"], err["parallax_error"]])
    observed, corr = _observe_astrometry(true, errors, rng)
    gmag = gmag_true + rng.normal(0, 1, n) * err["gmag_error"]
    bpmag = bp_true + rng.normal(0, 1, n) * err["bpmag_error"]
    rpmag = rp_true + rng.normal(0, 1, n) * err["rpmag_error"]

    table = pd.DataFrame({
        "x": x, "y": y,
        "pmra": observed[:, 0], "pmdec": observed[:, 1], "parallax": observed[:, 2],
        "pmra_error": errors[:, 0], "pmdec_error": errors[:, 1], "parallax_error": errors[:, 2],
        "pmra_pmdec_corr": corr[:, 0], "parallax_pmra_corr": corr[:, 1], "parallax_pmdec_corr": corr[:, 2],
        "gmag": gmag, "gmag_error": err["gmag_error"], "bp_rp": bpmag - rpmag,
        "bp_rp_error": np.hypot(err["bpmag_error"], err["rpmag_error"]),
        "true_pmra": true[:, 0], "true_pmdec": true[:, 1], "true_gmag": gmag_true,
        "is_object": True,
    })
    return table[table["gmag"] < max_gmag].reset_index(drop=True)


FIELD_COLUMNS = ["pmra", "pmdec", "parallax", "pmra_error", "pmdec_error", "parallax_error",
                 "pmra_pmdec_corr", "parallax_pmra_corr", "parallax_pmdec_corr",
                 "gmag", "gmag_error", "bp_rp", "bp_rp_error"]


def empirical_field_sample(catalogue: pd.DataFrame, max_probability: float = 0.01) -> pd.DataFrame:
    """
    Field stars of a GetGaia output catalogue: clean stars outside the
    object region with a negligible membership probability.
    """
    keep = catalogue["clean"] & ~catalogue["in_object_region"] & (catalogue["membership_prob"] < max_probability)
    return catalogue.loc[keep, FIELD_COLUMNS].reset_index(drop=True)


def make_field(field: pd.DataFrame, density: float, field_radius: float, rng: np.random.Generator,
               jitter: float = 0.5, release: str = "dr3") -> pd.DataFrame:
    """
    Uniformly distributed field stars resampled (with replacement) from an
    empirical field sample, with ``density`` stars per square degree inside
    a cone of ``field_radius`` degrees. Astrometric values are jittered by
    ``jitter`` times their error so that repeated draws are not identical.

    For a ``release`` other than the one of the empirical sample (assumed
    DR3), the listed errors are rescaled by the ratio of the ``pygaia``
    error models at each star's magnitude; the observed values keep the
    scatter of the original release, which for the field population (several
    mas/yr wide) is a negligible approximation.
    """
    n = rng.poisson(density * cone_area(field_radius))
    rows = field.iloc[rng.integers(0, len(field), n)].reset_index(drop=True).copy()
    for name in ("pmra", "pmdec", "parallax"):
        rows[name] = rows[name] + jitter * rows[f"{name}_error"] * rng.normal(0, 1, n)
    if release != "dr3":
        new, old = gaia_uncertainties(rows["gmag"], release), gaia_uncertainties(rows["gmag"], "dr3")
        for name in ("pmra_error", "pmdec_error", "parallax_error", "gmag_error"):
            rows[name] = rows[name] * new[name] / old[name]
        rows["bp_rp_error"] = rows["bp_rp_error"] * np.hypot(new["bpmag_error"], new["rpmag_error"]) / np.hypot(old["bpmag_error"], old["rpmag_error"])
    radius = field_radius * np.sqrt(rng.random(n))
    theta = rng.random(n) * 2 * np.pi
    rows["x"], rows["y"] = radius * np.cos(theta), radius * np.sin(theta)
    rows["true_pmra"] = np.nan
    rows["true_pmdec"] = np.nan
    rows["true_gmag"] = rows["gmag"]
    rows["is_object"] = False
    return rows


def make_mock(iso: pd.DataFrame, field: pd.DataFrame, params: ObjectParameters, field_density: float,
              field_radius: float = 1.0, max_gmag: float = 21.0, seed: int = 0,
              release: str = "dr3", velocity_fraction: float = 0.0, velocity_error: float = 2.0,
              v_sys: float = 55.0, v_field: float = -20.0, sigma_field: float = 90.0) -> pd.DataFrame:
    """
    Object plus field mock catalogue in the GetGaia column format, with the
    errors of ``release``. With ``velocity_fraction > 0`` a random fraction
    of the stars gets a line-of-sight velocity (``vlos``, ``vlos_error``):
    the members from N(``v_sys``, ``params.sigma_v``), the field from a broad
    Gaussian, both perturbed by ``velocity_error``.
    """
    rng = np.random.default_rng(seed)
    members = make_object(iso, params, rng, max_gmag, release)
    contaminants = make_field(field, field_density, field_radius, rng, release=release)
    mock = pd.concat([members, contaminants], ignore_index=True)
    mock = mock[np.hypot(mock["x"], mock["y"]) <= field_radius].reset_index(drop=True)
    mock["source_id"] = np.arange(len(mock))
    if velocity_fraction > 0:
        n = len(mock)
        is_object = mock["is_object"].to_numpy(dtype=bool)
        v_true = np.where(is_object, rng.normal(v_sys, params.sigma_v, n), rng.normal(v_field, sigma_field, n))
        has_v = rng.random(n) < velocity_fraction
        mock["true_vlos"] = v_true
        mock["vlos"] = np.where(has_v, v_true + rng.normal(0, velocity_error, n), np.nan)
        mock["vlos_error"] = np.where(has_v, velocity_error, np.nan)
    return mock
