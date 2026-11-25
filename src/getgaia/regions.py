"""
Definition of the object and field regions on the sky.

The downloaded cone is split into an *object region* (an ellipse that
follows the shape of the system) and a *field region* (the elliptical
annulus between that ellipse and the edge of the cone). The split is derived
from a preliminary fit of an elliptical profile plus a uniform background to
the stars that pass a loose proper-motion pre-selection, so that the field
annulus is free of members even for elongated systems.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .geometry import cone_area
from .sky import SkyProfile, fit_with_background

log = logging.getLogger(__name__)


def preselect_proper_motion(table: pd.DataFrame, pm_guess: tuple[float, float],
                            tolerance: float = 1.0, n_sigma: float = 3.0) -> np.ndarray:
    """
    Loose proper-motion pre-selection around ``pm_guess``.

    A star is kept when, on each axis, ``|pm - guess| < tolerance + n_sigma * error``.
    """
    keep = np.ones(len(table), dtype=bool)
    for name, guess in zip(("pmra", "pmdec"), pm_guess):
        value = table[name].to_numpy(dtype=float)
        error = table[f"{name}_error"].to_numpy(dtype=float)
        keep &= np.abs(value - guess) < tolerance + n_sigma * error
    return keep


def proper_motion_candidates(table: pd.DataFrame, search_radius: float, field_radius: float, n_max: int = 5,
                             scales: tuple[float, ...] = (0.1, 0.14, 0.2, 0.28, 0.4, 0.56, 0.8, 1.0),
                             bin_width: float = 0.25, pm_max: float = 30.0, floor: float = 0.35,
                             min_significance: float = 3.0, min_stars: int = 10, n_classes: int = 10,
                             merge_radius: float = 1.5, min_candidate_stars: int = 3) -> list[dict]:
    """
    Candidate systems in proper-motion space, from the excess of a growing
    aperture around the target over the surrounding field.

    Every star contributes a Gaussian kernel of width ``sqrt(floor^2 +
    error^2)`` to a density map of the proper-motion plane (stars are
    grouped in ``n_classes`` error classes to keep the smoothing fast). The
    map of the stars within ``scale * search_radius`` is compared, for each
    scale, with that of the stars beyond ``search_radius`` scaled by the
    ratio of the areas; the difference divided by its Poisson error (the
    kernels squared, summed the same way) is the significance of the
    excess in each cell. Every local maximum above ``min_significance``,
    over all the scales, is a candidate; candidates closer than
    ``merge_radius`` (mas/yr) are the same system seen from different
    scales and only the strongest is kept, up to ``n_max`` in all, ranked
    by significance.

    For each candidate the systemic proper motion is an iterative weighted
    mean of the stars within three bins (plus their errors) of the current
    estimate, weighted by the fraction of the excess in their cell, which
    removes the field, and by their inverse squared errors; its error is
    that of the weighted mean or the scatter, whichever is larger. The
    parallax is the median of the same stars, and the radius that holds
    half of the excess counts at that proper motion (from the radial growth
    of the counts over the field rate) is a size guess. The significance is
    a ranking statistic, the maximum over many cells, not a detection: the
    field-based detection test of the membership model decides afterwards
    whether there is a system at all.

    Returns a list of dictionaries with keys ``pmra``, ``pmdec``,
    ``pmra_error``, ``pmdec_error``, ``parallax``, ``significance``,
    ``half_radius``, ``aperture_radius``, ``n_stars``; empty when nothing reaches
    the threshold.
    """
    from scipy.ndimage import gaussian_filter, maximum_filter
    pmra = table["pmra"].to_numpy(dtype=float)
    pmdec = table["pmdec"].to_numpy(dtype=float)
    parallax = table["parallax"].to_numpy(dtype=float)
    era = table["pmra_error"].to_numpy(dtype=float)
    edec = table["pmdec_error"].to_numpy(dtype=float)
    err = np.sqrt(floor ** 2 + 0.5 * (era ** 2 + edec ** 2))
    r = table["separation"].to_numpy(dtype=float) if "separation" in table else np.hypot(table["x"].to_numpy(dtype=float),
                                                                          table["y"].to_numpy(dtype=float))
    ok = (np.isfinite(pmra) & np.isfinite(pmdec) & np.isfinite(err) & (np.abs(pmra) < pm_max)
          & (np.abs(pmdec) < pm_max))
    outer = ok & (r > search_radius) & (r <= field_radius)
    if outer.sum() < min_stars:
        return []
    edges = np.arange(-pm_max, pm_max + bin_width / 2, bin_width)
    centres = 0.5 * (edges[1:] + edges[:-1])
    widths = np.geomspace(floor, max(5.0, 2 * floor), n_classes)
    cls = np.clip(np.searchsorted(widths, err), 0, n_classes - 1)

    def maps(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Smoothed counts per cell and the sum of the squared kernels (its variance)."""
        d = np.zeros((len(centres), len(centres)))
        v = np.zeros_like(d)
        for k, w in enumerate(widths):
            sel = mask & (cls == k)
            if not sel.any():
                continue
            h, _, _ = np.histogram2d(pmra[sel], pmdec[sel], bins=[edges, edges])
            s = w / bin_width
            d += gaussian_filter(h, s, mode="constant")
            # kernel^2 is a Gaussian of width w/sqrt(2) with amplitude bin^2 / (4 pi w^2)
            # (same truncation radius as the density, or the tails of d would have no variance)
            v += (gaussian_filter(h, s / np.sqrt(2.0), mode="constant", truncate=4.0 * np.sqrt(2.0))
                  * bin_width ** 2 / (4.0 * np.pi * w ** 2))
        return d, v

    d_out, v_out = maps(outer)
    area_out = np.pi * (field_radius ** 2 - search_radius ** 2)
    ix = np.clip(np.digitize(pmra, edges) - 1, 0, len(centres) - 1)
    iy = np.clip(np.digitize(pmdec, edges) - 1, 0, len(centres) - 1)
    window = int(round(1.0 / bin_width)) * 2 + 1          # local maxima within +-1 mas/yr
    peaks = []                                            # (significance, i, j, radius, inner, d_in, f)
    for scale in scales:
        radius = scale * search_radius
        inner = ok & (r <= radius)
        if inner.sum() < min_stars:
            continue
        d_in, v_in = maps(inner)
        f = np.pi * radius ** 2 / area_out
        significance = (d_in - f * d_out) / np.sqrt(v_in + f * f * v_out + 1e-9)
        local = (significance == maximum_filter(significance, size=window)) & (significance >= min_significance)
        for i, j in zip(*np.nonzero(local)):
            peaks.append((float(significance[i, j]), int(i), int(j), radius, inner, d_in, f))
    peaks.sort(key=lambda t: -t[0])
    out = []
    for sig, i, j, radius, inner, d_in, f in peaks:
        # Proper motion: excess-weighted, error-weighted mean of the stars near the cell, iterated.
        with np.errstate(divide="ignore", invalid="ignore"):
            p_excess = np.nan_to_num(np.clip((d_in - f * d_out) / np.where(d_in > 0, d_in, np.nan), 0.0, 1.0))
        p_star = p_excess[ix, iy]
        centre = (float(centres[i]), float(centres[j]))
        near = np.zeros(len(pmra), dtype=bool)
        w_ra = w_dec = np.zeros(0)
        for _ in range(6):
            near = (inner & (p_star > 0) & (np.abs(pmra - centre[0]) < 3 * bin_width + era)
                    & (np.abs(pmdec - centre[1]) < 3 * bin_width + edec))
            if near.sum() < 3:
                break
            w_ra = p_star[near] / (era[near] ** 2 + 0.1 ** 2)
            w_dec = p_star[near] / (edec[near] ** 2 + 0.1 ** 2)
            centre = (float(np.sum(w_ra * pmra[near]) / np.sum(w_ra)), float(np.sum(w_dec * pmdec[near]) / np.sum(w_dec)))
        if any(np.hypot(centre[0] - c["pmra"], centre[1] - c["pmdec"]) < merge_radius for c in out):
            continue
        n_near = int(near.sum())
        if n_near < min_candidate_stars:
            continue                                   # a single bright star can make a cell, not a system
        if n_near >= 3:
            def error(values, w):
                formal = np.sqrt(1.0 / np.sum(w))
                mean = np.sum(w * values) / np.sum(w)
                n_eff = max(np.sum(w) ** 2 / np.sum(w ** 2), 1.0)
                scatter = np.sqrt(np.sum(w * (values - mean) ** 2) / np.sum(w) / n_eff)
                return float(max(formal, scatter))
            pm_err = (error(pmra[near], w_ra), error(pmdec[near], w_dec))
        else:
            pm_err = (np.nan, np.nan)
        plx = parallax[near]
        # Size guess: radial growth of the excess counts at this proper motion over the field rate.
        sel = (ok & (np.abs(pmra - centre[0]) < 3 * bin_width + 3 * era)
               & (np.abs(pmdec - centre[1]) < 3 * bin_width + 3 * edec))
        rate = (sel & outer).sum() / area_out
        grid = np.linspace(0.01, search_radius, 200)
        counts = np.searchsorted(np.sort(r[sel & (r <= search_radius)]), grid, side="right")
        excess = counts - rate * np.pi * grid ** 2
        k = int(np.argmax(excess))
        half_radius = float(grid[int(np.argmax(excess >= 0.5 * excess[k]))]) if excess[k] > 0 else float(radius)
        out.append(dict(pmra=centre[0], pmdec=centre[1], pmra_error=pm_err[0], pmdec_error=pm_err[1],
                        parallax=float(np.nanmedian(plx)) if np.isfinite(plx).any() else 0.0,
                        significance=sig, half_radius=half_radius, aperture_radius=float(radius), n_stars=n_near))
        if len(out) >= n_max:
            break
    return out


def proper_motion_peak(table: pd.DataFrame, search_radius: float, field_radius: float,
                       min_significance: float = 3.0, **kwargs) -> Optional[tuple]:
    """
    Strongest candidate of :func:`proper_motion_candidates`, as the tuple
    ``(pmra, pmdec, parallax, significance, half_radius, pmra_error,
    pmdec_error, n_stars)``, or ``None``.
    """
    cands = proper_motion_candidates(table, search_radius, field_radius, n_max=1,
                                     min_significance=min_significance, **kwargs)
    if not cands:
        return None
    c = cands[0]
    return (c["pmra"], c["pmdec"], c["parallax"], c["significance"], c["half_radius"],
            c["pmra_error"], c["pmdec_error"], c["n_stars"])


def estimate_distance(table: pd.DataFrame, pm: tuple[float, float], search_radius: float, field_radius: float,
                      radius: Optional[float] = None, window: float = 0.75, trgb_abs_mag: float = -3.5,
                      min_parallax_snr: float = 5.0, min_parallax: float = 0.05, min_tip_stars: int = 20,
                      bin_width: float = 0.2) -> Optional[dict]:
    """
    Distance of the system from the data alone, for a run that knows only
    its position: the parallax of the stars at the proper-motion peak when
    it is significant, otherwise the tip of the red giant branch.

    The stars within ``window`` (plus twice their error) of ``pm`` inside
    ``radius`` are compared with those of the field beyond the search
    radius, scaled by the areas. The parallax is the excess-weighted mean
    over parallax bins; it gives the distance when it exceeds
    ``min_parallax`` at ``min_parallax_snr``. Otherwise the luminosity
    function of the excess (stars with a parallax consistent with zero) is
    scanned from bright to faint: the magnitude at which the cumulative
    excess reaches five stars at three sigma is the onset of the giant
    branch, taken as the tip at ``trgb_abs_mag`` (no extinction
    correction); at least ``min_tip_stars`` must follow within 1.5 mag.
    Returns ``None`` when neither works.
    """
    pmra = table["pmra"].to_numpy(dtype=float)
    pmdec = table["pmdec"].to_numpy(dtype=float)
    era = table["pmra_error"].to_numpy(dtype=float)
    edec = table["pmdec_error"].to_numpy(dtype=float)
    plx = table["parallax"].to_numpy(dtype=float)
    eplx = table["parallax_error"].to_numpy(dtype=float)
    gmag = table["phot_g_mean_mag"].to_numpy(dtype=float) if "phot_g_mean_mag" in table else np.full(len(table), np.nan)
    r = table["separation"].to_numpy(dtype=float) if "separation" in table else np.hypot(table["x"].to_numpy(dtype=float),
                                                                          table["y"].to_numpy(dtype=float))
    radius = min(max(radius, 0.1), search_radius) if radius else search_radius
    comp = (np.isfinite(pmra) & np.isfinite(pmdec) & (np.abs(pmra - pm[0]) < window + 2 * era)
            & (np.abs(pmdec - pm[1]) < window + 2 * edec))
    inner = comp & (r <= radius)
    outer = comp & (r > search_radius) & (r <= field_radius)
    f = np.pi * radius ** 2 / (np.pi * (field_radius ** 2 - search_radius ** 2))
    out = {"aperture_radius": float(radius), "n_in_aperture": int(inner.sum()),
           "n_field_in_aperture_expected": float(f * outer.sum())}
    # Parallax: excess-weighted mean over bins.
    ok = np.isfinite(plx)
    edges = np.arange(-2.0, 5.0 + 1e-6, 0.05)
    centres = 0.5 * (edges[1:] + edges[:-1])
    h_in, _ = np.histogram(plx[inner & ok], bins=edges)
    h_out, _ = np.histogram(plx[outer & ok], bins=edges)
    excess = np.clip(h_in - f * h_out, 0, None)
    total = excess.sum()
    if total > 0:
        mean = float((excess * centres).sum() / total)
        var = (h_in + f * f * h_out) * (centres - mean) ** 2
        err = float(np.sqrt(var.sum()) / total)
        out.update(parallax_excess=mean, parallax_excess_error=err)
        if mean > min_parallax and err > 0 and mean / err >= min_parallax_snr:
            out.update(method="parallax", distance_kpc=float(1.0 / mean))
            return out
    # Tip of the red giant branch: onset of the excess luminosity function.
    far = ok & (plx < 3.0 * eplx + 0.1) & np.isfinite(gmag)
    edges = np.arange(10.0, 21.0 + 1e-6, bin_width)
    h_in, _ = np.histogram(gmag[inner & far], bins=edges)
    h_out, _ = np.histogram(gmag[outer & far], bins=edges)
    excess = h_in - f * h_out
    cum = np.cumsum(excess)
    cum_err = np.sqrt(np.cumsum(h_in + f * f * h_out) + 1.0)
    onset = np.flatnonzero((cum >= 5.0) & (cum / cum_err >= 3.0))
    if onset.size:
        k = int(onset[0])
        tip = float(edges[k])
        n_tip = float(excess[k:k + int(round(1.5 / bin_width))].sum())
        out.update(trgb_gmag=tip, n_tip_stars=n_tip)
        if n_tip >= min_tip_stars:
            out.update(method="trgb", distance_kpc=float(10.0 ** ((tip - trgb_abs_mag + 5.0) / 5.0) / 1000.0))
            return out
    return None


@dataclass
class Regions:
    """
    Object and field regions of the downloaded cone.

    Parameters
    ----------
    field_radius
        Radius (deg) of the downloaded cone.
    profile
        Elliptical profile defining the shape of the object region (its
        centre, ellipticity and position angle); ``None`` for a circle.
    inner_radius
        Semi-major axis (deg) of the ellipse separating object and field.
    """

    field_radius: float
    inner_radius: float
    profile: Optional[SkyProfile] = None
    object_fraction: Optional[float] = None    # from the preliminary fit
    n_preselected: Optional[int] = None
    source: str = "fit"                        # "fit", "fixed-centre", "literature" or "circle"
    literature_shape: Optional[tuple[float, float, float]] = None   # (r_h deg, ellipticity, PA) used for the validation
    passes: int = 1                              # 2 when the regions were redrawn from the fitted profile
    light_outside_final: Optional[float] = None  # fraction of the fitted profile in the annulus
    fallback_radius: float = 0.15
    max_size_ratio: float = 3.0
    area_total: float = field(init=False)
    area_object: float = field(init=False)

    def __post_init__(self):
        self.area_total = cone_area(self.field_radius)
        if self.profile is None:
            self.area_object = cone_area(min(self.inner_radius, self.field_radius))
        else:
            self.area_object = self.profile.area_inside(self.inner_radius)
        self.area_field = self.area_total - self.area_object

    @classmethod
    def circular(cls, search_radius: float, field_radius: float) -> "Regions":
        """Circle of radius ``search_radius`` inside a cone of ``field_radius``."""
        return cls(field_radius=field_radius, inner_radius=search_radius)

    def radius(self, x, y) -> np.ndarray:
        """Elliptical radius (deg) of the points; plain radius for a circle."""
        if self.profile is None:
            return np.hypot(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        return self.profile.elliptical_radius(x, y)

    def object_mask(self, x, y) -> np.ndarray:
        return self.radius(x, y) <= self.inner_radius

    def field_mask(self, x, y) -> np.ndarray:
        return ~self.object_mask(x, y)

    def light_outside(self, profile: SkyProfile, n_grid: int = 800) -> float:
        """Fraction of the mass of ``profile`` (normalised over the cone) that falls in the field annulus."""
        edge = np.linspace(-self.field_radius, self.field_radius, n_grid + 1)
        centre = 0.5 * (edge[1:] + edge[:-1])
        gx, gy = np.meshgrid(centre, centre)
        inside = gx ** 2 + gy ** 2 <= self.field_radius ** 2
        pdf = profile.pdf(gx[inside], gy[inside]) * (edge[1] - edge[0]) ** 2
        outside = self.field_mask(gx[inside], gy[inside])
        total = pdf.sum()
        return float(pdf[outside].sum() / total) if total > 0 else 0.0

    def redefined(self, profile: SkyProfile, n_object: float, n_field: float, contrast: float = 0.1,
                  min_half_light_radii: float = 3.0, max_half_light_radii: float = 5.0,
                  max_fraction_of_field: float = 0.9, min_inner: Optional[float] = None) -> "Regions":
        """
        The same regions redrawn from ``profile`` (e.g. the one fitted by the
        membership model); ``min_inner`` (e.g. a boundary given by the user)
        is a lower bound of the new boundary.
        """
        inner = contrast_boundary(profile, n_object, n_field, self.field_radius, contrast, min_half_light_radii,
                                  max_half_light_radii, max_fraction_of_field)
        if min_inner is not None:
            inner = max(inner, min(float(min_inner), max_fraction_of_field * self.field_radius))
        return Regions(field_radius=self.field_radius, inner_radius=inner, profile=profile.copy(),
                       object_fraction=n_object / max(n_object + n_field, 1e-12), n_preselected=self.n_preselected,
                       source=self.source, literature_shape=self.literature_shape, fallback_radius=self.fallback_radius,
                       max_size_ratio=self.max_size_ratio)

    def with_field_fraction(self, fraction: float) -> "Regions":
        """
        Copy whose field annulus has ``fraction`` of its area: the geometry
        seen by a model trained on a random ``fraction`` of the annulus
        stars (densities per area are then unchanged).
        """
        import copy
        out = copy.copy(self)
        out.area_field = self.area_field * fraction
        out.area_total = out.area_object + out.area_field
        return out

    def profile_problem(self, profile: SkyProfile) -> Optional[str]:
        """Validation of a refitted profile with the criteria of the preliminary fit (``None`` when acceptable)."""
        return profile_problem(profile, self.literature_shape, self.fallback_radius, self.max_size_ratio)

    def to_dict(self) -> dict:
        out = {
            "field_radius": self.field_radius,
            "object_boundary_radius": self.inner_radius,
            "area_total": self.area_total,
            "area_object": self.area_object,
            "area_field": self.area_field,
            "n_preselected": self.n_preselected,
            "preliminary_object_fraction": self.object_fraction,
            "preliminary_profile_source": self.source,
            "n_passes": self.passes,
            "profile_light_in_annulus": self.light_outside_final,
        }
        if self.profile is not None:
            out.update({f"preliminary_profile_{k}": v for k, v in self.profile.to_dict().items()})
        return out


def contrast_boundary(profile: SkyProfile, n_object: float, n_field: float, field_radius: float, contrast: float = 0.1,
                      min_half_light_radii: float = 3.0, max_half_light_radii: float = 5.0,
                      max_fraction_of_field: float = 0.9) -> float:
    """
    Semi-major axis of the object region: the elliptical radius where the
    object density, N_obj f(R), falls below ``contrast`` times the mean
    field density N_field / A, bounded between ``min_half_light_radii`` and
    ``max_half_light_radii`` of the profile and ``max_fraction_of_field``
    of the cone.
    """
    area = cone_area(field_radius)
    grid = np.linspace(0.0, field_radius, 2000)
    along_major = profile.pdf(profile.x0 + grid * np.sin(np.deg2rad(profile.position_angle)),
                              profile.y0 + grid * np.cos(np.deg2rad(profile.position_angle)))
    below = n_object * along_major < contrast * max(n_field, 1e-12) / area
    inner_radius = float(grid[np.argmax(below)]) if below.any() else np.inf
    floor = min_half_light_radii * profile.half_light_radius
    ceiling = min(max_fraction_of_field * field_radius, max_half_light_radii * profile.half_light_radius)
    ceiling = max(ceiling, floor)
    chosen = float(np.clip(inner_radius, floor, ceiling))
    if inner_radius > max_fraction_of_field * field_radius:
        log.warning("The object dominates out to %.2f deg; the field annulus starts at %.2f deg "
                    "(%.0f%% of the field radius). Consider a larger --field-radius.",
                    inner_radius, ceiling, 100 * max_fraction_of_field)
    elif inner_radius > ceiling:
        log.info("Contrast boundary (%.2f deg) capped at %.0f half-light radii (%.2f deg).",
                 inner_radius, max_half_light_radii, ceiling)
    return chosen


def profile_problem(profile: SkyProfile, literature_shape: Optional[tuple[float, float, float]] = None,
                    fallback_radius: float = 0.15, max_size_ratio: float = 3.0) -> Optional[str]:
    """
    Why a fitted profile is not acceptable (``None`` when it is).

    A fit is rejected when the profile reaches its size bound, when the
    target falls outside the fitted half-light ellipse, when the fitted
    centre lies farther than one literature half-light radius (or, without
    a literature shape, than the fitted half-light radius or
    ``fallback_radius``) from the target, or when the fitted size differs
    from the literature one by more than ``max_size_ratio``.
    """
    if profile.at_bound:
        return "profile at its size bound"
    offset = float(np.hypot(profile.x0, profile.y0))
    target_radius = float(profile.elliptical_radius(0.0, 0.0))
    if literature_shape is not None:
        rh_lit = float(literature_shape[0])
        if target_radius > profile.half_light_radius or offset > rh_lit:
            return f"centre {offset:.3f} deg from the target (literature r_h {rh_lit:.3f} deg)"
        ratio = profile.half_light_radius / max(rh_lit, 1e-6)
        if ratio > max_size_ratio or ratio < 1.0 / max_size_ratio:
            return f"half-light radius {profile.half_light_radius:.3f} deg vs {rh_lit:.3f} deg in the literature"
    elif offset > max(profile.half_light_radius, fallback_radius):
        return f"centre {offset:.3f} deg from the target"
    return None


def define_regions(table: pd.DataFrame, field_radius: float, pm_guess: Optional[tuple[float, float]],
                   profile_kind: str = "exponential", pm_tolerance: float = 1.0,
                   contrast: float = 0.1, inner_radius: Optional[float] = None,
                   initial_scale: float = 0.1, min_half_light_radii: float = 3.0,
                   max_fraction_of_field: float = 0.9, max_stars: int = 30000,
                   literature_shape: Optional[tuple[float, float, float]] = None,
                   fallback_radius: float = 0.15, max_half_light_radii: float = 5.0,
                   max_size_ratio: float = 3.0, literature_label: str = "literature") -> Regions:
    """
    Fit a preliminary elliptical profile and define the object/field regions.

    Parameters
    ----------
    table
        Stars with tangent-plane coordinates ``x``, ``y`` and proper motions.
    field_radius
        Radius (deg) of the downloaded cone.
    pm_guess
        Systemic proper motion used for the pre-selection; ``None`` skips it.
    profile_kind
        ``"exponential"`` or ``"plummer"``.
    pm_tolerance
        Tolerance (mas/yr) of the pre-selection.
    contrast
        The object region extends to the elliptical radius where the
        object's surface density falls below ``contrast`` times the field
        density (from the preliminary fit).
    inner_radius
        Explicit semi-major axis (deg) of the object/field boundary,
        bypassing the contrast rule.
    min_half_light_radii, max_fraction_of_field
        Floor (in half-light radii) and ceiling (as a fraction of
        ``field_radius``) of the boundary.
    max_stars
        At most this many pre-selected stars enter the preliminary fit.
    literature_shape
        ``(half_light_radius_deg, ellipticity, position_angle_deg)`` from
        the literature. It is the starting point of the fit and the
        reference of its validation: the fit fails when the profile reaches
        its size bound, when the target falls outside the fitted half-light
        ellipse or farther than the literature half-light radius from the
        fitted centre, or when the fitted size differs from the literature
        one by more than ``max_size_ratio``. A failed fit is repeated with
        the centre fixed on the target; if that fails too, the literature
        shape is used as it is. Without a literature shape the validation
        uses the fitted size and ``fallback_radius``, and the fallback is a
        circle.
    fallback_radius
        Radius (deg) of the circle centred on the target used when the fit
        fails and no literature shape is available.
    max_half_light_radii
        Ceiling of the object/field boundary from the contrast rule, in
        half-light radii (an exponential profile holds 99 per cent of its
        light within 4).
    max_size_ratio
        Largest acceptable ratio between the fitted and the literature
        half-light radii, either way.
    """
    x = table["x"].to_numpy(dtype=float)
    y = table["y"].to_numpy(dtype=float)
    if pm_guess is not None:
        weights = preselect_proper_motion(table, pm_guess, pm_tolerance).astype(float)
        log.info("Proper-motion pre-selection: %d of %d stars within %.1f mas/yr (+3 sigma) of %s.",
                 int(weights.sum()), len(table), pm_tolerance, np.round(pm_guess, 3))
    else:
        weights = np.ones(len(table))
        log.warning("No proper-motion guess: the preliminary sky fit uses all stars.")

    # The preliminary fit only needs the shape: a random subset is enough.
    use = np.flatnonzero(weights > 0)
    if len(use) > max_stars:
        use = np.random.default_rng(0).choice(use, size=max_stars, replace=False)
    scale_factor = 1.67835 if profile_kind == "exponential" else 1.0
    initial = None
    if literature_shape is not None:
        rh_lit, ell_lit, pa_lit = literature_shape
        initial = SkyProfile(kind=profile_kind, x0=0.0, y0=0.0, ellipticity=float(ell_lit), position_angle=float(pa_lit),
                             scale=rh_lit / scale_factor, region_radius=field_radius, fitted=True)

    def validate(profile: SkyProfile) -> Optional[str]:
        return profile_problem(profile, literature_shape, fallback_radius, max_size_ratio)

    profile, fraction = fit_with_background(x[use], y[use], field_radius, profile_kind, weights[use],
                                            scale=initial_scale, initial=initial)
    log.info("Preliminary profile: centre offset (%.4f, %.4f) deg, ellipticity %.3f, PA %.1f deg, "
             "half-light radius %.4f deg, object fraction %.3f", profile.x0, profile.y0,
             profile.ellipticity, profile.position_angle, profile.half_light_radius, fraction)

    # Fallbacks when the fit has failed (it wandered to a large-scale
    # structure of the field or away from the target): first the centre is
    # fixed on the target, then the whole literature shape.
    problem = validate(profile)
    fallback = "fit"
    if problem is not None and literature_shape is not None:
        log.warning("Preliminary profile fit failed (%s): refitting with the centre fixed on the target.", problem)
        profile, fraction = fit_with_background(x[use], y[use], field_radius, profile_kind, weights[use],
                                                initial=initial, fix_center=True)
        problem = validate(profile)
        fallback = "fixed-centre"
        log.info("Fixed-centre profile: ellipticity %.3f, PA %.1f deg, half-light radius %.4f deg, object fraction %.3f",
                 profile.ellipticity, profile.position_angle, profile.half_light_radius, fraction)
    if problem is not None:
        if literature_shape is not None:
            rh, ell, pa = literature_shape
            profile = initial.copy()
            fallback = literature_label
            log.warning("Profile fit failed (%s): using the %s shape (r_h %.3f deg, e %.2f, PA %.0f) "
                        "centred on the target.", problem, literature_label, rh, ell, pa)
        else:
            profile = SkyProfile(kind=profile_kind, x0=0.0, y0=0.0, ellipticity=0.0, position_angle=0.0,
                                 scale=fallback_radius / scale_factor, region_radius=field_radius, fitted=True)
            fallback = "circle"
            log.warning("Preliminary profile fit failed (%s): using a circle of %.2f deg centred on the target.",
                        problem, fallback_radius)
        if inner_radius is None:
            inner_radius = max(min_half_light_radii * profile.half_light_radius, fallback_radius)

    if inner_radius is None:
        n_total = weights.sum()
        inner_radius = contrast_boundary(profile, fraction * n_total, (1.0 - fraction) * n_total, field_radius, contrast,
                                         min_half_light_radii, max_half_light_radii, max_fraction_of_field)
    elif inner_radius > max_fraction_of_field * field_radius:
        # An explicit boundary (e.g. from the literature half-light radius)
        # must leave a control annulus inside the cone.
        log.warning("The requested object boundary (%.2f deg) leaves no field annulus inside the %.2f deg cone; "
                    "it is reduced to %.2f deg. Consider a larger --field-radius.", inner_radius, field_radius,
                    max_fraction_of_field * field_radius)
        inner_radius = max_fraction_of_field * field_radius
    regions = Regions(field_radius=field_radius, inner_radius=inner_radius, profile=profile,
                      object_fraction=fraction, n_preselected=int(weights.sum()), source=fallback,
                      literature_shape=literature_shape, fallback_radius=fallback_radius, max_size_ratio=max_size_ratio)
    n_field_stars = int(regions.field_mask(x, y).sum())
    log.info("Object region: ellipse of semi-major axis %.3f deg (%.2f deg^2); field annulus: %.2f deg^2 "
             "with %d stars.", inner_radius, regions.area_object, regions.area_field, n_field_stars)
    return regions
