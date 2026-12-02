"""
Elliptical surface-density profiles for the spatial term of the membership
model.

The profile is fitted by weighted maximum likelihood to the tangent-plane
positions of the stars, each weighted by its current membership probability.
It is normalised numerically over the observed circular region so that it
can be used directly as the spatial probability density of the members.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

log = logging.getLogger(__name__)

PROFILES = ("exponential", "plummer")
AT_BOUND_FRACTION = 0.95        # of the largest scale radius allowed: the profile is at its size bound
AT_BOUND_EVALUATIONS = 150      # consecutive evaluations at the bound after which the fit stops
REFIT_ITERATIONS = 500          # simplex iterations of a fit that starts from a previous solution (first fit: 4000)


class _ProfileAtBound(Exception):
    """Raised inside the fit of a profile whose scale radius stays at its upper bound."""


_GRID_CACHE: dict = {}      # (region_radius, n_grid) -> grid cells inside the circle


def elliptical_radius(x, y, x0, y0, ellipticity, position_angle):
    """
    Elliptical radius (semi-major axis of the ellipse through each point).

    ``position_angle`` is measured from North (+y) towards East (+x), in
    degrees; ``ellipticity`` is ``1 - b/a``.
    """
    theta = np.deg2rad(position_angle)
    dx, dy = np.asarray(x) - x0, np.asarray(y) - y0
    along = dx * np.sin(theta) + dy * np.cos(theta)     # along the major axis
    across = dx * np.cos(theta) - dy * np.sin(theta)    # along the minor axis
    return np.hypot(along, across / max(1.0 - ellipticity, 1e-3))


def profile_shape(radius, scale, kind: str):
    """Un-normalised surface density as a function of elliptical radius."""
    if kind == "exponential":
        return np.exp(-radius / scale)
    if kind == "plummer":
        return (1.0 + (radius / scale) ** 2) ** -2
    raise ValueError(f"Unknown profile '{kind}'; choose from {PROFILES}")


def moment_estimates(x, y, weights, kind: str):
    """
    Centre, ellipticity, position angle and scale radius from the weighted
    first and second moments of the positions.

    For an exponential profile the mean elliptical radius is ``2 * scale``;
    for a Plummer profile the half-mass radius equals ``scale``.
    """
    total = weights.sum()
    x0 = (weights * x).sum() / total
    y0 = (weights * y).sum() / total
    dx, dy = x - x0, y - y0
    cxx = (weights * dx * dx).sum() / total
    cyy = (weights * dy * dy).sum() / total
    cxy = (weights * dx * dy).sum() / total
    values, vectors = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
    major = vectors[:, 1]                                   # eigenvector of the largest eigenvalue
    position_angle = np.degrees(np.arctan2(major[0], major[1])) % 180.0
    ellipticity = 1.0 - np.sqrt(max(values[0], 1e-12) / max(values[1], 1e-12))
    radius = elliptical_radius(x, y, x0, y0, ellipticity, position_angle)
    if kind == "exponential":
        scale = 0.5 * (weights * radius).sum() / total
    else:
        order = np.argsort(radius)
        cumulative = np.cumsum(weights[order]) / total
        scale = radius[order][np.searchsorted(cumulative, 0.5)]
    return x0, y0, ellipticity, position_angle, max(scale, 1e-3)


@dataclass
class SkyProfile:
    """
    Elliptical surface-density profile normalised over a circle of radius
    ``region_radius`` centred on the origin of the tangent plane.

    Attributes are in degrees except ``ellipticity`` (dimensionless) and
    ``position_angle`` (degrees from North through East).
    """

    kind: str = "exponential"
    x0: float = 0.0
    y0: float = 0.0
    ellipticity: float = 0.0
    position_angle: float = 0.0
    scale: float = 0.1
    region_radius: float = 1.0
    n_grid: int = 400
    fitted: bool = False
    at_bound: bool = False
    # Upper bound of the scale radius as a fraction of the region radius. A
    # bounded profile cannot degenerate into a uniform distribution, which
    # would let the object component absorb a uniform field population.
    max_scale_fraction: float = 0.15

    @property
    def half_light_radius(self) -> float:
        """Semi-major axis enclosing half of the (untruncated) profile mass."""
        return 1.67835 * self.scale if self.kind == "exponential" else self.scale

    def _grid(self):
        """Centres of the grid cells inside the observed circle and the cell area (cached)."""
        key = (float(self.region_radius), int(self.n_grid))
        if key not in _GRID_CACHE:
            edge = np.linspace(-self.region_radius, self.region_radius, self.n_grid + 1)
            centre = 0.5 * (edge[1:] + edge[:-1])
            gx, gy = np.meshgrid(centre, centre, indexing="ij")
            inside = gx ** 2 + gy ** 2 <= self.region_radius ** 2
            if len(_GRID_CACHE) > 8:
                _GRID_CACHE.clear()
            _GRID_CACHE[key] = (gx[inside], gy[inside], (edge[1] - edge[0]) ** 2)
        return _GRID_CACHE[key]

    def _normalisation(self, x0, y0, ellipticity, position_angle, scale) -> float:
        """Integral of the un-normalised profile over the observed circle."""
        gx, gy, cell = self._grid()
        radius = elliptical_radius(gx, gy, x0, y0, ellipticity, position_angle)
        return float(profile_shape(radius, scale, self.kind).sum() * cell)

    def log_pdf(self, x, y) -> np.ndarray:
        """Log of the normalised surface density (per deg^2) at (x, y)."""
        radius = elliptical_radius(x, y, self.x0, self.y0, self.ellipticity, self.position_angle)
        norm = self._normalisation(self.x0, self.y0, self.ellipticity, self.position_angle, self.scale)
        return np.log(profile_shape(radius, self.scale, self.kind)) - np.log(norm)

    def pdf(self, x, y) -> np.ndarray:
        return np.exp(self.log_pdf(x, y))

    # ------------------------------------------------------------------
    def fit(self, x, y, weights=None, fix_center: bool = False) -> "SkyProfile":
        """
        Weighted maximum-likelihood fit of the profile parameters.

        Parameters
        ----------
        x, y : arrays
            Tangent-plane positions (deg) of all stars in the region.
        weights : array, optional
            Membership weight of each star (0-1).
        fix_center
            Keep the centre at the current ``(x0, y0)``.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        weights = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
        use = weights > 0
        x, y, weights = x[use], y[use], weights[use]
        total = weights.sum()
        if total <= 0:
            return self

        # Parameters are transformed to an unconstrained space:
        # ellipticity = 0.95 * sigmoid(u), scale = scale_max * sigmoid(v).
        scale_max = self.max_scale_fraction * self.region_radius

        def unpack(params):
            if fix_center:
                u, v, theta = params
                x0, y0 = self.x0, self.y0
            else:
                x0, y0, u, v, theta = params
            ellipticity = 0.95 / (1.0 + np.exp(-u))
            scale = scale_max / (1.0 + np.exp(-v))
            return x0, y0, ellipticity, theta, scale

        # A profile at its upper size bound has no well-defined optimum: in the unconstrained variable the
        # likelihood is nearly flat and the simplex only stops at its maximum number of iterations, about a
        # minute per fit, with a result that is flagged and rejected anyway. The search is stopped once the
        # scale has stayed at the bound for AT_BOUND_EVALUATIONS evaluations in a row, and the best point
        # seen is kept.
        track = {"at_bound": 0, "best": None, "value": np.inf}

        def negative_log_likelihood(params):
            x0, y0, ellipticity, theta, scale = unpack(params)
            radius = elliptical_radius(x, y, x0, y0, ellipticity, theta)
            log_shape = np.log(profile_shape(radius, scale, self.kind))
            norm = self._normalisation(x0, y0, ellipticity, theta, scale)
            value = -(weights * log_shape).sum() + total * np.log(norm)
            if np.isfinite(value) and value < track["value"]:
                track["value"], track["best"] = value, np.array(params, dtype=float)
            track["at_bound"] = track["at_bound"] + 1 if scale > AT_BOUND_FRACTION * scale_max else 0
            if track["at_bound"] >= AT_BOUND_EVALUATIONS and track["best"] is not None:
                raise _ProfileAtBound
            return value

        # Starting point from the weighted second moments of the positions:
        # they give the orientation, flattening and size directly, which
        # avoids the degenerate (ellipticity = 0) corner where the position
        # angle is undefined.
        warm = bool(self.fitted)
        if warm:          # warm start from the previous solution
            x0, y0, e0, pa0, scale0 = self.x0, self.y0, self.ellipticity, self.position_angle, self.scale
        else:
            x0, y0, e0, pa0, scale0 = moment_estimates(x, y, weights, self.kind)
        if fix_center:
            x0, y0 = self.x0, self.y0
        e0 = np.clip(e0, 0.02, 0.9)
        s0 = np.clip(scale0 / scale_max, 0.01, 0.99)
        start = [np.log(e0 / (0.95 - e0)), np.log(s0 / (1.0 - s0)), pa0]
        if not fix_center:
            start = [x0, y0] + start

        try:
            # A fit that starts from the solution of the previous step of the EM only has to follow the change
            # of the weights. With few or weak members some directions are flat and the simplex would use all
            # its iterations at every step; the EM converges all the same with a partial maximisation.
            solution = minimize(negative_log_likelihood, start, method="Nelder-Mead",
                                options={"xatol": 1e-4, "fatol": 1e-3, "adaptive": True,
                                         "maxiter": REFIT_ITERATIONS if warm else 4000}).x
        except _ProfileAtBound:
            solution = track["best"]
        self.x0, self.y0, self.ellipticity, theta, self.scale = unpack(solution)
        self.position_angle = float(theta % 180.0)
        self.fitted = True
        self.at_bound = self.scale > 0.95 * scale_max
        if self.at_bound:
            log.warning("Profile scale radius at its upper bound (%.3f deg): the spatial model may be absorbing "
                        "a large-scale structure of the field (e.g. a density gradient or a nearby system).",
                        self.scale)
        return self

    def elliptical_radius(self, x, y) -> np.ndarray:
        """Elliptical (semi-major axis) radius of the points with respect to this profile."""
        return elliptical_radius(x, y, self.x0, self.y0, self.ellipticity, self.position_angle)

    def area_inside(self, radius: float) -> float:
        """Area (deg^2) of the region ``elliptical_radius <= radius`` within the observed circle."""
        gx, gy, cell = self._grid()
        return float((self.elliptical_radius(gx, gy) <= radius).sum() * cell)

    def copy(self) -> "SkyProfile":
        return SkyProfile(**{k: getattr(self, k) for k in self.__dataclass_fields__})

    def to_dict(self) -> dict:
        """The parameters of the profile: kind, center offset from the target (deg, tangent plane), shape, sizes."""
        return {
            "kind": self.kind,
            "center_x": float(self.x0), "center_y": float(self.y0),
            "ellipticity": float(self.ellipticity),
            "position_angle": float(self.position_angle),
            "scale_radius": float(self.scale),
            "half_light_radius": float(self.half_light_radius),
            "at_size_bound": bool(self.at_bound),
        }


def fit_with_background(x, y, region_radius: float, kind: str = "exponential", weights=None,
                        scale: float = 0.1, n_iter: int = 20, tol: float = 1e-3,
                        initial: SkyProfile | None = None, fix_center: bool = False) -> tuple[SkyProfile, float]:
    """
    Fit an elliptical profile plus a uniform background to the positions by
    expectation maximisation.

    Parameters
    ----------
    x, y : arrays
        Tangent-plane positions (deg) of the stars inside the circle of
        radius ``region_radius``.
    weights : array, optional
        Prior weight of each star (e.g. 1 for stars passing a proper-motion
        pre-selection, 0 otherwise).
    scale
        Initial scale radius (deg), used when ``initial`` is not given.
    initial
        Starting profile (e.g. the literature centre, ellipticity, position
        angle and size); its centre is kept when ``fix_center`` is true.

    Returns
    -------
    profile : SkyProfile
        The fitted profile (normalised over the circle).
    object_fraction : float
        Fraction of the (weighted) stars belonging to the profile.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    area = np.pi * region_radius ** 2
    if initial is not None:
        profile = initial.copy()
        profile.kind, profile.region_radius, profile.fitted = kind, region_radius, True
        inside = profile.elliptical_radius(x, y) < 2.0 * profile.scale
    else:
        profile = SkyProfile(kind=kind, region_radius=region_radius, scale=scale)
        inside = np.hypot(x, y) < 2.0 * scale

    # Start with everything within two initial scale radii as object.
    member = np.where(weights * inside > 0, 0.9, 0.1) * (weights > 0)
    fraction = member.sum() / max(weights.sum(), 1e-12)
    for _ in range(n_iter):
        profile.fit(x, y, weights=weights * member, fix_center=fix_center)
        log_object = np.log(max(fraction, 1e-12)) + profile.log_pdf(x, y)
        log_field = np.log(max(1.0 - fraction, 1e-12)) - np.log(area)
        new_member = np.exp(log_object - np.logaddexp(log_object, log_field)) * (weights > 0)
        new_fraction = (weights * new_member).sum() / max(weights.sum(), 1e-12)
        change = np.abs(new_member - member).mean()
        member, fraction = new_member, new_fraction
        if change < tol:
            break
    return profile, float(fraction)
