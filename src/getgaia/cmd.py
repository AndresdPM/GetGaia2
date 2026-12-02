"""
Colour-magnitude density estimation with per-star photometric uncertainties.

The density of a population in the colour-magnitude diagram (CMD) is
estimated with a Gaussian kernel whose width is, for each star, the
quadrature sum of the star's own photometric errors and a smoothing floor
(a heteroscedastic kernel density estimate). To keep the cost linear in the
number of stars, the stars are deposited on a fine grid in groups of similar
kernel width, and each group is smoothed with a separable Gaussian filter.

The likelihood of *observing* a star at a given CMD position is the
population density convolved with that star's own error ellipse. This is
what :meth:`CMDDensity.evaluate` returns, so faint stars with large errors
are naturally compared with a broader density than bright, precise stars.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

LOG_2PI = np.log(2.0 * np.pi)
MAX_KERNEL_WIDTH = 1.0      # mag: largest kernel width of a star in colour or magnitude


class CMDDensity:
    """
    Heteroscedastic kernel density estimate on a (colour, magnitude) grid.

    Parameters
    ----------
    color_range, mag_range
        Extent of the grid (mag).
    pixel
        Grid step ``(colour, magnitude)`` in mag.
    floor
        Minimum kernel width ``(colour, magnitude)`` in mag, added in
        quadrature to the photometric errors. It sets the smoothing for
        bright stars whose errors are tiny.
    n_classes
        Number of kernel-width groups used to approximate the per-star widths.
    background
        Fraction of the total mass spread uniformly over the grid. It
        prevents zero likelihoods far from the data.
    """

    def __init__(self, color_range=(-1.0, 4.0), mag_range=(5.0, 22.0), pixel=(0.01, 0.02),
                 floor=(0.02, 0.02), n_classes: int = 12, background: float = 1e-3):
        self.color_range = tuple(color_range)
        self.mag_range = tuple(mag_range)
        self.pixel = tuple(pixel)
        self.floor = tuple(floor)
        self.n_classes = int(n_classes)
        self.background = float(background)

        self.n_color = int(np.ceil((self.color_range[1] - self.color_range[0]) / self.pixel[0]))
        self.n_mag = int(np.ceil((self.mag_range[1] - self.mag_range[0]) / self.pixel[1]))
        self.grid: np.ndarray | None = None        # density per mag^2, shape (n_color, n_mag)
        self.total_weight: float = 0.0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @property
    def grid_area(self) -> float:
        return (self.color_range[1] - self.color_range[0]) * (self.mag_range[1] - self.mag_range[0])

    def _bandwidths(self, color_err, mag_err):
        """Kernel widths (colour, magnitude) for each star."""
        color_err = np.nan_to_num(np.asarray(color_err, dtype=float), nan=0.0, posinf=MAX_KERNEL_WIDTH)
        mag_err = np.nan_to_num(np.asarray(mag_err, dtype=float), nan=0.0, posinf=MAX_KERNEL_WIDTH)
        # The widths are capped. In Gaia DR4 a few faint sources have colour errors of hundreds of magnitudes
        # (BP or RP fluxes compatible with zero; the largest one of DR3 is below 1 mag). The representative width
        # of a class is the rms of its stars, so one of them gave the whole class of the faintest stars a kernel
        # of thousands of pixels: no colour information for any of them, and tens of seconds per smoothing.
        return (np.minimum(np.hypot(color_err, self.floor[0]), MAX_KERNEL_WIDTH),
                np.minimum(np.hypot(mag_err, self.floor[1]), MAX_KERNEL_WIDTH))

    def _classes(self, sigma_c, sigma_m):
        """
        Split stars into ``n_classes`` groups of similar kernel width.

        Returns the class label of each star and the representative width of
        every class (colour and magnitude). Errors are mostly a function of
        magnitude, so a single ranking by the geometric mean width suffices.
        """
        size = np.sqrt(sigma_c * sigma_m)
        if len(size) == 0:
            return np.zeros(0, dtype=int), np.zeros(0), np.zeros(0)
        edges = np.unique(np.quantile(size, np.linspace(0, 1, self.n_classes + 1)))
        if len(edges) < 2:   # all stars share the same width
            edges = np.array([edges[0], edges[0] * 1.001 + 1e-9])
        labels = np.clip(np.searchsorted(edges, size, side="right") - 1, 0, len(edges) - 2)
        n_classes = len(edges) - 1
        rep_c = np.array([np.sqrt(np.mean(sigma_c[labels == k] ** 2)) if np.any(labels == k) else self.floor[0]
                          for k in range(n_classes)])
        rep_m = np.array([np.sqrt(np.mean(sigma_m[labels == k] ** 2)) if np.any(labels == k) else self.floor[1]
                          for k in range(n_classes)])
        return labels, rep_c, rep_m

    def _pixel_coordinates(self, color, mag):
        """Fractional pixel coordinates of (colour, magnitude) pairs."""
        i = (np.asarray(color, dtype=float) - self.color_range[0]) / self.pixel[0] - 0.5
        j = (np.asarray(mag, dtype=float) - self.mag_range[0]) / self.pixel[1] - 0.5
        return i, j

    # ------------------------------------------------------------------
    # Fit and evaluate
    # ------------------------------------------------------------------
    def fit(self, color, mag, color_err, mag_err, weights=None) -> "CMDDensity":
        """
        Build the density from stars with the given photometry and weights.

        Stars with undefined colour or magnitude are ignored. The result is
        normalised to unit mass over the grid (plus the uniform background).
        """
        color = np.asarray(color, dtype=float)
        mag = np.asarray(mag, dtype=float)
        weights = np.ones(len(color)) if weights is None else np.asarray(weights, dtype=float)
        # The kernel-width classes depend only on the photometry, not on the
        # weights, so that repeated fits with updated weights are consistent.
        valid = np.isfinite(color) & np.isfinite(mag)
        sigma_c, sigma_m = self._bandwidths(color_err, mag_err)
        labels, rep_c, rep_m = self._classes(sigma_c[valid], sigma_m[valid])
        color, mag, weights = color[valid], mag[valid], np.nan_to_num(weights[valid], nan=0.0)

        grid = np.zeros((self.n_color, self.n_mag))
        edges_c = self.color_range[0] + self.pixel[0] * np.arange(self.n_color + 1)
        edges_m = self.mag_range[0] + self.pixel[1] * np.arange(self.n_mag + 1)
        for k in range(len(rep_c)):
            sel = labels == k
            if not sel.any():
                continue
            hist, _, _ = np.histogram2d(color[sel], mag[sel], bins=[edges_c, edges_m], weights=weights[sel])
            grid += gaussian_filter(hist, sigma=(rep_c[k] / self.pixel[0], rep_m[k] / self.pixel[1]),
                                    mode="constant", truncate=4.0)

        self.total_weight = float(weights.sum())
        if self.total_weight > 0:
            grid /= self.total_weight * self.pixel[0] * self.pixel[1]   # -> density per mag^2
        self.grid = grid
        return self

    def evaluate(self, color, mag, color_err, mag_err, fit_weights=None) -> np.ndarray:
        """
        Likelihood density (per mag^2) of observing each star, i.e. the
        population density convolved with the star's own error kernel.

        Parameters
        ----------
        fit_weights : (N,), optional
            Weight that each of these same stars had in :meth:`fit`. When
            given, the star's own contribution is removed (leave-one-out), so
            isolated outliers do not support themselves.

        Stars with undefined photometry get ``NaN``.
        """
        if self.grid is None:
            raise RuntimeError("Call fit() before evaluate().")
        color = np.asarray(color, dtype=float)
        mag = np.asarray(mag, dtype=float)
        n = len(color)
        result = np.full(n, np.nan)
        valid = np.isfinite(color) & np.isfinite(mag)
        if not valid.any():
            return result

        sigma_c, sigma_m = self._bandwidths(color_err, mag_err)
        labels, rep_c, rep_m = self._classes(sigma_c[valid], sigma_m[valid])
        pix_i, pix_j = self._pixel_coordinates(color[valid], mag[valid])

        values = np.zeros(valid.sum())
        for k in range(len(rep_c)):
            sel = labels == k
            if not sel.any():
                continue
            smoothed = gaussian_filter(self.grid, sigma=(rep_c[k] / self.pixel[0], rep_m[k] / self.pixel[1]),
                                       mode="constant", truncate=4.0)
            values[sel] = map_coordinates(smoothed, [pix_i[sel], pix_j[sel]], order=1,
                                          mode="constant", cval=0.0)

        if fit_weights is not None and self.total_weight > 0:
            # Analytic self-contribution: a Gaussian of zero offset whose
            # covariance is twice the star's own kernel (fit + evaluation).
            w = np.asarray(fit_weights, dtype=float)[valid]
            self_term = w / self.total_weight / (2.0 * np.pi * 2.0 * sigma_c[valid] * sigma_m[valid])
            values = values - self_term

        values = np.maximum(values, 0.0)
        result[valid] = (1.0 - self.background) * values + self.background / self.grid_area
        return result

