"""Summary statistics of the member sample (systemic motion)."""

from __future__ import annotations

from math import floor, log10

import numpy as np
import pandas as pd


def round_to_error(value: float, error: float, significant: int = 1) -> tuple[float, float]:
    """Round ``value`` and ``error`` to the first significant digit(s) of the error."""
    if not np.isfinite(error) or error <= 0:
        return value, error
    digits = significant - int(floor(log10(abs(error)))) - 1
    return round(value, digits), round(error, digits)


def weighted_statistics(table: pd.DataFrame, columns, weights=None, label: str = "members") -> dict:
    """
    Error-weighted mean, plain mean, median and dispersion of ``columns``
    among the stars with non-zero ``weights`` (membership probabilities).

    For each column ``c`` with an error column ``c_error`` the dictionary
    holds ``c_<label>_weighted_mean``, ``c_<label>_weighted_mean_error``,
    ``c_<label>_mean``, ``c_<label>_mean_error``, ``c_<label>_median``,
    ``c_<label>_median_error`` and ``c_<label>_std``, plus
    ``n_<label>_effective``, the effective number of stars behind them. The
    median error is the upper limit 1.2533 * std / sqrt(N) valid for normal
    distributions.
    """
    weights = np.ones(len(table)) if weights is None else np.asarray(weights, dtype=float)
    stats: dict = {}
    n_eff = 0.0
    for column in columns:
        key = f"{column}_{label}"
        values = table[column].to_numpy(dtype=float)
        errors = table[f"{column}_error"].to_numpy(dtype=float) if f"{column}_error" in table else np.full(len(values), np.nan)
        use = np.isfinite(values) & (weights > 0)
        v, w = values[use], weights[use]
        e = errors[use]
        n_eff = w.sum() ** 2 / (w ** 2).sum() if use.any() else 0.0

        if use.any() and np.isfinite(e).all() and (e > 0).all():
            inv_var = w / e ** 2
            stats[f"{key}_weighted_mean"] = float((inv_var * v).sum() / inv_var.sum())
            stats[f"{key}_weighted_mean_error"] = float(np.sqrt(1.0 / inv_var.sum()))
        else:
            stats[f"{key}_weighted_mean"] = np.nan
            stats[f"{key}_weighted_mean_error"] = np.nan

        if use.any():
            mean = (w * v).sum() / w.sum()
            std = np.sqrt((w * (v - mean) ** 2).sum() / w.sum())
            order = np.argsort(v)
            cumulative = np.cumsum(w[order]) / w.sum()
            median = v[order][np.searchsorted(cumulative, 0.5)]
        else:
            mean = std = median = np.nan
        stats[f"{key}_mean"] = float(mean)
        stats[f"{key}_mean_error"] = float(std / np.sqrt(n_eff)) if n_eff > 0 else np.nan
        stats[f"{key}_median"] = float(median)
        stats[f"{key}_median_error"] = float(1.2533 * std / np.sqrt(n_eff)) if n_eff > 0 else np.nan
        stats[f"{key}_std"] = float(std)
    stats[f"n_{label}_effective"] = float(n_eff)
    return stats

