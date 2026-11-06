"""
Optional interactive refinement of the membership selection.

Two steps, both driven with matplotlib widgets in an interactive backend:

1. A slider chooses the probability threshold while the CMD, proper-motion
   and sky panels update live. Press *Enter* to accept.
2. Optionally, a lasso drawn on the CMD keeps only the enclosed members.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.widgets import LassoSelector, Slider

log = logging.getLogger(__name__)


NON_INTERACTIVE_BACKENDS = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}


def _interactive_backend_available() -> bool:
    """True when the current matplotlib backend can open windows (TkAgg, QtAgg, ...)."""
    backend = plt.get_backend().lower()
    if backend in NON_INTERACTIVE_BACKENDS:
        return False
    try:  # matplotlib >= 3.9 knows which backends are interactive
        from matplotlib.backends import BackendFilter, backend_registry
        return backend in backend_registry.list_builtin(BackendFilter.INTERACTIVE) or backend.startswith("module://")
    except ImportError:
        return True


def choose_threshold(table: pd.DataFrame, probability: np.ndarray, threshold: float = 0.5,
                     title: str = "", pm_center: Optional[tuple[float, float]] = None,
                     pm_halfwidth: float = 5.0) -> float:
    """Slider-based choice of the probability threshold. Returns the value."""
    if not _interactive_backend_available():
        log.warning("No interactive matplotlib backend; keeping threshold %.2f.", threshold)
        return threshold

    color = table["bp_rp"].to_numpy(float)
    mag = table["gmag"].to_numpy(float)
    pmra = table["pmra"].to_numpy(float)
    pmdec = table["pmdec"].to_numpy(float)
    x = table["x"].to_numpy(float)
    y = table["y"].to_numpy(float)
    probability = np.nan_to_num(probability, nan=0.0)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.subplots_adjust(right=0.88, bottom=0.12)
    slider_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    slider = Slider(slider_ax, "P", 0.0, 1.0, valinit=threshold, orientation="vertical")

    member = probability >= threshold
    top = [axes[0, 0].scatter(color[member], mag[member], s=3, c="C3"),
           axes[0, 1].scatter(pmra[member], pmdec[member], s=3, c="C3"),
           axes[0, 2].scatter(x[member], y[member], s=3, c="C3")]
    bottom = [axes[1, 0].scatter(color[~member], mag[~member], s=1, c="0.4"),
              axes[1, 1].scatter(pmra[~member], pmdec[~member], s=1, c="0.4"),
              axes[1, 2].scatter(x[~member], y[~member], s=1, c="0.4")]
    counter = axes[0, 0].set_title(f"{title}: {member.sum()} members")

    finite = np.isfinite(color)
    for ax in axes[:, 0]:
        ax.set_xlim(np.nanmin(color[finite]) - 0.2, np.nanmax(color[finite]) + 0.2)
        ax.set_ylim(np.nanmax(mag) + 0.3, np.nanmin(mag) - 0.3)
        ax.set_xlabel(r"$G_{BP}-G_{RP}$"); ax.set_ylabel(r"$G$")
    centre = pm_center or (np.nanmedian(pmra[member]) if member.any() else 0.0,
                           np.nanmedian(pmdec[member]) if member.any() else 0.0)
    for ax in axes[:, 1]:
        ax.set_xlim(centre[0] - pm_halfwidth, centre[0] + pm_halfwidth)
        ax.set_ylim(centre[1] - pm_halfwidth, centre[1] + pm_halfwidth)
        ax.set_xlabel(r"$\mu_{\alpha*}$"); ax.set_ylabel(r"$\mu_\delta$")
    radius = np.nanmax(np.hypot(x, y))
    for ax in axes[:, 2]:
        ax.set_xlim(radius, -radius); ax.set_ylim(-radius, radius); ax.set_aspect("equal")
        ax.set_xlabel("x [deg]"); ax.set_ylabel("y [deg]")
    for ax in axes.ravel():
        ax.grid(alpha=0.3)

    def update(value):
        sel = probability >= value
        for artist, (u, v) in zip(top, ((color, mag), (pmra, pmdec), (x, y))):
            artist.set_offsets(np.column_stack([u[sel], v[sel]]))
        for artist, (u, v) in zip(bottom, ((color, mag), (pmra, pmdec), (x, y))):
            artist.set_offsets(np.column_stack([u[~sel], v[~sel]]))
        counter.set_text(f"{title}: {sel.sum()} members")
        fig.canvas.draw_idle()

    slider.on_changed(update)
    fig.canvas.mpl_connect("key_press_event", lambda event: plt.close(fig) if event.key == "enter" else None)
    fig.suptitle("Move the slider to choose the probability threshold, then press Enter.")
    plt.show(block=True)
    return float(slider.val)


def lasso_cmd(table: pd.DataFrame, member: np.ndarray, title: str = "") -> np.ndarray:
    """
    Keep only the members enclosed by a lasso drawn on the CMD.
    Returns the refined boolean mask (unchanged if nothing was drawn).
    """
    if not _interactive_backend_available():
        log.warning("No interactive matplotlib backend; lasso refinement skipped.")
        return member
    color = table["bp_rp"].to_numpy(float)
    mag = table["gmag"].to_numpy(float)
    member = np.asarray(member, dtype=bool)

    fig, ax = plt.subplots(figsize=(6, 7))
    points = ax.scatter(color[member], mag[member], s=4, c="C3")
    ax.scatter(color[~member], mag[~member], s=1, c="0.5", alpha=0.3)
    finite = np.isfinite(color)
    ax.set_xlim(np.nanmin(color[finite]) - 0.2, np.nanmax(color[finite]) + 0.2)
    ax.set_ylim(np.nanmax(mag) + 0.3, np.nanmin(mag) - 0.3)
    ax.set_xlabel(r"$G_{BP}-G_{RP}$"); ax.set_ylabel(r"$G$"); ax.grid(alpha=0.3)
    fig.suptitle(f"{title}: draw a lasso around the members to keep, then press Enter.")

    selection = {"inside": None}

    def on_select(vertices):
        inside = Path(vertices).contains_points(points.get_offsets())
        selection["inside"] = inside
        colours = np.where(inside, "C3", "0.7")
        points.set_color(colours)
        fig.canvas.draw_idle()

    lasso = LassoSelector(ax, on_select)
    fig.canvas.mpl_connect("key_press_event", lambda event: plt.close(fig) if event.key == "enter" else None)
    plt.show(block=True)
    lasso.disconnect_events()

    if selection["inside"] is None:
        return member
    refined = member.copy()
    refined[np.flatnonzero(member)] = selection["inside"]
    return refined


def refine_selection(table: pd.DataFrame, probability: np.ndarray, threshold: float = 0.5,
                     title: str = "", pm_center=None, pm_halfwidth: float = 5.0,
                     ask_lasso: bool = True) -> tuple[float, np.ndarray]:
    """Run the slider and (optionally) the lasso; return ``(threshold, member mask)``."""
    threshold = choose_threshold(table, probability, threshold, title, pm_center, pm_halfwidth)
    member = np.nan_to_num(probability, nan=0.0) >= threshold
    if ask_lasso and _interactive_backend_available():
        answer = input("Refine the CMD selection with a lasso? [y/N] ").strip().lower()
        if answer in ("y", "yes"):
            member = lasso_cmd(table, member, title)
    return threshold, member
