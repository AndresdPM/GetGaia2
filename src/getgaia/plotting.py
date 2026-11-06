"""Diagnostic figures."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from matplotlib import patches
from matplotlib.offsetbox import AnchoredText
from matplotlib.patheffects import withStroke
import matplotlib.pyplot as plt

from .sky import SkyProfile


def _ellipse_patch(sky: SkyProfile, **kwargs) -> patches.Ellipse:
    """Ellipse at the half-light radius of a fitted sky profile."""
    a = sky.half_light_radius
    b = a * (1.0 - sky.ellipticity)
    # matplotlib measures the angle counter-clockwise from +x; the position
    # angle is measured from +y (North) towards +x (East).
    return patches.Ellipse((sky.x0, sky.y0), 2 * a, 2 * b, angle=90.0 - sky.position_angle,
                           fill=False, **kwargs)


def inner_label(ax, text: str, loc: str = "upper left", **kwargs) -> AnchoredText:
    """Text anchored inside the axes with a white stroke so it stays legible over the data."""
    label = AnchoredText(text, loc=loc, frameon=False, pad=0.2, borderpad=0.4, prop=kwargs)
    label.txt._text.set_path_effects([withStroke(foreground="w", linewidth=3)])
    ax.add_artist(label)
    return label


def plot_selection(table: pd.DataFrame, probability: np.ndarray, member: np.ndarray, title: str,
                   path: Optional[str] = None, pm_center: Optional[tuple[float, float]] = None,
                   sky: Optional[SkyProfile] = None, field_radius: Optional[float] = None,
                   pm_halfwidth: float = 5.0, quality_rejected: Optional[np.ndarray] = None,
                   regions=None, threshold: float = 0.5, figsize: tuple[float, float] = (12.0, 7.0),
                   isochrones: Optional[list] = None, literature_pm: Optional[tuple[float, float]] = None):
    """
    Six-panel summary: CMD, proper-motion plane and sky positions for the
    members (top, coloured by membership probability from ``threshold`` to
    1) and for the rejected stars (bottom). The counts are written inside
    the CMD panels; ``title`` is kept for the figure window only. Stars in ``quality_rejected``
    (probable members that fail the quality screening) are highlighted in
    the bottom row. The colour bar sits in its own axis so that the six
    panels share the same size. ``isochrones`` is a list of
    ``(colour, magnitude, label)`` arrays (already shifted to the distance
    and reddened) drawn on the CMD panels; ``literature_pm`` marks a
    reference proper motion in the PM panels with an open square.
    """
    color = table["bp_rp"].to_numpy(dtype=float)
    mag = table["gmag"].to_numpy(dtype=float)
    pmra = table["pmra"].to_numpy(dtype=float)
    pmdec = table["pmdec"].to_numpy(dtype=float)
    x = table["x"].to_numpy(dtype=float)
    y = table["y"].to_numpy(dtype=float)
    member = np.asarray(member, dtype=bool)
    rejected = ~member

    fig = plt.figure(figsize=figsize, num=title)
    grid = fig.add_gridspec(2, 3, left=0.06, right=0.9, bottom=0.08, top=0.94, wspace=0.32, hspace=0.18)
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(3)] for i in range(2)])
    (ax_cmd, ax_pm, ax_sky), (ax_cmd_r, ax_pm_r, ax_sky_r) = axes
    for ax in axes.ravel():          # every panel is a square of the same size
        ax.set_box_aspect(1)

    rejected_style = dict(c="0.8", s=0.6, alpha=0.6, linewidths=0, rasterized=True)
    member_style = dict(s=3, cmap="viridis", vmin=threshold, vmax=1, linewidths=0, rasterized=True)
    scatter = ax_cmd.scatter(color[member], mag[member], c=probability[member], **member_style)
    ax_pm.scatter(pmra[member], pmdec[member], c=probability[member], **member_style)
    ax_sky.scatter(x[member], y[member], c=probability[member], **member_style)
    ax_cmd_r.scatter(color[rejected], mag[rejected], **rejected_style)
    ax_pm_r.scatter(pmra[rejected], pmdec[rejected], **rejected_style)
    ax_sky_r.scatter(x[rejected], y[rejected], **rejected_style)
    if quality_rejected is not None and np.any(quality_rejected):
        q = np.asarray(quality_rejected, dtype=bool)
        highlight = dict(c="C1", s=2, alpha=0.6, linewidths=0, rasterized=True)
        ax_cmd_r.scatter(color[q], mag[q], label=f"{q.sum()} probable members failing quality cuts", **highlight)
        ax_pm_r.scatter(pmra[q], pmdec[q], **highlight)
        ax_sky_r.scatter(x[q], y[q], **highlight)
        ax_cmd_r.legend(loc="lower left", fontsize=8, markerscale=4)

    finite_color = np.isfinite(color)
    color_limits = ((np.nanpercentile(color[finite_color], 0.5) - 0.3, np.nanpercentile(color[finite_color], 99.5) + 0.3)
                    if finite_color.any() else (-1, 4))
    mag_limits = (np.nanmax(mag) + 0.3, np.nanmin(mag) - 0.3)
    if pm_center is None:
        pm_center = (np.nanmedian(pmra[member]) if member.any() else 0.0,
                     np.nanmedian(pmdec[member]) if member.any() else 0.0)
    pm_limits_x = (pm_center[0] - pm_halfwidth, pm_center[0] + pm_halfwidth)
    pm_limits_y = (pm_center[1] - pm_halfwidth, pm_center[1] + pm_halfwidth)
    if field_radius is None:
        field_radius = np.nanmax(np.hypot(x, y))

    iso_styles = ["-", "--", "-.", ":"]
    for ax in (ax_cmd, ax_cmd_r):
        if isochrones:
            for k, (iso_color, iso_mag, label) in enumerate(isochrones):
                ax.plot(iso_color, iso_mag, iso_styles[k % 4], color="k", lw=1.0, alpha=0.8,
                        label=label if ax is ax_cmd else None)
        ax.set_xlim(*color_limits)
        ax.set_ylim(*mag_limits)
        ax.set_ylabel(r"$G$ [mag]")
        ax.grid(alpha=0.3)
    if isochrones:
        ax_cmd.legend(loc="center right", fontsize=6, frameon=False, handlelength=1.5)
    for ax in (ax_pm, ax_pm_r):
        ax.set_xlim(*pm_limits_x)
        ax.set_ylim(*pm_limits_y)
        ax.set_ylabel(r"$\mu_\delta$ [mas yr$^{-1}$]")
        ax.grid(alpha=0.3)
        if member.any():
            ax.plot(*pm_center, "rx", ms=6, mew=1.5)
        else:       # no members: the model's object component is not a measurement
            ax.plot(*pm_center, "x", color="0.6", ms=6, mew=1.0)
        if literature_pm is not None:
            ax.plot(*literature_pm, "s", ms=7, mfc="none", mec="k", mew=1.2)
    for ax in (ax_sky, ax_sky_r):
        ax.set_xlim(field_radius, -field_radius)   # East to the left
        ax.set_ylim(-field_radius, field_radius)
        ax.set_ylabel(r"$y$ [deg]")
        ax.grid(alpha=0.3)
        if sky is not None:
            ax.add_patch(_ellipse_patch(sky, color="r", lw=1.5))
        if regions is not None and regions.profile is not None:
            boundary = regions.profile.copy()
            boundary.scale = regions.inner_radius / (1.67835 if boundary.kind == "exponential" else 1.0)
            ax.add_patch(_ellipse_patch(boundary, color="r", lw=1.0, ls="--"))
        elif regions is not None:
            ax.add_patch(patches.Circle((0, 0), regions.inner_radius, fill=False, color="r", lw=1.0, ls="--"))
    for ax in (ax_cmd, ax_pm, ax_sky):
        ax.tick_params(labelbottom=False)
    ax_cmd_r.set_xlabel(r"$G_{BP}-G_{RP}$ [mag]")
    ax_pm_r.set_xlabel(r"$\mu_{\alpha*}$ [mas yr$^{-1}$]")
    ax_sky_r.set_xlabel(r"$x$ [deg]")
    inner_label(ax_cmd, f"{member.sum()} members")
    inner_label(ax_cmd_r, f"{rejected.sum()} rejected")
    # Colour bar with exactly the height of the top-right panel: the panel
    # positions are final only after the square boxes have been applied.
    fig.canvas.draw()
    pos = ax_sky.get_position()
    cax = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.012, pos.height])
    fig.colorbar(scatter, cax=cax, label="membership probability")

    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    return fig


def plot_diagnostics(table: pd.DataFrame, probability: np.ndarray, member: np.ndarray,
                     labels: list[str], object_mean: np.ndarray, title: str,
                     path: Optional[str] = None, log_likelihood: Optional[list[float]] = None):
    """
    Four panels: probability histogram, parallax versus magnitude for
    members, proper motions versus magnitude, and the EM log-likelihood.
    """
    mag = table["gmag"].to_numpy(dtype=float)
    member = np.asarray(member, dtype=bool)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    finite = np.isfinite(probability)
    ax.hist(probability[finite], bins=50, color="0.4")
    ax.set_yscale("log")
    ax.set_xlabel("membership probability")
    ax.set_ylabel("stars")
    ax.set_title(title)

    ax = axes[0, 1]
    if "parallax" in table:
        plx = table["parallax"].to_numpy(dtype=float)
        err = table["parallax_error"].to_numpy(dtype=float)
        ax.errorbar(mag[member], plx[member], yerr=err[member], fmt=".", ms=2, color="0.5",
                    ecolor="0.8", elinewidth=0.5, rasterized=True)
        if "parallax" in labels:
            ax.axhline(object_mean[labels.index("parallax")], color="r", lw=1)
        ax.set_ylim(np.nanpercentile(plx[member], 1) - 0.5, np.nanpercentile(plx[member], 99) + 0.5) if member.any() else None
    ax.set_xlabel(r"$G$ [mag]")
    ax.set_ylabel(r"$\varpi$ [mas]")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for name, colour in (("pmra", "C0"), ("pmdec", "C1")):
        values = table[name].to_numpy(dtype=float)
        ax.plot(mag[member], values[member], ".", ms=2, color=colour, alpha=0.5, label=name, rasterized=True)
        ax.axhline(object_mean[labels.index(name)], color=colour, lw=1)
    if member.any():
        lo = min(np.nanpercentile(table.loc[member, "pmra"], 1), np.nanpercentile(table.loc[member, "pmdec"], 1))
        hi = max(np.nanpercentile(table.loc[member, "pmra"], 99), np.nanpercentile(table.loc[member, "pmdec"], 99))
        ax.set_ylim(lo - 1, hi + 1)
    ax.set_xlabel(r"$G$ [mag]")
    ax.set_ylabel(r"$\mu$ [mas yr$^{-1}$]")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    if log_likelihood:
        ax.plot(np.arange(1, len(log_likelihood) + 1), log_likelihood, "k.-")
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("log-likelihood")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    return fig
