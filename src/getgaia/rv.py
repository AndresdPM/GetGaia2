"""
Line-of-sight (radial) velocities in the membership model.

Radial velocities come from two sources: the Gaia RVS (``radial_velocity``
in the source table, bright stars only) and an optional external catalogue
matched to the Gaia sources by ``source_id`` or by sky position. Only a
fraction of the stars has a velocity; the membership model marginalises
over the missing ones, i.e. a star without a velocity is evaluated with the
astrometric, photometric and spatial terms alone, exactly as before.

The velocity term factorises from the astrometry: the object is a Gaussian
in velocity (systemic velocity and intrinsic dispersion, deconvolved from
the errors) and the field is a broad Gaussian that describes the Milky Way
along the line of sight. The field velocity distribution is *not* taken
from the external catalogue, which is usually targeted at likely members:
it is the reflex of the solar motion with a default dispersion of
100 km/s, refined on the Gaia RVS stars of the control annulus when there
are enough of them. Whether a star has a velocity is never used as
evidence; only its value is.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Solar motion with respect to the Galactic centre (km/s), astropy's
# Galactocentric defaults (Drimmel & Poggio 2018; Reid & Brunthaler 2004):
# U towards the centre, V in the direction of rotation, W towards the NGP.
SOLAR_MOTION = (12.9, 245.6, 7.78)
DEFAULT_FIELD_SIGMA = 100.0      # km/s, dispersion of the field along a typical halo line of sight


def field_velocity_mean(ra, dec) -> float:
    """
    Heliocentric line-of-sight velocity of a star at rest in the Galactic
    frame, i.e. minus the projection of the solar motion on the line of
    sight: the centre of the field velocity distribution along (ra, dec).
    """
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(ra=float(ra) * u.deg, dec=float(dec) * u.deg, frame="icrs").galactic
    l, b = c.l.rad, c.b.rad
    los = np.array([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])
    return float(-np.dot(SOLAR_MOTION, los))


def deconvolve_1d(v, err, weights, mean: float, var: float, min_var: float = 0.0,
                  max_var: Optional[float] = None, n_iter: int = 20) -> tuple[float, float]:
    """
    Weighted one-dimensional extreme deconvolution: the Gaussian (mean,
    variance) underlying measurements ``v`` with errors ``err`` and weights
    ``weights``. A few fixed-point iterations of the Bovy et al. (2011)
    updates for a single component.
    """
    v = np.asarray(v, dtype=float)
    e2 = np.asarray(err, dtype=float) ** 2
    w = np.asarray(weights, dtype=float)
    total = w.sum()
    if total <= 0:
        return mean, var
    for _ in range(n_iter):
        t = var + e2
        b = mean + var * (v - mean) / t                 # posterior mean of the true velocity of each star
        c = var - var * var / t                         # posterior variance
        mean = float((w * b).sum() / total)
        var = float((w * ((b - mean) ** 2 + c)).sum() / total)
        var = max(var, min_var)
        if max_var is not None:
            var = min(var, max_var)
    return mean, var


def log_gaussian_1d(v, err, mean: float, var: float) -> np.ndarray:
    """Log density of ``v`` under N(mean, var + err^2)."""
    t = var + np.asarray(err, dtype=float) ** 2
    return -0.5 * (np.log(2.0 * np.pi * t) + (np.asarray(v, dtype=float) - mean) ** 2 / t)


# ---------------------------------------------------------------------------
# External catalogues
# ---------------------------------------------------------------------------
DEFAULT_COLUMNS = {"ra": "ra", "dec": "dec", "id": "source_id", "rv": "rv", "err": "rv_error"}


def read_catalog(path: str | Path) -> pd.DataFrame:
    """Read a CSV, FITS or VOTable catalogue into a DataFrame."""
    path = Path(path)
    if path.suffix.lower() in (".csv", ".txt"):
        return pd.read_csv(path)
    from astropy.table import Table
    return Table.read(path).to_pandas()


def match_catalog(table: pd.DataFrame, catalog: pd.DataFrame, columns: Optional[dict] = None,
                  match_radius: float = 1.0, epoch: Optional[float] = None,
                  ref_epoch: float = 2016.0) -> pd.DataFrame:
    """
    Match an external velocity catalogue to the Gaia table.

    By ``source_id`` when the catalogue has that column, otherwise by sky
    position within ``match_radius`` arcsec (nearest counterpart; the Gaia
    positions are propagated with their proper motions to ``epoch`` when it
    is given). Returns a DataFrame aligned with ``table`` holding ``vlos``,
    ``vlos_error`` and ``vlos_matched`` (bool).
    """
    cols = {**DEFAULT_COLUMNS, **(columns or {})}
    n = len(table)
    out = pd.DataFrame({"vlos": np.full(n, np.nan), "vlos_error": np.full(n, np.nan),
                        "vlos_matched": np.zeros(n, dtype=bool)}, index=table.index)
    rv = pd.to_numeric(catalog[cols["rv"]], errors="coerce").to_numpy(dtype=float)
    err = (pd.to_numeric(catalog[cols["err"]], errors="coerce").to_numpy(dtype=float)
           if cols["err"] in catalog else np.full(len(catalog), np.nan))
    if np.isfinite(rv).any() and not np.isfinite(err[np.isfinite(rv)]).all():
        # Rows without an error get the median error of the catalogue.
        fill = float(np.nanmedian(err)) if np.isfinite(err).any() else 0.0
        missing = np.isfinite(rv) & ~np.isfinite(err)
        err = np.where(missing, fill, err)
        log.info("%d catalogue rows without a velocity error were assigned the median error, %.2f km/s.",
                 int(missing.sum()), fill)
    good = np.isfinite(rv) & np.isfinite(err)
    if cols["id"] in catalog:
        ids = pd.to_numeric(catalog[cols["id"]], errors="coerce")
        cat = pd.DataFrame({"source_id": ids, "vlos": rv, "vlos_error": err})[good].dropna(subset=["source_id"])
        cat["source_id"] = cat["source_id"].astype(np.int64)
        cat = cat.drop_duplicates("source_id")
        merged = table[["source_id"]].merge(cat, on="source_id", how="left")
        hit = merged["vlos"].notna().to_numpy()
        out.loc[hit, "vlos"] = merged.loc[hit, "vlos"].to_numpy()
        out.loc[hit, "vlos_error"] = merged.loc[hit, "vlos_error"].to_numpy()
        out["vlos_matched"] = hit
        log.info("External velocities matched by source_id: %d of %d catalogue rows found in the field.",
                 int(hit.sum()), len(cat))
        return out
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    cra = pd.to_numeric(catalog[cols["ra"]], errors="coerce").to_numpy(dtype=float)
    cdec = pd.to_numeric(catalog[cols["dec"]], errors="coerce").to_numpy(dtype=float)
    good &= np.isfinite(cra) & np.isfinite(cdec)
    if not good.any():
        log.warning("The velocity catalogue has no usable rows.")
        return out
    ra = table["ra"].to_numpy(dtype=float)
    dec = table["dec"].to_numpy(dtype=float)
    if epoch is not None and "pmra" in table:
        dt = float(epoch) - ref_epoch                     # years
        pmra = np.nan_to_num(table["pmra"].to_numpy(dtype=float)) / 3.6e6
        pmdec = np.nan_to_num(table["pmdec"].to_numpy(dtype=float)) / 3.6e6
        ra = ra + dt * pmra / np.cos(np.deg2rad(dec))
        dec = dec + dt * pmdec
    gaia = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    cat = SkyCoord(ra=cra[good] * u.deg, dec=cdec[good] * u.deg)
    idx, sep, _ = cat.match_to_catalog_sky(gaia)          # nearest Gaia source of every catalogue row
    ok = sep.arcsec <= match_radius
    rv_g, err_g = rv[good][ok], err[good][ok]
    best = {}
    for i, s, v_, e_ in zip(idx[ok], sep.arcsec[ok], rv_g, err_g):
        if i not in best or s < best[i][0]:              # keep the closest catalogue row per Gaia source
            best[i] = (s, v_, e_)
    pos = np.array(list(best.keys()), dtype=int)
    if len(pos):
        out.iloc[pos, out.columns.get_loc("vlos")] = [best[i][1] for i in pos]
        out.iloc[pos, out.columns.get_loc("vlos_error")] = [best[i][2] for i in pos]
        out.iloc[pos, out.columns.get_loc("vlos_matched")] = True
    log.info("External velocities matched by position (%.1f arcsec): %d of %d catalogue rows, %d Gaia sources.",
             match_radius, int(ok.sum()), int(good.sum()), len(pos))
    return out


def attach_radial_velocities(table: pd.DataFrame, catalog: Optional[pd.DataFrame] = None,
                             columns: Optional[dict] = None, match_radius: float = 1.0,
                             epoch: Optional[float] = None, prefer: str = "combine",
                             external_systematic: float = 0.0, gaia_systematic: float = 0.0) -> pd.DataFrame:
    """
    Add the columns ``vlos``, ``vlos_error`` and ``vlos_source`` to the
    table from the Gaia RVS velocities and, optionally, an external
    catalogue. Stars with both are combined by inverse variance
    (``prefer="combine"``) or take one source (``"external"``, ``"gaia"``).
    The systematic floors (zero-point uncertainties, km/s) are added in
    quadrature to the errors of each source.
    """
    n = len(table)
    v_gaia = table["radial_velocity"].to_numpy(dtype=float) if "radial_velocity" in table else np.full(n, np.nan)
    e_gaia = (table["radial_velocity_error"].to_numpy(dtype=float) if "radial_velocity_error" in table
              else np.full(n, np.nan))
    has_gaia = np.isfinite(v_gaia) & np.isfinite(e_gaia)
    e_gaia = np.hypot(e_gaia, gaia_systematic)
    vlos, verr = np.where(has_gaia, v_gaia, np.nan), np.where(has_gaia, e_gaia, np.nan)
    source = np.array(np.where(has_gaia, "gaia", "none"), dtype=object)
    if catalog is not None:
        ext = match_catalog(table, catalog, columns, match_radius, epoch)
        v_ext = ext["vlos"].to_numpy(dtype=float)
        e_ext = np.hypot(ext["vlos_error"].to_numpy(dtype=float), external_systematic)
        has_ext = ext["vlos_matched"].to_numpy()
        both = has_gaia & has_ext
        only_ext = has_ext & ~has_gaia
        vlos[only_ext], verr[only_ext], source[only_ext] = v_ext[only_ext], e_ext[only_ext], "external"
        if prefer == "external":
            vlos[both], verr[both], source[both] = v_ext[both], e_ext[both], "external"
        elif prefer == "combine":
            w1, w2 = 1.0 / e_gaia[both] ** 2, 1.0 / e_ext[both] ** 2
            vlos[both] = (w1 * v_gaia[both] + w2 * v_ext[both]) / (w1 + w2)
            verr[both] = 1.0 / np.sqrt(w1 + w2)
            source[both] = "combined"
        log.info("Radial velocities: %d from Gaia, %d from the external catalogue, %d from both (%s).",
                 int(has_gaia.sum()), int(only_ext.sum()), int(both.sum()), prefer)
    else:
        log.info("Radial velocities: %d stars with a Gaia RVS velocity.", int(has_gaia.sum()))
    table = table.copy()
    table["vlos"], table["vlos_error"], table["vlos_source"] = vlos, verr, source
    return table
