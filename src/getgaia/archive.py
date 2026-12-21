"""
Access to the ESA Gaia archive.

A cone is downloaded without waiting in the queue of asynchronous jobs: a
first synchronous query lists the HEALPix pixels of the cone and their number
of sources (:func:`healpix_pixels`), the pixels are grouped into
``source_id`` intervals of at most ``max_rows`` sources (:func:`plan_units`),
and each interval is retrieved through the synchronous interface in pages
ordered by ``source_id``, several intervals at a time (:func:`download`).
A query that fails is resubmitted as an asynchronous job (:func:`run_query`).
Every interval is cached on disk, so that an interrupted download resumes
where it stopped. Downloads made by earlier versions, in magnitude slices,
are still read from the cache.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows: no machine-wide archive slots
    fcntl = None

import numpy as np
import pandas as pd

from .releases import GaiaRelease, get_release

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Query description
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConeRegion:
    """A circular region on the sky (degrees)."""

    ra: float
    dec: float
    radius: float

    def adql(self, release: GaiaRelease) -> str:
        return (f"CONTAINS(POINT('ICRS', {release.table}.ra, {release.table}.dec), "
                f"CIRCLE('ICRS', {self.ra:.8f}, {self.dec:.8f}, {self.radius:.8f})) = 1")


@dataclass(frozen=True)
class QueryFilters:
    """
    Server-side filters applied in the ADQL ``WHERE`` clause.

    Loose cuts on proper motion and parallax reduce the download by orders
    of magnitude for distant systems; they must be wide enough to keep the
    field population needed by the membership model (the model is fitted
    inside the same box, so the result stays self-consistent).

    ``None`` disables a cut.
    """

    min_gmag: Optional[float] = None
    max_gmag: Optional[float] = 21.0
    pmra_range: Optional[tuple[float, float]] = None
    pmdec_range: Optional[tuple[float, float]] = None
    parallax_range: Optional[tuple[float, float]] = None
    max_pm_error: Optional[float] = None
    max_parallax_error: Optional[float] = None
    require_astrometry: bool = True   # keep only sources with proper motions
    require_photometry: bool = False  # keep only sources with BP and RP
    extra_conditions: tuple[str, ...] = ()

    def adql(self) -> list[str]:
        """Return the list of ADQL conditions."""
        conditions = []
        if self.min_gmag is not None:
            conditions.append(f"phot_g_mean_mag >= {self.min_gmag:.4f}")
        if self.max_gmag is not None:
            conditions.append(f"phot_g_mean_mag < {self.max_gmag:.4f}")
        if self.pmra_range is not None:
            lo, hi = self.pmra_range
            conditions.append(f"pmra BETWEEN {lo:.5f} AND {hi:.5f}")
        if self.pmdec_range is not None:
            lo, hi = self.pmdec_range
            conditions.append(f"pmdec BETWEEN {lo:.5f} AND {hi:.5f}")
        if self.parallax_range is not None:
            lo, hi = self.parallax_range
            conditions.append(f"parallax BETWEEN {lo:.5f} AND {hi:.5f}")
        if self.max_pm_error is not None:
            conditions.append(f"pmra_error < {self.max_pm_error:.5f}")
            conditions.append(f"pmdec_error < {self.max_pm_error:.5f}")
        if self.max_parallax_error is not None:
            conditions.append(f"parallax_error < {self.max_parallax_error:.5f}")
        if self.require_astrometry:
            conditions.append("pmra IS NOT NULL")
            conditions.append("pmdec IS NOT NULL")
        if self.require_photometry:
            conditions.append("bp_rp IS NOT NULL")
        conditions.extend(self.extra_conditions)
        return conditions


SourceIdRanges = Sequence[tuple[int, int]]


def healpix_level(radius: float, min_level: int = 2, max_level: int = 10) -> int:
    """HEALPix level whose pixels are a few times smaller than a cone of ``radius`` degrees."""
    return int(np.clip(np.round(np.log2(58.6 / max(radius, 1e-3))) + 1, min_level, max_level))


def source_id_ranges(pixels: Sequence[int], level: int) -> list[tuple[int, int]]:
    """
    Half-open ``source_id`` intervals covering the given nested HEALPix
    pixels of ``level`` (consecutive pixels are merged). Gaia source
    identifiers encode the level-12 pixel in their top bits, so these
    intervals select the pixels through the primary-key index.
    """
    shift = 35 + 2 * (12 - level)
    pixels = sorted(set(int(p) for p in pixels))
    ranges: list[tuple[int, int]] = []
    for pixel in pixels:
        if ranges and ranges[-1][1] == pixel << shift:
            ranges[-1] = (ranges[-1][0], (pixel + 1) << shift)
        else:
            ranges.append((pixel << shift, (pixel + 1) << shift))
    return ranges


def ranges_adql(ranges: SourceIdRanges | None) -> list[str]:
    """ADQL condition selecting the ``source_id`` intervals (empty if none)."""
    if not ranges:
        return []
    terms = [f"(source_id >= {lo} AND source_id < {hi})" for lo, hi in ranges]
    return ["(" + " OR ".join(terms) + ")"]


def build_query(release: GaiaRelease | str, region: ConeRegion, filters: QueryFilters | None = None,
                columns: Sequence[str] | None = None, mag_slice: tuple[float, float] | None = None,
                ranges: SourceIdRanges | None = None, top: int | None = None, order: bool = False) -> str:
    """
    Build the ADQL query for a region.

    Parameters
    ----------
    release
        Gaia release (object or name).
    region
        Cone to search.
    filters
        Server-side filters.
    columns
        Columns to retrieve; defaults to ``release.columns``.
    mag_slice
        Optional ``(gmin, gmax)`` half-open magnitude interval used when the
        download is split in slices.
    ranges
        Optional ``source_id`` intervals (from :func:`healpix_ranges`) that
        restrict the query to the HEALPix pixels covering the cone. Without
        them the archive's query planner may ignore the positional index
        when proper-motion or parallax filters are present, and the query
        then exceeds the 60 s execution limit of anonymous jobs.
    top, order
        ``TOP top`` rows, and ``ORDER BY source_id`` (keyset pagination).
    """
    release = get_release(release)
    columns = list(columns or release.select_list())
    filters = filters or QueryFilters()

    conditions = ranges_adql(ranges) + [region.adql(release), "phot_g_mean_mag IS NOT NULL"] + filters.adql()
    if mag_slice is not None:
        lo, hi = mag_slice
        conditions.append(f"phot_g_mean_mag >= {lo:.4f} AND phot_g_mean_mag < {hi:.4f}")

    select = "SELECT" if top is None else f"SELECT TOP {int(top)}"
    return (f"{select} {', '.join(columns)}\nFROM {release.table}\nWHERE "
            + "\n  AND ".join(conditions) + ("\nORDER BY source_id" if order else ""))


def build_histogram_query(release: GaiaRelease | str, region: ConeRegion,
                          filters: QueryFilters | None = None, bin_width: float = 0.1,
                          ranges: SourceIdRanges | None = None) -> str:
    """ADQL query returning the number of sources per G-magnitude bin."""
    release = get_release(release)
    filters = filters or QueryFilters()
    conditions = ranges_adql(ranges) + [region.adql(release), "phot_g_mean_mag IS NOT NULL"] + filters.adql()
    return (f"SELECT FLOOR(phot_g_mean_mag / {bin_width:.4f}) AS mbin, COUNT(*) AS n\n"
            f"FROM {release.table}\nWHERE " + "\n  AND ".join(conditions)
            + "\nGROUP BY mbin\nORDER BY mbin")


def plan_magnitude_slices(mbin: np.ndarray, counts: np.ndarray, bin_width: float,
                          max_rows: int) -> list[tuple[float, float]]:
    """
    Group consecutive magnitude bins into slices holding at most ``max_rows``.

    ``mbin`` are the integer bin indices returned by the histogram query and
    ``counts`` the number of sources in each. Empty bins are implicit. Returns
    half-open intervals ``[gmin, gmax)`` covering the whole magnitude range.
    """
    if len(mbin) == 0:
        return []
    order = np.argsort(mbin)
    mbin = np.asarray(mbin, dtype=int)[order]
    counts = np.asarray(counts, dtype=int)[order]

    slices = []
    start = mbin[0]
    accumulated = 0
    for i, (b, n) in enumerate(zip(mbin, counts)):
        if accumulated + n > max_rows and accumulated > 0:
            # Close the current slice before this bin.
            slices.append((round(float(start * bin_width), 6), round(float(b * bin_width), 6)))
            start = b
            accumulated = 0
        if n > max_rows:
            log.warning("Magnitude bin [%.2f, %.2f) holds %d sources, above max_rows=%d; "
                        "it will be downloaded in a single query.",
                        b * bin_width, (b + 1) * bin_width, n, max_rows)
        accumulated += n
    slices.append((round(float(start * bin_width), 6), round(float((mbin[-1] + 1) * bin_width), 6)))
    return slices


# ---------------------------------------------------------------------------
# Archive access
# ---------------------------------------------------------------------------
def cache_key(query: str) -> str:
    """Short, stable identifier of a query used to name its cache directory."""
    return hashlib.sha1(query.encode()).hexdigest()[:12]


SOCKET_TIMEOUT = 300.0   # seconds; a silent archive connection must not block forever


def _gaia():
    """Import astroquery lazily so that the rest of the package works offline."""
    import socket

    from astroquery.gaia import Gaia

    # astroquery's TAP client opens plain HTTP connections without a
    # timeout; an archive that stops answering would block a job for ever.
    if socket.getdefaulttimeout() is None:
        socket.setdefaulttimeout(SOCKET_TIMEOUT)
    return Gaia


ARCHIVE_SLOTS_VAR = "GETGAIA_ARCHIVE_SLOTS"
ARCHIVE_SLOTS_DIR_VAR = "GETGAIA_ARCHIVE_SLOTS_DIR"


@contextlib.contextmanager
def archive_slot(slots: Optional[int] = None, directory: str | os.PathLike | None = None, poll: float = 0.5):
    """
    Hold one of the machine-wide archive slots while a query runs.

    The ``getgaia`` processes of a batch (one per system, each with ``workers``
    concurrent queries) share a pool of ``GETGAIA_ARCHIVE_SLOTS`` simultaneous
    archive queries, so that a workstation with many cores does not open a
    hundred connections to the archive. The pool is a set of lock files in
    ``GETGAIA_ARCHIVE_SLOTS_DIR`` (default: ``getgaia-archive-slots`` in the
    temporary directory); a process that finds every slot taken waits. With
    the variable unset (or on a platform without ``fcntl``) no limit applies.
    """
    n = int(slots if slots is not None else os.environ.get(ARCHIVE_SLOTS_VAR, "0") or 0)
    if n <= 0 or fcntl is None:
        yield None
        return
    folder = Path(directory or os.environ.get(ARCHIVE_SLOTS_DIR_VAR) or Path(tempfile.gettempdir()) / "getgaia-archive-slots")
    folder.mkdir(parents=True, exist_ok=True)
    handle = None
    t0, warned = time.time(), False
    while handle is None:
        for index in range(n):
            candidate = open(folder / f"slot_{index:03d}.lock", "a")
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                handle = candidate
                break
            except OSError:
                candidate.close()
        if handle is None:
            if not warned and time.time() - t0 > 60:
                log.info("All %d archive slots are busy; waiting for one.", n)
                warned = True
            time.sleep(poll)
    try:
        yield handle
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def login(user: Optional[str] = None, password: Optional[str] = None) -> None:
    """
    Log in to the Gaia archive (optional).

    Anonymous access is enough for most use cases (up to 3 million rows per
    query). Logged-in users get larger quotas. Credentials are taken from the
    arguments, the ``GAIA_USER``/``GAIA_PASSWORD`` environment variables, or
    an interactive prompt.
    """
    import getpass

    Gaia = _gaia()
    user = user or os.environ.get("GAIA_USER") or input("Gaia archive user: ")
    password = password or os.environ.get("GAIA_PASSWORD") or getpass.getpass("Gaia archive password: ")
    Gaia.login(user=user, password=password)
    log.info("Logged in to the Gaia archive as %s.", user)


def logout() -> None:
    try:
        _gaia().logout()
    except Exception:  # pragma: no cover - best effort
        pass


def run_query(query: str, retries: int = 3, wait: float = 10.0, synchronous: bool = False,
              timeout: float = 1800.0, poll: float = 5.0) -> pd.DataFrame:
    """
    Run an ADQL query and return the result as a DataFrame, holding one of
    the machine-wide archive slots (:func:`archive_slot`) meanwhile.

    Asynchronous jobs (the default) have no size limit but wait in the
    archive queue, which can take minutes when the archive is busy. A job
    that has not finished after ``timeout`` seconds is deleted and
    resubmitted (up to ``retries`` times), so that a job lost on the
    server side does not block the pipeline forever.
    ``synchronous=True`` uses the immediate endpoint, suitable for small
    results (the archive truncates synchronous results to a few thousand
    rows); on failure it falls back to an asynchronous job. Asynchronous
    jobs are removed afterwards to free the user's quota.
    """
    with archive_slot():
        return _run_query(query, retries, wait, synchronous, timeout, poll)


def _run_query(query: str, retries: int, wait: float, synchronous: bool, timeout: float, poll: float) -> pd.DataFrame:
    Gaia = _gaia()
    last_error: Exception | None = None
    if synchronous:
        try:
            return Gaia.launch_job(query, verbose=False).get_results().to_pandas()
        except Exception as exc:
            log.warning("Synchronous query failed (%s); falling back to an asynchronous job.", exc)
    for attempt in range(1, retries + 1):
        job = None
        try:
            job = Gaia.launch_job_async(query, dump_to_file=False, verbose=False, background=True)
            log.debug("Archive job %s submitted.", job.jobid)
            t0 = time.time()
            while True:
                phase = job.get_phase(update=True)
                if phase == "COMPLETED":
                    break
                if phase in ("ERROR", "ABORTED"):
                    raise RuntimeError(f"archive job {job.jobid} ended in phase {phase}")
                if time.time() - t0 > timeout:
                    raise TimeoutError(f"archive job {job.jobid} still {phase} after {timeout:.0f} s")
                time.sleep(poll)
            table = job.get_results()
            _remove_job(Gaia, job)
            return table.to_pandas()
        except Exception as exc:  # network hiccups, archive maintenance, lost jobs, ...
            last_error = exc
            _remove_job(Gaia, job)
            log.warning("Query attempt %d/%d failed: %s", attempt, retries, exc)
            time.sleep(wait * attempt)
    raise RuntimeError(f"Gaia archive query failed after {retries} attempts") from last_error


def _remove_job(Gaia, job) -> None:
    """Delete an archive job (best effort)."""
    if job is None:
        return
    try:
        Gaia.remove_jobs([job.jobid], verbose=False)
    except Exception:
        pass


def healpix_pixels(release: GaiaRelease | str, region: ConeRegion, level: int | None = None) -> pd.DataFrame:
    """
    HEALPix pixels (nested, ``level``) that contain sources of the cone and
    their number of sources, from a synchronous query of the archive (a
    cone search alone uses the positional index and takes about a second).
    ``level`` defaults to :func:`healpix_level` of the radius. Columns
    ``hpx``, ``n`` and ``level``.
    """
    release = get_release(release)
    level = healpix_level(region.radius) if level is None else level
    query = (f"SELECT gaia_healpix_index({level}, source_id) AS hpx, COUNT(*) AS n\nFROM {release.table}\n"
             f"WHERE {region.adql(release)}\nGROUP BY hpx\nORDER BY hpx")
    pixels = run_query(query, synchronous=True).dropna(subset=["hpx"])
    pixels = pixels.astype({"hpx": int, "n": int}).reset_index(drop=True)
    pixels["level"] = level
    return pixels


def healpix_ranges(release: GaiaRelease | str, region: ConeRegion, level: int | None = None) -> list[tuple[int, int]]:
    """``source_id`` intervals of the HEALPix pixels covering the cone (see :func:`healpix_pixels`)."""
    pixels = healpix_pixels(release, region, level)
    ranges = source_id_ranges(pixels["hpx"].tolist(), int(pixels["level"].iloc[0]) if len(pixels) else 0)
    log.info("The cone covers %d HEALPix pixels (%d source_id intervals).", len(pixels), len(ranges))
    return ranges


def plan_units(pixels: Sequence[int], counts: Sequence[int], level: int, max_rows: int) -> list[tuple[int, int]]:
    """
    Group consecutive HEALPix pixels into ``source_id`` intervals holding
    at most ``max_rows`` sources each (a pixel with more sources forms an
    interval on its own and is paginated at download time).
    """
    shift = 35 + 2 * (12 - level)
    order = np.argsort(np.asarray(pixels))
    units: list[tuple[int, int]] = []
    unit_count = 0
    for pixel, count in zip(np.asarray(pixels)[order], np.asarray(counts)[order]):
        pixel, count = int(pixel), int(count)
        lo, hi = pixel << shift, (pixel + 1) << shift
        if units and units[-1][1] == lo and unit_count + count <= max_rows:
            units[-1] = (units[-1][0], hi)
            unit_count += count
        else:
            units.append((lo, hi))
            unit_count = count
    return units


def magnitude_histogram(release: GaiaRelease | str, region: ConeRegion,
                        filters: QueryFilters | None = None, bin_width: float = 0.1,
                        ranges: SourceIdRanges | None = None) -> pd.DataFrame:
    """Number of sources per G-magnitude bin matching the region and filters."""
    # A histogram has at most a few hundred rows: use the fast synchronous endpoint.
    hist = run_query(build_histogram_query(release, region, filters, bin_width, ranges=ranges), synchronous=True)
    hist = hist.dropna(subset=["mbin"])
    hist["mbin"] = hist["mbin"].astype(int)
    hist["n"] = hist["n"].astype(int)
    return hist


def download(release: GaiaRelease | str, region: ConeRegion, filters: QueryFilters | None = None,
             cache_dir: str | os.PathLike | None = None, max_rows: int = 20_000,
             workers: int = 4, resume: bool = True, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """
    Download all sources in ``region`` matching ``filters``.

    The cone is covered with HEALPix pixels (one synchronous query, see
    :func:`healpix_pixels`), grouped into ``source_id`` intervals of at
    most ``max_rows`` sources. Each interval is retrieved through the
    synchronous interface in pages of ``max_rows`` rows ordered by
    ``source_id`` (keyset pagination). Restricting the queries to
    ``source_id`` intervals keeps the archive on its primary-key index,
    and a page of 20 000 rows returns in a few seconds; the asynchronous
    interface, by contrast, aborts anonymous jobs after 60 s of execution
    and truncates their results at 50 000 rows (archive release 3.15,
    October 2026).

    Parameters
    ----------
    release
        Gaia release.
    region, filters
        What to download.
    cache_dir
        Directory where each interval is stored as CSV. If ``resume`` is
        true, existing files are reused instead of re-downloaded.
    max_rows
        Rows per query (page size); also the target size of the intervals.
    workers
        Number of concurrent archive queries.
    columns
        Columns to retrieve; defaults to ``release.columns``.
    """
    release = get_release(release)
    filters = filters or QueryFilters()
    cache = None
    if cache_dir is not None:
        # Files are cached in a sub-directory named after the query, so that
        # a different region, release or set of filters never reuses them.
        cache = Path(cache_dir) / cache_key(build_query(release, region, filters, columns=columns))
        cache.mkdir(parents=True, exist_ok=True)

    pixels = healpix_pixels(release, region)
    if len(pixels) == 0:
        return pd.DataFrame(columns=list(columns or release.columns))
    level = int(pixels["level"].iloc[0])
    ranges = source_id_ranges(pixels["hpx"].tolist(), level)
    log.info("Querying the %s magnitude histogram of the region...", release.table)
    hist = magnitude_histogram(release, region, filters, ranges=ranges)
    total = int(hist["n"].sum())
    if total == 0:
        return pd.DataFrame(columns=list(columns or release.columns))

    # Downloads made by earlier versions (asynchronous magnitude slices).
    if cache is not None and resume:
        legacy = sorted(cache.glob("slice_*.csv"))
        if legacy:
            frames = [pd.read_csv(path) for path in legacy]
            n_legacy = sum(len(f) for f in frames)
            if n_legacy >= 0.99 * total:
                log.info("%d sources loaded from the cache (%d magnitude slices).", n_legacy, len(legacy))
                data = pd.concat(frames, ignore_index=True)
                return data.drop_duplicates(subset="source_id").reset_index(drop=True)

    # The pixel counts (no filters) bound the filtered counts, so the
    # intervals hold at most max_rows sources each unless a single pixel
    # exceeds it, in which case the interval is paginated.
    units = plan_units(pixels["hpx"].tolist(), pixels["n"].tolist(), level, max_rows)
    log.info("%d sources (%d in the cone) in %d HEALPix level-%d pixels, %d source_id interval(s).",
             total, int(pixels["n"].sum()), len(pixels), level, len(units))

    def fetch_unit(index_unit):
        index, (lo, hi) = index_unit
        path = cache / f"unit_{index:03d}_{lo}_{hi}.csv" if cache is not None else None
        if path is not None and resume and path.exists():
            frame = pd.read_csv(path)
            log.info("Interval %d/%d: loaded from cache (%d sources).", index + 1, len(units), len(frame))
            return frame
        t0 = time.time()
        pages = []
        after = lo - 1
        while True:
            query = build_query(release, region, filters, columns=columns, ranges=[(after + 1, hi)],
                                top=max_rows, order=True)
            page = run_query(query, synchronous=True)
            pages.append(page)
            if len(page) < max_rows:
                break
            after = int(page["source_id"].max())
        frame = pd.concat(pages, ignore_index=True) if len(pages) > 1 else pages[0]
        log.info("Interval %d/%d: %d sources in %d page(s), %.0f s.", index + 1, len(units), len(frame), len(pages),
                 time.time() - t0)
        if path is not None:
            frame.to_csv(path, index=False)
        return frame

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(units)))) as pool:
        frames = list(pool.map(fetch_unit, enumerate(units)))

    data = pd.concat(frames, ignore_index=True)
    data = data.drop_duplicates(subset="source_id").reset_index(drop=True)
    if len(data) < 0.99 * total:
        log.warning("Downloaded %d sources but the histogram predicts %d.", len(data), total)
    log.info("Downloaded %d unique sources.", len(data))
    return data
