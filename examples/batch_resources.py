"""
Machine-aware settings shared by the batch drivers (``run_local_group.py``, ``run_tiers.py``).

A ``getgaia`` run is one single-threaded process: its numerical work is element-wise
numpy and per-star 3x3 matrices, which the BLAS threads cannot share (a 571 000-source
cone takes 212 s with one OpenBLAS thread and 221 s with 32), so a batch scales by
running systems concurrently, one process each, as far as the memory allows. A run
needs about ``MEMORY_PER_MSOURCE`` GB per million downloaded sources on top of
``MEMORY_BASE`` GB (peak resident size measured on Gaia DR3 cones with the default
settings, see :func:`estimate_memory_gb`); a workstation without swap kills a process
that exceeds the memory, so the scheduler admits a system only while the estimated
memory of the running systems plus its own fits the budget. The download phase is
bound by the archive, not by the CPU: every process shares one machine-wide pool of
``GETGAIA_ARCHIVE_SLOTS`` concurrent queries (see ``getgaia.archive.archive_slot``).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is optional
    psutil = None

log = logging.getLogger("getgaia.batch")

# Peak resident size of a run against its downloaded sources (Gaia DR3, default settings, replayed on
# 2026-11-25): 0.39 GB at 12 638, 1.63 GB at 571 158, 10.64 GB at 3 672 690 sources, i.e. 2.9 GB per million
# sources; the constants carry a 20 percent margin.
MEMORY_BASE = 0.5            # GB: interpreter, package and the fixed arrays of a run
MEMORY_PER_MSOURCE = 3.5     # GB per million downloaded sources (peak, default max_fit_stars)
MEMORY_FRACTION = 0.85       # share of the physical memory a batch may plan to use
TYPICAL_SOURCES = 1_000_000  # cone size assumed for a system whose size is unknown
DEFAULT_ARCHIVE_SLOTS = 16   # concurrent archive queries of the whole machine


# ----------------------------------------------------------------------------- machine
def physical_cores() -> int:
    """Physical cores (SMT siblings count once); falls back to the logical count."""
    if psutil is not None:
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    return logical_cpus()


def logical_cpus() -> int:
    return int(os.cpu_count() or 1)


def total_memory_gb() -> float:
    if psutil is not None:
        return psutil.virtual_memory().total / 1e9
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):  # pragma: no cover
        return 8.0


def available_memory_gb() -> Optional[float]:
    """Memory the kernel reports as available now, or None when unknown."""
    if psutil is None:
        return None
    return psutil.virtual_memory().available / 1e9


def estimate_memory_gb(n_sources: Optional[float]) -> float:
    """Peak memory of one run, in GB, from the number of downloaded sources."""
    n = TYPICAL_SOURCES if n_sources is None or not n_sources > 0 else float(n_sources)
    return MEMORY_BASE + MEMORY_PER_MSOURCE * n / 1e6


def memory_budget_gb(fraction: float = MEMORY_FRACTION) -> float:
    return fraction * total_memory_gb()


def default_jobs() -> int:
    """
    Systems run concurrently by default: one per physical core, within what the memory
    holds for cones of ``TYPICAL_SOURCES`` sources, and at least two. The memory-aware
    scheduler (:func:`scheduled_map`) keeps the actual concurrency below this bound when
    the systems that are waiting are larger than typical.
    """
    by_memory = int(memory_budget_gb() // estimate_memory_gb(TYPICAL_SOURCES))
    return max(2, min(physical_cores(), by_memory))


def limit_blas_threads(jobs: int) -> None:
    """
    One BLAS thread per run, whatever the number of jobs: the pipeline's linear algebra is
    per star (3x3 covariances, 2x2 profile moments) and gains nothing from threads, while a
    process that spawns 64 OpenBLAS threads wastes cores and memory bandwidth on a batch.
    Variables already set in the environment are respected.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def set_archive_slots(slots: int) -> None:
    """Machine-wide cap on concurrent archive queries, inherited by the ``getgaia`` processes."""
    os.environ.setdefault("GETGAIA_ARCHIVE_SLOTS", str(int(slots)))


def describe(jobs: int, budget_gb: float) -> str:
    return (f"{physical_cores()} physical cores ({logical_cpus()} logical), {total_memory_gb():.0f} GB memory; "
            f"up to {jobs} concurrent runs within {budget_gb:.0f} GB, "
            f"{os.environ.get('GETGAIA_ARCHIVE_SLOTS', 'unlimited')} archive slots, "
            f"{os.environ.get('OPENBLAS_NUM_THREADS', 'default')} BLAS thread(s) per run")


# ----------------------------------------------------------------------------- sizes
def sizes_from(batch_dir: str | os.PathLike | None) -> dict[str, int]:
    """
    Downloaded sources per system label (``<label>/<label>_summary.json``) in a previous
    batch, which predict the cone sizes, hence the memory, of a new batch of the same
    systems. Missing directory: empty mapping.
    """
    sizes: dict[str, int] = {}
    if not batch_dir:
        return sizes
    for summary in Path(batch_dir).glob("*/*_summary.json"):
        try:
            n = json.loads(summary.read_text()).get("n_downloaded")
        except (OSError, ValueError):
            continue
        if n:
            sizes[summary.parent.name] = int(n)
    return sizes


# ----------------------------------------------------------------------------- scheduler
def scheduled_map(func: Callable, items: Sequence, jobs: int, cost: Callable[[object], float] | None = None,
                  budget_gb: float | None = None, keep_free_gb: float = 4.0, label: Callable = str,
                  poll: float = 2.0) -> list:
    """
    ``[func(item) for item in items]`` with up to ``jobs`` items running concurrently, each
    admitted only while the estimated memory (``cost(item)`` GB, default
    :func:`estimate_memory_gb` of an unknown cone) of the running items plus its own fits
    ``budget_gb`` and the machine still has that much memory available. The largest items
    start first, so that the big cones never meet each other at the end of the batch; an
    item larger than the whole budget runs alone, with a warning. Results are returned in
    the order of ``items``.
    """
    cost = cost or (lambda item: estimate_memory_gb(None))
    budget = memory_budget_gb() if budget_gb is None else float(budget_gb)
    order = sorted(range(len(items)), key=lambda i: -cost(items[i]))
    results: list = [None] * len(items)
    running: dict = {}                      # future -> (index, cost)
    lock = threading.Lock()
    pending = list(order)
    waited_since: Optional[float] = None

    def admissible(index: int) -> bool:
        c = cost(items[index])
        if not running and c > budget:
            log.warning("%s needs about %.0f GB, above the budget of %.0f GB: running it alone.",
                        label(items[index]), c, budget)
            return True
        if sum(v[1] for v in running.values()) + c > budget:
            return False
        free = available_memory_gb()
        return free is None or free - c >= keep_free_gb

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        while pending or running:
            started = False
            if len(running) < jobs:
                for position, index in enumerate(pending):
                    if admissible(index):
                        future = pool.submit(func, items[index])
                        with lock:
                            running[future] = (index, cost(items[index]))
                        del pending[position]
                        started = True
                        waited_since = None
                        break
            if started:
                continue
            if not running:        # nothing runs and nothing fits: wait for memory to come back
                if waited_since is None:
                    waited_since = time.time()
                    log.warning("Waiting for free memory before starting %s (%.0f GB needed, %s GB available).",
                                label(items[pending[0]]), cost(items[pending[0]]),
                                "?" if available_memory_gb() is None else f"{available_memory_gb():.0f}")
                time.sleep(poll)
                continue
            done, _ = wait(list(running), timeout=poll, return_when=FIRST_COMPLETED)
            for future in done:
                index, _ = running.pop(future)
                results[index] = future.result()
    return results
