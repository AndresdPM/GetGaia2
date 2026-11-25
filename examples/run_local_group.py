#!/usr/bin/env python3
"""
Run GetGaia on the small Local Group galaxies within 850 kpc (or on the
Milky Way globular clusters with --catalogue clusters) and compile the
results in one table.

Usage::

    python examples/run_local_group.py --output-dir runs/local_group [--jobs 2] [--only "Draco dSph"]

Every galaxy is processed by the ``getgaia`` command in its own process
(a failure in one does not stop the others), with a
membership threshold of 0.9 (``--threshold``), the spatial term (unless
``--no-sky``) and the quasar systematics. The script is
resumable: galaxies whose summary already exists are skipped unless
``--rerun`` is given. The final table is ``local_group_summary.csv`` (and a
Markdown copy) in the output directory.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from getgaia import reselect, upgrade_summary

sys.path.insert(0, str(Path(__file__).parent))
from local_group_catalogue import LOCAL_GROUP  # noqa: E402
from globular_clusters_catalogue import GLOBULAR_CLUSTERS  # noqa: E402
from lvdb_keys import load_lvdb, lvdb_overrides  # noqa: E402
from batch_resources import (DEFAULT_ARCHIVE_SLOTS, default_jobs, describe, estimate_memory_gb,  # noqa: E402
                             limit_blas_threads, memory_budget_gb, scheduled_map, set_archive_slots, sizes_from)

# Large or very crowded systems that are not run by default.
SKIP = {"LMC", "SMC", "M 31", "M 33", "Sagittarius dSph"}

COMMON_FLAGS = ["--quasars", "--no-plots"]


def label(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def run_one(name: str, overrides: dict, output_dir: Path, rerun: bool, extra: list[str],
            distance: float | None = None) -> dict:
    """Run the pipeline on one galaxy; return a status dictionary."""
    summary_path = output_dir / label(name) / f"{label(name)}_summary.json"
    if summary_path.exists() and not rerun:
        return {"name": name, "status": "cached"}
    command = ["getgaia", "--name", name, "--output-dir", str(output_dir)] + COMMON_FLAGS + extra
    if distance is not None:
        command += ["--distance", str(distance)]
    for key, value in overrides.items():
        flag = f"--{key.replace('_', '-')}"
        if value is True:
            command += [flag]
        elif isinstance(value, (tuple, list)):
            command += [flag] + [str(v) for v in value]
        else:
            command += [flag, str(value)]
    log_path = output_dir / f"{label(name)}.stdout"
    t0 = time.time()
    with open(log_path, "w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    status = "ok" if completed.returncode == 0 else f"failed (exit {completed.returncode})"
    print(f"{name:24s} {status:18s} {time.time() - t0:6.0f} s", flush=True)
    return {"name": name, "status": status, "seconds": time.time() - t0}


def collect(output_dir: Path, galaxies: list, thresholds: tuple[float, ...] = ()) -> pd.DataFrame:
    """
    Gather the summaries into one table. For each threshold in
    ``thresholds`` the member list is re-selected from the saved catalogue
    (no refit; see :func:`getgaia.reselect`) and the number of members and
    expected contaminants at that threshold are added as columns.
    """
    rows = []
    for name, distance, _ in galaxies:
        path = output_dir / label(name) / f"{label(name)}_summary.json"
        row = {"name": name, "distance_kpc": distance}
        if not path.exists():
            row["status"] = "no result"
            rows.append(row)
            continue
        s = upgrade_summary(json.loads(path.read_text()))
        q = s.get("quasars", {})
        regions = s.get("regions", {})
        row.update({
            "status": "ok", "main_id": s["target"].get("main_id"),
            "ra": s["target"]["ra"], "dec": s["target"]["dec"],
            "search_radius": s["search_radius"], "field_radius": s["field_radius"],
            "annulus_inner": regions.get("object_boundary_radius"), "shape_source": regions.get("preliminary_profile_source"),
            "sky_source": s.get("profile_source"),
            "profile_at_bound": regions.get("preliminary_profile_at_size_bound"),
            "n_downloaded": s["n_downloaded"], "n_clean": s["n_clean"], "n_members": s["n_members"],
            "n_members_expected": s["n_members_expected"],
            "pmra": s["pmra_systemic"], "pmra_err_stat": s["pmra_systemic_error_statistical"],
            "pmra_err_sys": s.get("pmra_systemic_error_systematic"), "pmra_err_total": s.get("pmra_systemic_error_total"),
            "pmdec": s["pmdec_systemic"], "pmdec_err_stat": s["pmdec_systemic_error_statistical"],
            "pmdec_err_sys": s.get("pmdec_systemic_error_systematic"), "pmdec_err_total": s.get("pmdec_systemic_error_total"),
            "parallax": s.get("parallax_systemic"), "parallax_err_stat": s.get("parallax_systemic_error_statistical"),
            "parallax_err_total": s.get("parallax_systemic_error_total"),
            "pm_dispersion_ra": s.get("pmra_intrinsic_dispersion"), "pm_dispersion_dec": s.get("pmdec_intrinsic_dispersion"),
            "significance": s.get("detection_significance"), "n_field_lookalike": s.get("n_field_in_aperture_expected"),
            "n_field_members_expected": s.get("n_field_members_expected"),
            "pmra_simbad": s["target"].get("pmra"), "pmdec_simbad": s["target"].get("pmdec"),
            "pm_guess_source": s.get("pm_guess_source"), "result_class": s.get("result_class"),
            "detected_flag": s.get("detected"), "finder_consistent": s.get("finder_consistent"),
            "finder_pmra": (s.get("finder") or {}).get("pmra"), "finder_pmdec": (s.get("finder") or {}).get("pmdec"),
            "finder_pmra_err": (s.get("finder") or {}).get("pmra_error"), "finder_pmdec_err": (s.get("finder") or {}).get("pmdec_error"),
            "finder_significance": (s.get("finder") or {}).get("significance"),
            "distance_estimate": (s.get("distance_estimate") or {}).get("distance_kpc"),
            "distance_method": (s.get("distance_estimate") or {}).get("method"),
            "n_quasars": q.get("n_quasars_used"), "quasar_radius": q.get("radius"), "quasar_chi2": q.get("chi2_reduced"),
            "quasar_offset_pmra": q.get("pmra_offset_local", q.get("pmra_offset_field")),
            "quasar_offset_pmdec": q.get("pmdec_offset_local", q.get("pmdec_offset_field")),
            "quasar_offset_pmra_err": q.get("pmra_offset_local_error", q.get("pmra_offset_field_error")),
            "quasar_offset_pmdec_err": q.get("pmdec_offset_local_error", q.get("pmdec_offset_field_error")),
            "quasar_prior_floor": q.get("pmra_offset_local_prior_error"), "systematics_source": s.get("systematic_error_source"),
            "radial_velocity": s.get("vlos_members_weighted_mean"), "converged": s.get("em_converged"),
            "vlos": s.get("vlos_systemic"), "vlos_err_stat": s.get("vlos_systemic_error_statistical"),
            "vlos_err_total": s.get("vlos_systemic_error_total"), "vlos_dispersion": s.get("vlos_intrinsic_dispersion"),
            "n_rv_members": s.get("n_vlos_members_expected"), "n_rv": s.get("n_vlos_fitted"),
        })
        # Full covariance of the systemic PM (statistical, and total with the quasar systematics).
        for kind in ("statistical", "total"):
            cov = s.get(f"systemic_covariance_{kind}")
            if cov is not None:
                cov = np.asarray(cov, dtype=float)
                row[f"pm_cov_{kind}_00"], row[f"pm_cov_{kind}_01"], row[f"pm_cov_{kind}_11"] = cov[0, 0], cov[0, 1], cov[1, 1]
                row[f"pm_corr_{kind}"] = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]) if cov[0, 0] > 0 and cov[1, 1] > 0 else np.nan
        if thresholds:
            catalogue = pd.read_csv(output_dir / label(name) / f"{label(name)}_catalogue.csv",
                                    usecols=["membership_prob", "clean", "pmra", "pmdec", "parallax",
                                             "pmra_error", "pmdec_error", "parallax_error"])
            for threshold in (s["membership_threshold"],) + tuple(thresholds):
                sel = reselect(catalogue, threshold)
                tag = f"{threshold:.2f}".replace(".", "")
                row[f"n_members_{tag}"] = sel["n_members"]
                row[f"contamination_{tag}"] = sel["contamination_expected"]
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame) -> str:
    """Minimal Markdown table (no extra dependency)."""
    def fmt(value):
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.3f}"
        return "" if value is None else str(value)
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="runs/local_group")
    parser.add_argument("--jobs", type=int, default=default_jobs(),
                        help="galaxies processed concurrently, at most (default: one per physical core within the memory "
                             "budget; the scheduler admits each system only when its estimated memory fits)")
    parser.add_argument("--memory-budget", type=float, metavar="GB", default=None,
                        help="memory the batch may plan to use (default: 85%% of the physical memory)")
    parser.add_argument("--archive-slots", type=int, default=DEFAULT_ARCHIVE_SLOTS,
                        help="concurrent archive queries of the whole machine, shared by every getgaia process (0: no limit)")
    parser.add_argument("--sizes-from", metavar="DIR",
                        help="batch whose summaries give the cone size of each system, to estimate its memory "
                             "(default: --coords-from, then --cache-from)")
    parser.add_argument("--rerun", action="store_true", help="recompute galaxies with existing results")
    parser.add_argument("--only", nargs="*", help="process only these galaxies")
    parser.add_argument("--blind", action="store_true",
                        help="blind runs: only the position of each system (no LVDB, catalogue or Simbad guesses)")
    parser.add_argument("--coords-from", metavar="DIR",
                        help="take the coordinates of each system from the summaries of a previous batch in DIR and "
                             "skip the Simbad query (robust to Simbad outages; the position is the only input)")
    parser.add_argument("--include-large", action="store_true", help="also run the Magellanic Clouds, M31, M33, Sgr")
    parser.add_argument("--max-distance", type=float, default=850.0, help="distance limit [kpc]")
    parser.add_argument("--lvdb", help="directory with the Local Volume Database dwarf_*.csv files: their half-light "
                                       "radii and distances define the search radius, the object region and the distance")
    parser.add_argument("--catalogue", choices=("dwarfs", "clusters"), default="dwarfs",
                        help="Local Group dwarf galaxies or Milky Way globular clusters")
    parser.add_argument("--release", default="dr3", help="Gaia data release passed to every run (getgaia --release)")
    parser.add_argument("--exclude-bulge", action="store_true", help="skip the clusters flagged as bulge/inner disk")
    parser.add_argument("--collect-only", action="store_true", help="only rebuild the summary table from existing results")
    parser.add_argument("--threshold", type=float, default=0.9, help="membership threshold of the runs")
    parser.add_argument("--no-sky", action="store_true", help="run without the spatial term")
    parser.add_argument("--cache-from", help="directory of a previous batch whose download caches are linked into "
                                             "the new output directory (no new downloads)")
    parser.add_argument("--thresholds", type=float, nargs="*", default=[0.9],
                        help="extra membership thresholds applied offline to the saved catalogues (columns "
                             "n_members_<t>, contamination_<t> of the summary); the pipeline threshold is always included")
    parser.add_argument("extra", nargs="*", help="extra getgaia flags (after --)")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.catalogue == "clusters":
        galaxies = [(name, None, {k: v for k, v in ov.items() if k != "bulge"})
                    for name, ov in GLOBULAR_CLUSTERS if not (args.exclude_bulge and ov.get("bulge"))]
    else:
        galaxies = [g for g in LOCAL_GROUP if g[1] <= args.max_distance]
        if not args.include_large:
            galaxies = [g for g in galaxies if g[0] not in SKIP]
    if args.only:
        galaxies = [g for g in galaxies if g[0] in args.only]
    if args.blind:
        # Only the position survives: coordinates for the systems missing from Simbad, nothing else.
        keep = ("no_simbad", "ra", "dec")
        galaxies = [(name, None, {k: v for k, v in ov.items() if k in keep}) for name, dist, ov in galaxies]
    if args.coords_from:
        # Coordinates from the summaries of a previous batch (their Simbad resolution), so that this
        # batch does not depend on Simbad being up.
        found = []
        for name, dist, ov in galaxies:
            summary = Path(args.coords_from) / label(name) / f"{label(name)}_summary.json"
            if summary.exists():
                t = json.loads(summary.read_text())["target"]
                ov = {**ov, "no_simbad": True, "ra": float(t["ra"]), "dec": float(t["dec"])}
            found.append((name, dist, ov))
        galaxies = found
        print(f"coordinates taken from {args.coords_from} for "
              f"{sum('ra' in ov for _, _, ov in galaxies)} of {len(galaxies)} systems")
    elif args.lvdb:
        lvdb = load_lvdb(args.lvdb)
        galaxies = [(name, dist, {**lvdb_overrides(name, lvdb), **ov}) for name, dist, ov in galaxies]
        print(f"LVDB overrides applied to {sum(1 for g in galaxies if 'annulus_inner' in g[2])} systems", flush=True)
    limit_blas_threads(args.jobs)
    set_archive_slots(args.archive_slots)
    budget = args.memory_budget or memory_budget_gb()
    sizes = {**sizes_from(args.cache_from), **sizes_from(args.coords_from), **sizes_from(args.sizes_from)}
    cost = lambda g: estimate_memory_gb(sizes.get(label(g[0])))  # noqa: E731
    print(f"{len(galaxies)} galaxies, output in {output_dir}; {describe(args.jobs, budget)}; "
          f"cone sizes known for {sum(label(g[0]) in sizes for g in galaxies)} systems", flush=True)

    extra = (["--release", args.release, "--threshold", str(args.threshold)] + (["--no-sky"] if args.no_sky else [])
             + (["--blind"] if args.blind else []) + list(args.extra))
    if args.cache_from:
        # One shared cache tree (<cache-from>/<label>/cache) for every batch: existing cones are reused, new
        # downloads (another release, another cone) land there too instead of inside this batch.
        for name, _, _ in galaxies:
            source = Path(args.cache_from) / label(name) / "cache"
            target = output_dir / label(name) / "cache"
            if not target.exists():
                source.mkdir(parents=True, exist_ok=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(source.resolve())
    if not args.collect_only:
        scheduled_map(lambda g: run_one(g[0], g[2], output_dir, args.rerun, extra, g[1]), galaxies, args.jobs,
                      cost=cost, budget_gb=budget, label=lambda g: g[0])

    table = collect(output_dir, galaxies, tuple(args.thresholds))
    stem = "local_group_summary" if args.catalogue == "dwarfs" else "globular_clusters_summary"
    table.to_csv(output_dir / f"{stem}.csv", index=False)
    shown = table.reindex(columns=["name", "distance_kpc", "status", "n_downloaded", "n_members", "significance", "pmra",
                                   "pmra_err_stat", "pmra_err_sys", "pmdec", "pmdec_err_stat", "pmdec_err_sys",
                                   "pmra_simbad", "pmdec_simbad"])   # reindex: a batch whose runs all failed has no results
    (output_dir / f"{stem}.md").write_text(to_markdown(shown))
    print(shown.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
