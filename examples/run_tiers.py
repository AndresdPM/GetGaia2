"""
Quality tiers: run every system of a batch with the least prior information that recovers it.

Tier 1  position only (blind), finder at 3 sigma, distance from the data.
Tier 2  position and the literature distance (velocity rule among the candidates, dispersion bound): that of the
        LVDB or, for a dwarf galaxy missing from the LVDB tables, that of local_group_catalogue.py.
Tier 3  literature proper motion (the informed batch, run beforehand with run_local_group.py).
Tier 4  dedicated runs (structural parameters, dispersion cap, custom regions; run by hand).

A membership whose expected contamination exceeds 10 percent is class C (contaminated), not M, at tiers 1-3; a
dedicated run (tier 4) between 10 and 20 percent is reported with a warning, above 20 percent it is not a recovery.
A tier 1 result whose PM implies a tangential velocity above 1000 km/s at the literature distance (the
velocity bound of the finder, applied after the fact) is discarded. A system moves to the next tier until its result class is M (members isolated: detected and, when a
finder ran, consistent with it; the contamination is a separate flag); the table keeps the best class
reached and the tier where it was reached. The result class of a summary written by an older version of the pipeline is recomputed here.

Usage:
    python examples/run_tiers.py --catalogue dwarfs --lvdb paper/data/lvdb --coords-from runs/local_group_rv \
        --tier1-dir runs/local_group_blind --informed-dir runs/local_group_rv --tuned-dir runs/tuned_rv \
        --out runs/tiers_dwarfs [--jobs 2] [--only ...]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from getgaia import upgrade_summary

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from local_group_catalogue import LOCAL_GROUP  # noqa: E402
from globular_clusters_catalogue import GLOBULAR_CLUSTERS  # noqa: E402
from lvdb_keys import key_of, load_lvdb  # noqa: E402
from batch_resources import (DEFAULT_ARCHIVE_SLOTS, default_jobs, describe, estimate_memory_gb,  # noqa: E402
                             limit_blas_threads, memory_budget_gb, scheduled_map, set_archive_slots, sizes_from)

COMMON = ["--quasars", "--no-plots", "--threshold", "0.9", "--no-simbad"]
MAX_CONTAMINATION = 0.10      # the contamination limit of the M class (the pipeline's default)
MAX_CONTAMINATION_TIER4 = 0.20   # a dedicated run between the two limits is kept with a warning; above this it is not a recovery


def label(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def result_class(summary: dict) -> str:
    """M / F / N from a summary, recomputed for summaries without the field."""
    s = summary
    n = int(s.get("n_members") or 0)
    detected = s.get("detected")
    if detected is None:
        detected = bool((s.get("detection_significance") or -99) >= 3.0 and (s.get("n_members_expected") or 0) >= 5)
    consistent = s.get("finder_consistent")
    finder = s.get("finder") or (s.get("pm_guess") if (s.get("pm_guess_source") or "") in ("finder", "pm-peak-2sigma") else None)
    if s.get("velocity_exceeded"):
        return "F" if finder is not None else "N"
    if s.get("blind") and finder is None:
        return "N"             # blind run without a finder candidate: the fit followed the dominant population
    if detected and consistent in (None, True):
        # C: isolated but contaminated (expected field stars above max_contamination of the members)
        contamination = (s.get("n_field_members_expected") or 0.0) / max(n, 1)
        return "C" if contamination > MAX_CONTAMINATION else "M"
    if finder is not None:
        return "F"
    return "N"


def load_summary(folder: Path, lab: str) -> dict | None:
    path = folder / lab / f"{lab}_summary.json"
    return upgrade_summary(json.loads(path.read_text())) if path.exists() else None


def run_one(name: str, coords: tuple[float, float], out_dir: Path, cache_from: Path | None, extra: list[str]) -> dict:
    lab = label(name)
    target = out_dir / lab
    target.mkdir(parents=True, exist_ok=True)
    if cache_from is not None and (cache_from / lab / "cache").exists() and not (target / "cache").exists():
        # share the downloaded cone of the blind batch (a link, not a copy: the caches are tens of GB)
        (target / "cache").symlink_to((cache_from / lab / "cache").resolve(), target_is_directory=True)
    command = ["getgaia", "--name", name, "--ra", f"{coords[0]:.6f}", "--dec", f"{coords[1]:.6f}", "--output-dir",
               str(out_dir), "--blind"] + COMMON + extra
    t0 = time.time()
    with open(out_dir / f"{lab}.stdout", "w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    status = "ok" if completed.returncode == 0 else f"failed (exit {completed.returncode})"
    print(f"{name:24s} {status:18s} {time.time() - t0:6.0f} s", flush=True)
    return {"name": name, "status": status}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalogue", choices=("dwarfs", "clusters"), default="dwarfs")
    ap.add_argument("--release", default="dr3", help="Gaia data release passed to every run (getgaia --release)")
    ap.add_argument("--reject-unreliable", action="store_true",
                    help="reject the sources flagged as unreliable in every run (getgaia --reject-unreliable; Gaia DR4)")
    ap.add_argument("--lvdb", help="LVDB directory: literature distances (tier 2) and proper motions; a dwarf galaxy "
                                   "missing from it takes the distance of local_group_catalogue.py")
    ap.add_argument("--harris", help="Harris (1996, 2010 edition) catalogue CSV: distances of the globular clusters (Rsun)")
    ap.add_argument("--coords-from", required=True, help="batch directory whose summaries give the coordinates")
    ap.add_argument("--tier1-dir", required=True, help="existing blind batch (tier 1); systems run with an older "
                                                      "pipeline (2-sigma second attempt) are rerun")
    ap.add_argument("--informed-dir", required=True, help="informed batch (tier 3)")
    ap.add_argument("--tuned-dir", help="dedicated runs (tier 4)")
    ap.add_argument("--out", required=True, help="root of the tier directories and of tiers.csv")
    ap.add_argument("--jobs", type=int, default=default_jobs(),
                    help="systems run concurrently, at most (default: one per physical core within the memory budget; "
                         "the scheduler admits each system only when its estimated memory fits)")
    ap.add_argument("--memory-budget", type=float, metavar="GB", default=None,
                    help="memory the batch may plan to use (default: 85%% of the physical memory)")
    ap.add_argument("--archive-slots", type=int, default=DEFAULT_ARCHIVE_SLOTS,
                    help="concurrent archive queries of the whole machine, shared by every getgaia process (0: no limit)")
    ap.add_argument("--sizes-from", metavar="DIR",
                    help="batch whose summaries give the cone size of each system, to estimate its memory "
                         "(default: the blind batch of --tier1-dir, then --coords-from)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip", nargs="*", default=[], help="systems not to run (e.g. cones too large for the machine)")
    ap.add_argument("--max-distance", type=float, default=850.0)
    ap.add_argument("--exclude-bulge", action="store_true")
    ap.add_argument("--table-only", action="store_true", help="rebuild tiers.csv from the existing tier directories, run nothing")
    ap.add_argument("--rerun-old", action="store_true", help="rerun at tier 1 the systems whose blind summary was written "
                                                            "before the finder block was reported (no consistency check possible)")
    ap.add_argument("--rerun-all", action="store_true", help="rerun tiers 1 and 2 for every system with the current code; "
                                                            "the tier 1 batch is used only for its download caches")
    ap.add_argument("--max-velocity", type=float, default=1000.0, help="km/s: a tier 1 result faster than this at the "
                                                                      "literature distance is discarded and the system goes to tier 2")
    args = ap.parse_args(argv)
    limit_blas_threads(args.jobs)
    set_archive_slots(args.archive_slots)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    coords_dir, tier1_dir, informed_dir = Path(args.coords_from), Path(args.tier1_dir), Path(args.informed_dir)
    budget = args.memory_budget or memory_budget_gb()
    sizes = {**sizes_from(coords_dir), **sizes_from(tier1_dir), **sizes_from(out / "tier1"), **sizes_from(args.sizes_from)}
    cost = lambda n: estimate_memory_gb(sizes.get(label(n)))  # noqa: E731
    print(describe(args.jobs, budget) + f"; cone sizes known for {len(sizes)} systems", flush=True)
    tuned_dir = Path(args.tuned_dir) if args.tuned_dir else None
    if args.catalogue == "dwarfs":
        systems = [n for n, d, ov in LOCAL_GROUP if d <= args.max_distance and n not in {"LMC", "SMC", "M 31", "M 33", "Sagittarius dSph"}]
    else:
        systems = [n for n, ov in GLOBULAR_CLUSTERS if not (args.exclude_bulge and ov.get("bulge"))]
    if args.only:
        systems = [n for n in systems if n in args.only]
    systems = [n for n in systems if n not in args.skip]
    lvdb = load_lvdb(args.lvdb) if args.lvdb else None
    # Distances of the list of systems, for the dwarf galaxies that the LVDB tables lack (recent discoveries).
    list_distance = {n: float(d) for n, d, _ in LOCAL_GROUP} if args.catalogue == "dwarfs" else {}
    if lvdb is not None:
        from_list = [n for n in systems if n in list_distance
                     and not (key_of(n) in lvdb.index and np.isfinite(lvdb.loc[key_of(n), "distance"]))]
        if from_list:
            print(f"not in the LVDB, distance from the list of systems: {', '.join(from_list)}", flush=True)

    def coords_of(name):
        s = load_summary(coords_dir, label(name))
        return (float(s["target"]["ra"]), float(s["target"]["dec"])) if s else None

    harris = None
    if args.harris:
        harris = pd.read_csv(args.harris)
        harris["ID"] = harris["ID"].str.strip()
        harris = harris.set_index("ID")
    harris_aliases = {"Eridanus Cluster": "Eridanus", "Pyxis Cluster": "Pyxis"}
    harris_extra = {"Crater Cluster": 145.0, "ESO 280-SC06": 21.4}      # absent from the VizieR table

    def distance_of(name):
        if lvdb is not None:
            k = key_of(name)
            if k in lvdb.index and np.isfinite(lvdb.loc[k, "distance"]):
                return float(lvdb.loc[k, "distance"])
            if name in list_distance:
                return list_distance[name]
        if harris is not None:
            hid = harris_aliases.get(name, name)
            if hid in harris.index and np.isfinite(harris.loc[hid, "Rsun"]):
                return float(harris.loc[hid, "Rsun"])
            if name in harris_extra:
                return harris_extra[name]
        return None

    def is_marginal(s, cls):
        """Not recovered, but the membership reached 2-3 sigma with at least five expected members, from a run
        that was neither rejected by the velocity bound nor a blind run without a candidate."""
        f = s.get("finder") or {}
        return bool(cls != "M" and not s.get("velocity_exceeded") and not (s.get("blind") and not f and not s.get("pm_guess"))
                    and 2.0 <= (s.get("detection_significance") or -9) < 3.0 and (s.get("n_members_expected") or 0) >= 5)

    best = {}          # name -> (class, tier, summary, path, rank)
    warned = set()     # dedicated runs kept with a contamination warning (between the two limits)
    def contamination_of(s):
        return (s.get("n_field_members_expected") or 0.0) / max(s.get("n_members") or 1, 1)
    def record(name, tier, summary, path=None):
        if summary is None:
            return
        cls = result_class(summary)
        if tier == 4 and cls == "C" and contamination_of(summary) <= MAX_CONTAMINATION_TIER4:
            cls = "M"          # a dedicated run is the last resort: reported, with a warning
            warned.add(name)
        # Preference: recovered, then a marginal membership, then a finder candidate, then nothing.
        rank = {"M": 4, "C": 3, "F": 1, "N": 0}[cls]
        if cls != "M" and is_marginal(summary, cls):
            rank = max(rank, 2)
        if name not in best or rank > best[name][4]:
            best[name] = (cls, tier, summary, path, rank)

    # ---- tier 1: reuse the blind batch, rerun what an older pipeline produced with the 2-sigma attempt
    t1 = out / "tier1"; t1.mkdir(exist_ok=True)
    rerun = []
    for name in systems:
        lab = label(name)
        s = load_summary(t1, lab) or load_summary(tier1_dir, lab)
        # Rerun what the removed 2-sigma second attempt produced; older summaries get their class recomputed.
        if s is None and (tier1_dir / f"{lab}.stdout").exists():
            # A blind run that already failed in the batch (killed for memory in a dense field): not retried.
            print(f"{name:24s} tier 1 failed in the batch; left as N", flush=True)
        elif s is None or (s.get("pm_guess_source") or "") == "pm-peak-2sigma" or (
                args.rerun_old and "finder" not in s and load_summary(t1, lab) is None) or (
                args.rerun_all and load_summary(t1, lab) is None):
            rerun.append(name)
        else:
            record(name, 1, s, (t1 if load_summary(t1, lab) else tier1_dir) / lab)
    print(f"tier 1: {len(systems) - len(rerun)} reused, {len(rerun)} to run", flush=True)
    release = ["--release", args.release] + (["--reject-unreliable"] if args.reject_unreliable else [])
    if not args.table_only:
        scheduled_map(lambda n: run_one(n, coords_of(n), t1, tier1_dir, release), [n for n in rerun if coords_of(n)],
                      args.jobs, cost=cost, budget_gb=budget)
    for name in rerun:
        record(name, 1, load_summary(t1, label(name)), t1 / label(name))
    # The velocity bound of the finder, applied after the fact to the results of each tier at the literature
    # distance: a PM that implies a tangential velocity above the bound (at 3 sigma) belongs to a foreground
    # group, not to the system. The members' PM is tested for the M class, the finder's for the F class; a
    # rejected result is dropped, so that the next tiers decide.
    rejected = {}

    def velocity_check(tier):
        for name in systems:
            if name not in best or best[name][1] != tier or best[name][0] == "N" or distance_of(name) is None:
                continue
            cls, _, s, _, _ = best[name]
            f = s.get("finder") or {}
            if cls in ("M", "C"):
                pm, err = (s["pmra_systemic"], s["pmdec_systemic"]), (s.get("pmra_systemic_error_total") or s["pmra_systemic_error_statistical"],
                                                                     s.get("pmdec_systemic_error_total") or s["pmdec_systemic_error_statistical"])
            elif f:
                pm, err = (f["pmra"], f["pmdec"]), (f.get("pmra_error", 0.0), f.get("pmdec_error", 0.0))
            elif s.get("pm_guess") is not None:
                pm, err = tuple(s["pm_guess"]), (0.0, 0.0)      # older summaries: the finder's PM is the initial guess
            else:
                continue
            mu, e_mu = float(np.hypot(*pm)), float(np.hypot(*err))
            v_t = 4.740470 * distance_of(name) * max(mu - 3.0 * e_mu, 0.0)
            if v_t > args.max_velocity:
                print(f"{name:24s} tier {tier} {cls} discarded: {v_t:.0f} km/s at {distance_of(name):.0f} kpc", flush=True)
                rejected.setdefault(name, []).append(tier)
                del best[name]

    velocity_check(1)

    # ---- tier 2: the literature distance
    for tier, extra in ((2, []),):
        tdir = out / f"tier{tier}"; tdir.mkdir(exist_ok=True)
        todo = [n for n in systems if best.get(n, ("N",))[0] != "M" and distance_of(n) is not None and coords_of(n)]
        print(f"tier {tier}: {len(todo)} systems", flush=True)
        if not args.table_only:
            todo_run = [n for n in todo if load_summary(tdir, label(n)) is None]
            scheduled_map(lambda n: run_one(n, coords_of(n), tdir, t1, release + ["--distance", f"{distance_of(n):.3f}"] + extra),
                          todo_run, args.jobs, cost=cost, budget_gb=budget)
        for name in todo:
            record(name, tier, load_summary(tdir, label(name)), tdir / label(name))
        velocity_check(tier)

    # ---- tiers 3 and 4: existing runs
    for name in systems:
        if best.get(name, ("N",))[0] != "M":
            record(name, 3, load_summary(informed_dir, label(name)), informed_dir / label(name))
        if tuned_dir is not None and best.get(name, ("N",))[0] != "M":
            record(name, 4, load_summary(tuned_dir, label(name)), tuned_dir / label(name))
    velocity_check(3)
    velocity_check(4)

    # ---- table
    rows = []
    for name in systems:
        cls, tier, s, path, _ = best.get(name, ("N", None, None, None, 0))
        f = (s or {}).get("finder") or {}
        use_finder = cls == "F" and f
        marginal = bool(s) and is_marginal(s, cls)
        rows.append(dict(name=name, result_class=cls, tier=tier, code=f"{tier}{cls}" if tier else cls,
                         summary_dir=str(path) if path else None, tier1_rejected=1 in rejected.get(name, []),
                         velocity_rejected=",".join(str(t) for t in rejected.get(name, [])) or None, marginal=marginal,
                         contaminated=bool(name in warned and tier == 4 and cls == "M"),
                         pmra=f["pmra"] if use_finder else (s or {}).get("pmra_systemic"),
                         pmdec=f["pmdec"] if use_finder else (s or {}).get("pmdec_systemic"),
                         pmra_err=f.get("pmra_error") if use_finder else (s or {}).get("pmra_systemic_error_total"),
                         pmdec_err=f.get("pmdec_error") if use_finder else (s or {}).get("pmdec_systemic_error_total"),
                         n_members=(s or {}).get("n_members"), significance=(s or {}).get("detection_significance"),
                         contamination=((s or {}).get("n_field_members_expected") or 0.0) / max((s or {}).get("n_members") or 1, 1),
                         pm_guess_source=(s or {}).get("pm_guess_source"), distance_method=((s or {}).get("distance_estimate") or {}).get("method")))
    table = pd.DataFrame(rows)
    table.to_csv(out / "tiers.csv", index=False)
    print(table["code"].value_counts().sort_index().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
