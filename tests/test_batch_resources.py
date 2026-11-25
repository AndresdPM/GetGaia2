"""The memory-aware scheduler of the batch drivers (examples/batch_resources.py)."""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import batch_resources as br  # noqa: E402


def test_estimate_memory_grows_with_the_cone_and_has_a_default():
    assert br.estimate_memory_gb(None) == br.estimate_memory_gb(br.TYPICAL_SOURCES)
    assert br.estimate_memory_gb(2_000_000) > br.estimate_memory_gb(200_000) > br.MEMORY_BASE


def test_default_jobs_is_bounded_by_cores_and_memory():
    jobs = br.default_jobs()
    assert 2 <= jobs <= max(2, br.physical_cores())


def test_scheduled_map_respects_the_budget_and_starts_the_largest_first(monkeypatch):
    monkeypatch.setattr(br, "available_memory_gb", lambda: None)   # no live memory check in the test
    costs = {"big": 10.0, "a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}
    running, peak_load, peak_count, started = [], 0.0, 0, []
    lock = threading.Lock()

    def work(item):
        nonlocal peak_load, peak_count
        with lock:
            running.append(item)
            started.append(item)
            peak_load = max(peak_load, sum(costs[i] for i in running))
            peak_count = max(peak_count, len(running))
        time.sleep(0.05)
        with lock:
            running.remove(item)
        return item.upper()

    items = ["a", "big", "b", "c", "d"]
    results = br.scheduled_map(work, items, jobs=4, cost=lambda i: costs[i], budget_gb=11.0, poll=0.01)
    assert results == ["A", "BIG", "B", "C", "D"]      # input order
    assert started[0] == "big"                         # largest first
    assert peak_load <= 11.0
    assert peak_count <= 4


def test_scheduled_map_runs_an_oversized_item_alone(monkeypatch):
    monkeypatch.setattr(br, "available_memory_gb", lambda: None)
    seen = []
    results = br.scheduled_map(lambda i: seen.append(i) or i, ["x"], jobs=3, cost=lambda i: 50.0, budget_gb=10.0, poll=0.01)
    assert results == ["x"] and seen == ["x"]
