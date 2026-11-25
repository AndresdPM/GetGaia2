import numpy as np

from getgaia.archive import (ConeRegion, QueryFilters, build_histogram_query, build_query, cache_key, healpix_level,
                             plan_magnitude_slices, plan_units, source_id_ranges)
from getgaia.releases import DR3, DR4


def test_build_query_contains_region_filters_and_columns():
    region = ConeRegion(40.0, -34.45, 1.5)
    filters = QueryFilters(max_gmag=20.5, pmra_range=(-4.6, 5.4), parallax_range=(-5, 2))
    query = build_query(DR3, region, filters, mag_slice=(18.0, 19.0))
    assert "FROM gaiadr3.gaia_source" in query
    assert "CIRCLE('ICRS', 40.00000000, -34.45000000, 1.50000000)" in query
    assert "pmra BETWEEN -4.60000 AND 5.40000" in query
    assert "phot_g_mean_mag >= 18.0000 AND phot_g_mean_mag < 19.0000" in query
    assert "pmra IS NOT NULL" in query
    for column in ("source_id", "ruwe", "pmra_pmdec_corr", "phot_bp_rp_excess_factor"):
        assert column in query


def test_dr4_query_uses_dr4_table():
    query = build_query(DR4, ConeRegion(0, 0, 1))
    assert "FROM gaiadr4.gaia_source" in query
    assert "gaiadr4.gaia_source.ra" in query


def test_histogram_query_groups_by_bin():
    query = build_histogram_query(DR3, ConeRegion(0, 0, 1), bin_width=0.1)
    assert "FLOOR(phot_g_mean_mag / 0.1000) AS mbin" in query
    assert "GROUP BY mbin" in query


def test_plan_magnitude_slices_respects_max_rows():
    mbin = np.array([100, 101, 102, 105, 106])
    counts = np.array([5, 5, 12, 3, 3])
    slices = plan_magnitude_slices(mbin, counts, 0.1, max_rows=10)
    assert slices == [(10.0, 10.2), (10.2, 10.5), (10.5, 10.7)]
    # Every star is covered exactly once.
    for b, n in zip(mbin, counts):
        g = b * 0.1 + 0.05
        assert sum(lo <= g < hi for lo, hi in slices) == 1


def test_plan_single_slice_when_small():
    assert plan_magnitude_slices(np.array([150, 151]), np.array([1, 2]), 0.1, 100) == [(15.0, 15.2)]
    assert plan_magnitude_slices(np.array([]), np.array([]), 0.1, 100) == []


def test_cache_key_changes_with_region_and_filters():
    base = build_query(DR3, ConeRegion(40.0, -34.45, 1.3))
    larger = build_query(DR3, ConeRegion(40.0, -34.45, 1.8))
    filtered = build_query(DR3, ConeRegion(40.0, -34.45, 1.3), QueryFilters(max_gmag=20.0))
    assert cache_key(base) == cache_key(base)
    assert len({cache_key(base), cache_key(larger), cache_key(filtered)}) == 3


def test_source_id_ranges_merge_consecutive_pixels():
    ranges = source_id_ranges([5, 6, 7, 10, 3], level=6)
    shift = 35 + 2 * (12 - 6)
    assert ranges == [(3 << shift, 4 << shift), (5 << shift, 8 << shift), (10 << shift, 11 << shift)]
    # level-12 pixel 5502835794693324800 >> 35 belongs to level-5 pixel 5502835794693324800 >> (35 + 14)
    source_id = 5502835794693324800
    lo, hi = source_id_ranges([source_id >> (35 + 14)], level=5)[0]
    assert lo <= source_id < hi
    assert healpix_level(2.0) == 6 and healpix_level(0.2) == 9 and healpix_level(30.0) == 2


def test_build_query_with_ranges_puts_the_intervals_first():
    query = build_query(DR3, ConeRegion(0, 0, 1), ranges=[(10, 20), (30, 40)])
    where = query.split("WHERE", 1)[1]
    assert where.lstrip().startswith("((source_id >= 10 AND source_id < 20) OR (source_id >= 30 AND source_id < 40))")
    assert "CONTAINS" in where
    assert "source_id >=" not in build_query(DR3, ConeRegion(0, 0, 1))
    assert "source_id >= 10" in build_histogram_query(DR3, ConeRegion(0, 0, 1), ranges=[(10, 20)])


def test_plan_units_groups_consecutive_pixels_up_to_max_rows():
    shift = 35 + 2 * (12 - 6)
    units = plan_units([1, 2, 3, 5, 6], [100, 100, 100, 5000, 100], level=6, max_rows=250)
    assert units == [(1 << shift, 3 << shift), (3 << shift, 4 << shift), (5 << shift, 6 << shift), (6 << shift, 7 << shift)]
    assert plan_units([4, 3], [10, 10], level=6, max_rows=100) == [(3 << shift, 5 << shift)]


def test_build_query_pagination_clause():
    query = build_query(DR3, ConeRegion(0, 0, 1), ranges=[(10, 20)], top=500, order=True)
    assert query.startswith("SELECT TOP 500 ") and query.endswith("ORDER BY source_id")


def test_archive_slot_bounds_the_concurrent_queries(tmp_path):
    import threading
    import time

    from getgaia.archive import archive_slot

    active, peak, lock = 0, 0, threading.Lock()

    def query():
        nonlocal active, peak
        with archive_slot(slots=2, directory=tmp_path, poll=0.01) as held:
            assert held is not None
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.05)
            with lock:
                active -= 1

    threads = [threading.Thread(target=query) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["slot_000.lock", "slot_001.lock"]


def test_archive_slot_is_a_no_op_without_the_variable(monkeypatch):
    from getgaia.archive import ARCHIVE_SLOTS_VAR, archive_slot

    monkeypatch.delenv(ARCHIVE_SLOTS_VAR, raising=False)
    with archive_slot() as held:
        assert held is None
