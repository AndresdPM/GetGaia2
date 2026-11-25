"""Tests that talk to Simbad and the Gaia archive. Run with: pytest -m network"""

import numpy as np
import pytest

pytestmark = pytest.mark.network


def test_simbad_resolves_fornax():
    from getgaia.targets import query_simbad
    target = query_simbad("Fornax dSph")
    assert target is not None
    assert abs(target.ra - 39.997) < 0.01 and abs(target.dec + 34.449) < 0.01
    assert target.pm_known and abs(target.pmra - 0.38) < 0.05


def test_small_archive_download(tmp_path):
    from getgaia.archive import ConeRegion, QueryFilters, download
    table = download("dr3", ConeRegion(39.997, -34.449, 0.05), QueryFilters(max_gmag=19.0),
                     cache_dir=tmp_path, max_rows=500, workers=2)
    assert len(table) > 10
    assert {"source_id", "pmra", "ruwe", "bp_rp"} <= set(table.columns)
    assert table["phot_g_mean_mag"].max() < 19.0


def test_fornax_pipeline(tmp_path):
    """Full run on Fornax; the systemic proper motion must match the literature."""
    from getgaia.pipeline import PipelineConfig, run
    config = PipelineConfig(name="Fornax dSph", output_dir=str(tmp_path), max_gmag=20.0)
    result = run(config)
    assert result.summary["n_members"] > 5000
    assert {"membership_prob_astrometry", "membership_prob_cmd", "membership_prob_sky", "membership_prob", "member"} <= set(result.table.columns)
    assert len(result.table) == result.summary["n_downloaded"]
    # McConnachie & Venn (2020): (0.381, -0.358) mas/yr; Li et al. (2021): (0.382, -0.359).
    assert abs(result.summary["pmra_systemic"] - 0.381) < 0.03
    assert abs(result.summary["pmdec_systemic"] + 0.358) < 0.03
    assert abs(result.summary["parallax_systemic"]) < 0.05


def test_quasar_download_and_systematics(tmp_path):
    from getgaia.archive import ConeRegion
    from getgaia.corrections import apply_corrections
    from getgaia.quasars import download_quasars, estimate_quasar_systematics
    from getgaia.releases import DR3
    quasars = download_quasars(DR3, ConeRegion(39.997, -34.449, 1.5), cache_dir=tmp_path)
    assert len(quasars) > 200
    result = estimate_quasar_systematics(apply_corrections(quasars, DR3), use_parallax=True)
    assert result.n_used > 0.8 * result.n_total
    # DR3 small-scale systematics are a few 0.01 mas/yr; offsets are small.
    assert (np.abs(result.offset[:2]) < 0.1).all()
    assert (result.dispersion[:2] < 0.1).all()
