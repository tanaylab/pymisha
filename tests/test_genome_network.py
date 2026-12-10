"""Network smoke tests for genome asset fetchers. Skipped by default.

Run with: ``pytest -m network -v``
"""
from __future__ import annotations

import pytest


@pytest.mark.network
def test_install_intervals_ucsc_hg38(tmp_path):
    """Real UCSC fetch + install on hg38. Skipped by default."""
    pytest.skip("Requires network + a real hg38 groot; run manually.")


@pytest.mark.network
def test_blacklist_download_hg38():
    """The Boyle-Lab hg38 list downloads and parses."""
    import pymisha as pm
    from pymisha.genome import _install_sets

    saved = []
    orig = pm.gintervals_save
    pm.gintervals_save = lambda df, name: saved.append((df, name))
    try:
        raw = _install_sets._fetch_blacklist({"source": "ucsc", "assembly": "hg38"}, None)
        out = _install_sets._install_blacklist(raw, lambda c: c, "blacklist")
    finally:
        pm.gintervals_save = orig
    assert out["blacklist"] > 100
    assert list(saved[0][0].columns) == ["chrom", "start", "end", "type"]
