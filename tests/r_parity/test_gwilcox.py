"""Parity port of R misha ``test-gwilcox.R`` (sliding Wilcoxon test).

``gwilcox`` on a dense track over whole chromosomes matches R, as does the ``intervals.set.out`` round-trip.

Divergence (not asserted): as in ``test-gsegment``, R uses a tiny
``gmax.data.size`` to force the disk-streaming ``intervals.set.out`` path;
pymisha enforces ``CONFIG['max_data_size']`` there, so we run at the package
default (1e9). The written result matches R's baseline.

Divergence: R 5.24 counts the coordinates of a hit from the start of its scope
interval, and merges the hits of different scope intervals that overlap in those
coordinates; pymisha gives the chromosome's. Over the screened scope each of R's
rows is therefore looked up among pymisha's by its relative start and its P-value.
"""

from __future__ import annotations

import numpy as np

import pymisha as pm

from .baseline import assert_matches_baseline, load_baseline


def test_gwilcox_fixedbin(overlay_db):
    assert_matches_baseline(
        pm.gwilcox("test.fixedbin", 100000, 1000, maxpval=0.000001, intervals=pm.gintervals([1, 2], 0, -1)),
        "gwilcox.fixedbin",
    )


def test_gwilcox_fixedbin_screening(overlay_db):
    intervs = pm.gscreen("test.fixedbin < 0.2", pm.gintervals([1, 2], 0, -1))
    res = pm.gwilcox("test.fixedbin", 100000, 1000, maxpval=0.0001, intervals=intervs)
    scope = pm.gintervals_neighbors(res, intervs)
    assert (scope["dist"] == 0).all()
    assert ((res["start"].to_numpy() >= scope["start1"]) & (res["end"].to_numpy() <= scope["end1"])).all()
    # R's merged hits start at the first of theirs and have the lowest P-value of theirs
    base = load_baseline("gwilcox.fixedbin_screening")
    relative = set(zip(scope["chrom"].astype(str), scope["start"] - scope["start1"], strict=True))
    assert set(zip(base["chrom"].astype(str), base["start"].astype(int), strict=True)) <= relative
    pvals = np.sort(res["pval"].to_numpy())
    nearest = pvals[np.clip(np.searchsorted(pvals, base["pval"] * (1 - 1e-9)), 0, len(pvals) - 1)]
    np.testing.assert_allclose(nearest, base["pval"], rtol=1e-6)
    assert len(res) > len(base)


def test_gwilcox_fixedbin_interval_setting(overlay_db, track_namer):
    t = track_namer()
    pm.gwilcox(
        "test.fixedbin", 100000, 1000, maxpval=0.000001,
        intervals=pm.gintervals([1, 2], 0, -1), intervals_set_out=t,
    )
    assert_matches_baseline(pm.gintervals_load(t), "gwilcox.fixedbin_interval_setting")
