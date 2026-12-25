"""quantile virtual tracks over windows of more than 10,000 values: exact up to
CONFIG['max_data_size'], as R misha, for every source."""

import numpy as np
import pandas as pd
import pytest
from _chromdb_helpers import create_test_db

import pymisha as pm
from pymisha import extract

SIZE = 600_000
BIN = 2
PCT = [0, 0.013, 0.25, 0.5, 0.9, 1]
WINDOWS = pd.DataFrame({"chrom": "chr1", "start": [0, 100_000, 250_000], "end": [SIZE, 300_000, 280_000]})


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    prev = pm.CONFIG["progress"]
    pm.CONFIG["progress"] = False
    pm.gdb_init(create_test_db(tmp_path_factory.mktemp("vtq") / "db", [("chr1", SIZE)]))
    rng = np.random.default_rng(60427)
    starts = np.arange(0, SIZE, BIN)
    items = pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + BIN,
                          "score": rng.standard_normal(len(starts)).astype(np.float32).astype(float)})
    coords = items[["chrom", "start", "end"]]
    pm.gtrack_create_dense("dense", "x", coords, items["score"], BIN)
    pm.gtrack_create_sparse("sparse", "x", coords, items["score"])
    yield items
    pm.gvtrack_clear()
    pm.CONFIG["progress"] = prev


def expected(items, p, mask=None):
    vals = []
    for s, e in zip(WINDOWS["start"], WINDOWS["end"], strict=True):
        ok = (items["start"] >= s) & (items["end"] <= e)
        if mask is not None:
            ok &= (items["end"] <= mask[0]) | (items["start"] >= mask[1])
        vals.append(np.quantile(items["score"][ok].to_numpy(), p))
    return np.array(vals, dtype=np.float32)


def assert_same(res, want):
    np.testing.assert_allclose(np.asarray(res, dtype=np.float32), want, rtol=2e-7, atol=1e-9)


@pytest.mark.parametrize("scanner", [True, False])
@pytest.mark.parametrize("mask", [None, (150_000, 260_000)])
@pytest.mark.parametrize("src", ["dense", "sparse", "df"])
def test_exact(db, src, mask, scanner, monkeypatch):
    if not scanner:   # the Python path, whose entries read the sources themselves
        monkeypatch.setattr(extract, "_can_vtracks_use_cpp", lambda names: False)
    source = db if src == "df" else src
    names = []
    for i, p in enumerate(PCT):
        names.append(f"q{i}")
        pm.gvtrack_create(names[-1], source, "quantile", p,
                          filter=None if mask is None else pm.gintervals("chr1", *mask))
    # an expression of each, and all in one call, where the vtracks of a source share its reader
    for exprs in ([names[3]], names):
        res = pm.gextract(exprs, WINDOWS, iterator=WINDOWS)[exprs].to_numpy(np.float32)
        want = np.stack([expected(db, PCT[names.index(e)], mask) for e in exprs], axis=1)
        assert_same(res, want)


@pytest.mark.parametrize("src", ["dense", "sparse", "df"])
def test_sampled_beyond_max_data_size(db, src, monkeypatch):
    """Of the 300,000 values of the first window, a quantile among the 100,000 lowest or highest is
    exact and the median is an estimate."""
    pcts = [0, 0.2, 0.8, 1]
    for i, p in enumerate(pcts):
        pm.gvtrack_create(f"q{i}", db if src == "df" else src, "quantile", p)
    pm.gvtrack_create("med", db if src == "df" else src, "quantile", 0.5)
    names = [f"q{i}" for i in range(len(pcts))]
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 2000)
    first = WINDOWS.iloc[[0]]
    res = pm.gextract([*names, "med"], first, iterator=first)
    assert_same(res[names].to_numpy()[0], [expected(db, p)[0] for p in pcts])
    exact = expected(db, 0.5)[0]
    med = np.float32(res["med"].iloc[0])
    assert med != exact
    assert abs(med - exact) < 0.15


@pytest.mark.parametrize(("src", "scanner"), [("dense", True), ("sparse", True), ("df", True), ("df", False)])
def test_the_values_of_all_the_parts_of_a_filtered_window_weigh_the_same(db, src, scanner, monkeypatch):
    # 60,000 values before the mask, more than the limit, and 30,000 after it: 90,000 together, which
    # the lowest and highest values kept beside the sample (100,000 of each) give exactly
    if not scanner:
        monkeypatch.setattr(extract, "_can_vtracks_use_cpp", lambda names: False)
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 40_000)
    window, mask = pm.gintervals("chr1", 0, 200_000), pm.gintervals("chr1", 120_000, 140_000)
    items = db.copy()
    items.loc[items["start"] >= 140_000, "score"] += 5      # the parts differ
    if src != "df":
        create = pm.gtrack_create_dense if src == "dense" else pm.gtrack_create_sparse
        create("shifted", "x", items[["chrom", "start", "end"]], items["score"], *([BIN] if src == "dense" else []))
    try:
        for p in (0.1, 0.5, 0.7):
            pm.gvtrack_create("q", items if src == "df" else "shifted", "quantile", p, filter=mask)
            kept = items["score"][(items["end"] <= 120_000) | (items["start"].between(140_000, 199_999))]
            assert_same(pm.gextract("q", window, iterator=window)["q"], [np.float32(np.quantile(kept, p))])
    finally:
        pm.gvtrack_clear()
        if src != "df":
            pm.gtrack_rm("shifted", force=True)


def test_a_sampled_quantile_of_a_filtered_window_weighs_its_parts_by_their_values(db, monkeypatch):
    # 250,000 values of about 0 before the mask and 40,000 of about 100 after it, all sampled
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 20_000)
    window, mask = pm.gintervals("chr1", 0, SIZE), pm.gintervals("chr1", 500_000, 520_000)
    items = db.assign(score=np.where(db["start"] >= 520_000, 100.0, 0.0) + db["score"])
    kept = items["score"][(items["end"] <= 500_000) | (items["start"] >= 520_000)]
    pm.gvtrack_create("q", items, "quantile", 0.45, filter=mask)
    got = pm.gextract("q", window, iterator=window)["q"].item()
    pm.gvtrack_clear()
    assert abs(got - np.quantile(kept, 0.45)) < 0.05
