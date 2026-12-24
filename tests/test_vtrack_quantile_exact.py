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
