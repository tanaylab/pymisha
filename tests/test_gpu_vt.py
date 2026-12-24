"""Differential tests of the vtrack functions in pymisha._gpu_vt against gextract on the CPU:
positions, weighted.sum, global percentiles, filters of nearest, lse and sample, intervals
sources (distance, distance.center, distance.edge, coverage, neighbor.count) and Array tracks.

On copies of the test database (per-chromosome and indexed) with the tracks of test_gpu.py, a
random Array track (ties, cells left empty) and random intervals sources (overlapping, stranded,
on a coarse grid so that equal distances happen). Runs on torch's CPU backend, and on CUDA when
there is a GPU.
"""

import os
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import pymisha as pm  # noqa: E402
from pymisha import _gpu, _shared  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from _dbpath import TESTDB_ROOT  # noqa: E402
from test_gpu import _rand_filter, _rand_intervals, _touching, _write_tracks  # noqa: E402

SEED = 60427
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
POS = ["max.pos.abs", "max.pos.relative", "min.pos.abs", "min.pos.relative", "first.pos.abs",
       "first.pos.relative", "last.pos.abs", "last.pos.relative"]
SHIFTS = [(0, 0), (-37, 13), (-150, 150), (13, -5)]
SIZES = {"chr1": 500000, "chr2": 300000, "chrX": 200000}


def _write_array(root: Path, rng):
    """gpu_array: 6 columns of small integers (ties), cells left empty, some rows with no cell."""
    rows = []
    for c, n in SIZES.items():
        k = 0 if c == "chrX" else 1500
        gaps = rng.integers(1, 300, k)
        lens = rng.integers(1, 200, k)
        s = np.cumsum(gaps + np.r_[0, lens[:-1]])
        keep = s + lens <= n
        for a, ln in zip(s[keep], lens[keep], strict=True):
            vals = rng.integers(-3, 4, 6).astype(float)
            vals[rng.random(6) < 0.3] = np.nan
            rows.append([c, int(a), int(a + ln), *vals])
    df = pd.DataFrame(rows, columns=["chrom", "start", "end"] + [f"c{i}" for i in range(6)])
    path = root / "gpu_array.tsv"
    df.to_csv(path, sep="\t", index=False, na_rep="")
    pm.gtrack_array_import("gpu_array", "random array", str(path))
    path.unlink()


def _rand_source(rng, n=400, strand=False, grid=10):
    """Intervals on a grid of `grid` bp, overlapping each other, with a strand column if asked."""
    rows = []
    for c, L in SIZES.items():
        s = rng.integers(0, (L - 2000) // grid, n) * grid
        e = s + rng.integers(1, 120, n) * grid
        rows += [(c, int(a), int(b)) for a, b in zip(s, e, strict=True)]
    df = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    if strand:
        df["strand"] = rng.choice([1, -1, 0], len(df))
    return df


@pytest.fixture(autouse=True)
def _no_fork_with_torch_threads():
    with pm.gwith_config(multitasking=False):
        yield


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    prev = _shared._GROOT
    tmp = tmp_path_factory.mktemp("gpu_vt")
    rng = np.random.default_rng(SEED)
    with pm.gwith_config(multitasking=False):
        per = tmp / "perchrom" / "test"
        shutil.copytree(TESTDB_ROOT, per, ignore=shutil.ignore_patterns("*.trash.*"))
        _write_tracks(per, rng)
        pm.gdb_init(str(per))
        _write_array(per, rng)
        pm.gintervals_save(_rand_source(rng, 300, strand=True), "gpu_src")
        idx = tmp / "indexed" / "test"
        shutil.copytree(per, idx)
        pm.gdb_convert_to_indexed(str(idx), convert_tracks=True, remove_old_files=True)
    yield {"per-chromosome": per, "indexed": idx}
    pm.gvtrack_clear()
    pm.gdb_init(prev) if prev else pm.gdb_unload()


def _cpu(expr, intervals, iterator):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pm.gextract(expr, intervals, iterator=iterator, colnames=["v"], progress=False)


def _compare(r, intervals, iterator, label, rtol=0.0):
    ref = _cpu("vt", intervals, iterator)
    got = _gpu._gextract_frame("vt", intervals, iterator, ["v"], None, res=r)
    assert len(ref) == len(got), label
    for col in ("chrom", "start", "end", "intervalID"):
        assert (ref[col].astype(str).to_numpy() == got[col].astype(str).to_numpy()).all(), (label, col)
    a, b = ref["v"].to_numpy(float), got["v"].to_numpy(float)
    assert (np.isnan(a) == np.isnan(b)).all(), (label, int((np.isnan(a) != np.isnan(b)).sum()))
    ok = ~np.isnan(a)
    if rtol:
        np.testing.assert_allclose(b[ok], a[ok], rtol=rtol, atol=rtol, err_msg=label)
    else:
        np.testing.assert_array_equal(b[ok], a[ok], err_msg=label)
    return a


def _setup(dbs, fmt, device):
    pm.gdb_init(str(dbs[fmt]))
    rng = np.random.default_rng(SEED)
    return _gpu.Resident(device=device), _rand_intervals(rng, 25), _rand_filter(rng), rng


def _vt(src, func, filt=None, slice_=None, **kw):
    pm.gvtrack_create("vt", src, func=func, **kw)
    if slice_ is not None:
        pm.gvtrack_array_slice("vt", **slice_)
    if filt is not None:
        pm.gvtrack_filter("vt", filt)


# ------------------------------------------------------------------------------------- track sources

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fmt", ["per-chromosome", "indexed"])
@pytest.mark.parametrize("src", ["gpu_dense20", "gpu_sparse", "gpu_array", "dense_track"])
def test_positions_and_weighted_sum(dbs, device, fmt, src):
    r, iv, filt, rng = _setup(dbs, fmt, device)
    for i, func in enumerate([*POS, "weighted.sum"]):
        ss, es = SHIFTS[i % len(SHIFTS)]
        it = [20, 333, "intervals", "track"][i % 4]
        iterator = {"intervals": _touching(iv), "track": "sparse_track"}.get(it, it)
        for filtered in (False, True):
            _vt(src, func, filt if filtered else None, sshift=ss, eshift=es)
            _compare(r, iv, iterator, f"{src} {func} {ss},{es} it={it} filter={filtered}")
    pm.gvtrack_clear()


@pytest.mark.parametrize("device", DEVICES)
def test_sample_positions_are_valid_positions(dbs, device):
    """sample.pos draws differ from the CPU's: each is the start (cut to the window and, with a
    filter, to the unmasked part) of an item holding a value, between first.pos and last.pos."""
    r, iv, filt, rng = _setup(dbs, "per-chromosome", device)
    for src in ("gpu_dense20", "gpu_sparse", "gpu_array"):
        for filtered in (False, True):
            f = filt if filtered else None
            for func in ("sample.pos.abs", "sample.pos.relative"):
                _vt(src, func, f, sshift=-40, eshift=40)
                got = _gpu._gextract_frame("vt", iv, 100, ["v"], None, res=r)
                _vt(src, "first.pos" + func[10:], f, sshift=-40, eshift=40)
                lo = _cpu("vt", iv, 100)["v"].to_numpy()
                _vt(src, "last.pos" + func[10:], f, sshift=-40, eshift=40)
                hi = _cpu("vt", iv, 100)["v"].to_numpy()
                x = got["v"].to_numpy()
                assert (np.isnan(x) == np.isnan(lo)).all()
                ok = ~np.isnan(x)
                assert (x[ok] >= lo[ok]).all() and (x[ok] <= hi[ok]).all()
                if func.endswith(".abs"):
                    # an item with a value is read at that position
                    at = pd.DataFrame({"chrom": got["chrom"][ok], "start": x[ok].astype(np.int64)})
                    at["end"] = at["start"] + 1
                    _vt(src, "exists")
                    hold = pm.gextract("vt", at.reset_index(drop=True), iterator=at.reset_index(drop=True),
                                       progress=False)["vt"].to_numpy()
                    assert (hold == 1).all(), (src, func, filtered)
                    if filtered:
                        msk = pm.gintervals_canonic(filt)
                        cov = pm.gintervals_intersect(at.reset_index(drop=True), msk)
                        assert cov is None or len(cov) == 0
    pm.gvtrack_clear()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("src", ["gpu_dense20", "gpu_sparse", "gpu_array"])
def test_filtered_nearest_lse_sample(dbs, device, src):
    r, iv, filt, rng = _setup(dbs, "indexed", device)
    for ss, es in SHIFTS[:2]:
        _vt(src, "nearest", filt, sshift=ss, eshift=es)
        _compare(r, iv, 50, f"{src} nearest filtered")
        _vt(src, "lse", filt, sshift=ss, eshift=es)
        _compare(r, iv, 50, f"{src} lse filtered", rtol=1e-6)
    _vt(src, "sample", filt, sshift=-40, eshift=40)
    got = _gpu._gextract_frame("vt", iv, 100, ["v"], None, res=r)["v"].to_numpy()
    _vt(src, "min", filt, sshift=-40, eshift=40)
    mn = _cpu("vt", iv, 100)["v"].to_numpy()
    _vt(src, "max", filt, sshift=-40, eshift=40)
    mx = _cpu("vt", iv, 100)["v"].to_numpy()
    assert (np.isnan(got) == np.isnan(mn)).all()
    ok = ~np.isnan(got)
    assert (got[ok] >= mn[ok]).all() and (got[ok] <= mx[ok]).all()
    pm.gvtrack_clear()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("src", ["gpu_dense20", "dense_track"])
def test_global_percentile(dbs, device, src):
    """dense_track has R's pv.percentiles table; gpu_dense20 has none (it is computed)."""
    r, iv, filt, rng = _setup(dbs, "per-chromosome", device)
    for func in ("global.percentile", "global.percentile.min", "global.percentile.max"):
        for (ss, es), it in zip(SHIFTS[:3], (50, 333, "intervals"), strict=True):
            iterator = _touching(iv) if it == "intervals" else it
            for f in (None, filt):
                _vt(src, func, f, sshift=ss, eshift=es)
                _compare(r, iv, iterator, f"{src} {func} {ss},{es} filter={f is not None}")
    pm.gvtrack_clear()


# ------------------------------------------------------------------------------------- Array tracks

SLICES = [None, {"func": "avg"}, {"slice": [0, 2, 5], "func": "avg"}, {"slice": ["c1", "c3"], "func": "sum"},
          {"func": "sum"}, {"func": "min"}, {"slice": [4, 1], "func": "min"}, {"func": "max"},
          {"slice": [0, 1, 2], "func": "max"}, {"func": "stddev"}, {"slice": [0, 3, 4, 5], "func": "stddev"},
          {"slice": [1, 2, 3, 4], "func": "quantile", "params": 0.3}]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fmt", ["per-chromosome", "indexed"])
def test_array_slices_and_functions(dbs, device, fmt):
    r, iv, filt, rng = _setup(dbs, fmt, device)
    funcs = ["avg", "sum", "min", "max", "stddev", "quantile", "exists", "size", "first", "last", "nearest",
             "max.pos.abs", "weighted.sum"]
    for i, sl in enumerate(SLICES):
        for j, func in enumerate(funcs):
            if (i + j) % 3:
                continue
            ss, es = SHIFTS[(i + j) % len(SHIFTS)]
            kw = {"params": 0.7} if func == "quantile" else {}
            f = filt if func not in ("nearest",) and (i + j) % 2 else None
            _vt("gpu_array", func, f, sl, sshift=ss, eshift=es, **kw)
            it = [77, _touching(iv), "gpu_sparse"][j % 3]
            # stddev under a filter merges the parts in another order (as in test_gpu.py)
            _compare(r, iv, it, f"gpu_array slice={sl} {func} filter={f is not None}",
                     rtol=1e-6 if func == "stddev" and f is not None else 0.0)
        _vt("gpu_array", "lse", None, sl)
        _compare(r, iv, 50, f"gpu_array slice={sl} lse", rtol=1e-6)
    # the track itself, and as the iterator
    for expr, it in (("gpu_array", 100), ("gpu_array", None), ("array_track * 2 + gpu_dense20", "gpu_array")):
        ref = _cpu(expr, iv, it)
        got = _gpu._gextract_frame(expr, iv, it, ["v"], None, res=r)
        pd.testing.assert_frame_equal(ref.reset_index(drop=True), got, check_dtype=False)
    pm.gvtrack_clear()


# ------------------------------------------------------------------------------------- intervals sources

def _apart(src):
    """The rows of src that neither overlap nor touch a kept one before them, as distance with a
    margin needs."""
    src = src.sort_values(["chrom", "start"], kind="stable")
    prev = src.groupby("chrom")["end"].transform(lambda e: e.cummax().shift(fill_value=-1))
    return src[src["start"] > prev]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stranded", [False, True])
def test_intervals_sources(dbs, device, stranded):
    r, iv, filt, rng = _setup(dbs, "per-chromosome", device)
    src = _rand_source(rng, 400, strand=stranded)
    cases = [("distance", None), ("distance", 10), ("distance", [7]), ("distance.center", None),
             ("distance.edge", None), ("coverage", None), ("neighbor.count", 0), ("neighbor.count", 100),
             ("neighbor.count", 37.5),
             ("neighbor.count", 0.5)]
    for i, (func, params) in enumerate(cases):
        ss, es = SHIFTS[i % len(SHIFTS)]
        it = [10, 100, 333, "intervals"][i % 4]
        iterator = _touching(iv) if it == "intervals" else it
        for f in (None, filt):
            _vt(_apart(src) if func == "distance" and params else src, func, f, params=params, sshift=ss, eshift=es)
            _compare(r, iv, iterator, f"{func}({params}) {ss},{es} it={it} filter={f is not None}")
    pm.gvtrack_clear()


@pytest.mark.parametrize("device", DEVICES)
def test_intervals_set_source_and_ties(dbs, device):
    """An intervals set as the source; a grid-aligned source and iterator make equal distances on
    both sides, which gextract's own code answers."""
    r, iv, filt, rng = _setup(dbs, "indexed", device)
    for func in ("distance", "distance.center", "distance.edge", "coverage", "neighbor.count"):
        _vt("gpu_src", func, params=50 if func == "neighbor.count" else None)
        _compare(r, iv, 10, f"set {func}")
    src = pd.DataFrame({"chrom": "chr1", "start": [100, 300, 300, 451, 600, 640], "end": [200, 400, 420, 500, 700, 700],
                        "strand": [1, -1, 1, -1, -1, 1]})
    grid = pd.DataFrame({"chrom": "chr1", "start": [0], "end": [1200]})
    for func, params in (("distance", None), ("distance", 20), ("distance.center", None), ("distance.edge", None)):
        for s in (src, src.drop(columns="strand")):
            _vt(_apart(s) if params else s, func, params=params)
            _compare(r, grid, 10, f"ties {func}({params}) stranded={'strand' in s}")
            _compare(r, grid, 1, f"ties {func}({params}) stranded={'strand' in s}")
    pm.gvtrack_clear()


def test_value_source_raises(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    src = pd.DataFrame({"chrom": "chr1", "start": [100, 300], "end": [200, 400], "score": [1.0, 2.0]})
    pm.gvtrack_create("vv", src, func="avg")
    with pytest.raises(NotImplementedError, match="intervals source"):
        pm.gextract_torch("vv", pm.gintervals("chr1", 0, 1000), iterator=100, device="cpu")
    pm.gvtrack_clear()


@pytest.mark.parametrize("device", DEVICES)
def test_small_chunks(dbs, device):
    """Blocks of rows sorted by item count (taken when a query does not fit one block)."""
    r, iv, filt, rng = _setup(dbs, "per-chromosome", device)
    r = _gpu.Resident(device=device, chunk=257)
    src = _rand_source(rng, 400, strand=True)
    for vt, f in ((("gpu_sparse", "max.pos.relative"), filt), (("gpu_dense20", "last.pos.abs"), filt),
                  (("gpu_array", "weighted.sum"), None), ((src, "distance.center"), None),
                  ((src, "coverage"), filt), ((src, "neighbor.count"), filt)):
        _vt(vt[0], vt[1], f, params=20 if vt[1] == "neighbor.count" else None, sshift=-150, eshift=150)
        _compare(r, iv, 333, f"small chunks {vt[1]}")
    _vt("gpu_array", "avg", None, {"slice": [1, 2, 3, 4], "func": "quantile", "params": 0.3})
    _compare(r, iv, 333, "small chunks array quantile slice")
    pm.gvtrack_clear()


@pytest.mark.parametrize("device", DEVICES)
def test_filtered_coverage_rows_of_different_part_counts(dbs, device):
    """Filtered coverage over rows of one block with different numbers of unmasked parts, one of
    them after the last filter interval (its padded parts lie past the end of the filter)."""
    r, iv, filt, rng = _setup(dbs, "per-chromosome", device)
    src = pd.DataFrame({"chrom": "chr1", "start": [0], "end": [1000]})
    flt = pd.DataFrame({"chrom": "chr1", "start": [10, 30, 50], "end": [20, 40, 60]})
    rows = pd.DataFrame({"chrom": "chr1", "start": [0, 100], "end": [70, 200]})
    _vt(src, "coverage", flt)
    assert _compare(r, rows, rows, "coverage past the last filter interval").tolist() == [1.0, 1.0]
    _compare(_gpu.Resident(device=device, chunk=7), rows, rows, "coverage, small chunks")
    pm.gvtrack_clear()


@pytest.mark.parametrize("device", DEVICES)
def test_params_of_one_element(dbs, device):
    """params as a list, tuple or array of one element (R's length-1 vector), or a numpy scalar."""
    r, iv, filt, rng = _setup(dbs, "per-chromosome", device)
    src = _rand_source(rng, 200)
    for vsrc, func, p in (("gpu_dense20", "quantile", 0.3), ("gpu_sparse", "quantile", 0.8),
                          (_apart(src), "distance", 40), (src, "neighbor.count", 25)):
        _vt(vsrc, func, params=p)
        want = _compare(r, iv, 200, f"{func} params={p}")
        for form in ([p], np.float64(p)):
            _vt(vsrc, func, params=form)
            _compare(r, iv, 200, f"{func} params={form!r}")
        # gextract on the CPU drops a tuple or an array (it unwraps lists only): compare with p
        for form in ((p,), np.array([p])):
            _vt(vsrc, func, params=form)
            got = _gpu._gextract_frame("vt", iv, 200, ["v"], None, res=r)["v"].to_numpy()
            np.testing.assert_array_equal(got, want, err_msg=f"{func} params={form!r}")
    pm.gvtrack_clear()


def test_float16_array_slice_past_65504_raises(dbs):
    """float16 holds the slice of an Array track only up to 65504: a larger sum, or the FLT_MAX of
    min over an interval without records, raises (as values past 65504 in a track); float32 keeps
    them."""
    pm.gdb_init(str(dbs["per-chromosome"]))
    ivs = pd.DataFrame({"chrom": "chr1", "start": [100, 300, 500], "end": [200, 400, 600]})
    vals = np.array([[40000.0, 40000.0], [np.nan, np.nan], [1.0, 2.0]])
    pm.gtrack_array_create("gpu_arr_big", "x", ivs, vals, ["c0", "c1"])
    # gtrack_array_create, as R, leaves out the interval without values; a track written before
    # that holds it, an interval without records
    from pymisha._array_track import build_value_blocks, write_chrom_file

    write_chrom_file(Path(_shared._pymisha.pm_track_path("gpu_arr_big")) / "chr1", ivs["start"].to_numpy(),
                     ivs["end"].to_numpy(), build_value_blocks(vals))
    try:
        iv = pm.gintervals(["chr1"], [0], [1000])
        for slice_, match in (({"func": "sum"}, '"float32" or "bfloat16"'), ({"func": "min"}, '"float32"$'),
                              ({"func": "max"}, '"float32"$')):
            _vt("gpu_arr_big", "avg", None, slice_)
            with pytest.raises(ValueError, match=f"past float16's 65504; use dtype={match}"):
                _gpu._gextract_frame("vt", iv, 100, ["v"], None, res=_gpu.Resident(device="cpu", dtype="float16"))
            _compare(_gpu.Resident(device="cpu"), iv, 100, f"float32 slice {slice_}")
        # a slice within float16's range
        _vt("gpu_arr_big", "avg", None, {"slice": ["c1"], "func": "avg"})
        _vt("gpu_arr_big", "avg", None, {"func": "avg"})
        got = _gpu._gextract_frame("vt", pm.gintervals(["chr1"], [500], [600]), None, ["v"], None,
                                   res=_gpu.Resident(device="cpu", dtype="float16"))
        assert got["v"].tolist() == [1.5]
    finally:
        pm.gvtrack_clear()
        pm.gtrack_rm("gpu_arr_big", force=True)


def _long_source(rng):
    """Short intervals on a grid, stranded, plus intervals of every length up to a whole
    chromosome, some nested in others."""
    df = _rand_source(rng, 1500, strand=True)
    rows = [("chr1", 0, SIZES["chr1"]), ("chr1", 1000, 400000), ("chr1", 20000, 21000), ("chr2", 50000, 250000),
            ("chr2", 60000, 61500), ("chr2", 0, 300000), ("chrX", 10, 150010)]
    long = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    long["strand"] = rng.choice([1, -1, 0], len(long))
    return pd.concat([df, long], ignore_index=True)


@pytest.mark.parametrize("device", DEVICES)
def test_long_source_intervals(dbs, device):
    """distance.center and filtered neighbor.count on a source holding long intervals equal
    gextract's, and each row reads only the source intervals near it (the blocks stay narrow)."""
    r, iv, filt, rng = _setup(dbs, "per-chromosome", device)
    src = _long_source(rng)
    widths = []
    count_chunks = r._count_chunks

    def spy(cnt):
        for sl, K in count_chunks(cnt):
            widths.append(K)
            yield sl, K

    r._count_chunks = spy
    for func, f, p in (("distance.center", None, None), ("neighbor.count", filt, 0), ("neighbor.count", filt, 75)):
        for it in (10, 333):
            _vt(src, func, f, params=p)
            _compare(r, iv, it, f"long source {func}({p}) it={it}")
    # without a split by length, a row after the chromosome-long interval reads every interval
    # starting before it (hundreds)
    assert max(widths) < 60, max(widths)
    for func, f, p in (("distance.center", None, None), ("neighbor.count", filt, 20)):
        _vt(src, func, f, params=p, sshift=-150, eshift=150)
        _compare(_gpu.Resident(device=device, chunk=257), iv, 333, f"long source, small chunks {func}")
    pm.gvtrack_clear()
