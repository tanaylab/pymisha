"""device= of the track expression functions against the same functions on the CPU.

Each function is called with and without device= on the example database (per-chromosome and
indexed) plus two tracks with NaN, inf, -0 and negative values (gpu_dense20, gpu_sparse, as in
test_gpu.py), over several expressions, iterators and scopes. Runs on torch's CPU backend, and
on CUDA when there is a GPU.
"""

import io
import os
import re
import shutil
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import pymisha as pm  # noqa: E402
from pymisha import _gpu, _shared  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_gpu import _write_tracks  # noqa: E402

SEED = 60427
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
DEV = DEVICES[-1]

EXPRS = ["dense_track", "gpu_dense20", "gpu_sparse", "dense_track * 2 - gpu_dense20", "vmax", "vsum",
         "np.log2(1 + np.abs(vmax))"]
ITERATORS = [50, 333, None, "sparse_track", "touching"]


@pytest.fixture(autouse=True)
def _one_process():
    """torch starts threads, and the CPU functions fork: keep the CPU reference single-process."""
    with pm.gwith_config(multitasking=False, progress=False):
        yield


@pytest.fixture(scope="module", params=["per-chromosome", "indexed"])
def db(request, tmp_path_factory):
    prev = _shared._GROOT
    with pm.gwith_config(multitasking=False, progress=False):
        root = tmp_path_factory.mktemp("gpufuncs") / "test"
        shutil.copytree(pm.gdb_examples_path(), root)
        _write_tracks(root, np.random.default_rng(SEED))
        if request.param == "indexed":
            pm.gdb_convert_to_indexed(str(root), convert_tracks=True, remove_old_files=True)
        pm.gdb_init(str(root))
    _vtracks()
    yield request.param
    pm.gvtrack_clear()
    _gpu.clear()
    pm.gdb_init(prev) if prev else pm.gdb_unload()


def _vtracks():
    pm.gvtrack_create("vmax", "gpu_dense20", func="max", sshift=-30, eshift=30)
    pm.gvtrack_create("vsum", "gpu_sparse", func="sum")


def _scopes():
    """Scopes: the whole genome, intervals in random order with overlapping, touching and
    duplicated ones, one interval, and a region where gpu_dense20 is all NaN."""
    rng = np.random.default_rng(SEED)
    sizes = pm.gintervals_all().set_index("chrom")["end"].to_dict()
    rows = []
    for c, n in sizes.items():
        s = np.sort(rng.integers(0, n - 20000, 6))
        rows += [(c, int(a), int(a + rng.integers(100, 20000))) for a in s]
        rows.append((c, n - 777, n))
    df = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    extra = df.iloc[::4].copy()
    extra["start"] = extra["end"]
    extra["end"] = np.minimum(extra["end"] + 500, extra["chrom"].map(sizes))
    dup = df.iloc[1::5].copy()
    dup["end"] = dup["end"] - 7
    messy = pd.concat([df, extra[extra["start"] < extra["end"]], dup]).sample(frac=1, random_state=SEED)
    return {"all": None, "messy": messy.reset_index(drop=True), "one": pm.gintervals("chr2", 1234, 98765),
            "nan": pm.gintervals("chr1", 0, 600)}


def _iterator(it, scope):
    if it != "touching":
        return it
    rng = np.random.default_rng(SEED + 1)
    s = np.sort(rng.choice(np.arange(0, 290000, 10), 400, replace=False))
    e = s + rng.integers(1, 900, len(s))
    df = pd.DataFrame({"chrom": "chr2", "start": s, "end": e})
    t = df.iloc[::3].copy()
    t["start"], t["end"] = t["end"], t["end"] + 40     # touching the interval before
    return pd.concat([df, t]).sort_values("start").reset_index(drop=True)


def _both(f, *args, **kw):
    """f on the CPU and with device=: (result, result), or the two exceptions' types and messages."""
    out = []
    for dev in (None, DEV):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out.append(f(*args, **kw, **({"device": dev} if dev else {})))
        except Exception as exc:   # noqa: BLE001 - both sides must raise alike
            out.append((type(exc).__name__, str(exc).split("\n")[0]))
    return out


def _same_none_or_error(cpu, dev, label):
    """Whether cpu is None or an error, and then that dev is the same."""
    if cpu is None or isinstance(cpu, tuple):
        assert (dev is None and cpu is None) or (isinstance(dev, tuple) and dev == cpu), (label, cpu, dev)
        return True
    assert dev is not None and not isinstance(dev, tuple), (label, dev)
    return False


def _cases():
    for sname in _scopes():
        for it in ITERATORS:
            for expr in EXPRS:
                yield sname, it, expr


def _ulp_differs(expr):
    """Whether expr's values may differ in the last place on the device: torch's log, exp, sqrt,
    ... are not numpy's on CUDA, nor on every CPU."""
    return re.search(r"np\.(log|log2|log10|log1p|exp|expm1|sqrt|power|sin|cos|tanh)\(", expr) is not None


def _close(a, b, rtol=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    assert (np.isnan(a) == np.isnan(b)).all(), (a, b)
    ok = ~np.isnan(a)
    np.testing.assert_allclose(b[ok], a[ok], rtol=rtol, atol=0)


# ------------------------------------------------------------------------------------- reductions

@pytest.mark.parametrize("device", DEVICES)
def test_scope_merge_preserves_coordinate_validation(db, device):
    intervals = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 50], "end": [100, 30]})
    for backend in (None, device):
        with pytest.raises(pm.error, match="start coordinate must be lesser than end coordinate"):
            pm.gsummary("START", intervals, iterator=20, device=backend)


def test_gsummary(db):
    scopes = _scopes()
    for sname, it, expr in _cases():
        cpu, dev = _both(pm.gsummary, expr, scopes[sname], iterator=_iterator(it, scopes[sname]))
        if _same_none_or_error(cpu, dev, (sname, it, expr)):
            continue
        label = (sname, it, expr)
        assert list(cpu.index) == list(dev.index), label
        exact = 2 if _ulp_differs(expr) else 4        # the counts, and Min and Max
        a, b = cpu.iloc[:exact].to_numpy(), dev.iloc[:exact].to_numpy()
        assert (a == b)[~np.isnan(a)].all(), label
        _close(cpu.to_numpy(), dev.to_numpy())


def test_gquantiles(db):
    scopes = _scopes()
    pct = [0, 0.01, 0.25, 0.5, 0.77, 0.999, 1]
    for sname, it, expr in _cases():
        cpu, dev = _both(pm.gquantiles, expr, pct, scopes[sname], iterator=_iterator(it, scopes[sname]))
        if _same_none_or_error(cpu, dev, (sname, it, expr)):
            continue
        if _ulp_differs(expr):
            pd.testing.assert_series_equal(cpu, dev, check_exact=False, rtol=1e-12, atol=0,
                                           obj=str((sname, it, expr)))
        else:
            pd.testing.assert_series_equal(cpu, dev, check_exact=True, obj=str((sname, it, expr)))


def test_gscreen(db):
    scopes = _scopes()
    for sname in scopes:
        for it in ITERATORS:
            for expr in ("dense_track > 0.1", "gpu_dense20 > 1", "(gpu_sparse < 0) | (vmax > 6)",
                         "~(gpu_dense20 > 0)", "np.isnan(gpu_dense20)", "dense_track * 2"):
                cpu, dev = _both(pm.gscreen, expr, scopes[sname], iterator=_iterator(it, scopes[sname]))
                label = (sname, it, expr)
                if _same_none_or_error(cpu, dev, label):
                    continue
                pd.testing.assert_frame_equal(cpu.reset_index(drop=True), dev, obj=str(label))


@pytest.mark.parametrize("include_lowest", [False, True])
def test_gdist(db, include_lowest):
    scopes = _scopes()
    br1 = [-3, -1, 0, 0.1, 0.2, 1, 4]           # values fall on 0 and -1 ... (uniform-free)
    br2 = [-10, -5, 0, 5, 10]                   # equal bins: found by division
    for sname, it, expr in _cases():
        sc, itr = scopes[sname], _iterator(it, scopes[sname])
        cpu, dev = _both(pm.gdist, expr, br1, intervals=sc, iterator=itr, include_lowest=include_lowest)
        if _same_none_or_error(cpu, dev, (sname, it, expr)):
            continue
        np.testing.assert_array_equal(cpu, dev)
        assert cpu.dtype == dev.dtype
    for sname in scopes:
        cpu, dev = _both(pm.gdist, "gpu_dense20", br2, "dense_track", br1, intervals=scopes[sname],
                         iterator=100, include_lowest=include_lowest)
        np.testing.assert_array_equal(cpu, dev)
    cpu, dev = _both(pm.gdist, "gpu_dense20", br2, "dense_track", br1, iterator=100, dataframe=True,
                     names=["a", "b"])
    pd.testing.assert_frame_equal(cpu, dev)


@pytest.mark.parametrize("method", ["pearson", "spearman", "spearman.exact"])
def test_gcor(db, method):
    scopes = _scopes()
    pairs = [("dense_track", "gpu_dense20"), ("gpu_sparse", "dense_track * 3"), ("dense_track", "sparse_track"),
             ("gpu_dense20", "gpu_dense20")]
    for sname in scopes:
        for it in ITERATORS:
            for p in pairs:
                cpu, dev = _both(pm.gcor, *p, intervals=scopes[sname], iterator=_iterator(it, scopes[sname]),
                                 method=method, details=True)
                label = (sname, it, p)
                if _same_none_or_error(cpu, dev, label):
                    continue
                assert list(cpu.columns) == list(dev.columns) and list(cpu.index) == list(dev.index), label
                _close(cpu.to_numpy(), dev.to_numpy(), rtol=1e-9)
    # several pairs, one call
    cpu, dev = _both(pm.gcor, "dense_track", "gpu_dense20", "gpu_sparse", "dense_track", iterator=50,
                     method=method)
    _close(cpu, dev, rtol=1e-9)


def test_gcor_vtracks(db):
    """gcor of virtual tracks: both paths merge the scope and give each pair its own iterator,
    as pm_cor does."""
    sc = pm.gintervals(["chr1", "chr2"], [1000, 0], [200000, 250000])
    for method in ("pearson", "spearman.exact"):
        for it in (50, None, "sparse_track"):
            cpu, dev = _both(pm.gcor, "vmax", "dense_track", intervals=sc, iterator=it, method=method,
                             details=True)
            if it is None:
                # tracks of different bin sizes cannot share an implicit iterator: R's error
                assert isinstance(cpu, tuple) and "different bin sizes" in cpu[1], cpu
                assert dev == cpu, dev
                continue
            if _same_none_or_error(cpu, dev, None):
                continue
            _close(cpu.to_numpy(), dev.to_numpy(), rtol=1e-9)


def test_gcor_pair_without_shared_iterator(db):
    """A pair whose two expressions cannot share an implicit iterator raises R's error, not pairs
    values by position; another pair may still have another iterator."""
    sc = pm.gintervals("chr1", 39000, 44000)
    for pair, msg in ((("sparse_track", "gpu_sparse"), "more than one sparse track"),
                      (("dense_track", "gpu_dense20"), "different bin sizes"),
                      (("dense_track", "sparse_track"), "Cannot implicitly determine iterator policy")):
        cpu, dev = _both(pm.gcor, *pair, intervals=sc, details=True)
        assert isinstance(cpu, tuple) and msg in cpu[1] and cpu[0] == "error", cpu
        assert dev == cpu, dev
    cpu, dev = _both(pm.gcor, "dense_track", "dense_track * 2", "gpu_dense20", "gpu_dense20 + 1",
                     intervals=sc, details=True)
    _close(cpu.to_numpy(), dev.to_numpy(), rtol=1e-9)


@pytest.mark.parametrize("force_binning", [True, False])
@pytest.mark.parametrize("include_lowest", [False, True])
def test_glookup(db, force_binning, include_lowest):
    scopes = _scopes()
    br1, br2 = [-1, 0, 0.1, 0.2, 2], [-5, 0, 5]
    t1 = np.arange(4) * 10.0
    t2 = np.arange(8).reshape(4, 2) + 0.5
    for sname, it, expr in _cases():
        if sname == "all":
            continue
        sc, itr = scopes[sname], _iterator(it, scopes[sname])
        for args in ((t1, expr, br1), (t2, expr, br1, "gpu_dense20", br2)):
            cpu, dev = _both(pm.glookup, *args, intervals=sc, iterator=itr, include_lowest=include_lowest,
                             force_binning=force_binning)
            label = (sname, it, expr, len(args))
            if "v" in expr:
                # the CPU's path for virtual tracks extracts each expression with its own iterator
                # and bins values left-closed (see the test below)
                continue
            if _same_none_or_error(cpu, dev, label):
                continue
            pd.testing.assert_frame_equal(cpu.reset_index(drop=True), dev, obj=str(label))


def test_glookup_vtrack_bins_right_closed(db):
    """With a virtual track glookup takes its Python path, which bins a value equal to a break
    into the bin above it; the device bins as the C++ path (and misha) does, (b0, b1]. A vtrack
    that equals a track gives the track's lookup."""
    pm.gvtrack_create("vd", "dense_track", func="avg")
    sc = pm.gintervals("chr1", 0, 100000)
    ref = pm.glookup([1.0, 2.0, 3.0], "dense_track", [0, 0.1, 0.2, 1], intervals=sc, iterator=50)
    got = pm.glookup([1.0, 2.0, 3.0], "vd", [0, 0.1, 0.2, 1], intervals=sc, iterator=50, device=DEV)
    pd.testing.assert_frame_equal(ref, got)
    pm.gvtrack_rm("vd")


@pytest.mark.parametrize("include_lowest", [False, True])
def test_gpartition(db, include_lowest):
    scopes = _scopes()
    for sname, it, expr in _cases():
        if expr in ("vmax", "vsum", "np.log2(1 + np.abs(vmax))") and sname == "messy":
            continue        # the CPU extracts a vtrack expression over the scope as given, unmerged
        sc, itr = scopes[sname], _iterator(it, scopes[sname])
        for br in ([-3, -1, 0, 0.1, 0.2, 1, 4], [-10, -5, 0, 5, 10]):
            cpu, dev = _both(pm.gpartition, expr, br, sc, iterator=itr, include_lowest=include_lowest)
            label = (sname, it, expr, br)
            if _same_none_or_error(cpu, dev, label):
                continue
            pd.testing.assert_frame_equal(cpu.reset_index(drop=True), dev, obj=str(label))


def test_filtered_vtrack(db):
    """A vtrack with a filter (the CPU's Python path) over a canonic scope."""
    rng = np.random.default_rng(SEED)
    s = np.sort(rng.integers(0, 490000, 200))
    pm.gvtrack_create("vf", "gpu_dense20", func="avg")
    pm.gvtrack_filter("vf", pd.DataFrame({"chrom": "chr1", "start": s, "end": s + rng.integers(1, 500, 200)}))
    sc = pm.gintervals(["chr1", "chr2"], [0, 0], [400000, 300000])
    try:
        for it in (20, 100, None):
            cpu, dev = _both(pm.gsummary, "vf", sc, iterator=it)
            _close(cpu.to_numpy(), dev.to_numpy())
            cpu, dev = _both(pm.gquantiles, "vf", [0.1, 0.5, 0.9], sc, iterator=it)
            pd.testing.assert_series_equal(cpu, dev)
            cpu, dev = _both(pm.gdist, "vf", [-5, 0, 1, 5], intervals=sc, iterator=it)
            np.testing.assert_array_equal(cpu, dev)
            cpu, dev = _both(pm.gscreen, "vf > 2", sc, iterator=it)
            pd.testing.assert_frame_equal(cpu.reset_index(drop=True), dev)
    finally:
        pm.gvtrack_rm("vf")


def test_empty_and_all_nan(db):
    empty = pd.DataFrame({"chrom": pd.Series([], dtype=str), "start": pd.Series([], dtype=np.int64),
                          "end": pd.Series([], dtype=np.int64)})
    nan = pm.gintervals("chr1", 0, 600)          # gpu_dense20 is NaN in its first 30 bins
    for sc in (empty, nan):
        for f, args in ((pm.gsummary, ("gpu_dense20",)), (pm.gquantiles, ("gpu_dense20", [0.5]))):
            cpu, dev = _both(f, *args, sc, iterator=20)
            if isinstance(cpu, tuple):
                assert cpu == dev
            else:
                pd.testing.assert_series_equal(cpu, dev)
        cpu, dev = _both(pm.gdist, "gpu_dense20", [-1, 0, 1], intervals=sc, iterator=20)
        assert np.array_equal(cpu, dev) if not isinstance(cpu, tuple) else cpu == dev
        for f, args in ((pm.gscreen, ("gpu_dense20 > 0",)), (pm.gpartition, ("gpu_dense20", [-1, 0, 1]))):
            cpu, dev = _both(f, *args, sc, iterator=20)
            assert cpu is None and dev is None
        cpu, dev = _both(pm.gcor, "gpu_dense20", "dense_track", intervals=sc, iterator=20, details=True)
        if cpu is None or isinstance(cpu, tuple):
            assert cpu == dev
        else:
            _close(cpu.to_numpy(), dev.to_numpy())


def test_empty_iterator(db):
    """An empty intervals DataFrame as the iterator has no iterator intervals, not the scope's."""
    empty = pd.DataFrame({"chrom": pd.Series([], dtype=str), "start": pd.Series([], dtype=np.int64),
                          "end": pd.Series([], dtype=np.int64)})
    sc = pm.gintervals("chr1", 0, 300000)
    for f, args, kw in ((pm.gsummary, ("dense_track", sc), {}), (pm.gquantiles, ("dense_track", [0.5], sc), {}),
                        (pm.gdist, ("dense_track", [0, 1]), {"intervals": sc}),
                        (pm.gextract, ("dense_track", sc), {}), (pm.gscreen, ("dense_track > 0.1", sc), {}),
                        (pm.glookup, ([1.0], "dense_track", [0, 1]), {"intervals": sc}),
                        (pm.gpartition, ("dense_track", [0, 1], sc), {}),
                        (pm.gcor, ("dense_track", "dense_track"), {"intervals": sc, "details": True})):
        cpu, dev = _both(f, *args, iterator=empty, **kw)
        if isinstance(cpu, pd.Series):
            pd.testing.assert_series_equal(cpu, dev)
        elif isinstance(cpu, pd.DataFrame):
            pd.testing.assert_frame_equal(cpu, dev)
        elif not _same_none_or_error(cpu, dev, f.__name__):
            _close(cpu, dev)
    out = pm.gextract_torch("dense_track", sc, iterator=empty, device=DEV)
    assert all(len(v) == 0 for v in out.values())


@pytest.mark.parametrize("iv", [("chr1", -10, 100), ("chr1", 499900, 500100), ("chr1", 500, 100), ("chr9", 0, 100)])
def test_bad_intervals_raise_as_cpu(db, iv):
    sc = pd.DataFrame({"chrom": [iv[0]], "start": [iv[1]], "end": [iv[2]]})
    for f, args, kw in ((pm.gsummary, ("dense_track", sc), {}), (pm.gextract, ("dense_track", sc), {}),
                        (pm.gcor, ("dense_track", "gpu_dense20"), {"intervals": sc})):
        cpu, dev = _both(f, *args, iterator=50, **kw)
        assert cpu[0] == "error" and dev == cpu, (f.__name__, cpu, dev)


@pytest.mark.parametrize("it", [0, -5, 0.5, True, "zero_len", "reversed", "neg"])
def test_bad_iterator_raises_as_cpu(db, it):
    sc = pm.gintervals("chr1", 0, 300000)
    frames = {"zero_len": [("chr1", 100, 100), ("chr1", 300, 400)], "reversed": [("chr1", 500, 100)],
              "neg": [("chr1", -10, 100)]}
    if isinstance(it, str):
        it = pd.DataFrame(frames[it], columns=["chrom", "start", "end"])
    for f, args, kw in ((pm.gsummary, ("dense_track", sc), {}), (pm.gextract, ("dense_track", sc), {}),
                        (pm.gcor, ("dense_track", "gpu_dense20"), {"intervals": sc})):
        cpu, dev = _both(f, *args, iterator=it, **kw)
        assert cpu[0] == "error" and dev == cpu, (f.__name__, cpu, dev)


def test_long_scope_in_pieces(db, monkeypatch):
    """Iterator intervals evaluated a piece at a time: results do not depend on the pieces."""
    monkeypatch.setattr(_gpu, "_MAX_BINS", 997)
    sc = pm.gintervals(["chr1", "chr2"], [0, 0], [500000, 300000])
    cpu, dev = _both(pm.gscreen, "gpu_dense20 > 0", sc, iterator=20)
    pd.testing.assert_frame_equal(cpu.reset_index(drop=True), dev)
    cpu, dev = _both(pm.gpartition, "gpu_dense20", [-10, 0, 2, 10], sc, iterator=20)
    pd.testing.assert_frame_equal(cpu.reset_index(drop=True), dev)
    cpu, dev = _both(pm.gsummary, "gpu_dense20", sc, iterator=20)
    _close(cpu.to_numpy(), dev.to_numpy())
    cpu, dev = _both(pm.gcor, "gpu_dense20", "dense_track", intervals=sc, iterator=20, details=True)
    _close(cpu.to_numpy(), dev.to_numpy(), rtol=1e-9)


# ------------------------------------------------------------------------------------- outputs

def test_gtrack_create(db):
    from pymisha.tracks import _track_dir

    rng = np.random.default_rng(SEED)
    s = np.sort(rng.choice(np.arange(0, 290000, 7), 300, replace=False))
    iv = pd.DataFrame({"chrom": "chr2", "start": s, "end": s + 5})
    cases = [("dense_track * 2", 70), ("gpu_dense20 - vmax", 20), ("vsum", None), ("gpu_sparse", None),
             ("dense_track", "sparse_track"), ("dense_track + 1", iv)]
    for i, (expr, it) in enumerate(cases):
        a, b = f"tc_cpu{i}", f"tc_dev{i}"
        pm.gtrack_create(a, "d", expr, iterator=it)
        pm.gtrack_create(b, "d", expr, iterator=it, device=DEV)
        try:
            ia, ib = pm.gtrack_info(a), pm.gtrack_info(b)
            for k in ("type", "format", "bin_size", "size_in_bytes"):
                assert ia.get(k) == ib.get(k), (expr, k)
            att_a = {k: v for k, v in ia["attributes"].items() if k not in ("created.date", "created.by")}
            att_b = {k: v for k, v in ib["attributes"].items() if k not in ("created.date", "created.by")}
            assert att_a == att_b
            assert ib["attributes"]["created.by"] == ia["attributes"]["created.by"].replace(a, b)
            da, dbb = _track_dir(a), _track_dir(b)
            names = sorted(f for f in os.listdir(da) if not f.startswith("."))
            assert names == sorted(f for f in os.listdir(dbb) if not f.startswith(".")), expr
            for f in names:
                assert (da / f).read_bytes() == (dbb / f).read_bytes(), (expr, f)
        finally:
            pm.gtrack_rm(a, force=True)
            pm.gtrack_rm(b, force=True)


def test_gextract_outputs(db, tmp_path):
    scopes = _scopes()
    sc = scopes["messy"].assign(name=lambda d: "r" + d.index.astype(str), score=lambda d: d.index * 0.5)
    exprs = ["dense_track", "vmax", "gpu_dense20 * k"]
    v = {"k": 3}
    for it in (50, "touching", "sparse_track"):
        itr = _iterator(it, sc)
        for join in ("id", "intervals", "none"):
            cpu, dev = _both(pm.gextract, exprs, sc, iterator=itr, intervals_join=join, vars=v)
            pd.testing.assert_frame_equal(cpu.reset_index(drop=True), dev.reset_index(drop=True))
        for ext in ("tsv", "parquet"):
            fa, fb = tmp_path / f"a.{ext}", tmp_path / f"b.{ext}"
            pm.gextract(exprs, sc, iterator=itr, file=str(fa), vars=v, colnames=["a", "b", "c"])
            pm.gextract(exprs, sc, iterator=itr, file=str(fb), vars=v, colnames=["a", "b", "c"], device=DEV)
            if ext == "tsv" and DEV == "cuda":
                # vmax over 0 and -0 may be -0 on CUDA: the values are compared, not their text
                ta, tb = fa.read_text(), fb.read_text()
                assert ta.split("\n", 1)[0] == tb.split("\n", 1)[0]
                pd.testing.assert_frame_equal(pd.read_csv(io.StringIO(ta), sep="\t"),
                                              pd.read_csv(io.StringIO(tb), sep="\t"))
            elif ext == "tsv":
                assert fa.read_bytes() == fb.read_bytes()
            else:
                pd.testing.assert_frame_equal(pd.read_parquet(fa), pd.read_parquet(fb))
        pm.gextract(exprs, sc, iterator=itr, intervals_set_out="gx_cpu", vars=v)
        pm.gextract(exprs, sc, iterator=itr, intervals_set_out="gx_dev", vars=v, device=DEV)
        try:
            pd.testing.assert_frame_equal(pm.gintervals_load("gx_cpu"), pm.gintervals_load("gx_dev"))
        finally:
            pm.gintervals_rm("gx_cpu", force=True)
            pm.gintervals_rm("gx_dev", force=True)
    # an empty result: the file holds the header
    fa, fb = tmp_path / "e1.tsv", tmp_path / "e2.tsv"
    pm.gextract("gpu_sparse", pm.gintervals("chrX", 0, 1000), file=str(fa))
    pm.gextract("gpu_sparse", pm.gintervals("chrX", 0, 1000), file=str(fb), device=DEV)
    assert fa.read_bytes() == fb.read_bytes()


def test_outputs_saved_as_sets(db):
    sc = _scopes()["messy"]
    for f, args, kw in ((pm.gscreen, ("dense_track > 0.1",), {}),
                        (pm.gpartition, ("dense_track", [0, 0.1, 0.2, 1], sc), {}),
                        (pm.glookup, ([1.0, 2.0], "dense_track", [0, 0.1, 1]), {"intervals": sc})):
        if f is pm.gscreen:
            args = (*args, sc)
        f(*args, **kw, intervals_set_out="o_cpu")
        f(*args, **kw, intervals_set_out="o_dev", device=DEV)
        try:
            pd.testing.assert_frame_equal(pm.gintervals_load("o_cpu"), pm.gintervals_load("o_dev"))
        finally:
            pm.gintervals_rm("o_cpu", force=True)
            pm.gintervals_rm("o_dev", force=True)


def test_gextract_matrix_and_windows(db):
    iv = pm.gintervals(["chr1", "chr2", "chr1"], [1005, 2017, 1005], [1101, 2113, 1101])
    for it in (1, 32, 96):
        cpu, dev = _both(pm.gextract_matrix, ["dense_track", "vmax", "gpu_sparse"], iv, iterator=it)
        np.testing.assert_array_equal(cpu, dev)
    loci = pd.DataFrame({"chrom": "chr1", "start": [5000, 20000, 100, 40000], "end": [5001, 20001, 101, 40001],
                         "strand": [1, -1, 1, -1]})
    cpu, dev = _both(pm.gextract_windows, loci, tracks={"d": "dense_track", "v": "vmax"}, width=500, binsize=50)
    np.testing.assert_array_equal(cpu.x, dev.x)
    np.testing.assert_array_equal(cpu.y, dev.y)
    pd.testing.assert_frame_equal(cpu.intervals, dev.intervals)


def test_gextract_matrix_pad(db):
    length = int(pm.gintervals_all().set_index("chrom").loc["chr2", "end"])
    iv = pd.DataFrame({"chrom": ["chr2", "chr1", "chr2", "chr1"], "start": [length - 45, -30, 2017, -200],
                       "end": [length + 55, 70, 2117, -100]})
    for it in (1, 10, 20):
        cpu, dev = _both(pm.gextract_matrix, ["dense_track", "vmax", "gpu_sparse"], iv, iterator=it, pad=True)
        np.testing.assert_array_equal(cpu, dev)
        assert np.isnan(cpu[3]).all() and not np.isnan(cpu[0, :, 0]).all()


def test_gextract_keep_order(db):
    scope = _scopes()["messy"]
    cpu, dev = _both(pm.gextract, ["dense_track", "vmax"], scope, iterator=50, keep_order=True)
    pd.testing.assert_frame_equal(cpu, dev)
    pd.testing.assert_frame_equal(cpu, pm.gextract(["dense_track", "vmax"], scope, iterator=50)
                                  .sort_values("intervalID", kind="stable").reset_index(drop=True))


def test_vars(db):
    sc = pm.gintervals("chr1", 0, 50000)
    for v in ({"k": 2}, {"k": np.float32(0.5)}, {"k": True}):
        cpu, dev = _both(pm.gsummary, "dense_track * k", sc, vars=v)
        _close(cpu.to_numpy(), dev.to_numpy())
    cpu, dev = _both(pm.gscreen, "dense_track > k", sc, vars={"k": 0.2})
    pd.testing.assert_frame_equal(cpu, dev)
    with pytest.raises(NotImplementedError, match="vars: k"):
        pm.gextract("dense_track * k", sc, vars={"k": np.arange(3)}, device=DEV)


# ------------------------------------------------------------------------------------- refused

def test_refused_options(db):
    sc = pm.gintervals("chr1", 0, 50000)
    for f, args in ((pm.gextract, ("dense_track", sc)), (pm.gscreen, ("dense_track > 0", sc)),
                    (pm.gsummary, ("dense_track", sc)), (pm.gquantiles, ("dense_track", 0.5, sc)),
                    (pm.gpartition, ("dense_track", [0, 1], sc))):
        with pytest.raises(ValueError, match="band"):
            f(*args, band=(0, 10), device=DEV)
    with pytest.raises(ValueError, match="band"):
        pm.gdist("dense_track", [0, 1], intervals=sc, band=(0, 10), device=DEV)
    with pytest.raises(ValueError, match="band"):
        pm.gcor("dense_track", "dense_track", intervals=sc, band=(0, 10), device=DEV)
    with pytest.raises(ValueError, match="band"):
        pm.glookup([1.0], "dense_track", [0, 1], intervals=sc, band=(0, 10), device=DEV)
    with pytest.raises(ValueError, match="band"):
        pm.gtrack_create("tb", "d", "dense_track", iterator=50, band=(0, 10), device=DEV)
    with pytest.raises(Exception, match="2D"):
        pm.gsummary("rects_track", device=DEV)
    with pytest.raises(NotImplementedError, match="2D"):
        pm.gsummary("rects_track", sc, iterator=100, device=DEV)
    pssm = pd.DataFrame(np.full((4, 4), 0.25), columns=list("ACGT"))
    pm.gvtrack_create("vc", None, func="pwm.edit_distance", pssm=pssm, score_thresh=-5)
    with pytest.raises(NotImplementedError, match="pwm.edit_distance"):
        pm.gsummary("vc", sc, iterator=100, device=DEV)
    pm.gvtrack_rm("vc")
    with pytest.raises(Exception, match="logical"):
        pm.gscreen("dense_track * 2", sc, device=DEV)


# ------------------------------------------------------------------------------------- as the CPU

def test_max_data_size(db, tmp_path):
    """CONFIG['max_data_size'] limits the results the CPU limits, with the CPU's error."""
    sc = pm.gintervals("chr1", 0, 20000)
    br = [0, 0.05, 0.1, 0.5]
    limited = [
        (pm.gextract, ("dense_track", sc), {"iterator": 50}),
        (pm.gextract, ("vmax", sc), {"iterator": 50}),
        (pm.gextract, ("dense_track", sc), {"iterator": 50, "intervals_set_out": "md_out"}),
        (pm.gextract_matrix, ("dense_track", sc), {"iterator": 50}),
        (pm.gscreen, ("dense_track > 0.1", pm.gintervals("chr1", 0, 400000)), {"iterator": 50}),
        (pm.glookup, (np.arange(3.0), "dense_track", br), {"intervals": sc, "iterator": 50}),
        (pm.gdist, ("dense_track", np.linspace(0, 1, 202)), {"intervals": sc, "iterator": 50}),
        (pm.gcor, ("dense_track", "gpu_dense20"), {"intervals": sc, "iterator": 50, "method": "spearman.exact"}),
        (pm.gpartition, ("dense_track", br, sc), {"iterator": 50}),
    ]
    within = [
        (pm.gscreen, ("dense_track > 0.1", sc), {"iterator": 50}),
        (pm.gsummary, ("dense_track", sc), {"iterator": 50}),
        (pm.gquantiles, ("dense_track", [0.5], sc), {"iterator": 50}),
        (pm.gcor, ("dense_track", "gpu_dense20"), {"intervals": sc, "iterator": 50, "method": "spearman"}),
        (pm.gdist, ("dense_track", np.linspace(0, 1, 101)), {"intervals": sc, "iterator": 50}),
    ]
    with pm.gwith_config(max_data_size=100):
        for f, args, kw in limited:
            cpu, dev = _both(f, *args, **kw)
            assert isinstance(cpu, tuple) and "max_data_size" in cpu[1], (f.__name__, args, cpu)
            assert cpu[0] == dev[0], (f.__name__, args, cpu, dev)
            assert dev[1] == cpu[1] or (cpu[1].replace("rows", "records") == dev[1]), (f.__name__, args, cpu, dev)
        for f, args, kw in within:
            cpu, dev = _both(f, *args, **kw)
            assert not isinstance(cpu, tuple) and not isinstance(dev, tuple), (f.__name__, args, cpu, dev)
        # a file is not limited
        pm.gextract("dense_track", sc, iterator=50, file=str(tmp_path / "a.tsv"))
        pm.gextract("dense_track", sc, iterator=50, file=str(tmp_path / "b.tsv"), device=DEV)
        assert (tmp_path / "a.tsv").read_bytes() == (tmp_path / "b.tsv").read_bytes()
    pm.gintervals_rm("md_out", force=True)


def test_gextract_colnames(db):
    """Names given are kept; without them a repeated expression gets "_" appended. A repeated
    name, or a name of a column gextract adds, is refused on both paths, as in R."""
    sc = pm.gintervals("chr1", 0, 200)
    for exprs, names in ((["dense_track", "dense_track * 2"], ["x", "y"]), (["vmax"], ["v"]),
                         (["dense_track", "dense_track"], None)):
        cpu, dev = _both(pm.gextract, exprs, sc, iterator=50, colnames=names)
        assert list(cpu.columns) == list(dev.columns), (exprs, names, list(dev.columns))
        for i in range(cpu.shape[1]):
            pd.testing.assert_series_equal(cpu.iloc[:, i], dev.iloc[:, i])
    for names, msg in ((["intervalID"], "intervalID"), (["x", "intervalID"], "intervalID"),
                       (["start"], '"start"'), (["chrom"], '"chrom"'), (["x", "x"], 'two columns named "x"')):
        exprs = ["dense_track", "vmax"][: len(names)]
        cpu, dev = _both(pm.gextract, exprs, sc, iterator=50, colnames=names)
        assert cpu == dev and cpu[0] == "ValueError" and msg in cpu[1], (cpu, dev)


def test_coordinates_in_expressions(db):
    """START and END are the iterator interval's coordinates, as on the CPU; CHROM raises."""
    sc = pm.gintervals(["chr2", "chr1"], [0, 5000], [4000, 12000])
    for exprs in (["START", "END - START"], ["dense_track * (START > 6000)", "START / 3 + dense_track"],
                  ["START // 7", "np.sqrt(END)"]):
        cpu, dev = _both(pm.gextract, exprs, sc, iterator=50)
        pd.testing.assert_frame_equal(cpu, dev)
    cpu, dev = _both(pm.gscreen, "(START > 6000) & (dense_track > 0.1)", sc, iterator=50)
    pd.testing.assert_frame_equal(cpu.reset_index(drop=True), dev)
    cpu, dev = _both(pm.gsummary, "END - START", sc, iterator=333)
    pd.testing.assert_series_equal(cpu, dev)
    with pytest.raises(NotImplementedError, match="CHROM"):
        pm.gextract("CHROM == 'chr1'", sc, iterator=50, device=DEV)


def test_float_iterator_and_empty_percentiles(db):
    """A float bin size is taken as the CPU takes it; no percentiles raise as on the CPU."""
    sc = pm.gintervals(["chr1", "chr2"], [0, 1000], [20000, 9000])
    for it in (50.0, np.float64(50.0), 50.7):
        cpu, dev = _both(pm.gextract, "dense_track", sc, iterator=it)
        pd.testing.assert_frame_equal(cpu, dev)
        cpu, dev = _both(pm.gsummary, "dense_track", sc, iterator=it)
        _close(cpu.to_numpy(), dev.to_numpy())
        cpu, dev = _both(pm.gscreen, "dense_track > 0.1", sc, iterator=it)
        pd.testing.assert_frame_equal(cpu.reset_index(drop=True), dev)
        cpu, dev = _both(pm.gcor, "dense_track", "gpu_dense20", intervals=sc, iterator=it)
        _close(cpu, dev, rtol=1e-9)
    cpu, dev = _both(pm.gquantiles, "dense_track", [], sc, iterator=50)
    assert isinstance(cpu, tuple) and cpu == dev, (cpu, dev)


def test_bins_at_breaks(db):
    """A value on a break of equal bins: (v - b0) / size is divided as the CPU divides (0.3 / 0.1
    is just under 3, 0.3 * (1 / 0.1) just over), so 0.3 stays in (0.2, 0.3]."""
    sc = pm.gintervals("chr1", 0, 5000)
    br = [0, 0.1, 0.2, 0.3, 0.4]
    for expr in ("dense_track * 0 + 0.3", "dense_track * 0 + 0.6 / 2"):
        cpu, dev = _both(pm.gdist, expr, br, intervals=sc, iterator=50)
        np.testing.assert_array_equal(cpu, dev)
        assert cpu[2] > 0
        cpu, dev = _both(pm.glookup, np.arange(4.0), expr, br, intervals=sc, iterator=50)
        pd.testing.assert_frame_equal(cpu, dev)
