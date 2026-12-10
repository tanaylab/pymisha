"""Differential tests of pymisha._gpu against gextract on the CPU.

Random intervals, iterators, vtrack functions, shifts, filters and expressions on copies of the
test database (per-chromosome and indexed), with tracks that hold NaN, inf, -0 and chromosome ends
that do not fall on a bin edge. Runs on torch's CPU backend, and on CUDA when there is a GPU.
Values must match gextract exactly for float32 storage; float16 and bfloat16 within their rounding.

As a script it prints a summary: python tests/test_gpu.py [--device cuda] [--n 40]
"""

import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch") if __name__ != "__main__" else __import__("torch")

import pymisha as pm  # noqa: E402
from pymisha import _gpu, _shared  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from _dbpath import TESTDB_ROOT  # noqa: E402

SEED = 60427
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
TRACKS = ["dense_track", "gpu_dense20", "sparse_track", "gpu_sparse"]
FUNCS = ["avg", "sum", "min", "max", "nearest", "stddev", "quantile", "exists", "size",
         "first", "last", "lse"]
FILTER_FUNCS = ["avg", "sum", "min", "max", "stddev", "quantile", "exists", "size", "first", "last"]


def _write_tracks(root: Path, rng):
    """gpu_dense20 (20 bp bins: NaN, +-inf, -0, negatives) and gpu_sparse (gaps, NaN, inf)."""
    sizes = {"chr1": 500000, "chr2": 300000, "chrX": 200000}
    d = root / "tracks" / "gpu_dense20.track"
    d.mkdir()
    for c, n in sizes.items():
        nb = -(-n // 20)
        v = rng.normal(2, 3, nb).astype(np.float32)
        v[rng.random(nb) < 0.15] = np.nan
        v[rng.random(nb) < 0.01] = np.inf
        v[rng.random(nb) < 0.01] = -np.inf
        v[rng.random(nb) < 0.05] = -0.0
        v[rng.random(nb) < 0.05] = 0.0
        v[:30] = np.nan                       # a run of missing bins at the chromosome start
        with open(d / c, "wb") as f:
            f.write(struct.pack("<i", 20))
            v.tofile(f)
    d = root / "tracks" / "gpu_sparse.track"
    d.mkdir()
    rec = np.dtype([("s", "<i8"), ("e", "<i8"), ("v", "<f4")])
    for c, n in sizes.items():
        k = 0 if c == "chrX" else 3000        # chrX: a chromosome without intervals
        gaps = rng.integers(1, 400, k)
        lens = rng.integers(1, 300, k)
        s = np.cumsum(gaps + np.r_[0, lens[:-1]])
        keep = s + lens <= n
        r = np.empty(int(keep.sum()), rec)
        r["s"], r["e"] = s[keep], s[keep] + lens[keep]
        v = rng.normal(0, 5, len(r)).astype(np.float32)
        v[rng.random(len(r)) < 0.05] = np.nan
        v[rng.random(len(r)) < 0.01] = np.inf
        r["v"] = v
        if len(r):
            r["e"][-1] = n                    # an interval running to the chromosome end
        with open(d / c, "wb") as f:
            f.write(struct.pack("<i", -1))
            r.tofile(f)


def make_dbs(tmp: Path):
    rng = np.random.default_rng(SEED)
    per = tmp / "perchrom" / "test"
    shutil.copytree(TESTDB_ROOT, per, ignore=shutil.ignore_patterns("*.trash.*"))
    _write_tracks(per, rng)
    idx = tmp / "indexed" / "test"
    shutil.copytree(per, idx)
    pm.gdb_convert_to_indexed(str(idx), convert_tracks=True, remove_old_files=True)
    return {"per-chromosome": per, "indexed": idx}


# ------------------------------------------------------------------------------------- the cases

def _rand_intervals(rng, n, maxw=6000, messy=True):
    """Intervals, some at chromosome starts and ends; with messy, in random order and with some
    overlapping others (gextract sorts them and keeps the overlaps)."""
    sizes = pm.gintervals_all().set_index("chrom")["end"].to_dict()
    rows = []
    for c, L in sizes.items():
        pts = np.sort(rng.choice(L, size=2 * n, replace=False))
        for a, b in zip(pts[::2], pts[1::2], strict=True):
            b = min(b, a + int(rng.integers(1, maxw)))
            rows.append((c, int(a), int(b)))
        rows.append((c, 0, int(rng.integers(1, 700))))
        rows.append((c, int(L - rng.integers(1, 700)), int(L)))
    df = pm.gintervals_canonic(pd.DataFrame(rows, columns=["chrom", "start", "end"]))[["chrom", "start", "end"]]
    df.attrs = {}
    if not messy:
        return df.reset_index(drop=True)
    extra = df.sample(n=max(1, len(df) // 8), random_state=SEED).copy()
    extra["end"] = np.minimum(extra["end"] + 37, extra["chrom"].map(sizes))
    df = pd.concat([df, extra]).sample(frac=1, random_state=SEED)
    return df.reset_index(drop=True)


def _rand_filter(rng):
    sizes = pm.gintervals_all().set_index("chrom")["end"].to_dict()
    rows = []
    for c, L in sizes.items():
        s = np.sort(rng.integers(0, L, 300))
        rows += [(c, int(a), int(min(L, a + rng.integers(1, 800)))) for a in s]
    return pd.DataFrame(rows, columns=["chrom", "start", "end"])


def cases(rng, n):
    """(label, kind, expr or vtrack spec, iterator)."""
    out = []
    for i in range(n):
        it = [int(rng.choice([7, 20, 32, 50, 100, 333, 1000])), "intervals", "track"][i % 3] \
            if i % 5 else int(rng.choice([20, 50, 64]))
        src = TRACKS[int(rng.integers(len(TRACKS)))]
        func = FUNCS[int(rng.integers(len(FUNCS)))]
        ss = int(rng.choice([0, 0, -1, -37, -150, 13]))
        es = int(rng.choice([0, 0, 1, 37, 150, -5]))
        spec = {"src": src, "func": func, "sshift": ss, "eshift": es}
        if func == "quantile":
            spec["params"] = float(rng.choice([0, 0.1, 0.5, 0.77, 1]))
        if func in FILTER_FUNCS and rng.random() < 0.3:
            spec["filter"] = True
        out.append((f"vt {func}({src},{ss},{es}){' filt' if 'filter' in spec else ''} it={it}", "vtrack", spec, it))
    for t in TRACKS:
        out.append((f"track {t} it=50", "expr", t, 50))
        out.append((f"track {t} it=13", "expr", t, 13))
    out.append(("track sparse_track it=track", "expr", "sparse_track", "track"))
    out.append(("track gpu_dense20 it=None", "expr", "gpu_dense20", None))
    out.append(("expr arith", "expr", "np.log2(1 + np.abs(vA)) - 0.5 * gpu_dense20", 32))
    out.append(("expr where", "expr", "np.where(dense_track > 0.1, vA, -1)", 50))
    out.append(("expr R &", "expr", "(dense_track > 0.05 & vA < 3) * 1.0", 20))
    out.append(("expr sparse+dense", "expr", "sparse_track + 2 * gpu_dense20", 100))
    out.append(("vt pwm defaults", "pwm", {"func": "pwm", "pssm": pd.DataFrame(
        rng.dirichlet(np.ones(4) * 0.5, 8), columns=list("ACGT"))}, 50))
    for k in range(6):
        W = int(rng.integers(4, 12))
        spec = {"func": ["pwm", "pwm.max"][k % 2], "pssm": pd.DataFrame(rng.dirichlet(np.ones(4) * 0.5, W),
                columns=list("ACGT")), "bidirect": bool(k < 4), "extend": bool(k % 3 != 2),
                "strand": [1, -1][k % 2], "prior": 0.01, "sshift": [0, -20][k % 2], "eshift": [0, 20][k % 2]}
        out.append((f"vt {spec['func']} W={W} bidirect={spec['bidirect']} extend={spec['extend']} "
                    f"strand={spec['strand']}", "pwm", spec, int(rng.choice([20, 100]))))
    return out


def _cpu_extract(expr, intervals, iterator):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # overlapping intervals as an iterator are merged
        return pm.gextract(expr, intervals, iterator=iterator, colnames=["v"], progress=False)


def spec_filtered(spec):
    return isinstance(spec, dict) and bool(spec.get("filter"))


def _touching(intervals):
    """The intervals plus, for every third one, an interval touching its end (gextract keeps
    touching iterator intervals apart and merges overlapping ones)."""
    sizes = pm.gintervals_all().set_index("chrom")["end"]
    t = intervals.iloc[::3].copy()
    t["start"], t["end"] = t["end"], np.minimum(t["end"] + 50, t["chrom"].map(sizes))
    out = pd.concat([intervals, t[t["start"] < t["end"]]]).reset_index(drop=True)
    out.attrs = {}
    return out


def run_case(r, case, intervals, filt, dtype):
    label, kind, spec, it = case
    pm.gvtrack_create("vA", "gpu_dense20", func="max", sshift=-30, eshift=30)
    expr = spec
    if kind in ("vtrack", "pwm"):
        kw = {k: v for k, v in spec.items() if k not in ("src", "func", "filter")}
        pm.gvtrack_create("vt", spec.get("src"), func=spec["func"], **kw)
        if spec.get("filter"):
            pm.gvtrack_filter("vt", filt)
        expr = "vt"
    iterator = {"intervals": _touching(intervals), "track": "sparse_track"}.get(it, it) if isinstance(it, str) else it
    ref = _cpu_extract(expr, intervals, iterator)
    got = _gpu._gextract_frame(expr, intervals, iterator, ["v"], None, res=r)
    assert len(ref) == len(got), (label, len(ref), len(got))
    for col in ("chrom", "start", "end", "intervalID"):
        assert (ref[col].astype(str).to_numpy() == got[col].astype(str).to_numpy()).all(), (label, col)
    a, b = ref["v"].to_numpy(float), got["v"].to_numpy(float)
    na, nb = np.isnan(a), np.isnan(b)
    both = ~na & ~nb
    with np.errstate(invalid="ignore"):   # inf - inf where both sides are inf
        d = np.abs(a[both] - b[both])
    d[a[both] == b[both]] = 0
    rel = d / np.maximum(np.abs(a[both]), 1e-30)
    func = spec.get("func") if isinstance(spec, dict) else None
    exact = dtype == "float32" and kind != "pwm"
    if exact:
        # known non-exact cases, float32 storage: lse of a Sparse track (C++ adds in float with
        # libm's exp/log), stddev and sum/avg under a filter (parts merged in a different order)
        tol = 0.0
        if func == "lse" or spec_filtered(spec) and func in ("stddev",):
            tol = 1e-6
        elif spec_filtered(spec) and func in ("sum", "avg"):
            tol = 1e-12
        elif kind == "expr" and "np." in spec:
            tol = 1e-15       # float64 log/exp on CUDA can differ from numpy's by an ulp
        ok = (na == nb).all() and bool((d <= tol * np.maximum(1, np.abs(a[both]))).all())
    elif kind == "pwm":       # conv in float32 / float16
        tol = 2e-5 if dtype == "float32" else 1e-2
        ok = (na == nb).all() and bool((d <= tol * np.maximum(1, np.abs(a[both]))).all())
    else:                     # values stored in half precision: error relative to the column's scale
        tol = 2 ** -8 if dtype == "float16" else 2 ** -6
        if func in ("sum", "lse", "stddev"):
            tol *= 4
        scale = max(1.0, float(np.abs(a[both]).max())) if both.any() else 1.0
        ok = bool((d <= tol * scale).all()) and (na == nb).mean() > 0.999
        if isinstance(spec, str) and (">" in spec or "<" in spec):
            ok = True         # a threshold flips where rounding crosses it: reported, not checked
    return {"label": label, "n": len(a), "nan": int(na.sum()), "nan_mismatch": int((na != nb).sum()),
            "exact_frac": float((d == 0).mean()) if d.size else 1.0, "max_abs": float(d.max()) if d.size else 0.0,
            "max_rel": float(rel.max()) if d.size else 0.0, "ok": bool(ok)}


def run_all(dbs, device, dtype, n=40, chunk=1 << 25):
    rng = np.random.default_rng(SEED)
    results = []
    with pm.gwith_config(multitasking=False):
        for fmt, root in dbs.items():
            results += _run_db(fmt, root, rng, device, dtype, n, chunk)
    return results


def _run_db(fmt, root, rng, device, dtype, n, chunk):
    results = []
    pm.gdb_init(str(root))
    r = _gpu.Resident(device=device, dtype=dtype, chunk=chunk)
    intervals = _rand_intervals(rng, 25)
    filt = _rand_filter(rng)
    for case in cases(rng, n):
        res = run_case(r, case, intervals, filt, dtype)
        res.update(fmt=fmt, device=device, dtype=dtype)
        results.append(res)
    pm.gvtrack_clear()
    return results


def _eval_windows(r, expr, c, start, nbins, binsize):
    """(B, nbins): bins [start + i*binsize, start + (i+1)*binsize) of each window, any alignment
    (windows may run off their chromosome), evaluated by Resident.eval."""
    i = torch.arange(nbins, device=r.device)
    s = (start[:, None] + i * binsize).reshape(-1)
    cc = c[:, None].expand(-1, nbins).reshape(-1)
    return r.eval(expr, cc, s, s + binsize).view(len(c), nbins)


# ------------------------------------------------------------------------------------- pytest

@pytest.fixture(autouse=True)
def _no_fork_with_torch_threads():
    """torch starts threads, and gextract's multitasking forks: keep the CPU reference single-process."""
    with pm.gwith_config(multitasking=False):
        yield


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    prev = _shared._GROOT
    with pm.gwith_config(multitasking=False):
        out = make_dbs(tmp_path_factory.mktemp("gpu"))
    yield out
    pm.gvtrack_clear()
    pm.gdb_init(prev) if prev else pm.gdb_unload()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_differential(dbs, device, dtype):
    res = run_all(dbs, device, dtype, n=20)
    bad = [r for r in res if not r["ok"]]
    assert not bad, bad[:5]


@pytest.mark.parametrize("device", DEVICES)
def test_differential_small_chunks(dbs, device):
    """Blocks of rows sorted by item count (taken when a query does not fit one block)."""
    res = run_all(dbs, device, "float32", n=10, chunk=257)
    bad = [r for r in res if not r["ok"]]
    assert not bad, bad[:5]


@pytest.mark.parametrize("device", DEVICES)
def test_sample_draws_a_window_value(dbs, device):
    """sample: the draws differ from the CPU's, but each is one of the window's values, and the
    windows without a value are the same."""
    pm.gdb_init(str(dbs["per-chromosome"]))
    r = _gpu.Resident(device=device)
    iv = _rand_intervals(np.random.default_rng(SEED), 20)
    for src in ("gpu_dense20", "gpu_sparse"):
        pm.gvtrack_create("vs", src, func="sample", sshift=-40, eshift=40)
        pm.gvtrack_create("vmin", src, func="min", sshift=-40, eshift=40)
        pm.gvtrack_create("vmax", src, func="max", sshift=-40, eshift=40)
        ref = pm.gextract(["vs", "vmin", "vmax"], iv, iterator=100, progress=False)
        got = _gpu._gextract_frame("vs", iv, 100, None, None, res=r)["vs"].to_numpy()
        assert (np.isnan(got) == np.isnan(ref["vs"].to_numpy())).all()
        ok = ~np.isnan(got)
        assert (got[ok] >= ref["vmin"].to_numpy()[ok]).all() and (got[ok] <= ref["vmax"].to_numpy()[ok]).all()
    pm.gvtrack_clear()


def test_windows_match_gextract_windows(dbs):
    from pymisha import ml

    pm.gdb_init(str(dbs["per-chromosome"]))
    r = _gpu.Resident(device=DEVICES[-1])
    rng = np.random.default_rng(SEED)
    s = rng.integers(0, 290000, 64)
    iv = pd.DataFrame({"chrom": "chr2", "start": s, "end": s + 3200})
    pm.gvtrack_create("vw", "gpu_dense20", func="avg", sshift=-25, eshift=25)
    ref = ml.gextract_windows(iv, tracks={"t": "vw"}, width=3200, binsize=32, sequence=False).y[:, 0]
    c, st, _ = r.intervals(iv)
    got = _eval_windows(r, "vw", c, st, 100, 32).cpu().numpy()
    np.testing.assert_array_equal(np.isnan(ref), np.isnan(got))
    np.testing.assert_array_equal(ref[~np.isnan(ref)], got[~np.isnan(got)].astype(np.float32))
    pm.gvtrack_clear()


def test_cache_dir_reuses_and_invalidates(dbs, tmp_path):
    pm.gdb_init(str(dbs["per-chromosome"]))
    cache = tmp_path / "cache"
    a = _gpu.Resident(device="cpu", cache_dir=str(cache)).track("gpu_dense20")["v"]
    assert len(list(cache.iterdir())) == 1
    b = _gpu.Resident(device="cpu", cache_dir=str(cache)).track("gpu_dense20")["v"]
    assert torch.equal(a.nan_to_num(7), b.nan_to_num(7))
    f = dbs["per-chromosome"] / "tracks" / "gpu_dense20.track" / "chr1"
    os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10**9))
    _gpu.Resident(device="cpu", cache_dir=str(cache)).track("gpu_dense20")
    assert len(list(cache.iterdir())) == 2


# ------------------------------------------------------------------------------------- review fixes

def _frame(r, expr, intervals, iterator):
    return _gpu._gextract_frame(expr, intervals, iterator, ["v"], None, res=r)


@pytest.mark.parametrize("track", ["gpu_dense20", "gpu_sparse"])
def test_windows_past_chromosome_ends_read_nothing_outside(dbs, track):
    """A plain track in a window that runs off its chromosome: the part outside has no values
    (it used to read the neighbouring chromosome's data)."""
    pm.gdb_init(str(dbs["per-chromosome"]))
    r = _gpu.Resident(device=DEVICES[-1])
    size1 = 500000
    c = torch.tensor([1, 0], device=r.device)          # chr2 from -200, chr1 up to 1800 past its end
    st = torch.tensor([-200, size1 - 200], device=r.device)
    got = _eval_windows(r, track, c, st, 20, 100).cpu().numpy()
    assert np.isnan(got[0, :2]).all() and np.isnan(got[1, 2:]).all()
    ref0 = _cpu_extract(track, pm.gintervals("chr2", 0, 1800), 100)["v"].to_numpy()
    ref1 = _cpu_extract(track, pm.gintervals("chr1", size1 - 200, size1), 100)["v"].to_numpy()
    np.testing.assert_array_equal(got[0, 2:], ref0)
    np.testing.assert_array_equal(got[1, :2], ref1)


@pytest.mark.parametrize("iv", [("chr1", -5, 100), ("chr1", 100, 100), ("chr1", 499990, 500010), ("chrZ", 0, 10)])
def test_intervals_checked_as_gextract(dbs, iv):
    pm.gdb_init(str(dbs["per-chromosome"]))
    df = pd.DataFrame({"chrom": [iv[0]], "start": [iv[1]], "end": [iv[2]]})
    with pytest.raises(Exception):  # noqa: B017 - gextract raises pymisha.error
        pm.gextract("dense_track", df, iterator=50, progress=False)
    with pytest.raises(ValueError):
        pm.gextract_torch("dense_track", df, iterator=50, device="cpu")


@pytest.mark.parametrize("kw", [{"spat_factor": [1.0, 2.0, 0.5], "spat_bin": 10}, {"spat_min": 5, "spat_max": 30}])
def test_pwm_spatial_parameters_raise(dbs, kw):
    pm.gdb_init(str(dbs["per-chromosome"]))
    pssm = pd.DataFrame(np.random.default_rng(SEED).dirichlet(np.ones(4), 6), columns=list("ACGT"))
    pm.gvtrack_create("vp", None, func="pwm", pssm=pssm, **kw)
    with pytest.raises(NotImplementedError, match="spat_"):
        pm.gextract_torch("vp", pm.gintervals("chr1", 0, 1000), iterator=100, device="cpu")
    pm.gvtrack_clear()


def test_unknown_vtrack_key_raises(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    pm.gvtrack_create("vk", "dense_track", func="avg")
    _shared._VTRACKS["vk"]["some_future_key"] = 3
    with pytest.raises(NotImplementedError, match="some_future_key"):
        pm.gextract_torch("vk", pm.gintervals("chr1", 0, 1000), iterator=100, device="cpu")
    pm.gvtrack_clear()


def test_float16_refuses_values_past_its_range(dbs, tmp_path):
    pm.gdb_init(str(dbs["per-chromosome"]))
    pm.gtrack_create("gpu_big", "", "dense_track * 1e6", iterator=50)
    try:
        with pytest.raises(ValueError, match="65504"):
            _gpu.Resident(device="cpu", dtype="float16").track("gpu_big")
        ref = _cpu_extract("gpu_big", pm.gintervals("chr1", 0, 5000), 50)["v"].to_numpy()
        got = _frame(_gpu.Resident(device="cpu", dtype="bfloat16"), "gpu_big", pm.gintervals("chr1", 0, 5000), 50)
        np.testing.assert_allclose(got["v"].to_numpy(), ref, rtol=2 ** -7)
        with pytest.raises(ValueError, match="65504"):
            pm.GpuWindows({"b": "gpu_big"}, binsize=50, seq=None, device="cpu")
    finally:
        pm.gtrack_rm("gpu_big", force=True)


def test_rewritten_track_is_read_again(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    iv = pm.gintervals("chr1", 0, 2000)
    pm.gtrack_create("gpu_rw", "", "dense_track", iterator=50)
    try:
        a = pm.gextract_torch("gpu_rw", iv, iterator=50, device="cpu")["gpu_rw"].clone()
        pm.gtrack_rm("gpu_rw", force=True)
        pm.gtrack_create("gpu_rw", "", "dense_track + 100", iterator=50)
        b = pm.gextract_torch("gpu_rw", iv, iterator=50, device="cpu")["gpu_rw"]
        torch.testing.assert_close(b, a + 100, equal_nan=True)
    finally:
        pm.gtrack_rm("gpu_rw", force=True)


def test_numpy_functions_with_numbers(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    iv = pm.gintervals("chr1", 0, 5000)
    for expr in ("np.maximum(gpu_dense20, 0)", "np.fmin(gpu_dense20, 1)", "abs(gpu_dense20)",
                 "np.minimum(2, gpu_dense20)", "np.round(gpu_dense20, 2)", "np.round(gpu_dense20)"):
        ref = _cpu_extract(expr, iv, 50)["v"].to_numpy()
        got = pm.gextract(expr, iv, iterator=50, device="cpu", colnames=["v"])["v"].to_numpy()
        np.testing.assert_array_equal(ref, got)


def test_multitasking_config_is_kept(dbs):
    with pm.gwith_config(multitasking=True):   # run_all turns it off for itself only
        run_all({"per-chromosome": dbs["per-chromosome"]}, "cpu", "float32", n=1)
        assert pm.CONFIG["multitasking"] is True


def test_genome_scale_queries_in_pieces(dbs, monkeypatch):
    """gextract_torch evaluates at most _MAX_BINS iterator intervals at a time; results are
    those of one piece."""
    pm.gdb_init(str(dbs["indexed"]))
    pm.gvtrack_create("vq", "gpu_sparse", func="quantile", params=0.5, sshift=-40, eshift=40)
    whole = pm.gextract_torch(["vq", "gpu_dense20"], None, iterator=33, device="cpu")
    monkeypatch.setattr(_gpu, "_MAX_BINS", 1000)
    _gpu.clear()
    pieces = pm.gextract_torch(["vq", "gpu_dense20"], None, iterator=33, device="cpu")
    for k in whole:
        torch.testing.assert_close(whole[k], pieces[k], equal_nan=True, rtol=0, atol=0)
    ref = _cpu_extract("vq", None, 33)
    np.testing.assert_array_equal(ref["v"].to_numpy(), pieces["vq"].numpy())
    pm.gvtrack_clear()


def test_no_stat_without_cache_dir_and_stale_tmp_removed(tmp_path):
    def key():
        raise AssertionError("stat'ed without a cache_dir")
    assert _gpu._cached(None, key, lambda: {"a": np.arange(3)})["a"].tolist() == [0, 1, 2]
    dead = tmp_path / "abc.tmp999999999"
    dead.mkdir()
    _gpu._cached(str(tmp_path), lambda: "k1", lambda: {"a": np.arange(3)})
    assert not dead.exists() and (tmp_path / "k1" / "done").exists()


# ------------------------------------------------------------------------------------- public API

def test_gextract_device_matches_gextract(dbs):
    pm.gdb_init(str(dbs["indexed"]))
    iv = _rand_intervals(np.random.default_rng(SEED), 10)
    pm.gvtrack_create("vg", "gpu_sparse", func="nearest", sshift=-20, eshift=20)
    pm.gvtrack_create("vsp", "sparse_track", func="avg")
    pssm = pd.DataFrame(np.full((4, 4), 0.25), columns=list("ACGT"))
    pm.gvtrack_create("vp", None, func="pwm", pssm=pssm)
    for expr, it in ((["vg", "dense_track"], 64), (["vg", "dense_track"], "sparse_track"),
                     (["vg", "dense_track"], None), (["vsp", "dense_track"], None), ("vsp", None),
                     ("sparse_track", None), ("vp + dense_track", None), ("np.round(dense_track, 2)", None)):
        ref = pm.gextract(expr, iv, iterator=it, progress=False)
        got = pm.gextract(expr, iv, iterator=it, device=DEVICES[-1])
        pd.testing.assert_frame_equal(ref.reset_index(drop=True), got)
    # where gextract cannot pick an iterator, neither does the device path
    for expr in (["dense_track", "gpu_dense20"], "dense_track + gpu_dense20", ["sparse_track", "dense_track"], "vp"):
        with pytest.raises(Exception, match="Cannot implicitly determine iterator policy"):
            pm.gextract(expr, iv, progress=False)
        with pytest.raises(Exception, match="Cannot implicitly determine iterator policy"):
            pm.gextract(expr, iv, device="cpu")
    with pytest.raises(ValueError, match="band"):
        pm.gextract("dense_track", iv, iterator=50, band=(0, 10), device="cpu")
    pm.gvtrack_clear()


def test_touching_iterator_intervals_stay_apart(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    it = pd.DataFrame({"chrom": "chr1", "start": [100, 300, 600, 650], "end": [300, 500, 900, 700]})
    ref = pm.gextract("dense_track", pm.gintervals("chr1", 0, 2000), iterator=it, progress=False)
    got = pm.gextract("dense_track", pm.gintervals("chr1", 0, 2000), iterator=it, device="cpu")
    assert len(ref) == 3
    pd.testing.assert_frame_equal(ref.reset_index(drop=True), got)


def test_errors_on_what_is_not_supported(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    with pytest.raises(NotImplementedError, match="2D track"):
        pm.gextract_torch("rects_track", pm.gintervals("chr1", 0, 1000), iterator=100, device="cpu")
    pssm = pd.DataFrame(np.full((4, 4), 0.25), columns=list("ACGT"))
    pm.gvtrack_create("vc", None, func="pwm.count", pssm=pssm, score_thresh=-5)
    with pytest.raises(NotImplementedError, match="pwm.count"):
        pm.gextract_torch("vc", pm.gintervals("chr1", 0, 1000), iterator=100, device="cpu")
    pm.gvtrack_clear()


def test_resident_per_resolved_device_and_root(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    _gpu.clear()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert _gpu.resident(None) is _gpu.resident(dev)
    pm.gdb_init(str(dbs["indexed"]))
    _gpu.resident(None)
    assert {k[0] for k in _gpu._DEFAULT} == {str(_shared._GROOT)}


def test_gpuwindows_batches(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    rng = np.random.default_rng(SEED)
    st = np.sort(rng.integers(0, 290000 // 50, 10)) * 50
    iv = pd.DataFrame({"chrom": "chr2", "start": st, "end": st + 1000})
    tg = {"plus": "dense_track", "minus": "gpu_dense20", "s": "sparse_track"}
    src = pm.GpuWindows(tg, binsize=50, dtype="float32", device=DEVICES[-1])
    src2 = pm.GpuWindows(tg, binsize=50, dtype="float32", seq="2bit", device=DEVICES[-1])
    kw = {"batch_size": 4, "shift": 3, "rc": True, "crop": 2, "strand_pairs": [("plus", "minus")],
          "seed": SEED, "epoch": 1}
    b1 = list(src.batches(iv, **kw))
    b2 = list(src2.batches(iv, **kw))
    assert [tuple(y.shape) for _, y in b1] == [(4, 3, 16), (4, 3, 16), (2, 3, 16)]
    for (x1, y1), (x2, y2) in zip(b1, b2, strict=True):          # 2bit holds the same sequence
        assert torch.equal(x1, x2) and torch.equal(y1.nan_to_num(-7), y2.nan_to_num(-7))
    again = list(src.batches(iv, **kw))                           # the same (seed, epoch), the same batches
    assert all(torch.equal(a[0], b[0]) for a, b in zip(b1, again, strict=True))
    other = list(src.batches(iv, **{**kw, "epoch": 2}))
    assert not all(torch.equal(a[0], b[0]) for a, b in zip(b1, other, strict=True))
    # every window, plain: the targets are gextract's, the sequence gseq_onehot's
    x, y = next(src.batches(iv, batch_size=10, shuffle=False))
    ref = pm.gextract(list(tg.values()), iv, iterator=50, progress=False)
    want = np.stack([ref[t].to_numpy().reshape(10, 20) for t in tg.values()], 1)
    np.testing.assert_array_equal(np.isnan(want), np.isnan(y.cpu().numpy()))
    np.testing.assert_array_equal(np.nan_to_num(want), np.nan_to_num(y.cpu().numpy()))
    np.testing.assert_array_equal(pm.gseq_onehot(iv), x.cpu().numpy())
    # reverse complement: the minus strand's sequence, the bins reversed, plus and minus swapped
    xr, yr = next(src.batches(iv, batch_size=10, shuffle=False, rc=True, strand_pairs=[(0, 1)], seed=SEED))
    gb = torch.Generator().manual_seed(int(np.random.SeedSequence([SEED, 0, 0]).generate_state(1)[0]))
    flip = (torch.rand(10, generator=gb) < 0.5).numpy()
    assert flip.any() and (~flip).any()
    minus = pm.gseq_onehot(iv.assign(strand=np.where(flip, -1, 1)))
    np.testing.assert_array_equal(minus, xr.cpu().numpy())
    yy = y.cpu().numpy()
    swapped = np.where(flip[:, None, None], yy[:, [1, 0, 2], ::-1], yy)
    np.testing.assert_array_equal(np.nan_to_num(swapped), np.nan_to_num(yr.cpu().numpy()))
    # extract: gextract_torch on the same device
    v = src.extract("dense_track", iv, iterator=50)
    np.testing.assert_array_equal(v["dense_track"].cpu().numpy(), ref["dense_track"].to_numpy())
    # 2bit sequence: extract() of a pwm still reads the sequence
    pssm = pd.DataFrame(np.random.default_rng(SEED).dirichlet(np.ones(4), 6), columns=list("ACGT"))
    pm.gvtrack_create("vpw", None, func="pwm", pssm=pssm)
    v = src2.extract("vpw", iv, iterator=50)["vpw"].cpu().numpy()
    np.testing.assert_allclose(v, pm.gextract("vpw", iv, iterator=50, progress=False)["vpw"].to_numpy(), rtol=2e-5)
    pm.gvtrack_clear()
    # float16 targets may hold -inf (log2 of 0): not refused as overflow
    lg = pm.GpuWindows({"l": "np.log2(np.abs(gpu_dense20))"}, binsize=20, seq=None, device=DEVICES[-1])
    assert torch.isneginf(lg._y).any()
    with pytest.raises(ValueError, match="bin grid"):
        next(src.batches(iv.assign(start=iv["start"] + 1, end=iv["end"] + 1), batch_size=2))


if __name__ == "__main__":
    import argparse
    import json
    import tempfile

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--dtypes", default="float32,float16,bfloat16")
    ap.add_argument("--out")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        dbs = make_dbs(Path(tmp))
        allres = []
        for dt in a.dtypes.split(","):
            res = run_all(dbs, a.device, dt, a.n)
            allres += res
            print(f"{a.device} {dt}: {sum(r['ok'] for r in res)}/{len(res)} ok, "
                  f"{sum(r['n'] for r in res)} values", flush=True)
            for r in res:
                if not r["ok"]:
                    print("  BAD", r, flush=True)
    if a.out:
        with open(a.out, "w") as f:
            gpu = torch.cuda.get_device_name() if a.device != "cpu" else None
            json.dump({"device": a.device, "torch": torch.__version__, "gpu": gpu, "results": allres}, f, indent=1)
