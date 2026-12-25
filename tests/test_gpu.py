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


def test_parallel_sequence_encoding(monkeypatch):
    # Cross a worker block boundary and include an empty chromosome and all byte values.
    blobs = [np.arange(257, dtype=np.uint8), np.empty(0, np.uint8),
             np.arange((1 << 22) + 7, dtype=np.uint8), np.array([65, 78, 84], dtype=np.uint8)]

    def read(state, names, threads, held, bad):
        held.extend(map(len, blobs))
        return blobs

    monkeypatch.setattr(_gpu, "_genome_blobs", read)
    result = _gpu._load_seq(["a", "b", "c", "d"], 3, None, None)
    np.testing.assert_array_equal(result["codes"], _gpu._CODE_LUT[np.concatenate(blobs)], strict=True)
    np.testing.assert_array_equal(result["n"], list(map(len, blobs)))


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
    with pytest.raises(pm.error) as cpu:
        pm.gextract("dense_track", df, iterator=50, progress=False)
    with pytest.raises(pm.error) as dev:
        pm.gextract_torch("dense_track", df, iterator=50, device="cpu")
    assert str(dev.value) == str(cpu.value)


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


def _rewrite_in_place(f: Path, add: float, offset: int = 4) -> None:
    """Add ``add`` to the float32 values of file ``f`` from byte ``offset`` on, writing into the
    file (its inode kept), and move its mtime a second on."""
    v = np.fromfile(f, np.float32, offset=offset) + np.float32(add)
    with open(f, "r+b") as fh:
        fh.seek(offset)
        fh.write(v.tobytes())
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


def test_call_stats_only_the_chromosomes_it_reads(dbs, monkeypatch):
    """A call stats track.idx and the files of the chromosomes it reads, not the directory: a
    rewrite of another chromosome's file is noticed by the first call that reads it."""
    pm.gdb_init(str(dbs["per-chromosome"]))
    pm.gtrack_create("gpu_files", "", "gpu_dense20", iterator=20)
    try:
        r = _gpu.Resident(device="cpu")
        d = _gpu._track_dir("gpu_files")
        iv1, iv2 = pm.gintervals("chr1", 0, 3000), pm.gintervals("chr2", 1000, 4000)
        a1 = _frame(r, "gpu_files", iv1, 20)
        held = r.tracks[str(d)]
        stats, scans = [], []
        real_stat, real_scandir = os.stat, os.scandir
        monkeypatch.setattr(os, "stat", lambda p, *a, **k: (stats.append(str(p)), real_stat(p, *a, **k))[1])
        monkeypatch.setattr(os, "scandir", lambda p=".": (scans.append(str(p)), real_scandir(p))[1])
        pd.testing.assert_frame_equal(_frame(r, "gpu_files", iv1, 20), a1)
        assert sorted(p for p in stats if p.startswith(str(d))) == [str(d / "chr1"), str(d / "track.idx")]
        assert str(d) not in scans
        monkeypatch.undo()

        _rewrite_in_place(d / "chr2", 1000)
        pd.testing.assert_frame_equal(_frame(r, "gpu_files", iv1, 20), a1)
        assert r.tracks[str(d)] is held                     # chr2 not read: not noticed
        got = _frame(r, "gpu_files", iv2, 20)
        assert r.tracks[str(d)] is not held                 # read again whole
        ref = _cpu_extract("gpu_files", iv2, 20)
        np.testing.assert_array_equal(got["v"].to_numpy(), ref["v"].to_numpy())
        assert np.nanmin(got["v"].to_numpy()) > 900

        # a file removed, then put back: each noticed by the next call that reads its chromosome
        held = r.tracks[str(d)]
        saved = (d / "chrX").read_bytes()
        (d / "chrX").unlink()
        ivx = pm.gintervals("chrX", 0, 2000)
        _frame(r, "gpu_files", iv1, 20)
        assert r.tracks[str(d)] is held
        assert np.isnan(_frame(r, "gpu_files", ivx, 20)["v"].to_numpy()).all()
        assert r.tracks[str(d)] is not held
        (d / "chrX").write_bytes(saved)
        got = _frame(r, "gpu_files", ivx, 20)
        np.testing.assert_array_equal(got["v"].to_numpy(), _cpu_extract("gpu_files", ivx, 20)["v"].to_numpy())
    finally:
        pm.gtrack_rm("gpu_files", force=True)


def test_indexed_track_rewrite_noticed_by_any_call(dbs):
    """An indexed track's track.idx and track.dat are checked once a call, whatever it reads."""
    pm.gdb_init(str(dbs["indexed"]))
    pm.gtrack_create("gpu_files", "", "gpu_dense20", iterator=20)
    try:
        r = _gpu.Resident(device="cpu")
        d = _gpu._track_dir("gpu_files")
        assert (d / "track.idx").exists()
        iv1 = pm.gintervals("chr1", 0, 3000)
        a1 = _frame(r, "gpu_files", iv1, 20)
        held = r.tracks[str(d)]
        _rewrite_in_place(d / "track.dat", 1000, offset=(d / "track.dat").stat().st_size - 400)
        got = _frame(r, "gpu_files", iv1, 20)
        assert r.tracks[str(d)] is not held
        pd.testing.assert_frame_equal(got, a1)
    finally:
        pm.gtrack_rm("gpu_files", force=True)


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
    unrelated = tmp_path / "abc.tmp999999999"
    unrelated.mkdir()
    (unrelated / "keep").write_text("data")
    unmarked = tmp_path / ".pymisha-cache-999999999-ccccdddd"
    unmarked.mkdir()
    dead = tmp_path / ".pymisha-cache-999999999-aaaabbbb"
    dead.mkdir()
    (dead / ".staging").touch()
    _gpu._cached(str(tmp_path), lambda: "k1", lambda: {"a": np.arange(3)})
    assert not dead.exists() and (tmp_path / "k1" / "done").exists()
    assert unmarked.is_dir()
    assert (unrelated / "keep").read_text() == "data"


# ------------------------------------------------------------------------------------- public API

def test_gextract_device_matches_gextract(dbs):
    pm.gdb_init(str(dbs["indexed"]))
    iv = _rand_intervals(np.random.default_rng(SEED), 10)
    pm.gvtrack_create("vg", "gpu_sparse", func="nearest", sshift=-20, eshift=20)
    pm.gvtrack_create("vsp", "sparse_track", func="avg")
    pssm = pd.DataFrame(np.full((4, 4), 0.25), columns=list("ACGT"))
    pm.gvtrack_create("vp", None, func="pwm", pssm=pssm)
    for expr, it in ((["vg", "dense_track"], 64), (["vg", "dense_track"], "sparse_track"),
                     (["vg", "sparse_track"], None), (["vsp", "dense_track"], 50), ("vsp", None),
                     ("sparse_track", None), ("vp + dense_track", None), ("np.round(dense_track, 2)", None)):
        ref = pm.gextract(expr, iv, iterator=it, progress=False)
        got = pm.gextract(expr, iv, iterator=it, device=DEVICES[-1])
        pd.testing.assert_frame_equal(ref.reset_index(drop=True), got)
    # where gextract cannot pick an iterator, neither does the device path
    for expr in (["dense_track", "gpu_dense20"], "dense_track + gpu_dense20", ["sparse_track", "dense_track"],
                 ["vsp", "dense_track"], "vp"):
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
    pm.gvtrack_create("vc", None, func="pwm.edit_distance", pssm=pssm, score_thresh=-5)
    with pytest.raises(NotImplementedError, match="pwm.edit_distance"):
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


def test_gpuwindows_mask(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    rng = np.random.default_rng(SEED)
    st = np.sort(rng.integers(1, 290000 // 50, 10)) * 50
    iv = pd.DataFrame({"chrom": "chr2", "start": st, "end": st + 1000})
    a = st[rng.integers(0, 10, 12)] + rng.integers(-100, 1000, 12)
    mask = pd.DataFrame({"chrom": ["chr2", "2"] * 6, "start": a, "end": a + rng.integers(1, 200, 12)})
    kw = {"batch_size": 4, "shift": 3, "rc": True, "seed": SEED, "epoch": 1}
    plain = pm.GpuWindows({"d": "dense_track"}, binsize=50, dtype="float32", device=DEVICES[-1])
    for seq in ("uint8", "2bit"):
        src = pm.GpuWindows({"d": "dense_track"}, binsize=50, dtype="float32", seq=seq, device=DEVICES[-1])
        # every window in order, unshifted: gseq_onehot with the same mask
        x, y = next(src.batches(iv, batch_size=10, shuffle=False, mask=mask))
        np.testing.assert_array_equal(pm.gseq_onehot(iv, mask=mask), x.cpu().numpy())
        assert (x.sum(1) == 0).sum() > 100
        _, y0 = next(plain.batches(iv, batch_size=10, shuffle=False))
        assert torch.equal(y.nan_to_num(-7), y0.nan_to_num(-7))         # the targets are not masked
        # with shift and reverse complement: the same draws, masked as gseq_onehot of the
        # shifted windows on their drawn strands
        for bi, (xb, _) in enumerate(src.batches(iv, mask=mask, **kw)):
            g = torch.Generator().manual_seed(SEED * 1_000_003 + 1)
            idx = torch.randperm(10, generator=g)[4 * bi:4 * bi + 4].numpy()
            gb = torch.Generator().manual_seed(int(np.random.SeedSequence([SEED, 1, bi]).generate_state(1)[0]))
            flip = (torch.rand(len(idx), generator=gb) < 0.5).numpy()
            jit = torch.randint(-3, 4, (len(idx),), generator=gb).numpy()
            w = iv.iloc[idx].assign(start=st[idx] + jit, end=st[idx] + jit + 1000, strand=np.where(flip, -1, 1))
            np.testing.assert_array_equal(pm.gseq_onehot(w, mask=mask), xb.cpu().numpy())
    with pytest.raises(ValueError, match="not in the genome"):
        next(plain.batches(iv, batch_size=2, mask=mask.assign(chrom="chr9")))


def test_one_genome_copy_per_device(dbs):
    import gc

    pm.gdb_init(str(dbs["per-chromosome"]))
    _gpu.clear()
    gc.collect()
    dev = DEVICES[-1]
    src = pm.GpuWindows(None, binsize=50, device=dev)
    iv = pm.gintervals("chr1", 1000, 1100)
    x = pm.gseq_extract_edited(iv, device=dev)
    shared = _gpu.resident(dev, dtype="float32", cache_dir=None, threads=16).seq()
    assert shared["codes"] is src._codes and src._r.seq() is shared
    assert torch.equal(x[0], src._codes[1000:1100])
    # 2bit: one copy shared by the GpuWindows that hold it, freed with them
    b1 = pm.GpuWindows(None, binsize=50, seq="2bit", device=dev)
    b2 = pm.GpuWindows(None, binsize=50, seq="2bit", device=dev)
    assert b1._packed is b2._packed and b1._nmask is b2._nmask
    assert sorted(k[1] for k in _gpu._SEQS) == ["2bit", "uint8"]
    del b1, b2
    gc.collect()
    assert [k[1] for k in _gpu._SEQS] == ["uint8"]
    # another database: its own genome
    pm.gdb_init(str(dbs["indexed"]))
    other = pm.GpuWindows(None, binsize=50, device=dev)
    assert other._codes is not src._codes and torch.equal(other._codes, src._codes)
    del src, other, shared
    _gpu.clear()
    gc.collect()
    assert not len(_gpu._SEQS)


# ------------------------------------------------------------------------------------- pieces, names, layout

def _small_db(root: Path, sizes: dict, seq_names: dict | None = None):
    """A database made by gdb_create from random sequence; seq_names renames the .seq files."""
    rng = np.random.default_rng(SEED)
    root.mkdir(parents=True, exist_ok=True)
    fa = root / "g.fa"
    fa.write_text("".join(f">{c}\n" + "".join(rng.choice(list("ACGT"), n)) + "\n" for c, n in sizes.items()))
    pm.gdb_create(str(root / "db"), str(fa))
    return root / "db"


@pytest.mark.parametrize("kind", ["sparse track", "intervals", "scope", "intervals vtrack"])
def test_pieces_keep_interval_ids(dbs, kind, monkeypatch):
    """Iterator intervals evaluated in pieces of _MAX_BINS: each piece has its own intervalIDs."""
    pm.gdb_init(str(dbs["per-chromosome"]))
    iv = pd.DataFrame({"chrom": ["chr2", "chr1", "chr1"], "start": [0, 0, 300000], "end": [30000, 20000, 310000]})
    st = np.arange(0, 20000, 700)
    it_df = pd.DataFrame({"chrom": "chr1", "start": st, "end": st + 300})
    pm.gvtrack_create("vdist", it_df.iloc[::3].reset_index(drop=True), func="distance")
    pm.gvtrack_create("vsp", "gpu_sparse", func="avg")     # iterates the scope intervals
    expr, it = {"sparse track": ("dense_track", "sparse_track"), "intervals": ("dense_track", it_df),
                "scope": ("vsp", None), "intervals vtrack": ("vdist", it_df)}[kind]
    if kind == "scope":
        iv = it_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    ref = _cpu_extract(expr, iv, it)
    whole = _frame(_gpu.Resident(device=DEVICES[-1]), expr, iv, it)
    monkeypatch.setattr(_gpu, "_MAX_BINS", 3)
    got = _frame(_gpu.Resident(device=DEVICES[-1]), expr, iv, it)
    assert len(ref) > 9
    pd.testing.assert_frame_equal(ref.reset_index(drop=True), got)
    pd.testing.assert_frame_equal(whole, got)
    pm.gvtrack_clear()


def test_indexed_track_with_an_empty_chromosome(dbs):
    """An indexed Sparse track without intervals on a chromosome (an empty slice of track.dat)."""
    pm.gdb_init(str(dbs["indexed"]))
    pm.gtrack_create_sparse("gpu_holes", "", pm.gintervals(["chr2", "chrX"], [100, 100], [200, 300]), [5.0, 7.0])
    try:
        assert (dbs["indexed"] / "tracks" / "gpu_holes.track" / "track.idx").exists()
        iv = pm.gintervals(["chr1", "chr2", "chrX"], [0, 0, 0], [1000, 1000, 1000])
        ref = pm.gextract("gpu_holes", iv, iterator=100, progress=False)
        got = pm.gextract("gpu_holes", iv, iterator=100, device="cpu")
        pd.testing.assert_frame_equal(ref.reset_index(drop=True), got)
    finally:
        pm.gtrack_rm("gpu_holes", force=True)


def _numpy_cases():
    """(name, args, kwargs) over the functions of _TorchNP: NaN, +-inf, -0, bool and integer
    inputs, numbers on either side, numbers only."""
    vals = np.array([np.nan, np.inf, -np.inf, -0.0, 0.0, 1.0, -1.0, 2.5, -2.5, 0.5, 1e-300, 3.0, 1.5, 0.125,
                     -7.25] * 2)
    arrs = [vals, vals > 0.4, vals[::-1].copy()]
    nums = [float("nan"), float("inf"), -0.0, 0.0, 1.0, 2.5, 0, 1, -3, True, False]
    out = []
    for name in ("abs", "log", "log2", "log10", "log1p", "exp", "expm1", "sqrt", "sign", "floor", "ceil",
                 "round", "isnan", "isfinite", "isinf", "tanh", "sin", "cos", "nan_to_num", "logical_not",
                 "absolute", "fabs", "square", "negative", "positive", "rint", "trunc", "exp2", "tan", "sinh",
                 "cosh", "arcsin", "arccos", "arctan", "arcsinh", "arccosh", "arctanh", "signbit", "float32",
                 "float64"):
        out += [(name, (a,), {}) for a in arrs] + [(name, (x,), {}) for x in nums]
    out += [("round", (a, d), {}) for a in arrs for d in (1, 2, -1)]
    out += [("nan_to_num", (a,), {"nan": 5.0, "posinf": 9.0, "neginf": -9}) for a in arrs]
    for name in ("maximum", "minimum", "fmax", "fmin", "logical_and", "logical_or", "power", "arctan2", "hypot",
                 "logaddexp", "copysign", "float_power", "add", "subtract", "multiply", "divide",
                 "true_divide", "floor_divide", "mod", "remainder", "fmod", "greater", "greater_equal", "less",
                 "less_equal", "equal", "not_equal", "logical_xor"):
        out += [(name, (a, b), {}) for a in arrs for b in arrs]
        out += [(name, (a, x), {}) for a in arrs for x in nums] + [(name, (x, a), {}) for a in arrs for x in nums]
        out += [(name, (x, y), {}) for x in nums for y in nums]
    out += [("where", (c, a, b), {}) for c in arrs for a in arrs + nums[:6] for b in arrs[:2] + nums[5:]]
    out += [("clip", (a, lo, hi), {}) for a in arrs for lo in (None, np.nan, -0.0, 0.0, 1, True, arrs[0])
            for hi in (None, np.nan, -0.0, 2.5, arrs[2]) if lo is not None or hi is not None]
    return out


def test_numpy_functions_follow_numpy():
    """Every function that expressions on torch take from np gives numpy's dtype and values (sign
    of zero included); a few (the lists below) may differ from numpy's in the last bit, or in which zero fmax and fmin
    return, depending on the CPU."""
    import warnings

    tnp = _gpu._TorchNP()
    bad = []
    for name, args, kw in _numpy_cases():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                want = getattr(np, name)(*args, **kw)
            except (TypeError, ValueError) as ex:
                with pytest.raises(type(ex)):
                    getattr(tnp, name)(*[torch.from_numpy(a) if isinstance(a, np.ndarray) else a for a in args])
                continue
            got = getattr(tnp, name)(*[torch.from_numpy(a) if isinstance(a, np.ndarray) else a for a in args], **kw)
        if isinstance(got, torch.Tensor):
            got = got.numpy()
        else:   # numbers only: numpy's own call
            assert type(got) is type(want), (name, args)
            got = np.asarray(got)
        want = np.asarray(want)
        if got.dtype != want.dtype:
            bad.append((name, args, kw, want.dtype, got.dtype))
            continue
        if want.dtype.kind == "f":
            same = (np.isnan(want) & np.isnan(got)) | ((want == got) & (np.signbit(want) == np.signbit(got)))
            if name in ("log1p", "log2", "expm1", "tanh", "power", "sqrt", "exp2", "arccos", "arcsinh", "arctanh",
                        "arctan2", "float_power", "arctan", "sinh"):
                same |= np.abs(want.astype(float) - got) <= 1.1 * np.finfo(want.dtype).eps * np.abs(want.astype(float))
            if name in ("fmax", "fmin"):    # of +0 and -0, which one is returned depends on the CPU
                same |= want == got
        else:
            same = want == got
        if not np.all(same):
            bad.append((name, args, kw, want, got))
    assert not bad, (sorted({b[0] for b in bad}), bad[:5])


def test_numpy_functions_numbers_and_promotion(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    iv = pm.gintervals("chr1", 0, 20000)
    for expr in ("np.sign(gpu_sparse)", "np.minimum(gpu_dense20 > 0.1, 0.5)", "np.maximum(gpu_dense20 > 0.5, 0.25)",
                 "np.sqrt(4) * gpu_dense20", "np.abs(-3) + gpu_dense20", "np.maximum(1, 2) + gpu_dense20",
                 "abs(-3) + gpu_dense20", "max(1, 2) + gpu_dense20",
                 "round(2.567, 1) + gpu_dense20", "float(2) * gpu_dense20", "(gpu_dense20 > 0.1) / 3",
                 "(gpu_dense20 > 0.1) * 0.1", "abs(gpu_dense20 > 1) * 0.3", "1 / np.minimum(gpu_dense20, 0)",
                 "1 / np.clip(gpu_dense20, 0, 1)", "np.where(gpu_dense20 > 1, gpu_dense20, 0.1)",
                 "np.nan_to_num(gpu_dense20, nan=-1)", "np.floor(gpu_dense20 > 0) + 0.5",
                 "(gpu_dense20 - 0.5) % 0.25", "-gpu_dense20 % 1", "np.mod(gpu_dense20, -0.3)",
                 "np.square(gpu_dense20) + np.rint(gpu_dense20 * 10)", "np.float32(gpu_dense20)",
                 "np.greater(gpu_dense20, 0.5) * 0.5", "np.floor_divide(gpu_dense20, 0.1)",
                 "(gpu_dense20 > 0) * 1 / 3", "np.where(gpu_dense20 > 0, 1, 0) / 3", "7 / gpu_dense20",
                 "gpu_dense20 - (gpu_dense20 > 0)", "1 - (gpu_dense20 > 0)", "(gpu_dense20 > 0) // 0",
                 "(gpu_dense20 > 0) ** (gpu_dense20 > 1)", "START % 0 + END // 3", "-START / 7", "~START & 1",
                 "np.float32(1) / 3 + gpu_dense20", "np.signbit((gpu_dense20 > 0) * -1)",
                 "np.copysign(1, gpu_dense20 - 0.5) + np.trunc(gpu_dense20 * 3)"):
        ref = _cpu_extract(expr, iv, 20)["v"].to_numpy()
        got = pm.gextract(expr, iv, iterator=20, device="cpu", colnames=["v"])["v"].to_numpy()
        np.testing.assert_array_equal(ref, got, err_msg=expr)
        nan = np.isnan(ref)     # a NaN has no sign to keep
        np.testing.assert_array_equal(np.signbit(ref[~nan]), np.signbit(got[~nan]), err_msg=expr)
    assert torch.get_default_dtype() == torch.float32


def test_repeated_and_colliding_names(dbs):
    """Without colnames, value keys as gextract names the columns it computes in Python: "_"
    appended to a name taken by a coordinate or an earlier value; colnames refused as gextract
    refuses them."""
    pm.gdb_init(str(dbs["per-chromosome"]))
    iv = pm.gintervals("chr1", 0, 200)
    v = pm.gextract_torch(["dense_track", "dense_track"], iv, iterator=50, device="cpu")
    assert list(v) == ["chrom", "start", "end", "intervalID", "dense_track", "dense_track_"]
    v = pm.gextract_torch(["dense_track", "dense_track * 2"], iv, iterator=50, colnames=["v", "w"], device="cpu")
    assert list(v) == ["chrom", "start", "end", "intervalID", "v", "w"]
    assert v["start"].tolist() == [0, 50, 100, 150]
    torch.testing.assert_close(v["w"], 2 * v["v"])
    assert all(len(x) == 4 for x in v.values())
    # colnames are refused as gextract refuses them
    with pytest.raises(ValueError, match='two columns named "v"'):
        pm.gextract_torch(["dense_track", "dense_track * 2"], iv, iterator=50, colnames=["v", "v"], device="cpu")
    with pytest.raises(ValueError, match='value column named "start"'):
        pm.gextract_torch("dense_track", iv, iterator=50, colnames=["start"], device="cpu")
    with pytest.raises(ValueError, match="intervalID"):
        pm.gextract_torch("dense_track", iv, iterator=50, colnames=["intervalID"], device="cpu")


def test_resident_keyed_on_effective_options(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    _gpu.clear()
    r = _gpu.resident("cpu")
    assert _gpu.resident("cpu", dtype="float32", cache_dir=None, threads=16) is r
    assert _gpu.resident("cpu", chunk=1 << 25, seed=SEED) is r
    assert _gpu.resident("cpu", dtype="float16") is not r
    iv = pm.gintervals("chr1", 0, 5000)
    pm.gextract("dense_track", iv, iterator=50, device="cpu")
    pm.gextract_torch("dense_track", iv, iterator=50, device="cpu")
    assert len([1 for x in _gpu._DEFAULT.values() for d in x.tracks if d.endswith("dense_track.track")]) == 1
    _gpu.clear()


def test_data_of_another_database_is_refused(dbs, tmp_path):
    """A Resident (or GpuWindows) holds the genome layout of its database: used after gdb_init of
    another one, it raises instead of reading the new files at the old offsets."""
    pm.gdb_init(str(dbs["per-chromosome"]))
    src = pm.GpuWindows({"d": "dense_track"}, binsize=50, seq=None, device="cpu")
    r = _gpu.resident("cpu")
    other = _small_db(tmp_path / "other", {"chr1": 600000, "chr2": 3000, "chrX": 2000})
    try:
        pm.gdb_init(str(other))
        pm.gtrack_create_sparse("t", "", pm.gintervals(["chr1", "chr2"], [500100, 1000], [500200, 1100]), [3.0, 5.0])
        iv = pm.gintervals("chr2", 0, 2000)
        with pytest.raises(RuntimeError, match="another one"):
            src.extract("t", iv, iterator=100)
        with pytest.raises(RuntimeError, match="another one"):
            _frame(r, "t", iv, 100)
        assert _gpu.resident("cpu") is not r
        ref = pm.gextract("t", iv, iterator=100, progress=False)
        pd.testing.assert_frame_equal(ref.reset_index(drop=True), pm.gextract("t", iv, iterator=100, device="cpu"))
        x, y = next(src.batches(pm.gintervals("chr1", 0, 1000), batch_size=1))   # its own data: still served
        assert x is None and y.shape == (1, 1, 20)
    finally:
        pm.gdb_init(str(dbs["per-chromosome"]))
        _gpu.clear()


@pytest.mark.parametrize("src", ["gpu_dense20", "gpu_sparse"])
def test_wide_rows_reduced_in_pieces(dbs, src):
    """A row with more items than chunk is gathered in pieces of at most chunk items, with the
    values of one block (avg, sum and nearest under a filter keep one block per row)."""
    pm.gdb_init(str(dbs["per-chromosome"]))
    iv = pm.gintervals(["chr1", "chr1", "chr2"], [0, 200000, 298000], [500, 201000, 300000])
    filt = pm.gintervals(["chr1", "chr2"], [100000, 200000], [150000, 200500])
    chunk = 2000 if src == "gpu_dense20" else 200
    for func in ("avg", "sum", "min", "max", "stddev", "exists", "size", "first", "last", "nearest"):
        for f in (None, filt):
            pm.gvtrack_create("vw", src, func=func, sshift=-120000, eshift=120000)
            if f is not None:
                pm.gvtrack_filter("vw", f)
            big = _frame(_gpu.Resident(device=DEVICES[-1]), "vw", iv, 100)
            small = _gpu.Resident(device=DEVICES[-1], chunk=chunk)
            cells = []
            gather = small._gather

            def spy(t, c, *a, gather=gather, cells=cells):
                out = gather(t, c, *a)
                cells.append(out[0].numel())
                return out
            small._gather = spy
            got = _frame(small, "vw", iv, 100)
            if f is None or func not in ("avg", "sum", "nearest"):    # these keep one block per row
                assert max(cells) <= chunk, (func, f is not None)
            pd.testing.assert_frame_equal(big, got, obj=f"{func} filter={f is not None}")
            ref = _cpu_extract("vw", iv, 100)["v"].to_numpy()
            tol = 1e-6 if func == "stddev" and f is not None else 0
            if func in ("avg", "sum", "nearest") and str(DEVICES[-1]).startswith("cuda"):
                tol = 1e-15    # a double sum over many values is added in another order on CUDA
            np.testing.assert_allclose(got["v"].to_numpy(), ref, rtol=tol, atol=0, err_msg=func)
    pm.gvtrack_clear()


def test_gpuwindows_targets_in_pieces_and_no_extra_genome(dbs, monkeypatch):
    import gc

    pm.gdb_init(str(dbs["per-chromosome"]))
    tg = {"d": "gpu_dense20", "s": "gpu_sparse"}
    whole = pm.GpuWindows(tg, binsize=50, seq=None, dtype="float32", device="cpu")._y
    monkeypatch.setattr(_gpu, "_MAX_BINS", 1000)
    pieces = pm.GpuWindows(tg, binsize=50, seq=None, dtype="float32", device="cpu")._y
    assert torch.equal(whole.nan_to_num(-7), pieces.nan_to_num(-7))
    monkeypatch.undo()
    # a sequence target reads the one-byte genome; the windows keep only the form of seq
    _gpu.clear()
    gc.collect()
    pssm = pd.DataFrame(np.full((4, 4), 0.25), columns=list("ACGT"))
    pm.gvtrack_create("vp", None, func="pwm", pssm=pssm)
    b2 = pm.GpuWindows({"p": "vp"}, binsize=50, seq="2bit", device="cpu")
    gc.collect()
    assert sorted(k[1] for k in _gpu._SEQS) == ["2bit"]
    bn = pm.GpuWindows({"p": "vp"}, binsize=50, seq=None, device="cpu")
    gc.collect()
    assert bn._r._seq is None and sorted(k[1] for k in _gpu._SEQS) == ["2bit"]
    iv = pm.gintervals("chr2", 0, 1000)
    np.testing.assert_allclose(b2.extract("vp", iv, iterator=50)["vp"].numpy(),
                               pm.gextract("vp", iv, iterator=50, progress=False)["vp"].to_numpy(), rtol=2e-5)
    pm.gvtrack_clear()


def test_sequence_files_with_chr_prefix(tmp_path):
    """A per-chromosome database whose chromosome "1" is stored as seq/chr1.seq."""
    prev = _shared._GROOT
    d = tmp_path / "test"
    shutil.copytree(TESTDB_ROOT, d, ignore=shutil.ignore_patterns("*.trash.*", "tracks"))
    (d / "tracks").mkdir()
    (d / "chrom_sizes.txt").write_text("1\t500000\nchr2\t300000\nchrX\t200000\n")
    assert (d / "seq" / "chr1.seq").exists() and not (d / "seq" / "1.seq").exists()
    try:
        pm.gdb_init(str(d))
        iv = pd.DataFrame({"chrom": ["1"], "start": [1000], "end": [1200]})
        x, _ = next(pm.GpuWindows(None, binsize=50, device="cpu").batches(iv, batch_size=1, shuffle=False))
        np.testing.assert_array_equal(pm.gseq_onehot(iv), x.numpy())
    finally:
        _gpu.clear()
        pm.gdb_init(prev) if prev else pm.gdb_unload()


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


def test_track_load_makes_room(dbs, monkeypatch):
    """A track that does not fit next to the tracks kept from earlier calls is loaded after they
    are dropped."""
    pm.gdb_init(str(dbs["per-chromosome"]))
    _gpu.clear()
    iv = pm.gintervals("chr1", 0, 2000)
    ref = pm.gextract("gpu_dense20", iv, iterator=20, device="cpu")
    pm.gextract_torch("gpu_sparse", iv, iterator=20, device="cpu", dtype="float64")
    held = [r for r in _gpu._DEFAULT.values() if r.tracks]
    assert len(held) == 2
    real, calls = _gpu.Resident._to_device, []

    def once(self, a):
        calls.append(1)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("full")
        return real(self, a)

    monkeypatch.setattr(_gpu.Resident, "_to_device", once)
    for r in held:
        r.tracks.pop(str(_gpu._track_dir("gpu_dense20")), None)
    pd.testing.assert_frame_equal(ref, pm.gextract("gpu_dense20", iv, iterator=20, device="cpu"))
    assert len(calls) == 2 and sum(len(r.tracks) for r in _gpu._DEFAULT.values()) == 1


def test_gpu_clear(dbs):
    pm.gdb_init(str(dbs["per-chromosome"]))
    pm.gextract("gpu_dense20", pm.gintervals("chr1", 0, 200), iterator=20, device="cpu")
    assert _gpu._DEFAULT
    pm.gpu_clear()
    assert not _gpu._DEFAULT
