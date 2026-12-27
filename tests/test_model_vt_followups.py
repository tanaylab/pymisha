"""Model virtual tracks: the geometry probe cached per model, odd bin counts, one-column
function sources, heads with one value per window, heads= to score, gtrack_create and gscreen in pieces
under MAX_BINS."""
import gc
import shutil
import weakref

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _model_vt

_SCOPE = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [1000, 290013], "end": [6000, 300000]})


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("mvf") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


class _Counting(ProbedGcModel):
    """GcModel that counts the geometry probes: one all-N window."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.probes = 0

    def score(self, codes):
        codes = np.asarray(codes)
        if codes.shape == (1, self.seq_len) and (codes == 4).all():
            self.probes += 1
        return super().score(codes)


def _gc(chrom, start, end):
    """G/C count of each interval."""
    seqs = pm.gseq_extract(pd.DataFrame({"chrom": chrom, "start": start, "end": end}))
    return np.array([sum(b in "GCgc" for b in s) for s in seqs], dtype=float)


def test_geometry_probed_once_per_model():
    m = _Counting(2048, 32, 32)
    pm.gvtrack_create("m", m, head="gc")
    first = pm.gextract("m", _SCOPE, iterator=32)
    second = pm.gextract("m", _SCOPE, iterator=32)
    assert m.probes == 1
    pd.testing.assert_frame_equal(first, second)


def test_geometry_reprobed_when_track_names_change():
    m = _Counting(2048, 32, 32, heads=("gc",))
    pm.gvtrack_create("m", m)
    pm.gextract("m", _SCOPE, iterator=32)
    assert m.probes == 1
    m.track_names = ["gc", "idx"]
    pm.gvtrack_create("idx", m, head="idx")
    df = pm.gextract("idx", _SCOPE, iterator=32)
    assert m.probes == 2
    one = (df["chrom"] == "chr1").to_numpy()     # chr2's last span is cut
    np.testing.assert_array_equal(df["idx"].to_numpy()[one], df["start"].to_numpy()[one] // 32 % 32)
    m.seq_len = 2050
    pm.gextract("idx", _SCOPE, iterator=32)
    assert m.probes == 3


def test_geometry_cache_does_not_keep_the_model():
    m = GcModel(40, 3, 10)
    _model_vt.model_geometry(m, "vt")
    ref = weakref.ref(m)
    del m
    gc.collect()
    assert ref() is None


def test_model_geometry_unhashable_model():
    class Unhashable(ProbedGcModel):
        __hash__ = None     # type: ignore[assignment]

        def __eq__(self, other):
            return True

    m = Unhashable(40, 3, 10)
    assert _model_vt.model_geometry(m, "vt") == (40, 10, 3, 30)
    assert _model_vt.model_geometry(m, "vt") == (40, 10, 3, 30) and m.calls == 1


def test_model_geometry_no_weakref_probed_each_time():
    class Slotted:
        __slots__ = ("seq_len", "bin_size", "track_names", "calls")

        def __init__(self):
            self.seq_len, self.bin_size, self.track_names, self.calls = 40, 10, ["a"], 0

        def score(self, codes):
            self.calls += 1
            return np.zeros((len(codes), 3, 1))

    m = Slotted()
    with pytest.raises(TypeError):
        weakref.ref(m)
    for _ in range(2):
        assert _model_vt.model_geometry(m, "vt") == (40, 10, 3, 30)
    assert m.calls == 2


@pytest.mark.parametrize("seq_len", [40, 41])
@pytest.mark.parametrize("bin_size", [10, 9])
def test_odd_bins_middle_bin_centred(seq_len, bin_size):
    m = GcModel(seq_len, 3, bin_size)
    pm.gvtrack_create("gc", m, head="gc")
    pm.gvtrack_create("idx", m, head="idx")
    rng = np.random.default_rng(60427)
    start = np.sort(rng.choice(np.arange(100, 100000, 200), 20, replace=False))
    pts = pd.DataFrame({"chrom": "chr1", "start": start, "end": start + 1})
    df = pm.gextract(["gc", "idx"], pts, iterator=pts)
    np.testing.assert_array_equal(df["idx"].to_numpy(), np.ones(len(pts)))
    # the middle bin starts at centre - bin_size // 2
    lo = start - bin_size // 2
    np.testing.assert_array_equal(df["gc"].to_numpy(), _gc("chr1", lo, lo + bin_size))
    # a frame of 3 bins centred on lo's bin, longer than the stride: 3 windows, the frame's
    # bins are exactly its bases
    pm.gvtrack_create("s", m, func="sum", head="gc", stride=bin_size)
    iv = pd.DataFrame({"chrom": "chr1", "start": lo - bin_size, "end": lo + 2 * bin_size})
    np.testing.assert_array_equal(pm.gextract("s", iv, iterator=iv)["s"].to_numpy(),
                                  _gc("chr1", lo - bin_size, lo + 2 * bin_size))
    # a fixed-bin scan: the grid from the chromosome origin, with every stride
    for stride in (None, bin_size, 2 * bin_size):
        pm.gvtrack_create("g", m, head="gc", stride=stride)
        pm.gvtrack_create("i", m, head="idx", stride=stride)
        grid = pm.gextract(["g", "i"], _SCOPE, iterator=bin_size)
        full = grid["end"] - grid["start"] == bin_size
        s = grid["start"].to_numpy()[full]
        np.testing.assert_array_equal(grid["g"].to_numpy()[full],
                                      _gc(grid["chrom"].to_numpy()[full], s, s + bin_size))
        if stride is None:      # each bin predicted once, at its place in its span
            idx = grid["i"].to_numpy()[full]
            cut = s >= 300000 // bin_size * bin_size - 3 * bin_size     # chr2's last, cut span
            np.testing.assert_array_equal(idx[~cut], s[~cut] // bin_size % 3)


def test_odd_bins_cut_last_span():
    # chr2 is 300000 bp: with 3 bins of 7 bp the last span is cut and its window re-centred;
    # its bins still read their own bases
    m = GcModel(40, 3, 7)
    pm.gvtrack_create("g", m, head="gc")
    for end in (299999, 300000):
        iv = pd.DataFrame({"chrom": ["chr2"], "start": [299900], "end": [end]})
        df = pm.gextract("g", iv, iterator=7)
        full = (df["end"] - df["start"] == 7).to_numpy() & (df["end"] <= 300000 // 7 * 7).to_numpy()
        s = df["start"].to_numpy()[full]
        np.testing.assert_array_equal(df["g"].to_numpy()[full], _gc("chr2", s, s + 7))


def test_function_source_one_column():
    iv = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [100, 5000, 0], "end": [400, 5003, 1000]})
    values = np.array([3.5, -1.0, 7.25])
    as_df = pd.DataFrame({"chrom": iv["chrom"], "start": iv["start"], "end": iv["end"], "v": values})
    pm.gvtrack_create("ref", as_df)
    want = pm.gextract("ref", iv, iterator=iv)["ref"].to_numpy()
    forms = {
        "array": lambda d: values[: len(d)],
        "series": lambda d: pd.Series(values[: len(d)], index=np.arange(len(d))[::-1]),
        "frame": lambda d: pd.DataFrame({"x": values[: len(d)]}),
    }
    for name, f in forms.items():
        pm.gvtrack_create(name, f)
        np.testing.assert_array_equal(pm.gextract(name, iv, iterator=iv)[name].to_numpy(), want)
    pm.gvtrack_create("two", lambda d: pd.DataFrame({"x": values[: len(d)], "y": values[: len(d)]}))
    with pytest.raises(ValueError, match="two.*one value per interval"):
        pm.gextract("two", iv, iterator=iv)


@pytest.mark.parametrize("it", ["frames", 9, 20])
def test_odd_bins_device_equals_cpu(it):
    pytest.importorskip("torch")
    m = GcModel(41, 3, 9)
    pm.gvtrack_create("gc", m, head="gc", sshift=-13, eshift=11)
    pm.gvtrack_create("idx", m, head="idx", stride=9)
    frames = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [1000, 3000, 299950],
                           "end": [1001, 3100, 300000]})
    scope, iterator = (frames, frames) if it == "frames" else (_SCOPE, it)
    host = pm.gextract(["gc", "idx"], scope, iterator=iterator)
    dev = pm.gextract(["gc", "idx"], scope, iterator=iterator, device="cpu")
    pd.testing.assert_frame_equal(host, dev, check_dtype=False)


class _DictModel(ProbedGcModel):
    """GcModel returning a dict: ``gc`` and ``idx`` as (n, bins), ``tot`` (n,) the G/C count of
    the window's whole output span. ``asked`` records the ``heads`` given to each call (None
    when not given); ``kw`` picks how score takes them: "named", "kwargs" or None."""

    def __init__(self, seq_len, bins, bin_size, heads=("gc", "tot"), kw="named", every=False):
        super().__init__(seq_len, bins, bin_size, heads=heads)
        self.asked = []
        self.every = every      # return every head, whatever was asked
        if kw == "named":
            self.score = self._named
        elif kw == "kwargs":
            self.score = self._kwargs
        else:
            self.score = self._plain

    def _dict(self, codes, heads):
        self.asked.append(None if heads is None else list(heads))
        names = self.track_names
        base = GcModel(self.seq_len, self.n_bins, self.bin_size, heads=("gc", "idx"))
        arr = base.score(codes)
        self.calls += 1
        self.windows += len(arr)
        d = {"gc": arr[:, :, 0], "idx": arr[:, :, 1], "tot": arr[:, :, 0].sum(axis=1)}
        want = names if heads is None or self.every else heads
        return {h: d[h] for h in want}

    def _named(self, codes, heads=None):
        return self._dict(codes, heads)

    def _kwargs(self, codes, **kw):
        return self._dict(codes, kw.get("heads"))

    def _plain(self, codes):
        return self._dict(codes, None)


def test_one_value_head_shares_forward_pass():
    m = _DictModel(2048, 32, 32)
    pm.gvtrack_create("gc", m, head="gc")
    pm.gvtrack_create("tot", m, head="tot")
    chr1 = _SCOPE.iloc[:1]
    df = pm.gextract(["gc", "tot"], chr1, iterator=32)
    windows = m.windows - 1     # less the geometry probe
    assert m.calls - 1 == -(-windows // 64)
    s = df["start"].to_numpy()
    b = s // 32 * 32            # the grid bin of each row (the first row is a partial bin)
    np.testing.assert_array_equal(df["gc"].to_numpy(), _gc("chr1", b, b + 32))
    w0 = s // 1024 * 1024       # the window owning each bin (stride = span = 1024)
    np.testing.assert_array_equal(df["tot"].to_numpy(), _gc("chr1", w0, w0 + 1024))
    # reading the profile head only runs the model as often
    m2 = _DictModel(2048, 32, 32)
    pm.gvtrack_create("gc2", m2, head="gc")
    pd.testing.assert_series_equal(pm.gextract("gc2", chr1, iterator=32)["gc2"], df["gc"],
                                   check_names=False)
    assert m2.calls == m.calls


def test_all_one_value_heads_one_bin():
    m = _DictModel(100, 7, 10, heads=("tot",), kw=None)
    assert _model_vt.model_geometry(m, "t") == (100, 10, 1, 10)
    pm.gvtrack_create("t", m)
    df = pm.gextract("t", _SCOPE.iloc[:1], iterator=10)
    s = df["start"].to_numpy()
    # one bin of 10 bp, the window's 7 central bins' G/C count
    np.testing.assert_array_equal(df["t"].to_numpy(), _gc("chr1", s - 30, s + 40))


def test_heads_keyword_passed():
    m = _DictModel(2048, 32, 32, heads=("gc", "idx", "tot"))
    pm.gvtrack_create("t", m, head="tot")
    pm.gvtrack_create("g", m, head="gc")
    pm.gextract("t + g", _SCOPE, iterator=32)
    assert m.asked[0] == ["gc", "idx", "tot"]       # the geometry probe asks for all
    assert len(m.asked) > 1 and all(h == ["gc", "tot"] for h in m.asked[1:])
    # overlapping frames: the Python path asks the same
    m.asked.clear()
    iv = pd.DataFrame({"chrom": "chr1", "start": [1000, 1500], "end": [2000, 2500]})
    pm.gextract(["t", "g"], iv, iterator=iv)
    assert m.asked and all(h == ["gc", "tot"] for h in m.asked)


def test_heads_keyword_absent_unchanged():
    plain = _DictModel(2048, 32, 32, heads=("gc", "idx", "tot"), kw=None)
    named = _DictModel(2048, 32, 32, heads=("gc", "idx", "tot"))
    arr = GcModel(2048, 32, 32)
    pm.gvtrack_create("p", plain, head="idx")
    pm.gvtrack_create("n", named, head="idx")
    pm.gvtrack_create("a", arr, head="idx")
    pm.gvtrack_create("pg", plain, head="gc")
    pm.gvtrack_create("ag", arr, head="gc")
    df = pm.gextract(["p", "n", "a", "pg", "ag"], _SCOPE, iterator=32)
    assert all(h is None for h in plain.asked)
    np.testing.assert_array_equal(df["p"], df["a"])
    np.testing.assert_array_equal(df["n"], df["a"])
    np.testing.assert_array_equal(df["pg"], df["ag"])


def test_heads_kwargs_only_not_passed():
    # **kwargs alone does not take heads: score gets none and may return every head
    class Wrapped(GcModel):
        def score(self, codes, **kwargs):
            assert "heads" not in kwargs
            return super().score(codes)

    pm.gvtrack_create("w", Wrapped(2048, 32, 32), head="idx")
    pm.gvtrack_create("a", GcModel(2048, 32, 32), head="idx")
    df = pm.gextract(["w", "a"], _SCOPE, iterator=32)
    np.testing.assert_array_equal(df["w"], df["a"])
    m = _DictModel(2048, 32, 32, heads=("gc", "idx", "tot"), kw="kwargs")
    pm.gvtrack_create("k", m, head="tot")
    pm.gextract("k", _SCOPE, iterator=32)
    assert m.asked and all(h is None for h in m.asked)


def test_heads_asked_but_all_returned_error():
    class AllHeads(GcModel):
        def score(self, codes, heads=None):
            return super().score(codes)

    pm.gvtrack_create("m", AllHeads(2048, 32, 32), head="gc")
    with pytest.raises(ValueError, match=r"Virtual track m:.*\(\d+, 32, 2\).*\(\d+, 32, 1\).*heads"):
        pm.gextract("m", _SCOPE, iterator=32)
    m = _DictModel(2048, 32, 32, every=True)        # extra keys in a dict are ignored
    pm.gvtrack_create("d", m, head="gc")
    pm.gvtrack_create("e", GcModel(2048, 32, 32), head="gc")
    df = pm.gextract(["d", "e"], _SCOPE, iterator=32)
    np.testing.assert_array_equal(df["d"], df["e"])


def test_dict_missing_head_error():
    class Missing(_DictModel):
        def _dict(self, codes, heads):
            d = super()._dict(codes, heads)
            if len(codes) > 1:
                d.pop("tot", None)
            return d

    pm.gvtrack_create("mt", Missing(2048, 32, 32), head="tot")
    with pytest.raises(ValueError, match="Virtual track mt:.*tot"):
        pm.gextract("mt", _SCOPE, iterator=32)

    class BadShape(_DictModel):
        def _dict(self, codes, heads):
            d = super()._dict(codes, heads)
            d["tot"] = np.zeros((len(codes), 3))
            return d

    pm.gvtrack_create("bs", BadShape(2048, 32, 32), head="gc")
    with pytest.raises(ValueError, match="Virtual track bs:.*head tot.*\\(1, 3\\)"):
        pm.gextract("bs", _SCOPE, iterator=32)

    class NoShape(_DictModel):
        def _dict(self, codes, heads):
            d = super()._dict(codes, heads)
            d["tot"] = list(d["tot"])
            return d

    pm.gvtrack_create("ns", NoShape(2048, 32, 32), head="tot")
    with pytest.raises(ValueError, match="Virtual track ns:.*head tot as list"):
        pm.gextract("ns", _SCOPE, iterator=32)


@pytest.mark.parametrize("it", ["frames", 32])
def test_device_one_value_head_matches_cpu(it):
    torch = pytest.importorskip("torch")

    class Torch(_DictModel):
        def _dict(self, codes, heads):
            return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in super()._dict(codes, heads).items()}

    m = Torch(2048, 32, 32)
    pm.gvtrack_create("gc", m, head="gc")
    pm.gvtrack_create("tot", m, head="tot", func="max")
    frames = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [1000, 3000, 299950],
                           "end": [1001, 5100, 300000]})
    scope, iterator = (frames, frames) if it == "frames" else (_SCOPE, it)
    host = pm.gextract(["gc", "tot"], scope, iterator=iterator)
    dev = pm.gextract(["gc", "tot"], scope, iterator=iterator, device="cpu")
    pd.testing.assert_frame_equal(host, dev, check_dtype=False)
    assert host["tot"].notna().all()


def _saturation(chrom, start, end):
    """chrom, start, ref, alt: every alternative base at every A/C/G/T base of [start, end)."""
    seq = pm.gseq_extract(pd.DataFrame({"chrom": [chrom], "start": [start], "end": [end]}))[0].upper()
    rows = [(chrom, start + i, b, a) for i, b in enumerate(seq) if b in "ACGT" for a in "ACGT" if a != b]
    return pd.DataFrame(rows, columns=["chrom", "start", "ref", "alt"])


class _GFunction:
    """f(rows): the row's start; f(rows, variants=df): plus 1 where the substitution's alt is G.
    Keeps the variants tables it got."""

    def __init__(self):
        self.got = []

    def __call__(self, rows, variants=None):
        out = rows["start"].to_numpy(dtype=float)
        if variants is None:
            return out
        assert list(variants.columns) == ["chrom", "start", "ref", "alt"]
        assert variants.index.equals(rows.index)
        assert (variants["chrom"].to_numpy() == rows["chrom"].to_numpy()).all()
        self.got.append(variants.copy())
        return out + (variants["alt"] == "G").to_numpy()


def test_function_source_variants():
    f = _GFunction()
    pm.gvtrack_create("f", f, sshift=-2, eshift=1)
    iv = pm.gintervals("chr1", 10000, 10010)
    res = pm.gextract_variants("f", iv, iterator=5)
    # saturation: the bases of each row after the shifts, [start - 2, end + 1)
    for (s, e), grp in res.groupby(["start", "end"]):
        want = _saturation("chr1", s - 2, e + 1)
        np.testing.assert_array_equal(grp["pos"], want["start"])
        np.testing.assert_array_equal(grp["alt"], want["alt"])
    np.testing.assert_array_equal(res["f.ref"], res["start"] - 2)
    np.testing.assert_array_equal(res["f.alt"] - res["f.ref"], (res["alt"] == "G").astype(float))
    got = pd.concat(f.got)
    assert sorted(zip(got["start"], got["alt"], strict=True)) == sorted(zip(res["pos"], res["alt"], strict=True))
    # a variants table: only the substitutions inside a row after the shifts pair with it
    v = _saturation("chr1", 9990, 10020).iloc[::5].reset_index(drop=True)
    res = pm.gextract_variants("f", iv, variants=v, iterator=5)
    assert len(res)
    assert ((res["pos"] >= res["start"] - 2) & (res["pos"] < res["end"] + 1)).all()
    inside = [(p, a) for p, a in zip(v["start"], v["alt"], strict=True) if 9998 <= p < 10011]
    assert sorted(zip(res["pos"], res["alt"], strict=True)) == sorted(
        [(p, a) for p, a in inside for s in (10000, 10005) if s - 2 <= p < s + 6])
    np.testing.assert_array_equal(res["f.alt"] - res["f.ref"], (res["alt"] == "G").astype(float))


def test_function_source_without_variants_kw_refused():
    iv = pm.gintervals("chr1", 10000, 10010)
    funcs = {
        "plain": lambda d: np.zeros(len(d)),
        "kw": lambda d, **kw: np.zeros(len(d)),
        "nodefault": lambda d, variants: np.zeros(len(d)),
    }
    for name, f in funcs.items():
        pm.gvtrack_create(name, f)
        with pytest.raises(ValueError, match=rf"{name}: .*parameter named variants"):
            pm.gextract_variants(name, iv, iterator=5)


def test_model_saturation_rows():
    pm.gvtrack_create("gc", GcModel(2048, 32, 32), head="gc")
    iv = pm.gintervals("chr1", 10020, 10024)
    assert "N" not in pm.gseq_extract(iv)[0].upper()
    res = pm.gextract_variants("gc", iv, iterator=iv)
    assert len(res) == 12
    assert ((res["pos"] >= 10020) & (res["pos"] < 10024)).all()
    assert res["gc.ref"].nunique() == 1
    table = res[["chrom", "pos", "ref", "alt"]].rename(columns={"pos": "start"})
    explicit = pm.gextract_variants("gc", iv, variants=table, iterator=iv)
    pd.testing.assert_frame_equal(res, explicit)
    # the shifts widen the bases scored; the chromosome end cuts them
    pm.gvtrack_create("gc2", GcModel(2048, 32, 32), head="gc", sshift=-2, eshift=3)
    res = pm.gextract_variants("gc2", iv, iterator=iv)
    np.testing.assert_array_equal(res["pos"], _saturation("chr1", 10018, 10027)["start"])
    end = int(pm.gintervals_all().set_index("chrom").loc["chr2", "end"])
    tail = pm.gintervals("chr2", end - 3, end)
    res = pm.gextract_variants("gc2", tail, iterator=tail)
    np.testing.assert_array_equal(res["pos"], _saturation("chr2", end - 5, end)["start"])


def test_model_saturation_with_pwm_keeps_pwm_reach():
    pssm = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]])
    pm.gvtrack_create("p", None, "pwm.max", pssm=pssm, bidirect=False, extend=True, prior=0.01)
    pm.gvtrack_create("gc", GcModel(2048, 32, 32), head="gc", sshift=-32, eshift=31)
    iv = pm.gintervals("chr1", 30000, 30004)
    alone = pm.gextract_variants("p", iv, iterator=1)
    res = pm.gextract_variants("p + gc", iv, iterator=1)
    cols = ["chrom", "start", "end", "pos", "ref", "alt", "intervalID"]
    pd.testing.assert_frame_equal(res[cols], alone[cols])
    gc_ref = res["p + gc.ref"] - alone["p.ref"]
    assert (gc_ref > 0).all()


def test_model_and_function_saturation():
    f = _GFunction()
    pm.gvtrack_create("gc", GcModel(2048, 32, 32), head="gc", sshift=-1, eshift=2)
    pm.gvtrack_create("f", f, sshift=-5, eshift=5)
    iv = pm.gintervals("chr1", 10020, 10024)
    model = pm.gextract_variants("gc", iv, iterator=iv)
    res = pm.gextract_variants("gc + f", iv, iterator=iv)
    # the model's shifted row decides the pairs; the function's wider shifts do not widen them
    np.testing.assert_array_equal(res["pos"], _saturation("chr1", 10019, 10026)["start"])
    np.testing.assert_array_equal(res["pos"], model["pos"])
    np.testing.assert_array_equal(res["gc + f.ref"], model["gc.ref"] + 10015)
    np.testing.assert_array_equal(res["gc + f.alt"] - model["gc.alt"] - 10015, (res["alt"] == "G").astype(float))
    got = pd.concat(f.got)
    assert sorted(zip(got["start"], got["alt"], strict=True)) == sorted(zip(res["pos"], res["alt"], strict=True))


# --------------------------------------------------------------------------- pieces under MAX_BINS

def _count_pieces(monkeypatch, cap):
    """MAX_BINS lowered to cap; returns the list of piece counts of the queries run in pieces."""
    monkeypatch.setattr(_model_vt, "MAX_BINS", cap)
    seen = []
    real = _model_vt.scope_pieces

    def spy(*a, **kw):
        res = real(*a, **kw)
        if res is not None:
            seen.append(len(res[0]))
        return res

    monkeypatch.setattr(_model_vt, "scope_pieces", spy)
    return seen


def _track_files(track):
    from pathlib import Path

    d = Path(pm._pymisha.pm_track_path(track))
    return {f.name: f.read_bytes() for f in sorted(d.iterdir()) if not f.name.startswith(".")}


def _rm(*tracks):
    for t in tracks:
        if pm.gtrack_exists(t):
            pm.gtrack_rm(t, force=True)


def _frames():
    """Intervals 1 to 300 bp long, at least 100 bp apart (no overlap after the shifts)."""
    rng = np.random.default_rng(60427)
    parts = []
    for chrom in ("chr1", "chr2", "chrX"):
        start = np.cumsum(rng.integers(400, 1000, 150))
        parts.append(pd.DataFrame({"chrom": chrom, "start": start, "end": start + rng.integers(1, 300, 150)}))
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("iterator", [100, "frames"])
def test_gtrack_create_model_in_pieces(monkeypatch, iterator):
    # overlapping windows (stride < span), shifts and an iterator off the model's bins: values
    # that depend on which window a bin is read from
    it = _frames() if iterator == "frames" else iterator
    pm.gvtrack_create("m", GcModel(1024, 16, 32, stride=64), head="idx", sshift=-40, eshift=40)
    try:
        pm.gtrack_create("whole", "", "m", iterator=it)
        seen = _count_pieces(monkeypatch, 300)
        pm.gtrack_create("pieces", "desc", "m", iterator=it)
        assert len(seen) == 1 and seen[0] > 10
        assert _track_files("pieces") == _track_files("whole")
        assert pm.gtrack_info("pieces")["type"] == pm.gtrack_info("whole")["type"]
        assert pm.gtrack_attr_get("pieces", "description") == "desc"
        assert "gtrack.create" in pm.gtrack_attr_get("pieces", "created.by")
        monkeypatch.undo()
        scope = it if iterator == "frames" else None
        got = pm.gextract("pieces", scope, iterator=it)
        want = pm.gextract("m", scope, iterator=it)
        np.testing.assert_allclose(got["pieces"].to_numpy(), want["m"].to_numpy().astype(np.float32),
                                   equal_nan=True)
        with pytest.raises(Exception, match="exists"):
            pm.gtrack_create("pieces", "", "m", iterator=it)
    finally:
        _rm("whole", "pieces")


def test_gtrack_create_function_in_pieces(monkeypatch):
    pm.gvtrack_create("f", lambda iv: _gc(iv["chrom"], iv["start"], iv["end"]))
    try:
        pm.gtrack_create("whole", "", "f", iterator=1000)
        seen = _count_pieces(monkeypatch, 150)
        pm.gtrack_create("pieces", "", "f", iterator=1000)
        assert seen and seen[0] > 3
        assert _track_files("pieces") == _track_files("whole")
    finally:
        _rm("whole", "pieces")


def test_gtrack_create_model_in_pieces_indexed(monkeypatch, tmp_path):
    root = tmp_path / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    try:
        pm.gdb_convert_to_indexed(str(root), force=True)
        pm.gdb_init(str(root))
        pm.gvtrack_create("m", GcModel(1024, 16, 32, stride=64), head="idx")
        frames = _frames()
        pm.gtrack_create("whole", "", "m", iterator=100)
        pm.gtrack_create("whole_f", "", "m", iterator=frames)
        seen = _count_pieces(monkeypatch, 300)
        pm.gtrack_create("pieces", "", "m", iterator=100)
        pm.gtrack_create("pieces_f", "", "m", iterator=frames)
        assert len(seen) == 2
        assert _track_files("pieces") == _track_files("whole")
        assert _track_files("pieces_f") == _track_files("whole_f")
    finally:
        pm.gvtrack_clear()
        pm.gdb_init(str(TESTDB_ROOT))


@pytest.mark.parametrize("iterator", [100, "frames"])
def test_gscreen_model_in_pieces(monkeypatch, iterator):
    it = _frames() if iterator == "frames" else iterator
    scope = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2", "chrX"], "start": [0, 150000, 1000, 0],
                          "end": [160000, 400000, 300000, 200000]})     # overlapping, merged
    pm.gvtrack_create("m", GcModel(1024, 16, 32, stride=64), head="idx", sshift=-40, eshift=40)
    pm.gvtrack_create("g", GcModel(1024, 16, 32), head="gc")
    for expr in ("m > 6", "m >= 0", "g > 14"):     # short runs, runs as long as the scope
        whole = pm.gscreen(expr, scope, iterator=it)
        with monkeypatch.context() as mp:
            seen = _count_pieces(mp, 300)
            got = pm.gscreen(expr, scope, iterator=it)
            assert seen and seen[0] > 10
        assert whole is not None and len(whole) > 1
        pd.testing.assert_frame_equal(got, whole)
    if iterator == 100:
        assert len(pm.gscreen("m >= 0", scope, iterator=it)) == 3     # one run per chromosome


def test_gscreen_model_in_pieces_intervals_set_out(monkeypatch):
    pm.gvtrack_create("g", GcModel(1024, 16, 32), head="gc")
    whole = pm.gscreen("g > 14", iterator=100)
    _count_pieces(monkeypatch, 300)
    try:
        assert pm.gscreen("g > 14", iterator=100, intervals_set_out="screen_out") is None
        got = pm.gintervals_load("screen_out")
        pd.testing.assert_frame_equal(got[["chrom", "start", "end"]].reset_index(drop=True),
                                      whole[["chrom", "start", "end"]], check_dtype=False)
    finally:
        if pm.gintervals_exists("screen_out"):
            pm.gintervals_rm("screen_out", force=True)


def test_gsummary_gquantiles_gdist_in_pieces_over_cap(monkeypatch):
    # (test_model_vt_pieces.py checks them, and the other functions, in detail)
    pm.gvtrack_create("g", GcModel(1024, 16, 32), head="gc")
    whole = (pm.gsummary("g", iterator=100), pm.gquantiles("g", [0.5], iterator=100),
             pm.gdist("g", [0, 10, 20], iterator=100))
    seen = _count_pieces(monkeypatch, 300)
    pd.testing.assert_series_equal(pm.gsummary("g", iterator=100), whole[0])
    pd.testing.assert_series_equal(pm.gquantiles("g", [0.5], iterator=100), whole[1])
    np.testing.assert_array_equal(pm.gdist("g", [0, 10, 20], iterator=100), whole[2])
    assert len(seen) == 3 and min(seen) > 10


@pytest.mark.parametrize("track", ["sparse_track", "array_track"])
def test_gtrack_create_model_in_pieces_track_iterator(monkeypatch, track):
    # a Sparse or Array track as the iterator: its own intervals, in pieces
    pm.gvtrack_create("m", GcModel(1024, 16, 32, stride=64), head="idx")
    try:
        pm.gtrack_create("whole", "", "m", iterator=track)
        seen = _count_pieces(monkeypatch, 300)
        pm.gtrack_create("pieces", "", "m", iterator=track)
        assert seen and seen[0] > 3
        assert _track_files("pieces") == _track_files("whole")
    finally:
        _rm("whole", "pieces")


def test_one_iterator_interval_over_cap(monkeypatch):
    # one iterator interval alone over the cap: a clear error, not endless pieces
    pm.gvtrack_create("g", GcModel(1024, 16, 32), head="gc")
    fr = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [100000]})
    monkeypatch.setattr(_model_vt, "MAX_BINS", 300)
    with pytest.raises(ValueError, match="one iterator interval needs"):
        pm.gscreen("g > 14", fr, iterator=fr)
    try:
        with pytest.raises(ValueError, match="one iterator interval needs"):
            pm.gtrack_create("tt", "", "g", iterator=fr)
        assert not pm.gtrack_exists("tt")
    finally:
        _rm("tt")
    with pytest.raises(ValueError, match="one iterator interval needs"):
        pm.gextract("g", fr, iterator=fr)


# --------------------------------------------------------------------------- final review fixes

def test_gscreen_function_touching_scope_pieces_equal_whole(monkeypatch):
    # a function of the interval's extent over touching scope intervals: the scan merges the
    # scope, so its row [100, 110) is 10 bp, in a whole run and in pieces
    pm.gvtrack_create("f", lambda r: (r["end"] - r["start"]).to_numpy())
    sc = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [100, 105], "end": [105, 200]})
    whole = pm.gscreen("f > 7", sc, iterator=10)
    seen = _count_pieces(monkeypatch, 5)
    pd.testing.assert_frame_equal(pm.gscreen("f > 7", sc, iterator=10), whole)
    assert seen and seen[0] > 1
    assert whole.values.tolist() == [["chr1", 100, 200]]


class _Const:
    seq_len, bin_size, track_names = 10, 10, ["a"]

    def score(self, codes):
        return np.full((len(codes), 1, 1), 7.0)


def test_filtered_nearest_not_split(monkeypatch):
    # the frame [0, 1) has no bin of its own; nearest reads past the filter in another frame
    pm.gvtrack_create("m", _Const(), func="nearest")
    pm.gvtrack_filter("m", pd.DataFrame({"chrom": ["chr1"], "start": [1000], "end": [1010]}))
    fr = pd.DataFrame({"chrom": ["chr1"] * 3, "start": [0, 100, 200], "end": [1, 110, 210]})
    whole = pm.gscreen("m > 6", fr, iterator=fr)
    assert len(whole) == 3
    monkeypatch.setattr(_model_vt, "MAX_BINS", 3)
    pd.testing.assert_frame_equal(pm.gscreen("m > 6", fr, iterator=fr), whole)
    monkeypatch.setattr(_model_vt, "MAX_BINS", 1)     # the whole query has 2 bins
    with pytest.raises(ValueError, match="the query needs"):
        pm.gscreen("m > 6", fr, iterator=fr)


class _AB:
    seq_len, bin_size = 10, 10

    def __init__(self):
        self.track_names = ["a", "b"]

    def score(self, codes):
        return {"a": np.full(len(codes), 1.0), "b": np.full(len(codes), 9.0)}


def test_head_selected_by_name():
    m = _AB()
    pm.gvtrack_create("v", m, head="a")
    iv = pm.gintervals("chr1", 0, 20)
    assert pm.gextract("v", iv, iterator=10)["v"].tolist() == [1, 1]
    m.track_names = ["b", "a"]
    assert pm.gextract("v", iv, iterator=10)["v"].tolist() == [1, 1]
    m.track_names = ["b"]
    with pytest.raises(ValueError, match="no longer a head"):
        pm.gextract("v", iv, iterator=10)


def test_stride_checked_against_current_bin_size():
    class Ones:
        seq_len, bin_size, track_names, stride = 24, 4, ["a"], 4

        def score(self, codes):
            return np.ones((len(codes), 2, 1))

    m = Ones()
    pm.gvtrack_create("o", m)
    m.bin_size = 6
    with pytest.raises(ValueError, match="not a multiple of the model's bin_size"):
        pm.gextract("o", pm.gintervals("chr1", 0, 60), iterator=6)


def test_variants_function_with_filter():
    def f(rows, variants=None):
        return (rows["start"] // 10).to_numpy(dtype=float)

    pm.gvtrack_create("f", f)
    # [100, 110) covered whole, [110, 120) in part, [120, 130) not; and a filter outside
    pm.gvtrack_filter("f", pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [100, 115], "end": [110, 117]}))
    res = pm.gextract_variants("f", pm.gintervals("chr1", 100, 130), iterator=10)
    ref = pm.gextract("f", pm.gintervals("chr1", 100, 130), iterator=10)
    assert np.isnan(ref["f"].iloc[0]) and ref["f"].iloc[1:].tolist() == [11, 12]
    got = res.groupby("start")[["f.ref", "f.alt"]].first()
    assert got.loc[100].isna().all()
    assert got.loc[110].tolist() == [11, 11] and got.loc[120].tolist() == [12, 12]


@pytest.mark.parametrize("iterator", [16, "frames"])
def test_pieces_bound_materialised_bins(monkeypatch, iterator):
    # stride = bin_size: every bin is planned by 16 windows; the planner counts all of them
    cap = 3000
    monkeypatch.setattr(_model_vt, "MAX_BINS", cap)
    pm.gvtrack_create("m", GcModel(1024, 16, 16, stride=16), head="gc")
    it = _frames() if iterator == "frames" else iterator
    pieces, got_it = _model_vt.scope_pieces(["m"], None, it)
    genome = pm.gintervals_all()
    sizes = genome["end"].to_numpy()
    cidx = {c: i for i, c in enumerate(genome["chrom"])}
    for p in pieces:
        c = np.array([cidx[x] for x in p["chrom"]])
        s, e = p["start"].to_numpy(), p["end"].to_numpy()
        if got_it == -1:
            w, _ = _model_vt.plan_frames(c, s, e, sizes, 1024, 256, 16, 16)
        else:
            w = _model_vt.plan_grid(c, s, e, sizes, 1024, 256, 16, 16)
        assert len(w.chrom) * 16 <= cap


def test_device_over_cap_message(monkeypatch):
    pytest.importorskip("torch")
    pm.gvtrack_create("g", GcModel(32, 4, 4), head="gc")
    monkeypatch.setattr(_model_vt, "MAX_BINS", 12)     # one 4 bp row plans at most 11 bins
    sc = pm.gintervals("chr1", 0, 60)
    assert pm.gscreen("g >= 0", sc, iterator=4) is not None
    with pytest.raises(ValueError, match="gtrack_create without device="):
        pm.gscreen("g >= 0", sc, iterator=4, device="cpu")


def test_track_dir_mode_in_pieces(monkeypatch):
    import os

    pm.gvtrack_create("g", GcModel(1024, 16, 32), head="gc")
    old = os.umask(0o077)
    try:
        pm.gtrack_create("whole", "", "g", iterator=100)
        _count_pieces(monkeypatch, 300)
        pm.gtrack_create("pieces", "", "g", iterator=100)
        mode = [os.stat(pm._pymisha.pm_track_path(t)).st_mode & 0o777 for t in ("whole", "pieces")]
        assert mode[0] == mode[1]
    finally:
        os.umask(old)
        _rm("whole", "pieces")


def test_gscreen_intervals_iterator_no_scope():
    pm.gvtrack_create("g", GcModel(32, 4, 4), head="gc")
    assert pm.gscreen("g >= 0", iterator=pm.gintervals_all()) is not None


@pytest.mark.parametrize("cap", [None, 50])
def test_overlapping_iterator_warned_once(monkeypatch, cap):
    pm.gvtrack_create("g", GcModel(1024, 16, 32), head="gc")
    fr = pd.DataFrame({"chrom": ["chr1"] * 4, "start": [0, 50, 5000, 5050], "end": [100, 150, 5100, 5150]})
    if cap:
        seen = _count_pieces(monkeypatch, cap)
    with pytest.warns(UserWarning) as rec:
        pm.gscreen("g >= 0", fr, iterator=fr)
    assert sum("Overlapping intervals" in str(w.message) for w in rec) == 1
    if cap:
        assert seen and seen[0] > 1


def test_dict_head_not_array_refused():
    class SeriesHead:
        seq_len, bin_size, track_names = 10, 10, ["a"]

        def score(self, codes):
            return {"a": pd.Series(np.ones(len(codes)))}

    pm.gvtrack_create("v", SeriesHead())
    with pytest.raises(ValueError, match="expected a numpy array or a tensor"):
        pm.gextract("v", pm.gintervals("chr1", 0, 20), iterator=10)


# --------------------------------------------------------------------------- second review fixes

def test_function_sees_the_scan_rows_on_touching_scope():
    # scope rows [100, 105) and [105, 130) touch: the scan's rows are [100, 110), [110, 120),
    # [120, 130), and the function is called on those
    pm.gvtrack_create("ln", lambda r: (r["end"] - r["start"]).to_numpy())
    pm.gvtrack_create("st", lambda r: r["start"].to_numpy())
    sc = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [100, 105], "end": [105, 130]})
    assert pm.gscreen("ln == 10", sc, iterator=10).values.tolist() == [["chr1", 100, 130]]
    assert pm.gscreen("(st > 102) & (st < 103)", sc, iterator=10) is None
    s = pm.gsummary("ln", sc, iterator=10)
    assert (s["Total intervals"], s["Min"], s["Sum"]) == (3, 10, 30)
    assert pm.gquantiles("ln", [0.0], sc, iterator=10).tolist() == [10]
    assert pm.gdist("ln", [0, 7, 12], intervals=sc, iterator=10).tolist() == [0, 3]


def test_function_pieces_scope_order_of_chromosomes(monkeypatch):
    # disjoint rows on chr2 after a long chr1 row: pieces, as with the chromosomes swapped
    pm.gvtrack_create("g", GcModel(1024, 16, 32), head="gc")
    pm.gvtrack_create("f", lambda r: (r["end"] - r["start"]).to_numpy())
    sc = pd.DataFrame({"chrom": ["chr1", "chr2", "chr2"], "start": [0, 100, 5000],
                       "end": [100000, 2000, 9000]})
    whole = pm.gscreen("g + f > 10", sc, iterator=16)
    seen = _count_pieces(monkeypatch, 500)
    pd.testing.assert_frame_equal(pm.gscreen("g + f > 10", sc, iterator=16), whole)
    assert seen and seen[0] > 1


class _NegInf:
    seq_len, bin_size, track_names = 10, 10, ["a"]

    def score(self, codes):
        return np.full((len(codes), 1, 1), -np.inf)


def test_overlapping_shifted_frames_not_split(monkeypatch):
    # touching frames that overlap once shifted: the whole query runs on the Python path, so no
    # pieces (which would each run on the C++ path), refused over the cap
    pm.gvtrack_create("m", _NegInf(), func="max", sshift=-1, eshift=1)
    fr = pd.DataFrame({"chrom": ["chr1"] * 3, "start": [100, 110, 120], "end": [110, 120, 130]})
    assert pm.gscreen("np.isnan(m)", fr, iterator=fr) is None
    monkeypatch.setattr(_model_vt, "MAX_BINS", 4)
    assert _model_vt.scope_pieces(["np.isnan(m)"], fr, fr, canonic_scope=True) is None
    with pytest.raises(ValueError, match="the query needs"):
        pm.gscreen("np.isnan(m)", fr, iterator=fr)


def test_gtrack_create_overlapping_shifted_frames_refused_whatever_the_cap(monkeypatch):
    pm.gvtrack_create("m", GcModel(320, 2, 160), head="gc", sshift=-300, eshift=300)
    fr = pd.DataFrame({"chrom": ["chr1"] * 5, "start": [1000, 1500, 5000, 5300, 9000],
                       "end": [1100, 1600, 5100, 5400, 9100]})
    try:
        for cap in (None, 30, 12):
            if cap:
                monkeypatch.setattr(_model_vt, "MAX_BINS", cap)
            with pytest.raises((NotImplementedError, ValueError)):
                pm.gtrack_create("tt", "", "m", iterator=fr)
            assert not pm.gtrack_exists("tt")
    finally:
        _rm("tt")


class _Wide:
    """1,000 one-base bins, stride 1: a 10 bp frame plans 11,000 bins before 10 are kept."""
    seq_len, bin_size, track_names, stride = 1000, 1, ["a"], 1

    def score(self, codes):
        return np.ones((len(codes), 1000, 1))


def test_one_frame_over_cap_refused_before_its_bins(monkeypatch):
    pm.gvtrack_create("b", _Wide())
    one = pd.DataFrame({"chrom": ["chr1"], "start": [1000], "end": [1010]})
    monkeypatch.setattr(_model_vt, "MAX_BINS", 20)
    listed = []
    real = _model_vt.bins_of
    monkeypatch.setattr(_model_vt, "bins_of", lambda *a, **kw: listed.append(1) or real(*a, **kw))
    with pytest.raises(ValueError, match="one iterator interval needs"):
        pm.gscreen("b > 0", one, iterator=one)
    assert not listed


def test_function_result_not_written_to():
    buf = np.full(6, 7.0)

    def ro(rows, variants=None):
        return np.broadcast_to(7.0, (len(rows),))

    def shared(rows, variants=None):
        return buf[:len(rows)]

    sc = pm.gintervals("chr1", 100, 160)
    flt = pd.DataFrame({"chrom": ["chr1"], "start": [90], "end": [150]})
    for name, f in (("ro", ro), ("shared", shared)):
        pm.gvtrack_create(name, f, sshift=-1, eshift=1)     # shifts: the Python path
        pm.gvtrack_filter(name, flt)
        got = pm.gextract(name, sc, iterator=10)[name].to_numpy()
        assert np.isnan(got[:4]).all() and (got[4:] == 7).all()
    np.testing.assert_array_equal(buf, np.full(6, 7.0))


def test_pieces_check_the_scope_as_a_whole_run(monkeypatch):
    pm.gvtrack_create("g", GcModel(32, 4, 4), head="gc")
    sc = pd.DataFrame({"chrom": ["chr1"], "start": [100], "end": [700], "strand": [2]})
    with pytest.raises(Exception, match="Invalid strand value 2") as whole:
        pm.gscreen("g >= 0", sc, iterator=10)
    seen = _count_pieces(monkeypatch, 20)
    with pytest.raises(Exception, match="Invalid strand value 2") as split:
        pm.gscreen("g >= 0", sc, iterator=10)
    assert str(split.value) == str(whole.value)
    assert not seen     # refused before the pieces are returned


def test_gvtrack_info_head_by_name():
    m = GcModel(1024, 16, 32)
    pm.gvtrack_create("a", m, head="idx")
    m.track_names = ["idx", "gc"]
    assert pm.gvtrack_info("a")["head"] == "idx"
