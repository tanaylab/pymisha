"""Tests of pymisha._gpu_seq: the sequence virtual tracks of gextract_torch against gextract, and
gseq_pwm, gseq_kmer and gseq_potts on tensors of codes against the same functions on strings.

Runs on torch's CPU backend, and on CUDA when there is a GPU.
"""

import itertools
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import _pymisha  # noqa: E402

import pymisha as pm  # noqa: E402
from pymisha import _gpu, _gpu_seq, _shared  # noqa: E402
from pymisha._shared import _potts_params  # noqa: E402

SEED = 60427
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module")
def examples():
    prev = _shared._GROOT
    pm.gdb_init_examples()
    yield str(_shared._GROOT)
    pm.gvtrack_clear()
    _gpu.clear()
    pm.gdb_init(prev) if prev else pm.gdb_unload()


def _intervals(rng):
    """Random intervals, chromosome starts and ends (chr1 and chrX end in N, chr2 in bases), and
    intervals across the edges of N runs."""
    sizes = pm.gintervals_all().set_index("chrom")["end"].to_dict()
    rows = []
    for c, L in sizes.items():
        for a in rng.choice(L - 3000, 12, replace=False):
            rows.append((c, int(a), int(a + rng.integers(1, 3000))))
        rows += [(c, 0, 517), (c, L - 517, L), (c, L - 3, L)]
    rows += [("chr1", 167000, 167600), ("chr1", 217000, 217400), ("chrX", 84500, 85200),
             ("chr1", 460900, 461500)]
    return pd.DataFrame(rows, columns=["chrom", "start", "end"])


def _pssm(rng, w=7):
    return pd.DataFrame(rng.dirichlet(np.ones(4) * 0.5, w), columns=list("ACGT"))


def _potts(rng, w=6):
    e = rng.normal(size=(w, 4))
    J = [rng.normal(size=(4, 4)) for _ in range(4)]
    return {"e": e, "J": J, "pairs": np.array([[1, 2], [1, 4], [3, 6], [2, 5]]), "intercept": 0.3}


def _specs(rng):
    """name -> (gvtrack_create arguments, comparison): "exact" or "float" (within float rounding)."""
    pssm = _pssm(rng)
    counts = (pssm * 20).round()                      # a count matrix with zeros, prior 0
    m = _potts(rng)
    tied = {"e": np.zeros((4, 4)), "J": [np.zeros((4, 4))], "pairs": np.array([[1, 3]]), "intercept": 0.0}
    sf = {"spat_factor": [0.5, 1, 2, 3], "spat_bin": 7}
    return {
        "kmer.count": ({"func": "kmer.count", "kmer": "ACG", "strand": 0}, "exact"),
        "kmer.count palindrome strand 1 no extend": (
            {"func": "kmer.count", "kmer": "CG", "strand": 1, "extend": False}, "exact"),
        "kmer.count strand -1 shifted": (
            {"func": "kmer.count", "kmer": "TTAG", "strand": -1, "sshift": -10, "eshift": 7}, "exact"),
        "kmer.frac": ({"func": "kmer.frac", "kmer": "GAT", "strand": 0}, "exact"),
        "kmer.frac strand 1 no extend shifted": (
            {"func": "kmer.frac", "kmer": "GATC", "strand": 1, "extend": False, "sshift": 3, "eshift": -2}, "exact"),
        "masked.count": ({"func": "masked.count"}, "exact"),
        "masked.frac shifted": ({"func": "masked.frac", "sshift": -13, "eshift": 29}, "exact"),
        "pwm": ({"func": "pwm", "pssm": pssm}, "float"),
        "pwm.max counts prior 0": ({"func": "pwm.max", "pssm": counts, "prior": 0.0}, "float"),
        "pwm.count": ({"func": "pwm.count", "pssm": pssm, "score_thresh": -9.0}, "exact"),
        "pwm.count strand -1 no extend": (
            {"func": "pwm.count", "pssm": pssm, "score_thresh": -8.0, "bidirect": False, "strand": -1,
             "extend": False}, "exact"),
        "pwm.max.pos": ({"func": "pwm.max.pos", "pssm": pssm}, "exact"),
        "pwm.max.pos strand 1 shifted": (
            {"func": "pwm.max.pos", "pssm": pssm, "bidirect": False, "strand": 1, "sshift": -5, "eshift": 5},
            "exact"),
        "pwm.max.pos strand -1": ({"func": "pwm.max.pos", "pssm": pssm, "bidirect": False, "strand": -1}, "exact"),
        "pwm spatial": ({"func": "pwm", "pssm": pssm, **sf}, "float"),
        "pwm.max spatial range": ({"func": "pwm.max", "pssm": pssm, **sf, "spat_min": 5, "spat_max": 60}, "float"),
        "pwm.max.pos spatial": (
            {"func": "pwm.max.pos", "pssm": pssm, "spat_factor": [3, 1, 2], "spat_bin": 11, "spat_min": 3}, "exact"),
        "pwm.max.pos spatial strand -1": (
            {"func": "pwm.max.pos", "pssm": pssm, "spat_factor": [3, 1, 2], "spat_bin": 11, "spat_min": 3,
             "spat_max": 40, "bidirect": False, "strand": -1}, "exact"),
        "pwm.count spatial": (
            {"func": "pwm.count", "pssm": pssm, "spat_factor": [0.1, 1, 5], "spat_bin": 9, "score_thresh": -8.5,
             "spat_max": 45}, "exact"),
        "pwm range only": ({"func": "pwm", "pssm": pssm, "spat_min": 4, "spat_max": 30}, "float"),
        "potts": ({"func": "potts", **m}, "float"),
        "potts.max": ({"func": "potts.max", **m}, "exact"),
        "potts.max strand -1": ({"func": "potts.max", **m, "bidirect": False, "strand": -1}, "exact"),
        "potts.max.pos": ({"func": "potts.max.pos", **m}, "exact"),
        "potts.max.pos strand 1 shifted": (
            {"func": "potts.max.pos", **m, "bidirect": False, "strand": 1, "sshift": -4, "eshift": 9}, "exact"),
        "potts.max.pos strand -1": ({"func": "potts.max.pos", **m, "bidirect": False, "strand": -1}, "exact"),
        "potts.max.pos all tied": ({"func": "potts.max.pos", **tied}, "exact"),
        "potts.max.pos all tied strand -1 no extend": (
            {"func": "potts.max.pos", **tied, "bidirect": False, "strand": -1, "extend": False}, "exact"),
        "potts.count": ({"func": "potts.count", **m, "score_thresh": 1.5}, "exact"),
        "potts.count no extend": ({"func": "potts.count", **m, "score_thresh": 0.5, "extend": False}, "exact"),
    }


_SPECS = list(_specs(np.random.default_rng(SEED)))


def _compare(label, kind, ref, got):
    a, b = ref["v"].to_numpy(float), got["v"].to_numpy(float)
    assert len(a) == len(b), label
    for col in ("chrom", "start", "end", "intervalID"):
        assert (ref[col].astype(str).to_numpy() == got[col].astype(str).to_numpy()).all(), (label, col)
    na, nb = np.isnan(a), np.isnan(b)
    assert (na == nb).all(), (label, np.flatnonzero(na != nb)[:5])
    both = ~na
    with np.errstate(invalid="ignore"):
        d = np.where(a[both] == b[both], 0.0, np.abs(a[both] - b[both]))
    if kind == "exact":
        assert (d == 0).all(), (label, d.max())
    else:
        assert (d <= 4e-6 * np.maximum(1, np.abs(a[both]))).all(), (label, d.max())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", _SPECS)
def test_vtrack_matches_gextract(examples, device, name):
    rng = np.random.default_rng(SEED)
    spec, kind = _specs(rng)[name]
    iv = _intervals(rng)
    it_iv = iv.iloc[::4].copy()
    it_iv["end"] = np.minimum(it_iv["end"] + 40, it_iv["chrom"].map(pm.gintervals_all().set_index("chrom")["end"]))
    pm.gvtrack_create("vs", None, **spec)
    r = _gpu.Resident(device=device, chunk=1 << 16)    # small blocks: rows of many lengths per call
    with pm.gwith_config(multitasking=False):
        for it in (20, 137, it_iv, 1):
            scope = iv.iloc[:6] if isinstance(it, int) and it == 1 else iv
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref = pm.gextract("vs", scope, iterator=it, colnames=["v"], progress=False)
            got = _gpu._gextract_frame("vs", scope, it, ["v"], None, res=r)
            _compare(f"{name} it={it if isinstance(it, int) else 'intervals'}", kind, ref, got)
    pm.gvtrack_rm("vs")


def test_masked_on_indexed_genome(examples, tmp_path):
    root = tmp_path / "idx"
    shutil.copytree(examples, root)
    try:
        pm.gdb_init(str(root))
        pm.gdb_convert_to_indexed(str(root), convert_tracks=False, remove_old_files=True)
        pm.gdb_init(str(root))
        pm.gvtrack_create("vm", None, func="masked.count", sshift=-7)
        pm.gvtrack_create("vk", None, func="kmer.frac", kmer="AC", strand=1)
        iv = _intervals(np.random.default_rng(SEED))
        for v in ("vm", "vk"):
            ref = pm.gextract(v, iv, iterator=50, colnames=["v"], progress=False)
            got = pm.gextract(v, iv, iterator=50, colnames=["v"], device="cpu")
            pd.testing.assert_frame_equal(ref.reset_index(drop=True), got)
    finally:
        pm.gdb_init(examples)
        _gpu.clear()


def test_unsupported_raise(examples):
    pssm = _pssm(np.random.default_rng(SEED))
    iv = pm.gintervals("chr1", 0, 1000)
    for func in ("pwm.edit_distance", "pwm.edit_distance.pos", "pwm.edit_distance.lse",
                 "pwm.edit_distance.lse.pos", "pwm.max.edit_distance", "pwm.n_mutations"):
        pm.gvtrack_create("ve", None, func=func, pssm=pssm, score_thresh=-5)
        with pytest.raises(NotImplementedError, match="not supported on torch"):
            pm.gextract_torch("ve", iv, iterator=100, device="cpu")
    pm.gvtrack_create("ve", None, func="kmer.count", kmer="ACG")
    pm.gvtrack_filter("ve", pm.gintervals("chr1", 100, 200))
    with pytest.raises(NotImplementedError, match="filter"):
        pm.gextract_torch("ve", iv, iterator=100, device="cpu")
    pm.gvtrack_rm("ve")


# ------------------------------------------------------------------------------ gseq_* on tensors

def _codes(rng, n=40, L=60):
    codes = rng.integers(0, 4, (n, L))
    codes[rng.random((n, L)) < 0.03] = 4
    codes[3, :] = 4
    codes[4, 20:40] = 4
    codes[5, :30] = codes[5, 30:]          # a repeat: tied windows
    strs = ["".join("ACGTN"[c] for c in r) for r in codes]
    return codes, strs


def _close(label, ref, got, tol):
    a = np.asarray(ref, dtype=float)
    b = got.cpu().numpy().astype(float)
    assert a.shape == b.shape, label
    assert (np.isnan(a) == np.isnan(b)).all(), (label, np.flatnonzero(np.isnan(a) != np.isnan(b))[:5])
    m = ~np.isnan(a)
    with np.errstate(invalid="ignore"):
        d = np.where(a[m] == b[m], 0.0, np.abs(a[m] - b[m]))
    assert (d <= tol * np.maximum(1, np.abs(a[m]))).all(), (label, d.max())


@pytest.mark.parametrize("device", DEVICES)
def test_gseq_pwm_tensor(device):
    rng = np.random.default_rng(SEED)
    codes, strs = _codes(rng)
    x = torch.as_tensor(codes, dtype=torch.uint8, device=device)
    pssm = rng.dirichlet(np.ones(4) * 0.5, 6)
    sp, ep = rng.integers(1, 30, len(strs)), rng.integers(10, 70, len(strs))
    for mode, bid, strand, roi, ext, spat, neut, pol in itertools.product(
            ["lse", "max", "pos", "count"], [True, False], [1, -1], [False, True], [False, True, 3],
            [None, "factor", "range"], [None, ["N"]], ["average", "log_quarter", "na"]):
        if (bid and strand == -1) or (neut is None and pol != "average"):
            continue
        kw = {"mode": mode, "bidirect": bid, "strand": strand, "extend": ext, "neutral_chars": neut,
              "neutral_chars_policy": pol}
        if mode == "count":
            kw["score_thresh"] = -8.0
        if roi:
            kw.update(start_pos=sp, end_pos=ep)
        if spat == "factor":
            kw.update(spat_factor=[0.5, 2, 1, 3], spat_bin=7)
        elif spat == "range":
            kw.update(spat_factor=[0.5, 2], spat_bin=5, spat_min=3, spat_max=40)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = pm.gseq_pwm(strs, pssm, **kw)
        got = pm.gseq_pwm(x, pssm, **kw)
        assert got.device == x.device
        # log_quarter without N goes to the C++ scorer, which sums in float
        _close(str(kw), ref, got, 2e-6 if pol == "log_quarter" else 1e-12)
    ref = pm.gseq_pwm(strs, pssm, mode="pos", return_strand=True)
    pos, strand = pm.gseq_pwm(x, pssm, mode="pos", return_strand=True)
    _close("pos", ref["pos"], pos, 0)
    assert (ref["strand"].fillna(0).to_numpy() == strand.cpu().numpy()).all()


@pytest.mark.parametrize("device", DEVICES)
def test_gseq_pwm_scores_tensor(device):
    rng = np.random.default_rng(SEED)
    codes, strs = _codes(rng)
    x = torch.as_tensor(codes, dtype=torch.uint8, device=device)
    pssm = rng.dirichlet(np.ones(4) * 0.5, 6)
    sp, ep = rng.integers(1, 30, len(strs)), rng.integers(10, 70, len(strs))
    for bid, strand, roi, ext in itertools.product([True, False], [1, -1], [False, True], [False, True, 2]):
        if bid and strand == -1:
            continue
        kw = {"bidirect": bid, "strand": strand, "extend": ext}
        if roi:
            kw.update(start_pos=sp, end_pos=ep)
        ref = pm.gseq_pwm(strs, pssm, mode="scores", **kw)
        got = pm.gseq_pwm(x, pssm, mode="scores", **kw).cpu().numpy()
        assert got.dtype == np.float32
        for i, a in enumerate(ref):
            np.testing.assert_array_equal(a, got[i], err_msg=f"{kw} row {i}")


@pytest.mark.parametrize("device", DEVICES)
def test_gseq_kmer_tensor(device):
    rng = np.random.default_rng(SEED)
    codes, strs = _codes(rng)
    x = torch.as_tensor(codes, device=device)
    sp, ep = rng.integers(-3, 30, len(strs)), rng.integers(10, 70, len(strs))
    for km, mode, strand, roi, ext in itertools.product(["ACG", "CG", "T"], ["count", "frac"], [0, 1, -1],
                                                        [False, True], [False, True, 4]):
        kw = {"mode": mode, "strand": strand, "extend": ext}
        if roi:
            kw.update(start_pos=sp, end_pos=ep)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = pm.gseq_kmer(strs, km, **kw)
            got = pm.gseq_kmer(x, km, **kw)
        _close(f"{km} {kw}", ref, got, 0)


@pytest.mark.parametrize("device", DEVICES)
def test_gseq_potts_tensor(device):
    rng = np.random.default_rng(SEED)
    codes, strs = _codes(rng)
    x = torch.as_tensor(codes, device=device)
    model = _potts(rng, 6)
    for mode, bid, strand in itertools.product(["lse", "max", "pos", "count"], [True, False], [1, -1]):
        if bid and strand == -1:
            continue
        kw = {"mode": mode, "bidirect": bid, "strand": 0 if bid else strand}
        if mode == "count":
            kw["score_thresh"] = 0.5
        _close(str(kw), pm.gseq_potts(strs, model, **kw), pm.gseq_potts(x, model, **kw), 1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_strings_on_device(device):
    rng = np.random.default_rng(SEED)
    _, strs = _codes(rng)
    seqs = [strs[0][:30], None, strs[1].lower(), "ACG", ""]
    pssm = rng.dirichlet(np.ones(4), 5)
    model = _potts(rng, 6)
    for f, args, kw in ((pm.gseq_pwm, (pssm,), {}), (pm.gseq_pwm, (pssm,), {"mode": "pos"}),
                        (pm.gseq_kmer, ("ACG",), {"strand": 1}), (pm.gseq_potts, (model,), {})):
        got = f(seqs, *args, device=device, **kw)
        assert torch.is_tensor(got) and got.device.type == torch.device(device).type
        _close(f.__name__, f(seqs, *args, **kw), got, 1e-12)
    with pytest.raises(NotImplementedError, match="gap"):
        pm.gseq_kmer(["AC-GT"], "ACG", device=device)
    with pytest.raises(NotImplementedError, match="treats differently"):
        pm.gseq_pwm(["ACGTX"], pssm, neutral_chars=["N", "X"], device=device)


def test_edited_windows_scored_on_device(examples):
    """The codes gseq_extract_edited returns score as gseq_pwm scores their strings."""
    iv = pm.gintervals("chr2", 1000, 1200)
    ed = pm.gseq_edit_implant([1, 2], [1050, 1100], "TGACTCA")
    x = pm.gseq_extract_edited(iv.iloc[[0, 0, 0]], ed, device="cpu")
    strs = ["".join("ACGTN"[c] for c in r) for r in x.tolist()]
    pssm = np.array([[0.1, 0.1, 0.1, 0.7], [0.1, 0.1, 0.7, 0.1], [0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1]])
    _close("edited", pm.gseq_pwm(strs, pssm, mode="max"), pm.gseq_pwm(x, pssm, mode="max"), 1e-12)


# ------------------------------------------------------------------------------ memory bounds


def _spy(monkeypatch, name, widths, arg, col):
    """Record the size of dimension col of argument arg of _gpu_seq.<name> per call."""
    f = getattr(_gpu_seq, name)

    def g(*a, **k):
        widths.append(int(a[arg].shape[col]))
        return f(*a, **k)
    monkeypatch.setattr(_gpu_seq, name, g)


def test_masked_rows_in_blocks(examples, monkeypatch):
    """masked.* reads r.chunk // _MASKED_ROW_CELLS intervals at a time, with the values of one
    block of all of them."""
    rng = np.random.default_rng(SEED)
    iv = _intervals(rng)
    chunk = 1 << 10
    rows = []
    _spy(monkeypatch, "_lower_before", rows, 1, 0)
    for spec in ({"func": "masked.count"}, {"func": "masked.frac", "sshift": -7, "eshift": 11}):
        pm.gvtrack_create("vm", None, **spec)
        ref = pm.gextract("vm", iv, iterator=20, colnames=["v"], progress=False)
        rows.clear()
        got = _gpu._gextract_frame("vm", iv, 20, ["v"], None, res=_gpu.Resident(device="cpu", chunk=chunk))
        assert len(ref) > 2 * chunk // _gpu_seq._MASKED_ROW_CELLS
        assert max(rows) <= chunk // _gpu_seq._MASKED_ROW_CELLS
        whole = _gpu._gextract_frame("vm", iv, 20, ["v"], None, res=_gpu.Resident(device="cpu"))
        pd.testing.assert_frame_equal(got, whole)
        _compare(str(spec), "exact", ref, got)
    pm.gvtrack_rm("vm")


def _long_specs(rng):
    pssm = _pssm(rng)
    flat = pd.DataFrame(np.full((5, 4), 0.25), columns=list("ACGT"))     # every window ties
    m = _potts(rng)
    m7 = _potts(rng, 7)
    tied = {"e": np.zeros((4, 4)), "J": [np.zeros((4, 4))], "pairs": np.array([[1, 3]]), "intercept": 0.0}
    sf = {"spat_factor": [0.5, 1, 2, 3, 0.2], "spat_bin": 700, "spat_min": 30, "spat_max": 4200}
    return {
        "pwm": ({"func": "pwm", "pssm": pssm}, "float"),
        "pwm.max": ({"func": "pwm.max", "pssm": pssm}, "float"),
        "pwm.count": ({"func": "pwm.count", "pssm": pssm, "score_thresh": -8.0}, "exact"),
        "pwm.max.pos": ({"func": "pwm.max.pos", "pssm": pssm}, "exact"),
        "pwm.max.pos spatial": ({"func": "pwm.max.pos", "pssm": pssm, **sf}, "exact"),
        "pwm.count spatial": ({"func": "pwm.count", "pssm": pssm, "score_thresh": -8.0, **sf}, "exact"),
        "pwm.max.pos strand -1": (
            {"func": "pwm.max.pos", "pssm": pssm, "bidirect": False, "strand": -1}, "exact"),
        "pwm.max.pos all tied strand -1": (
            {"func": "pwm.max.pos", "pssm": flat, "bidirect": False, "strand": -1}, "exact"),
        "pwm.max.pos all tied": ({"func": "pwm.max.pos", "pssm": flat}, "exact"),
        "kmer.count": ({"func": "kmer.count", "kmer": "ACG"}, "exact"),
        "kmer.frac strand 1": ({"func": "kmer.frac", "kmer": "GA", "strand": 1}, "exact"),
        "potts": ({"func": "potts", **m}, "float"),
        "potts.max": ({"func": "potts.max", **m7}, "exact"),
        "potts.max.pos": ({"func": "potts.max.pos", **m}, "exact"),
        "potts.max.pos strand -1": ({"func": "potts.max.pos", **m7, "bidirect": False, "strand": -1}, "exact"),
        "potts.max.pos all tied": ({"func": "potts.max.pos", **tied}, "exact"),
        "potts.count": ({"func": "potts.count", **m, "score_thresh": 1.0}, "exact"),
    }


@pytest.mark.parametrize("name", list(_long_specs(np.random.default_rng(SEED))))
def test_long_rows_in_pieces(examples, monkeypatch, name):
    """A row longer than r.chunk bases is scored in pieces of at most r.chunk bases, with the
    values of the whole row at once (the log-sum-exp within double rounding)."""
    spec, kind = _long_specs(np.random.default_rng(SEED))[name]
    rng = np.random.default_rng(SEED)
    sizes = pm.gintervals_all().set_index("chrom")["end"].to_dict()
    rows = [(c, int(a), int(a + rng.integers(3000, 9000))) for c in sizes for a in rng.choice(sizes[c] - 9000, 4)]
    rows += [(c, 0, L) for c, L in sizes.items()] + [("chr1", 166000, 168600), ("chr1", 10, 900)]
    iv = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    chunk = 1 << 10
    pm.gvtrack_create("vl", None, **spec)
    with warnings.catch_warnings(), pm.gwith_config(multitasking=False):
        warnings.simplefilter("ignore")
        ref = pm.gextract("vl", iv, iterator=iv, colnames=["v"], progress=False)
    widths: list[int] = []
    for f in ("pwm_windows", "kmer_hits", "potts_windows"):
        _spy(monkeypatch, f, widths, 0, 1)
    got = _gpu._gextract_frame("vl", iv, iv, ["v"], None, res=_gpu.Resident(device="cpu", chunk=chunk))
    assert widths and max(widths) <= chunk + 16
    whole = _gpu._gextract_frame("vl", iv, iv, ["v"], None, res=_gpu.Resident(device="cpu"))
    a, b = got["v"].to_numpy(), whole["v"].to_numpy()
    if spec["func"] in ("pwm", "potts"):
        np.testing.assert_allclose(a, b, rtol=2e-7, atol=0)
    else:
        np.testing.assert_array_equal(a, b)
    _compare(name, kind, ref, got)
    pm.gvtrack_rm("vl")


# ------------------------------------------------------------------------------ C++ arithmetic


def test_pssm_log_table_is_logf(examples):
    """The PSSM log table is the C library's logf of each float probability, as DnaProbVec's: a
    pwm.count threshold equal to a window's score counts that window as gextract does."""
    p = np.array([[0.0, 0.0018458214275843576, 0.9523816250542395, 0.03342697484096297],
                  [0.2870410839534564, 0.3604762825310135, 0.0, 0.2742992456120719],
                  [0.0, 0.09735794086050444, 0.6160802670928812, 0.2865009950063412]])
    kw = {"bidirect": False, "strand": 1, "prior": 0.5}
    cpu = np.float32(pm.gseq_pwm(["CAA"], p, mode="scores", **kw)[0][0])
    tor = pm.gseq_pwm(["CAA"], p, mode="scores", device="cpu", **kw)[0, 0].item()
    assert cpu == np.float32(tor)
    iv = pm.gintervals_all()
    pm.gvtrack_create("vc", None, func="pwm.count", pssm=p, score_thresh=float(cpu), **kw)
    ref = pm.gextract("vc", iv, iterator=iv, colnames=["v"], progress=False)
    got = _gpu._gextract_frame("vc", iv, iv, ["v"], None, res=_gpu.Resident(device="cpu"))
    _compare("pwm.count at a score", "exact", ref, got)
    pm.gvtrack_create("vc", None, func="pwm", pssm=p, **kw)
    ref = pm.gextract("vc", iv, iterator=20, colnames=["v"], progress=False)
    got = _gpu._gextract_frame("vc", iv, 20, ["v"], None, res=_gpu.Resident(device="cpu"))
    _compare("pwm", "exact", ref, got)
    pm.gvtrack_rm("vc")


def _potts_models(rng):
    """Models the C++ scores with the blocked kernel and with the naive one, of odd and even
    width, with no, local, full and scattered couplings."""
    out = []
    for W, kind in itertools.product((1, 2, 5, 6, 11, 41, 60), ("none", "local", "full", "scattered")):
        allp = [(i, j) for i in range(W) for j in range(i + 1, W)]
        if kind == "none" or not allp:
            pr = []
        elif kind == "local":
            pr = [(i, i + 1) for i in range(W - 1)]
        elif kind == "full":
            if W > 11:
                continue
            pr = allp
        else:
            pr = [allp[i] for i in sorted(rng.choice(len(allp), min(len(allp), 3 * W), replace=False))]
        m = {"e": rng.normal(size=(W, 4)), "intercept": float(rng.normal())}
        if pr:
            m.update(pairs=np.array(pr) + 1, J=[rng.normal(size=(4, 4)) for _ in pr])
        out.append(m)
    return out


# GG and CC (its reverse complement) score the same on paper: a tie decided by rounding
_TIE_MODEL = {
    "e": np.array([[1.0009562501048208, -0.816244352651733, 1.2828891412830763, -1.3362352182279411],
                   [-0.6490372575889208, -2.0980401897297756, 1.1656995998053425, -1.418742029623825]]),
    "intercept": 0.1505312117751615, "pairs": np.array([[1, 2]]),
    "J": [np.array([[0.5941873447621128, -0.04970970719249946, -1.221743091782698, -0.5640774282168336],
                    [0.06085857749362845, 1.0746596728391349, 0.1568515946465734, -1.1036528020711114],
                    [0.13121317210076472, -0.6813482506268522, 0.18577493346364937, -0.13862500227719252],
                    [-0.2434976894087109, -0.5548534358927509, -0.46808848928563357, -1.2107018380059773]])]}


@pytest.mark.parametrize("device", DEVICES)
def test_potts_scores_are_the_cpp_sums(device):
    """Each window's Potts score is summed by the kernel the C++ picks for the model and its
    reverse-complement twin, in its order: gseq_potts on device equals the CPU bit for bit, and
    mode="pos" names the same position and strand where two strands tie on paper."""
    rng = np.random.default_rng(SEED)
    blocked = set()
    for m in _potts_models(rng):
        W = len(m["e"])
        params = _potts_params(m, bidirect=False, extend=False, strand=1, score_thresh=0.0, what="test")
        codes = rng.integers(0, 4, size=(4, W), dtype=np.int32)
        use = _pymisha.pm_potts_score_codes_cmp(params, codes)["use_blocked"]
        model = _gpu_seq._potts_model(m, "cpu")
        mine = (model[4] is not None, _gpu_seq._potts_rc(*model)[4] is not None)
        assert tuple(bool(u) for u in use) == mine, (W, len(m.get("pairs", [])))
        blocked |= set(mine)
        seqs = ["".join(rng.choice(list("ACGTN"), int(rng.integers(W, W + 80)), p=[0.245] * 4 + [0.02]))
                for _ in range(12)]
        for kw in ({"mode": "max", "bidirect": False, "strand": 1}, {"mode": "max", "bidirect": False, "strand": -1},
                   {"mode": "pos", "bidirect": True}, {"mode": "pos", "bidirect": False, "strand": -1}):
            ref = np.asarray(pm.gseq_potts(seqs, m, **kw))
            got = pm.gseq_potts(seqs, m, device=device, **kw).cpu().numpy()
            np.testing.assert_array_equal(ref, got, err_msg=f"W={W} {kw}")
    assert blocked == {True, False}
    m = _TIE_MODEL
    s = "tacggaaccctcgagga"     # GG at 4 and its reverse complement CC at 8 score the same on paper
    assert pm.gseq_potts(s, m, mode="pos")[0] == pm.gseq_potts(s, m, mode="pos", device=device)[0].item()


def test_potts_max_pos_vtrack_at_strand_ties(examples):
    """potts.max.pos names gextract's position and strand where a window and a reverse-complement
    window score the same on paper."""
    rng = np.random.default_rng(SEED)
    iv = pm.gintervals_all()
    for m in [_TIE_MODEL, _potts(rng)] + [x for x in _potts_models(rng) if 1 < len(x["e"]) < 12]:
        for kw in ({}, {"bidirect": False, "strand": -1}):
            pm.gvtrack_create("vt", None, func="potts.max.pos", **m, **kw)
            with warnings.catch_warnings(), pm.gwith_config(multitasking=False):
                warnings.simplefilter("ignore")
                ref = pm.gextract("vt", iv, iterator=40, colnames=["v"], progress=False)
            got = _gpu._gextract_frame("vt", iv, 40, ["v"], None, res=_gpu.Resident(device="cpu"))
            _compare(f"W={len(m['e'])} {kw}", "exact", ref, got)
    pm.gvtrack_rm("vt")


@pytest.mark.parametrize("device", DEVICES)
def test_strings_above_latin1(device):
    """A character above U+00FF is read as its UTF-8 bytes, one code each, as on the CPU."""
    rng = np.random.default_rng(SEED)
    seqs = ["ACGTĀACGTACG", "GAT€TACAéCGAG", "中ACGTTGCA", "TTGCAÿ"]
    pssm = rng.dirichlet(np.ones(4), 3)
    model = _potts(rng)
    for f, args, kw in ((pm.gseq_kmer, ("ACG",), {"mode": "frac"}),
                        (pm.gseq_kmer, ("CG",), {"mode": "count", "strand": 1}),
                        (pm.gseq_pwm, (pssm,), {"mode": "pos"}), (pm.gseq_pwm, (pssm,), {"mode": "lse"}),
                        (pm.gseq_potts, (model,), {"mode": "pos"})):
        _close(f"{f.__name__} {kw}", f(seqs, *args, **kw), f(seqs, *args, device=device, **kw), 1e-12)
    ref = pm.gseq_pwm(seqs, pssm, mode="scores")
    got = pm.gseq_pwm(seqs, pssm, mode="scores", device=device).cpu().numpy()
    for i, a in enumerate(ref):
        np.testing.assert_array_equal(a, got[i, :len(a)], err_msg=f"row {i}")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bidirect,strand,shift", [(False, 1, -16), (False, -1, 19), (True, 1, 0), (True, -1, 5)])
@pytest.mark.parametrize("edits", [0, 1])
def test_contiguous_potts_max(examples, device, bidirect, strand, shift, edits, monkeypatch):
    """Exercise the overlapping-window path across gaps, chromosome edges and internal blocks."""
    from _potts_oracle import potts_ref_model

    model = potts_ref_model(9, "full", SEED)
    pm.gvtrack_create("vc", None, "potts.max",
                      params=dict(model, bidirect=bidirect, strand=strand, extend=True, max_edits=edits))
    pm.gvtrack_iterator("vc", sshift=shift, eshift=shift)
    iv = pm.gintervals(["chr1", "chr1", "chr2"], [0, 403, 299800], [260, 800, 300000])
    try:
        ref = pm.gextract("vc", iv, iterator=1, progress=False)
        r = _gpu.Resident(device=device, chunk=100)
        monkeypatch.setattr(r, "_count_chunks", lambda cnt: pytest.fail("used padded windows"))
        got = _gpu._gextract_frame("vc", iv, 1, ["vc"], None, res=r)
        pd.testing.assert_frame_equal(got, ref, check_exact=not bidirect)
    finally:
        pm.gvtrack_rm("vc")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pairs", ["full", "sparse", "none"])
@pytest.mark.parametrize("bidirect,strand", [(False, 1), (False, -1), (True, 1)])
def test_one_edit_potts_general_intervals(examples, device, pairs, bidirect, strand):
    from _potts_oracle import potts_ref_model

    model = potts_ref_model(7, pairs, SEED)
    pm.gvtrack_create("vc", None, "potts.max",
                      params=dict(model, bidirect=bidirect, strand=strand, extend=False, max_edits=1))
    iv = pm.gintervals(["chr1", "chr1", "chr2"], [2, 330, 299800], [8, 580, 300000])
    try:
        ref = pm.gextract("vc", iv, iterator=iv, progress=False)
        r = _gpu.Resident(device=device, chunk=40)
        got = _gpu._gextract_frame("vc", iv, iv, ["vc"], None, res=r)
        pd.testing.assert_frame_equal(got, ref, check_exact=not bidirect)
    finally:
        pm.gvtrack_rm("vc")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("func", ["pwm.max", "kmer.count", "potts.max+", "potts.max-", "potts.max2"])
def test_gextract_variants_device_matches_native(examples, device, func):
    """Saturation, a listed variant set and score_thresh give the native rows and values."""
    from _potts_oracle import potts_ref_model

    rng = np.random.default_rng(SEED)
    if func == "pwm.max":
        pm.gvtrack_create("vv", None, func="pwm.max", pssm=_pssm(rng), bidirect=True, extend=True)
    elif func == "kmer.count":
        pm.gvtrack_create("vv", None, func="kmer.count", kmer="ACG", extend=True)
    else:
        model = potts_ref_model(7, "full", SEED)
        bidirect, strand = func[-1] == "2", -1 if func[-1] == "-" else 1
        pm.gvtrack_create("vv", None, "potts.max",
                          params=dict(model, bidirect=bidirect, strand=strand, extend=True))
        pm.gvtrack_iterator("vv", sshift=-3, eshift=-3)
    iv = pm.gintervals(["chr1", "chr2"], [1000, 0], [1040, 30])
    listed = pm.gseq_extract(pm.gintervals("chr1", 1010, 1016))
    variants = pd.DataFrame({"chrom": "chr1", "start": np.arange(1010, 1016),
                             "ref": list(listed[0].upper()), "alt": "T"})
    variants = variants[variants["ref"] != "T"]
    try:
        vals = pm.gextract("vv", iv, iterator=1)["vv"]
        thresh = float(np.nanmin(vals) + np.nanmax(vals)) / 2
        for kw in ({}, {"variants": variants}, {"score_thresh": thresh}):
            ref = pm.gextract_variants("vv", iv, iterator=1, **kw)
            got = pm.gextract_variants("vv", iv, iterator=1, device=device, **kw)
            assert ref is not None and len(ref)
            pd.testing.assert_frame_equal(got, ref, rtol=1e-6)
    finally:
        pm.gvtrack_rm("vv")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("strand,shift", [(1, -16), (-1, 19)])
def test_single_run_potts(examples, device, strand, shift, monkeypatch):
    from _potts_oracle import potts_ref_model

    from pymisha import _gpu_seq

    model = potts_ref_model(9, "full", SEED)
    pm.gvtrack_create("single_run", None, "potts.max",
                      params=dict(model, bidirect=False, strand=strand, extend=True))
    pm.gvtrack_iterator("single_run", sshift=shift, eshift=shift)
    try:
        start = 0 if shift < 0 else 495000
        iv = pm.gintervals("chr1", start, start + 5000)
        ref = pm.gextract("single_run", iv, iterator=1)
        monkeypatch.setattr(_gpu_seq, "_potts_contiguous", lambda *a: pytest.fail("run not recognized"))
        got = pm.gextract("single_run", iv, iterator=1, device=device)
        pd.testing.assert_frame_equal(got, ref, check_exact=True)
    finally:
        pm.gvtrack_rm("single_run")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("strand", [1, -1])
def test_substitution_deltas(examples, device, strand):
    from _potts_oracle import potts_ref_model

    from pymisha import _gpu_seq

    r = _gpu.Resident(device=device)
    cfg = dict(potts_ref_model(11, "full", SEED), bidirect=False, strand=strand, extend=True)
    sc = _gpu_seq._PottsVt(r, cfg, "potts.max")
    t = r.torch
    codes = t.arange(128, device=device) % 4
    sq = {"codes": codes, "held": t.tensor([128], device=device), "off": t.tensor([0], device=device)}
    starts = t.arange(10, 20, device=device).repeat_interleave(52)
    pos = starts + (t.arange(len(starts), device=device) // 4) % 13 - 1
    alt = t.arange(len(starts), device=device) % 4
    got = t.empty_like(starts, dtype=t.float64)
    assert _gpu_seq._potts_substitutions(sc, sq, starts * 0, starts, starts + 1, (pos, alt), got)
    idx = starts[:, None] + t.arange(11, device=device)
    edited = t.where(idx == pos[:, None], alt[:, None], codes[idx])
    expected = _gpu_seq.potts_windows(edited, sc.model, sc.icpt, 1, strand == -1)
    t.testing.assert_close(got, expected[:, 0].float().double(), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_delta_cancellation(examples, device):
    from pymisha import _gpu_seq

    r = _gpu.Resident(device=device)
    cfg = dict(e=np.array([[1e20, 1., 2., 3.]]), bidirect=False, extend=True)
    sc = _gpu_seq._PottsVt(r, cfg, "potts.max")
    t = r.torch
    sq = {"codes": t.tensor([0], device=device), "held": t.tensor([1], device=device),
          "off": t.tensor([0], device=device)}
    starts = t.zeros(256, dtype=t.long, device=device)
    got = t.empty_like(starts, dtype=t.float64)
    assert _gpu_seq._potts_substitutions(sc, sq, starts, starts, starts + 1,
                                         (starts, starts + 1), got)
    assert (got == 1.).all()
