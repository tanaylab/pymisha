"""gsynth_sample(device=...): the torch sampler against the model and the C++ sampler.

Runs on torch's CPU backend, and on CUDA when there is a GPU.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import pymisha as pm  # noqa: E402
import pymisha._shared as _shared  # noqa: E402
from pymisha import _gpu_edit as G  # noqa: E402

SEED = 60427
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _vtracks():
    pm.gvtrack_create("gc_frac", None, "kmer.frac", kmer="G")
    pm.gvtrack_create("c_frac", None, "kmer.frac", kmer="C")
    pm.gvtrack_create("cg_frac", None, "kmer.frac", kmer="CG", strand=1)


@pytest.fixture(scope="module")
def model_2d():
    """k=2 model on chr1 of the example database, stratified by G+C (5 bins) and CpG (4 bins)."""
    pm.gdb_init_examples()
    _vtracks()
    model = pm.gsynth_train(
        {"expr": "gc_frac + c_frac", "breaks": [0, 0.3, 0.4, 0.5, 0.6, 1]},
        {"expr": "cg_frac", "breaks": [0, 0.01, 0.02, 0.04, 1]},
        intervals=pm.gintervals("1", 0, 160_000), iterator=200, k=2)
    yield model
    for v in ("gc_frac", "c_frac", "cg_frac"):
        pm.gvtrack_rm(v)


@pytest.fixture(autouse=True)
def _vtracks_back():
    pm.gdb_init_examples()
    if "cg_frac" not in _shared._VTRACKS:
        _vtracks()


def _windows(n, L=1000, chrom="1", step=1500):
    return pm.gintervals([chrom] * n, np.arange(n) * step, np.arange(n) * step + L)


def _transitions(seqs, k):
    """(4**k, 4) counts of the base after each k-mer, k-mers of ACGT only."""
    x = seqs.long().cpu().numpy() if hasattr(seqs, "cpu") else G.encode(seqs)[0].reshape(len(seqs), -1).astype(np.int64)
    cnt = np.zeros((4 ** k, 4))
    L = x.shape[1]
    win = np.stack([x[:, i:L - k + i] for i in range(k + 1)], axis=-1)
    ok = (win < 4).all(-1)
    ctx = (win[..., :k] * (4 ** np.arange(k - 1, -1, -1))).sum(-1)
    np.add.at(cnt, (ctx[ok], win[..., k][ok]), 1)
    return cnt


def _probs(cdf):
    return np.diff(np.concatenate([np.zeros((len(cdf), 1)), cdf], axis=1), axis=1)


@pytest.mark.parametrize("dev", DEVICES)
def test_seed(dev, model_2d):
    iv = _windows(20, 500)
    x = pm.gsynth_sample(model_2d, intervals=iv, seed=SEED, n_samples=2, device=dev)
    assert x.shape == (40, 500) and x.dtype == torch.uint8 and x.device.type == dev
    assert torch.equal(x, pm.gsynth_sample(model_2d, intervals=iv, seed=SEED, n_samples=2, device=dev))
    assert not torch.equal(x, pm.gsynth_sample(model_2d, intervals=iv, seed=SEED + 1, n_samples=2, device=dev))
    np.random.seed(SEED)
    a = pm.gsynth_sample(model_2d, intervals=iv, device=dev)
    np.random.seed(SEED)
    assert torch.equal(a, pm.gsynth_sample(model_2d, intervals=iv, device=dev))
    # in the order of the rows, the samples of an interval one after the other, as without device
    two = pm.gsynth_sample(model_2d, intervals=iv, seed=SEED, n_samples=3, device=dev)
    reverse = pm.gsynth_sample(model_2d, intervals=iv.iloc[::-1], seed=SEED, n_samples=3, device=dev)
    assert two.shape == (60, 500)
    assert torch.equal(reverse, two.reshape(20, 3, 500).flip(0).reshape(60, 500))


@pytest.mark.parametrize("dev", DEVICES)
def test_mask_copy_and_n(dev, model_2d):
    # chr1 has N from 167280; the window holds 280 bases then N
    iv = pm.gintervals(["1", "1", "2"], [167_000, 20_000, 1_000], [168_000, 21_000, 2_000])
    mask = pm.gintervals(["1", "1", "2"], [20_100, 20_900, 1_500], [20_300, 21_500, 1_501])
    x = pm.gsynth_sample(model_2d, intervals=iv, mask_copy=mask, seed=SEED, n_samples=3, device=dev).cpu().numpy()
    ref = G.encode(pm.gseq_extract(pm.gintervals(["1", "1", "2"], [20_000, 167_000, 1_000],
                                                 [21_000, 168_000, 2_000])))[0].reshape(3, -1)
    ref = np.repeat(ref, 3, axis=0)
    keep = np.zeros_like(ref, dtype=bool)
    keep[0:3, 100:300] = keep[0:3, 900:] = True            # chr1:20000, rows 0-2
    keep[6:9, 500] = True                                   # chr2, rows 6-8
    keep |= ref == 4
    assert (ref[3:6, 280:] == 4).all()
    assert np.array_equal(x[keep], ref[keep])
    assert (x[~keep] < 4).all()
    assert not np.array_equal(x[~keep], ref[~keep])
    # without preserve_n the N stretch is sampled
    y = pm.gsynth_sample(model_2d, intervals=iv, preserve_n=False, seed=SEED, device=dev).cpu().numpy()
    assert (y < 4).all()


@pytest.mark.parametrize("dev", DEVICES)
def test_preserve_n_keeps_only_n(dev, tmp_path):
    """As the C++ sampler: preserve_n keeps N and n; other non-ACGT codes (R, Y, ...) are sampled."""
    rng = np.random.default_rng(SEED)
    seq = "".join(rng.choice(list("ACGT"), 2000))
    seq = seq[:1000] + "RYMKnnNNSW" + seq[1010:]
    fasta = tmp_path / "iupac.fa"
    fasta.write_text(">chr1\n" + "\n".join(seq[i:i + 60] for i in range(0, len(seq), 60)) + "\n")
    (tmp_path / "iupac.fa.fai").write_text("chr1\t2000\t6\t60\t61\n")
    pm.gsetroot(str(fasta))
    model = pm.gsynth_train(k=1)
    iv = pm.gintervals("chr1", 990, 1020)
    is_n = np.array([c in "Nn" for c in seq[990:1020]])
    x = pm.gsynth_sample(model, intervals=iv, preserve_n=True, seed=SEED, n_samples=50, device=dev).cpu().numpy()
    assert (x[:, is_n] == 4).all()
    assert (x[:, ~is_n] < 4).all()
    cpp = pm.gsynth_sample(model, intervals=iv, preserve_n=True, seed=SEED)[0]
    assert [c in "Nn" for c in cpp] == is_n.tolist()


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("expr", ["dense_track", "gc_frac + c_frac"])   # torch bins, CPU bins
def test_bins_as_the_cpu_sampler(dev, expr):
    """A model whose bin 0 always draws A and bin 1 always T: past the first k bases every base
    is set by the bin of the position k to its left, and equals the C++ sampler's."""
    breaks = [0, 0.1, 1] if expr == "dense_track" else [0, 0.4, 1]
    m = pm.gsynth_train({"expr": expr, "breaks": breaks}, intervals=pm.gintervals("1", 0, 100_000),
                        iterator=50, k=3)
    cdf = [np.tile([1.0, 1.0, 1.0, 1.0], (64, 1)), np.tile([0.0, 0.0, 0.0, 1.0], (64, 1))]
    m = replace(m, model_data={**m.model_data, "cdf": cdf})
    iv = pm.gintervals(["1"] * 6, np.arange(6) * 7000 + 13, np.arange(6) * 7000 + 613)
    x = G.decode(pm.gsynth_sample(m, intervals=iv, seed=SEED, device=dev))
    y = [s.upper() for s in pm.gsynth_sample(m, intervals=iv, seed=SEED)]
    v = pm.gextract(expr, iv, iterator=50)
    for i, (a, b) in enumerate(zip(x, y, strict=True)):
        assert a[3:] == b[3:]
        w = v[v["intervalID"] == i + 1]
        pos = iv["start"].iloc[i] + np.arange(3, 600) - 3
        val = w.iloc[np.searchsorted(w["start"].to_numpy(), pos, side="right") - 1].iloc[:, 3].to_numpy()
        assert a[3:] == "".join(np.where(val < breaks[1], "A", "T"))


@pytest.mark.parametrize("dev", DEVICES)
def test_rows_as_the_cpu_sampler(dev, model_2d):
    """A model whose every (bin, context) draws one base, the first k bases of each interval in
    mask_copy: nothing is random, so the rows equal the C++ sampler's, whatever the order of the
    intervals (repeated, overlapping, on several chromosomes), with n_samples, mask_copy,
    bin_merge and cell_merge."""
    m = model_2d
    rng = np.random.default_rng(SEED)
    cdf = [(np.arange(4)[None, :] >= rng.integers(0, 4, len(c))[:, None]).astype(float)
           for c in m.model_data["cdf"]]
    m = replace(m, model_data={**m.model_data, "cdf": cdf})
    iv = pm.gintervals(["2", "1", "X", "1", "2", "1", "1"], [0, 100, 5000, 2950, 4500, 100, 600],
                       [1000, 1100, 6000, 3950, 5500, 1100, 1600])
    first = iv.assign(end=iv["start"] + m.k)
    mask = pd.concat([first, pm.gintervals(["1", "2", "1"], [3000, 100, 500], [3100, 5000, 700])],
                     ignore_index=True)
    merge = [[{"from": (0.3, 0.5), "to": (0.5, 0.6)}], None]
    cm = [{"from": [0.55, 0.005], "to": [0.35, 0.03]}]
    for kw in ({}, {"bin_merge": merge}, {"cell_merge": cm}):
        x = G.decode(pm.gsynth_sample(m, intervals=iv, mask_copy=mask, n_samples=2, seed=SEED, device=dev, **kw))
        y = pm.gsynth_sample(m, intervals=iv, mask_copy=mask, n_samples=2, seed=SEED, **kw)
        assert len(x) == 14 and x == [s.upper() for s in y]
    assert len(set(x)) == 6          # one interval is given twice


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("cell", [(0.45, 0.015), (0.35, 0.05)])
def test_one_cell_frequencies(dev, cell, model_2d):
    """bin_merge maps every bin of each dimension to one bin: every window is sampled from the
    chosen (G+C, CpG) cell. The transitions of a large sample follow that cell's CDF, and agree
    with the C++ sampler's."""
    m = model_2d
    merge = [[{"from": (-np.inf, np.inf), "to": v}] for v in cell]
    flat = pm.gsynth_cell_merge(m, [{"from": list(cell), "to": list(cell)}])["source_flat"].iloc[0] - 1
    p = _probs(m.model_data["cdf"][flat])
    iv = _windows(100, 1000)          # chr1 0-150 kb: windows of many cells
    x = pm.gsynth_sample(m, intervals=iv, bin_merge=merge, n_samples=4, seed=SEED, device=dev)
    cnt = _transitions(x, 2)
    n = cnt.sum(1, keepdims=True)
    assert n.min() > 2000
    assert (np.abs(cnt / n - p) <= 5 * np.sqrt(p * (1 - p) / n) + 1e-9).all()
    # the C++ sampler with the same arguments
    y = pm.gsynth_sample(m, intervals=iv, bin_merge=merge, n_samples=4, seed=SEED)
    cy = _transitions(y, 2)
    ny = cy.sum(1, keepdims=True)
    pooled = (cnt + cy) / (n + ny)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n + 1 / ny))
    assert (np.abs(cnt / n - cy / ny) <= 5 * se + 1e-9).all()
    # the same with cell_merge, every other cell redirected to the chosen one: the same draws
    mids = [np.asarray(s["breaks"][:-1]) + np.diff(s["breaks"]) / 2 for s in m.dim_specs]
    cm = [{"from": [a, b], "to": list(cell)} for b in mids[1] for a in mids[0]]
    del cm[flat]
    z = pm.gsynth_sample(m, intervals=iv, cell_merge=cm, n_samples=4, seed=SEED, device=dev)
    assert torch.equal(x, z)


@pytest.mark.parametrize("dev", DEVICES)
def test_natural_bins_frequencies(dev, model_2d):
    """Windows in their own cells: (k+1)-mer frequencies agree with the C++ sampler's."""
    iv = _windows(100, 1000)
    x = pm.gsynth_sample(model_2d, intervals=iv, n_samples=4, seed=SEED, device=dev)
    y = pm.gsynth_sample(model_2d, intervals=iv, n_samples=4, seed=SEED)
    a, b = _transitions(x, 2).ravel(), _transitions(y, 2).ravel()
    pa, pb = a / a.sum(), b / b.sum()
    pooled = (a + b) / (a.sum() + b.sum())
    se = np.sqrt(pooled * (1 - pooled) * (1 / a.sum() + 1 / b.sum()))
    assert (np.abs(pa - pb) <= 5 * se).all()


@pytest.mark.parametrize("dev", DEVICES)
def test_gaps_of_different_lengths(dev, model_2d):
    """Gaps of different lengths between kept sites: the whole window sampled with the sites in
    mask_copy; or, on the CPU, the gaps themselves as intervals."""
    win = pm.gintervals("1", 30_000, 31_000)
    sites = pm.gintervals("1", [30_100, 30_420, 30_800], [30_150, 30_500, 30_830])
    x = pm.gsynth_sample(model_2d, intervals=win.iloc[[0, 0]], mask_copy=sites, seed=SEED, n_samples=3, device=dev)
    assert x.shape == (6, 1000)
    ref = G.encode(pm.gseq_extract(win))[0]
    rel = [(s - 30_000, e - 30_000) for s, e in zip(sites["start"], sites["end"], strict=True)]
    for s, e in rel:
        assert (x[:, s:e].cpu().numpy() == ref[s:e]).all()
    gaps = pm.gintervals_diff(win, sites)
    seqs = pm.gsynth_sample(model_2d, intervals=gaps, mask_copy=None, seed=SEED)
    assert [len(s) for s in seqs] == (gaps["end"] - gaps["start"]).tolist() == [100, 270, 300, 170]


def test_device_errors(model_2d):
    with pytest.raises(ValueError, match="one length"):
        pm.gsynth_sample(model_2d, intervals=pm.gintervals(1, [0, 10], [100, 120]), device="cpu")
    with pytest.raises(ValueError, match="output must be None"):
        pm.gsynth_sample(model_2d, "x.fa", intervals=_windows(2), device="cpu")
    with pytest.raises(ValueError, match="inside their chromosomes"):
        pm.gsynth_sample(model_2d, intervals=pm.gintervals(1, 499_900, 500_000).assign(end=500_100),
                         device="cpu")
    with pytest.raises(ValueError, match="bin_merge"):
        pm.gsynth_sample(model_2d, intervals=_windows(2), bin_merge=[None], device="cpu")
    assert pm.gsynth_sample(model_2d, intervals=pd.DataFrame({"chrom": [], "start": [], "end": []}),
                            device="cpu").shape == (0, 0)
