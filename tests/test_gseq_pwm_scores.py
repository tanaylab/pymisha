"""gseq_pwm(mode="scores") scores every window of a sequence; it has to give, bit
for bit, what the pwm virtual track gives at iterator=1 with extend=True."""

from __future__ import annotations

import numpy as np
import pytest

import pymisha as pm

_CFGS = [(True, 1), (False, 1), (False, -1)]


@pytest.fixture(autouse=True)
def _clean_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _pssm5():
    return np.array([
        [0.70, 0.10, 0.15, 0.05],
        [0.05, 0.60, 0.25, 0.10],
        [0.10, 0.15, 0.65, 0.10],
        [0.20, 0.10, 0.10, 0.60],
        [0.55, 0.20, 0.15, 0.10],
    ])


def _pssm12():
    m = np.random.default_rng(7).uniform(0.05, 1, size=(12, 4))
    return m / m.sum(axis=1, keepdims=True)


def _vs_track(pssm, chrom, start, end, prior, bidirect, strand, csize):
    pm.gvtrack_create("v", None, func="pwm", pssm=pssm, prior=prior,
                      bidirect=bidirect, strand=strand, extend=True)
    iv = pm.gintervals(chrom, start, end)
    x = pm.gextract("v", iv, iterator=1)["v"].to_numpy()
    n = end - start
    s = pm.gseq_extract(pm.gintervals(chrom, start, min(end + len(pssm) - 1, csize)))[0]
    y = pm.gseq_pwm(s, pssm, mode="scores", bidirect=bidirect, strand=strand,
                    prior=prior, end_pos=n, extend=True)[0][:n]
    pm.gvtrack_rm("v")
    return x, y


def _check(x, y):
    assert y.dtype == np.float32
    assert np.array_equal(y, x.astype(np.float32), equal_nan=True)


def test_scores_equal_pwm_vtrack_at_iterator_1():
    sizes = pm.gintervals_all()
    c1, c2 = sizes["chrom"].iloc[0], sizes["chrom"].iloc[1]
    csize = int(sizes["end"].iloc[0])
    ivs = [(c1, 1000, 1400), (c2, 50000, 50300), (c1, csize - 300, csize)]
    for prior in (0, 0.01):
        for bd, st in _CFGS:
            for pssm in (_pssm5(), _pssm12()):
                for chrom, a, b in ivs:
                    cs = int(sizes.loc[sizes["chrom"] == chrom, "end"].iloc[0])
                    _check(*_vs_track(pssm, chrom, a, b, prior, bd, st, cs))


def test_scores_minus_inf_on_n_windows(tmp_path):
    sq = "ACGTTGCA" * 5 + "NNN" + "TTGACCAG" * 5
    fa = tmp_path / "c.fa"
    fa.write_text(">chr1\n" + sq + "\n")
    root = tmp_path / "ndb"
    pm.gdb_create(str(root), str(fa), db_format="per-chromosome")
    pm.gdb_init(str(root))
    n = len(sq)
    chrom = pm.gintervals_all()["chrom"].iloc[0]
    for prior in (0, 0.01):
        for bd, st in _CFGS:
            x, y = _vs_track(_pssm5(), chrom, 0, n, prior, bd, st, n)
            _check(x, y)
            assert np.all(y[36:43] == -np.inf)


def test_scores_roi_and_extend():
    s = "acgtACGTac"
    pssm = np.eye(4) * 0.6 + 0.1
    cases = [
        ({}, [1, 2, 3, 4, 5, 6, 7]),
        ({"start_pos": 3, "end_pos": 8}, [3, 4, 5]),
        ({"start_pos": 3, "end_pos": 8, "extend": True}, [3, 4, 5, 6, 7]),
        ({"start_pos": 3, "end_pos": 8, "extend": 1}, [3, 4, 5, 6]),
    ]
    for bd, st in _CFGS:
        for kw, idx in cases:
            v = pm.gseq_pwm(s, pssm, mode="scores", bidirect=bd, strand=st, **kw)[0]
            assert np.array_equal(np.flatnonzero(~np.isnan(v)) + 1, idx)
            for i in idx:
                ref = pm.gseq_pwm(s[i - 1:i + 3], pssm, mode="lse", bidirect=bd, strand=st)[0]
                assert v[i - 1] == pytest.approx(ref, abs=1e-5)


def test_scores_shape():
    r = pm.gseq_pwm(["ACGTACGT", "AC", None], _pssm5(), mode="scores")
    assert isinstance(r, list)
    assert [None if v is None else len(v) for v in r] == [8, 2, None]
    assert np.all(np.isnan(r[1]))
    assert r[0].dtype == np.float32
    assert pm.gseq_pwm([], _pssm5(), mode="scores") == []


def test_scores_refusals():
    p = _pssm5()
    for kw in ({"spat_factor": [1, 2]}, {"neutral_chars": ["N"]}):
        with pytest.raises(ValueError, match='mode="scores"'):
            pm.gseq_pwm("ACGTACGT", p, mode="scores", **kw)
    with pytest.raises(ValueError, match='mode="scores"'):
        pm.gseq_pwm("AC-GTACGT", p, mode="scores")
    v = pm.gseq_pwm("AC-GTACGT", p, mode="scores", skip_gaps=False)[0]
    assert np.all(v[:3] == -np.inf)
    assert np.all(np.isfinite(v[3:5]))
