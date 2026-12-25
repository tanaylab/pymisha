"""gsynth_train, gsynth_score and gsynth_sample against values of R misha 5.20 on the test
database, and arguments R refuses or handles."""
import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm

SPARSE = {"expr": "sparse_track", "breaks": [0.2, 0.45, 0.5, 0.55, 1]}

# The counts of gsynth.train(list(expr = "sparse_track", breaks = c(0.2, 0.45, 0.5, 0.55, 1)), k = 1):
# a line per bin, the contexts A, C, G, T of the next base A, then of C, G and T
ONE = """2256 1167 974 1396 832 698 532 974 1071 114 698 1167 1662 1071 832 2256
1152 398 324 764 349 180 160 324 401 24 180 398 744 401 349 1152
828 326 268 450 236 142 132 268 291 22 142 326 512 291 236 828
1206 286 366 484 219 118 100 366 384 14 118 286 544 384 219 1206"""
THREE = """4390 2182 1881 2520 1575 1239 990 1881 2047 226 1239 2182 2970 2047 1575 4390
1922 781 663 1126 611 325 306 663 743 52 325 781 1226 743 611 1922
979 381 305 512 269 165 132 305 293 36 165 381 636 293 269 979
1531 371 435 604 295 185 134 435 485 12 185 371 646 485 295 1531"""
MASKED = """3092 1547 1295 1904 1091 834 702 1295 1399 154 834 1547 2258 1399 1091 3092
1561 617 548 938 490 258 238 548 614 40 258 617 1008 614 490 1561
801 313 256 406 216 135 116 256 247 30 135 313 512 247 216 801
1239 303 380 490 248 155 96 380 418 8 155 303 520 418 248 1239"""


@pytest.fixture(autouse=True)
def _db():
    pm.gdb_init(str(TESTDB_ROOT))


def _three():
    return pm.gintervals(["chr1", "chr1", "chr2"], [150, 40333, 1001], [30001, 90007, 120777])


def _mask(names=("chr1", "chr2")):
    return pd.DataFrame({"chrom": list(names), "start": [5000, 2000], "end": [20000, 50000]})


@pytest.mark.parametrize("scope, mask, counts, masked", [
    ("one", None, ONE, 0), ("three", None, THREE, 0), ("three", _mask(), MASKED, 63002),
    ("three", _mask(("1", "2")), MASKED, 63002)], ids=["one", "three", "mask", "mask_alias"])
@pytest.mark.parametrize("chunk", [None, 20000])
def test_train_on_a_sparse_track_without_an_iterator(scope, mask, counts, masked, chunk):
    """Only the bases of the track's intervals are counted."""
    iv = pm.gintervals("chr1", 0, 100000) if scope == "one" else _three()
    m = pm.gsynth_train(SPARSE, intervals=iv, mask=mask, k=1, max_chunk_size=chunk, num_cores=1)
    expected = [np.array(line.split(), dtype=np.uint64).reshape(4, 4).T for line in counts.splitlines()]
    for got, want in zip(m.model_data["counts"], expected, strict=True):
        np.testing.assert_array_equal(got, want)
    assert m.per_bin_kmers.tolist() == [int(e.sum()) for e in expected]
    assert (m.total_masked, m.total_n) == (masked, 0)


def test_train_on_two_dimensions_of_a_sparse_track():
    m = pm.gsynth_train(SPARSE, {"expr": "sparse_track*2", "breaks": [0, 1, 2]}, intervals=_three(), k=1)
    assert m.per_bin_kmers.tolist() == [33334, 12800, 0, 0, 0, 0, 6100, 8000]


def test_score_takes_a_mask_of_chromosome_aliases():
    iv = pm.gintervals("chr1", 0, 100000)
    m = pm.gsynth_train(intervals=iv, k=2)
    got = {}
    for name in ("1", "chr1"):
        mask = pd.DataFrame({"chrom": [name], "start": [0], "end": [50000]})
        track = f"score_mask_{name}"
        try:
            pm.gsynth_score(m, track, intervals=iv, mask=mask, resolution=100)
            got[name] = pm.gextract(track, iv, iterator=100)[track].to_numpy()
        finally:
            pm.gtrack_rm(track, force=True)
    np.testing.assert_array_equal(got["1"], got["chr1"])
    assert int(np.isnan(got["1"]).sum()) == 500     # as R misha


@pytest.fixture
def no_aa(tmp_path):
    """A database whose sequence holds neither AA nor TT, and its sequence."""
    rng = np.random.RandomState(60427)
    seq = "".join(rng.choice(["ACG", "CCG", "CGG"], 3000)).replace("AA", "AC").replace("TT", "GT")
    (tmp_path / "g.fa").write_text(f">chr1\n{seq}\n")
    pm.gdb_create(str(tmp_path / "db"), str(tmp_path / "g.fa"))
    pm.gdb_init(str(tmp_path / "db"))
    return seq


def test_a_bin_that_lacks_only_the_context_of_a_is_not_sparse(no_aa, recwarn):
    m = pm.gsynth_train(k=2, pseudocount=0)
    assert m.per_bin_kmers[0] > 10000
    s = pm.gsynth_sample(m, seed=60427)[0]
    train = no_aa + pm.gseq_revcomp(no_aa)
    for base in "ACGT":
        assert abs(s.count(base) / len(s) - train.count(base) / len(train)) < 0.02
    two = pm.gintervals(["chr1", "chr1"], [0, 10], [10, 5000])    # each starts without a context
    for seed in range(5):
        assert max(pm.gsynth_sample(m, intervals=two, seed=seed)[1].count(b) for b in "ACGT") < 3000
    pm.gsynth_score(m, "score", resolution=100, sparse_policy="uniform")
    v = pm.gextract("score", pm.gintervals("chr1", 100, 8000), iterator=100)["score"].to_numpy()
    assert not np.isclose(v, 100 * np.log(0.25)).any()
    assert not [w for w in recwarn if "sparse" in str(w.message)]


def test_seeds():
    iv = pm.gintervals("chr1", 0, 3000)
    two = pm.gintervals(["chr1", "chr1"], [0, 1000], [1000, 2000])
    m = pm.gsynth_train(intervals=iv, k=2)
    ways = [lambda s: pm.gsynth_sample(m, intervals=iv, seed=s), lambda s: pm.gsynth_random(intervals=iv, seed=s),
            lambda s: pm.gsynth_sample(m, intervals=two, seed=s, max_chunk_size=1000, num_cores=1)]
    for way in ways:
        assert way(60427) == way(60427.0) == way(np.int64(60427))
        assert way(-1) == way(-1) != way(1)
        assert way(2**40 + 5) == way(2**40 + 5)
        for bad in (2**64, -2**64, 0.5, float("nan"), "7"):
            with pytest.raises((TypeError, ValueError), match="seed"):
                way(bad)


@pytest.mark.parametrize("probs, message", [
    ({"A": 0, "C": 0, "G": 0, "T": 0}, "at least one positive"),
    ({"A": -1, "C": 1, "G": 1, "T": 1}, "non-negative"),
    ({"A": np.nan, "C": 1, "G": 1, "T": 1}, "finite")])
def test_nuc_probs_that_are_no_distribution(probs, message):
    with pytest.raises(ValueError, match=message):
        pm.gsynth_random(intervals=pm.gintervals("chr1", 0, 100), nuc_probs=probs)


def test_unsorted_breaks_are_sorted():
    iv = pm.gintervals("chr1", 0, 100000)
    m = [pm.gsynth_train({"expr": "dense_track", "breaks": b, "bin_merge": [{"from": [0, 0.1], "to": 0.15}]},
                         intervals=iv, iterator=100, k=2)
         for b in ([0, 0.1, 0.2, 0.3], [0.3, 0.1, 0.2, 0])]
    assert m[1].dim_specs == m[0].dim_specs
    assert m[1].per_bin_kmers.tolist() == m[0].per_bin_kmers.tolist()
    assert m[0].per_bin_kmers.sum() > 0


@pytest.mark.parametrize("compress", [False, True])
def test_save_keeps_the_breaks_exactly(tmp_path, compress):
    """Breaks taken from track values keep their bins in the loaded model (R misha PR)."""
    breaks = sorted(set(pm.gquantiles("dense_track", list(np.arange(0, 1.01, 0.1)), iterator=100)))
    model = pm.gsynth_train({"expr": "dense_track", "breaks": breaks}, k=1, iterator=100)
    path = str(tmp_path / ("m.zip" if compress else "m.gsm"))
    pm.gsynth_save(model, path, compress=compress)
    loaded = pm.gsynth_load(path)
    assert loaded.dim_specs[0]["breaks"] == model.dim_specs[0]["breaks"] == list(breaks)
    iv = pm.gintervals("chr1", 0, 100000)
    assert (pm.gsynth_sample(loaded, intervals=iv, seed=60427)
            == pm.gsynth_sample(model, intervals=iv, seed=60427))
