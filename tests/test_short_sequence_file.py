"""A chromosome whose sequence file holds fewer bases than chrom_sizes.txt gives the chromosome (a
truncated copy): what reads the sequence works with the bases there are, and reads nothing past
them. The results are those of a database whose chromosome ends where the file does."""

import os

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm

SIZE, THERE = 5000, 3103        # what chrom_sizes.txt says, and the bases in the file
K = 5


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    """(a database whose file is cut short, one whose chromosome has the bases of that file)"""
    root = tmp_path_factory.mktemp("short_seq")
    bases = "".join(np.random.default_rng(60427).choice(list("ACGTacgtN"), SIZE, p=[0.12] * 8 + [0.04]))
    out = []
    for name, size in (("cut", SIZE), ("whole", THERE)):
        (root / name).mkdir()
        fasta = root / name / "chr1.fa"
        fasta.write_text(f">chr1\n{bases[:size]}\n")
        pm.gdb_create(str(root / name / "db"), str(fasta), db_format="per-chromosome")
        out.append(str(root / name / "db"))
    seq, = [f for f in os.listdir(f"{out[0]}/seq") if f.endswith(".seq")]
    os.truncate(f"{out[0]}/seq/{seq}", THERE)
    yield out
    pm.gdb_init(str(TESTDB_ROOT))


def _on_both(dbs, func):
    got = []
    for db in dbs:
        pm.gvtrack_clear()
        pm.gdb_init(db)
        got.append(func())
    return got


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("k", [1, K, 8])
def test_gsynth_train_counts_the_bases_there_are(dbs, k, masked):
    # it counted what was in memory after them, and could crash
    def train():
        mask = pm.gintervals("chr1", [500, 3000], [600, 3050]) if masked else None
        return pm.gsynth_train(k=k, mask=mask, allow_parallel=False)

    cut, whole = _on_both(dbs, train)
    np.testing.assert_array_equal(np.asarray(cut.model_data["counts"][0]), np.asarray(whole.model_data["counts"][0]))
    assert (cut.total_kmers, cut.total_n, cut.total_masked) == (whole.total_kmers, whole.total_n, whole.total_masked)


def test_gsynth_writes_whole_chromosomes(dbs):
    pm.gdb_init(dbs[0])
    model = pm.gsynth_train(k=K, allow_parallel=False)
    there, = pm.gseq_extract(pm.gintervals_all())
    assert len(there) == THERE
    keep = pm.gintervals("chr1", 3000, 3300)
    for kw in ({"mask_copy": keep}, {"mask_copy": keep, "preserve_n": False}, {"preserve_n": True}):
        for seqs in (pm.gsynth_sample(model, output_format="vector", seed=60427, **kw),
                     pm.gsynth_random(output_format="vector", seed=60427, **kw)):
            seq, = seqs
            assert len(seq) == SIZE and set(seq.upper()) <= set("ACGTN")
            if "mask_copy" in kw:
                assert seq[3000:THERE] == there[3000:]
    replaced, = pm.gsynth_replace_kmer("CG", "GC", output_format="vector")
    assert len(replaced) == THERE


def test_gseq_functions_read_the_bases_there_are(dbs):
    def calls():
        scope = pm.gintervals("chr1", [0, 3000], [100, THERE])
        reach = pd.DataFrame({"chrom": "chr1", "start": [0, 3000], "end": [100, pm.gintervals_all()["end"][0]]})
        return [pm.gseq_extract(reach), *(pm.gseq_kmer_dist(reach, k=k) for k in (1, 6)),
                pm.gseq_kmer(pm.gseq_extract(reach), "ACG"), pm.gseq_extract(scope)]

    cut, whole = _on_both(dbs, calls)
    assert cut[0] == whole[0] == whole[-1]
    for a, b in zip(cut[1:3], whole[1:3], strict=True):
        pd.testing.assert_frame_equal(a, b)
    np.testing.assert_array_equal(cut[3], whole[3])
    # a fixed width is filled with N
    pm.gdb_init(dbs[0])
    onehot = np.asarray(pm.gseq_onehot(pd.DataFrame({"chrom": "chr1", "start": [3000], "end": [3200]})))
    by_base = onehot[0] if onehot.shape[-1] == 4 else onehot[0].T
    assert (by_base[THERE - 3000:].std(axis=1) == 0).all()


PSSM = pd.DataFrame(np.random.default_rng(60427).dirichlet(np.ones(4), 8), columns=list("ACGT"))
_PWM = {"pssm": PSSM, "prior": 0.01}
VTRACKS = {
    **dict.fromkeys(("pwm", "pwm.max", "pwm.max.pos"), _PWM),
    **{f: {**_PWM, "score_thresh": -8.0} for f in ("pwm.count", "pwm.edit_distance", "pwm.edit_distance.pos",
                                                   "pwm.max.edit_distance", "pwm.n_mutations",
                                                   "pwm.edit_distance.lse", "pwm.edit_distance.lse.pos")},
    "kmer.count": {"kmer": "ACG"}, "kmer.frac": {"kmer": "ACGTACGTA"}, "masked.count": {}, "masked.frac": {},
}


@pytest.mark.parametrize("func", VTRACKS)
@pytest.mark.parametrize("iterator", [7, 50])
def test_sequence_virtual_tracks_read_the_bases_there_are(dbs, func, iterator):
    # the intervals wholly within the file (with the bases a motif needs past them) have the values
    # of the whole database; those past it are computed without a read past the file
    def extract():
        kw = dict(VTRACKS[func])
        if func != "masked.count" and func != "masked.frac":
            kw["extend"] = True
        pm.gvtrack_create("v", None, func, sshift=-10, eshift=12, **kw)
        return pm.gextract("v", pm.gintervals_all(), iterator=iterator, colnames="v")

    cut, whole = _on_both(dbs, extract)
    inside = (cut["end"] <= THERE - 40).sum()
    np.testing.assert_array_equal(cut["v"][:inside], whole["v"][:inside])
    assert len(cut) == -(-SIZE // iterator)
