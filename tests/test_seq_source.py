"""seq=: the bases of a second genome, while the tracks stay in the open database.

Every read with seq= is compared against opening that genome as its own database and reading
the same windows there.
"""

import json
import multiprocessing
import os
import shutil

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel

import pymisha as pm
from pymisha import ml

SEED = 60427
_SEQ_LEN, _BINS, _BIN = 2048, 32, 32


@pytest.fixture(autouse=True)
def _no_progress(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)


@pytest.fixture(scope="module", autouse=True)
def db(tmp_path_factory):
    """A copy of the test database: the model tests create tracks in it."""
    root = tmp_path_factory.mktemp("seq_source") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield str(root)
    pm.gdb_init(str(TESTDB_ROOT))


def write_fasta(path, records, width=80):
    """A FASTA of (name, sequence) records, *width* bases a line, and its .fai."""
    fai, off = [], 0
    with open(path, "w") as f:
        for name, s in records:
            head = f">{name}\n"
            body = "".join(s[i:i + width] + "\n" for i in range(0, len(s), width))
            f.write(head + body)
            fai.append(f"{name}\t{len(s)}\t{off + len(head)}\t{width}\t{width + 1}\n")
            off += len(head) + len(body)
    with open(f"{path}.fai", "w") as f:
        f.write("".join(fai))
    return str(path)


def read_fasta(path):
    """The records of a FASTA, in order."""
    out, name = {}, None
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                name = line[1:].strip()
                out[name] = []
            else:
                out[name].append(line.strip())
    return {name: "".join(parts) for name, parts in out.items()}


@pytest.fixture(scope="module")
def other(tmp_path_factory, db):
    """A designed genome over the database's coordinates: every chromosome rotated by 100 bases."""
    chroms = pm.gintervals_all()
    seqs = [s.upper() for s in pm.gseq_extract(chroms)]
    return write_fasta(tmp_path_factory.mktemp("genomes") / "designed.fa",
                       [(str(c), s[100:] + s[:100]) for c, s in zip(chroms["chrom"], seqs, strict=True)])


@pytest.fixture(scope="module")
def other_db(tmp_path_factory, other):
    """The same genome as a database root of its own: chrom_sizes.txt, tracks/ and seq/."""
    root = tmp_path_factory.mktemp("designed_db")
    (root / "tracks").mkdir()
    (root / "seq").mkdir()
    with open(root / "chrom_sizes.txt", "w") as sizes:
        for name, seq in read_fasta(other).items():
            (root / "seq" / f"{name}.seq").write_text(seq)
            sizes.write(f"{name}\t{len(seq)}\n")
    return str(root)


def loci(n=20, width=2000, seed=5):
    iv = ml.gsample_random(n, width, seed=seed)
    iv["strand"] = np.where(np.arange(len(iv)) % 3 == 0, -1, 1)
    return iv


def in_genome(root, call):
    """*call* with *root* as the open database; the test database is restored afterwards."""
    here = pm.gdb_info()["path"]
    pm.gsetroot(str(root))      # a FASTA or a database root, as seq= takes it
    try:
        return call()
    finally:
        pm.gdb_init(here)


# ----------------------------------------------------------------------------- gseq_onehot


def test_gseq_onehot_reads_the_other_genome(other):
    iv = loci()
    here = pm.gseq_onehot(iv)
    got = pm.gseq_onehot(iv, seq=other)
    np.testing.assert_array_equal(pm.gseq_onehot(iv, seq=other, codes=True),
                                  np.where(got.any(axis=1), got.argmax(axis=1), 4))
    np.testing.assert_array_equal(got, in_genome(other, lambda: pm.gseq_onehot(iv)))
    assert not np.array_equal(got, here)
    # padding, another dtype and the strand go the same way
    edge = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [-10, 90], "end": [90, 190],
                         "strand": [1, -1]})
    np.testing.assert_array_equal(
        pm.gseq_onehot(edge, pad=True, dtype=np.float32, seq=other),
        in_genome(other, lambda: pm.gseq_onehot(edge, pad=True, dtype=np.float32)))
    np.testing.assert_array_equal(pm.gseq_onehot(iv), here)     # the open database is unchanged


def test_gseq_onehot_reads_a_database_root(other, other_db):
    iv = loci()
    np.testing.assert_array_equal(pm.gseq_onehot(iv, seq=other_db), pm.gseq_onehot(iv, seq=other))
    np.testing.assert_array_equal(pm.gseq_onehot(iv, seq=other_db),
                                  in_genome(other_db, lambda: pm.gseq_onehot(iv)))


def test_gseq_onehot_reads_an_indexed_genome(tmp_path, other, other_db):
    """An indexed genome (seq/genome.idx) reads by chrom id, so the chromosomes must be those of
    that genome: here it lists them in another order than the open database does."""
    root = tmp_path / "indexed"
    shutil.copytree(other_db, root)
    lines = (root / "chrom_sizes.txt").read_text().splitlines(keepends=True)
    (root / "chrom_sizes.txt").write_text("".join(lines[::-1]))      # chrX, chr2, chr1
    pm.gdb_convert_to_indexed(groot=str(root), validate=False)
    assert (root / "seq" / "genome.idx").exists()
    assert (pm._pymisha.pm_gdb_chrom_order(str(root))[0]
            != [str(c) for c in pm.gintervals_all()["chrom"]])      # other chrom ids
    iv = loci()
    np.testing.assert_array_equal(pm.gseq_onehot(iv, seq=str(root)), pm.gseq_onehot(iv, seq=other))
    np.testing.assert_array_equal(pm.gseq_onehot(iv, seq=str(root)),
                                  in_genome(str(root), lambda: pm.gseq_onehot(iv)))


def test_seq_errors(tmp_path, other):
    iv = loci(4)
    with pytest.raises(FileNotFoundError, match="no FASTA file or database root"):
        pm.gseq_onehot(iv, seq=str(tmp_path / "nothing.fa"))
    (tmp_path / "plain").mkdir()
    with pytest.raises(FileNotFoundError, match="no chrom_sizes.txt"):
        pm.gseq_onehot(iv, seq=str(tmp_path / "plain"))
    bare = tmp_path / "unindexed.fa"
    bare.write_text(">chr1\nACGT\n")
    with pytest.raises(FileNotFoundError, match="samtools faidx"):
        pm.gseq_onehot(iv, seq=str(bare))
    with pytest.raises(ValueError, match="must be the path of a FASTA"):
        pm.gseq_onehot(iv, seq=17)
    with pytest.raises(ValueError, match="needs x given as intervals"):
        pm.gseq_onehot(["ACGT"], seq=other)
    with pytest.raises(ValueError, match="sequence is False"):
        pm.gextract_windows(iv, "dense_track", width=200, sequence=False, seq=other)


def test_seq_must_hold_the_chromosomes_of_the_database(tmp_path):
    iv = pm.gintervals(["chr1", "chr2"], [1000, 1000], [3000, 3000])
    short = write_fasta(tmp_path / "short.fa", [("chr1", "A" * 500000), ("chr2", "C" * 299999)])
    with pytest.raises(ValueError, match="gives chr2 299999 bp, the database gives it 300000 bp"):
        pm.gseq_onehot(iv, seq=short)
    missing = write_fasta(tmp_path / "one.fa", [("chr1", "A" * 500000)])
    with pytest.raises(ValueError, match="has no chromosome chr2"):
        pm.gseq_onehot(iv, seq=missing)
    named = write_fasta(tmp_path / "named.fa", [("1", "A" * 500000), ("2", "C" * 300000)])
    with pytest.raises(ValueError, match="it has 1; the names must be the database's"):
        pm.gseq_onehot(iv, seq=named)
    # only the chromosomes that are read must match
    one = pm.gintervals("chr1", 1000, 3000)
    np.testing.assert_array_equal(pm.gseq_onehot(one, seq=short), pm.gseq_onehot(one, seq=missing))


# ----------------------------------------------------------------------------- gextract_windows


def test_gextract_windows_keeps_the_tracks_of_the_database(other):
    iv = loci()
    kw = {"width": 1000, "signal_width": 500, "binsize": 50}
    want = pm.gextract_windows(iv, {"d": "dense_track"}, **kw)
    got = pm.gextract_windows(iv, {"d": "dense_track"}, seq=other, **kw)
    np.testing.assert_array_equal(got.y, want.y)
    pd.testing.assert_frame_equal(got.intervals, want.intervals)
    pd.testing.assert_frame_equal(got.dropped, want.dropped)
    assert not np.array_equal(got.x, want.x)
    np.testing.assert_array_equal(got.x, in_genome(other, lambda: pm.gseq_onehot(
        want.intervals[["chrom", "start", "end", "strand"]])))
    # jitter and the count filters read the same windows
    jit = {"width": 1000, "jitter": 100, "binsize": 50, "min_counts": 0}
    a = pm.gextract_windows(iv, "dense_track", seq=other, **jit)
    b = pm.gextract_windows(iv, "dense_track", **jit)
    np.testing.assert_array_equal(a.y, b.y)
    assert a.x.shape == b.x.shape and not np.array_equal(a.x, b.x)


# ----------------------------------------------------------------------------- WindowDataset


def make_ds(**kw):
    args = {"tracks": {"d": "dense_track", "d2": "dense_track * 2"}, "width": 1000, "binsize": 50,
            "signal_width": 500, "batch_size": 8, "seed": SEED}
    args.update(kw)
    return ml.WindowDataset(args.pop("intervals", loci()), **args)


OPTIONS = {
    "plain": {},
    "padded, shifted and flipped": {"pad": True, "shift_max": 30, "reverse_complement": True},
    "cropped": {"samples_per_region": 2, "shift_max": 20, "reverse_complement": True, "pad": True},
    "bin sizes": {"binsize": {"d": 50, "d2": 1}, "shift_tracks": ["d2"], "shift_max": 20,
                  "reverse_complement": True},
    "ranked": {"rank": 1, "world_size": 3, "shuffle": True, "shift_max": 30},
}


@pytest.mark.parametrize("options", list(OPTIONS.values()), ids=list(OPTIONS))
def test_dataset_reads_the_other_genome(other, options):
    iv = loci()
    plain, with_seq = make_ds(intervals=iv, **options), make_ds(intervals=iv, seq=other, **options)
    assert len(plain) == len(with_seq)
    for i in range(len(plain)):
        x, y, meta = with_seq[i]
        wx, wy, wmeta = plain[i]
        pd.testing.assert_frame_equal(meta, wmeta)          # the same windows, drawn the same way
        for size, array in (y.items() if isinstance(y, dict) else [(None, y)]):
            np.testing.assert_array_equal(array, wy if size is None else wy[size])
        assert not np.array_equal(x, wx)
        cols = ["chrom", "start", "end"] + (["strand"] if "strand" in meta else [])
        np.testing.assert_array_equal(
            x, in_genome(other, lambda m=meta: pm.gseq_onehot(m[cols], pad=True)))


def test_dataset_seq_in_the_spec(other):
    iv = loci()
    ds = make_ds(intervals=iv, seq=other, shift_max=10)
    assert ds.seq == os.path.abspath(other)
    assert ds.spec["seq"] == ds.seq and json.loads(ds.spec.to_json())["seq"] == ds.seq
    again = ml.WindowDataset.from_spec(ds.spec, iv)
    assert again.seq == ds.seq
    np.testing.assert_array_equal(again[0][0], ds[0][0])
    assert "seq" not in make_ds().spec


def test_dataset_refuses_a_genome_that_does_not_match(tmp_path):
    short = write_fasta(tmp_path / "short.fa", [("chr1", "A" * 499999)])
    with pytest.raises(ValueError, match="499999 bp, the database gives it 500000 bp"):
        make_ds(intervals=pm.gintervals("chr1", 1000, 3000), seq=short)


def test_dataset_windows_and_read_of_another_genome(other):
    """The same windows read from two genomes: ds.windows of one, ds.read of the other."""
    iv = loci()
    here = make_ds(intervals=iv, shift_max=30, reverse_complement=True)
    there = make_ds(intervals=iv, shift_max=30, reverse_complement=True, seq=other)
    table = here.windows(range(8))
    a, ya, _ = here.read(table)
    b, yb, meta = there.read(table)
    pd.testing.assert_frame_equal(meta, table)
    np.testing.assert_array_equal(ya, yb)       # the tracks are the database's
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(b, in_genome(other, lambda: pm.gseq_onehot(
        table[["chrom", "start", "end", "strand"]])))


# ----------------------------------------------------------------------------- models


def model():
    return GcModel(_SEQ_LEN, _BINS, _BIN)


def test_gtrack_create_from_model_scores_the_other_genome(other, other_db):
    """The track seq= writes is the one the second genome's own database writes."""
    want = in_genome(other_db, lambda: (pm.gtrack_create_from_model(model(), prefix="own_"),
                                        pm.gextract("own_gc", pm.gintervals_all(), iterator=_BIN))[1])
    pm.gtrack_create_from_model(model(), prefix="here_")
    tracks = pm.gtrack_create_from_model(model(), prefix="seq_", seq=other)
    pm._pymisha.pm_dbreload()
    try:
        assert tracks == ["seq_gc", "seq_idx"]
        got = pm.gextract("seq_gc", pm.gintervals_all(), iterator=_BIN)
        assert got[["chrom", "start", "end"]].equals(want[["chrom", "start", "end"]])
        np.testing.assert_array_equal(got["seq_gc"].to_numpy(), want["own_gc"].to_numpy())
        assert not np.array_equal(got["seq_gc"].to_numpy(),
                                  pm.gextract("here_gc", pm.gintervals_all(), iterator=_BIN)
                                  ["here_gc"].to_numpy())
        # a FASTA and the same genome as a database root give the same track
        pm.gtrack_create_from_model(model(), prefix="root_", seq=other_db)
        pm._pymisha.pm_dbreload()
        np.testing.assert_array_equal(
            pm.gextract("root_gc", pm.gintervals_all(), iterator=_BIN)["root_gc"].to_numpy(),
            got["seq_gc"].to_numpy())
    finally:
        for name in ("here_gc", "here_idx", "seq_gc", "seq_idx", "root_gc", "root_idx"):
            pm.gtrack_rm(name, force=True)
        pm._pymisha.pm_dbreload()


def test_gtrack_create_from_model_ranks_must_agree_on_seq(other, tmp_path):
    staging = str(tmp_path / "staging")
    pm.gtrack_create_from_model(model(), heads=["gc"], prefix="r_", rank=0, world_size=2,
                                staging=staging, seq=other)
    # the two values are left out of the message when their paths are long
    with pytest.raises(ValueError, match="rank 0 (has seq|and this call differ in seq)"):
        pm.gtrack_create_from_model(model(), heads=["gc"], prefix="r_", rank=1, world_size=2,
                                    staging=staging)
    pm.gtrack_create_from_model(model(), heads=["gc"], prefix="r_", rank=1, world_size=2,
                                staging=staging, seq=other)
    try:
        assert pm.gtrack_create_from_model_finish(staging) == ["r_gc"]
        pm.gtrack_create_from_model(model(), heads=["gc"], prefix="whole_", seq=other)
        pm._pymisha.pm_dbreload()
        np.testing.assert_array_equal(
            pm.gextract("r_gc", pm.gintervals_all(), iterator=_BIN)["r_gc"].to_numpy(),
            pm.gextract("whole_gc", pm.gintervals_all(), iterator=_BIN)["whole_gc"].to_numpy())
    finally:
        for name in ("r_gc", "whole_gc"):
            pm.gtrack_rm(name, force=True)
        shutil.rmtree(staging, ignore_errors=True)
        pm._pymisha.pm_dbreload()


def test_ranks_of_the_other_genome_with_binsize(other, tmp_path):
    """seq and binsize together, whole and in ranks: both are recorded with the run."""
    kw = {"heads": ["gc"], "seq": other, "binsize": 20}
    for rank in range(2):
        pm.gtrack_create_from_model(model(), prefix="rb_", rank=rank, world_size=2, staging=tmp_path / "s", **kw)
    plan = json.loads((tmp_path / "s" / "rank-1.json").read_text())["plan"]
    assert (plan["seq"], plan["binsize"], plan["bin_size"]) == (other, 20, _BIN)
    pm.gtrack_create_from_model_finish(tmp_path / "s")
    pm.gtrack_create_from_model(model(), prefix="wb_", **kw)
    pm.gtrack_create_from_model(model(), prefix="hb_", heads=["gc"], binsize=20)
    try:
        got = pm.gextract(["rb_gc", "wb_gc", "hb_gc"], pm.gintervals_all(), iterator=20)
        np.testing.assert_array_equal(got["rb_gc"], got["wb_gc"])
        assert not np.array_equal(got["rb_gc"], got["hb_gc"])
    finally:
        for name in ("rb_gc", "wb_gc", "hb_gc"):
            pm.gtrack_rm(name, force=True)


def test_a_run_without_seq_records_what_it_always_did(tmp_path):
    """The record of a run without seq is the one pymisha wrote before seq existed."""
    staging = tmp_path / "plain"
    pm.gtrack_create_from_model(model(), heads=["gc"], prefix="p_", rank=0, world_size=1,
                                staging=str(staging))
    with open(next(staging.glob("rank-0.json"))) as f:
        assert "seq" not in json.load(f)["plan"]
    shutil.rmtree(staging, ignore_errors=True)


def test_the_model_cache_keeps_the_genomes_apart(other):
    """A window scored in one genome does not answer for the same window in the other."""
    from pymisha import _model_vt, _seq_source

    m = model()
    m.cache_key = "designed"
    root = _seq_source.source(other).root
    chrom_names = [str(c) for c in pm.gintervals_all()["chrom"]]
    span = _BINS * _BIN
    start = np.array([10000, 20000])
    off = start + (_SEQ_LEN - span) // 2
    w = _model_vt.Windows(np.zeros(2, dtype=np.int64), start, off, off + span)
    pm.gvtrack_cache_clear()
    try:
        here = _model_vt.run_model(m, w, chrom_names, bins=_BINS, name="")
        there = _model_vt.run_model(m, w, chrom_names, bins=_BINS, name="", seq_root=root)
        assert _model_vt._CACHE.nbytes > 0
        again = _model_vt.run_model(m, w, chrom_names, bins=_BINS, name="", seq_root=root)
        np.testing.assert_array_equal(there, again)
        assert not np.array_equal(here, there)
        # what the other genome's own database scores
        want = in_genome(other, lambda: _model_vt.run_model(model(), w, chrom_names, bins=_BINS,
                                                            name=""))
        np.testing.assert_array_equal(there, want)
    finally:
        pm.gvtrack_cache_clear()


def test_several_models_score_the_other_genome(other, other_db):
    """Models on threads of their own read the second genome, as one model does."""
    want = in_genome(other_db, lambda: (pm.gtrack_create_from_model(model(), heads=["gc"], prefix="one_"),
                                        pm.gextract("one_gc", pm.gintervals_all(), iterator=_BIN))[1])
    pm.gtrack_create_from_model([model(), model()], heads=["gc"], prefix="two_", seq=other)
    pm._pymisha.pm_dbreload()
    try:
        np.testing.assert_array_equal(
            pm.gextract("two_gc", pm.gintervals_all(), iterator=_BIN)["two_gc"].to_numpy(),
            want["one_gc"].to_numpy())
    finally:
        pm.gtrack_rm("two_gc", force=True)
        pm._pymisha.pm_dbreload()


def _batch_digest(args):
    ds, i = args
    x, y, meta = ds[i]
    return x.tobytes(), y.tobytes(), meta["index"].tolist()


def test_dataset_reads_the_other_genome_in_a_fork_pool(other):
    """Forked workers read the genome the parent resolved, with no root of their own."""
    ds = make_ds(seq=other, shuffle=True, prefetch=2, shift_max=20, reverse_complement=True)
    tasks = [(ds, i) for i in range(len(ds))]
    serial = [_batch_digest(t) for t in tasks]
    with multiprocessing.get_context("fork").Pool(2, initializer=ml._worker_init) as pool:
        assert pool.map(_batch_digest, tasks, chunksize=1) == serial


def test_a_corrected_index_is_read_again(tmp_path):
    fa = write_fasta(tmp_path / "g.fa", [("chr1", "ACGT" * 25)], width=100)
    pm.gdb_create(str(tmp_path / "db"), fa)
    prev = pm._shared._GROOT
    other = write_fasta(tmp_path / "other.fa", [("chr1", "GGCC" * 25)], width=100)
    good = (tmp_path / "other.fa.fai").read_text()
    link = tmp_path / "link.fa"
    link.symlink_to(other)
    try:
        pm.gdb_init(str(tmp_path / "db"))
        iv = pm.gintervals("chr1", 0, 100)
        for path in (other, str(link)):
            with open(f"{other}.fai", "w") as f:
                f.write(good.replace("\t100\t", "\t90\t", 1))
            with pytest.raises(ValueError, match="90 bp"):
                pm.gseq_onehot(iv, seq=path)
            with open(f"{other}.fai", "w") as f:
                f.write(good)
            assert pm.gseq_onehot(iv, seq=path).sum(axis=(0, 2)).tolist() == [0, 50, 50, 0]
    finally:
        pm.gdb_init(prev)
