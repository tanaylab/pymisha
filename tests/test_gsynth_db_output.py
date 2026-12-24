"""gsynth_sample, gsynth_random and gsynth_replace_kmer refuse an output that is a file of the
working database (R misha's .gsynth_check_not_db_file, test-gsynth-chunks.R)."""
import hashlib
import os

import numpy as np
import pytest

import pymisha as pm

REFUSED = "a file of the current database$"


@pytest.fixture
def genome(tmp_path):
    """A database of two chromosomes of 10000 random bases, and the same genome as a FASTA."""
    rng = np.random.default_rng(60427)
    seqs = ["".join(rng.choice(list("ACGT"), 10000)) for _ in range(2)]
    fastas = []
    for i, seq in enumerate(seqs, 1):
        fasta = tmp_path / f"chr{i}.fasta"
        fasta.write_text(f">chr{i}\n{seq}\n")
        fastas.append(str(fasta))
    db = tmp_path / "db"
    pm.gdb_create(str(db), fastas, db_format="per-chromosome")
    pm.gdb_init(str(db))
    fa = tmp_path / "g.fa"
    fa.write_text(f">chr1\n{seqs[0]}\n>chr2\n{seqs[1]}\n")
    (tmp_path / "g.fa.fai").write_text("chr1\t10000\t6\t10000\t10001\nchr2\t10000\t10013\t10000\t10001\n")
    return tmp_path, db, fa


def _md5(files):
    return [hashlib.md5(open(f, "rb").read()).hexdigest() for f in files]


def _run(fn, out, fmt, model):
    iv = pm.gintervals(["chr1", "chr2"], 0, 10000)
    if fn == "one":
        pm.gsynth_sample(model, str(out), output_format=fmt, intervals=iv, seed=60427)
    elif fn == "chunked":
        pm.gsynth_sample(model, str(out), output_format=fmt, intervals=iv, seed=60427, max_chunk_size=5000,
                         num_cores=1)
    elif fn == "random":
        pm.gsynth_random(intervals=iv, output=str(out), output_format=fmt, seed=60427)
    else:
        pm.gsynth_replace_kmer("CG", "GC", intervals=iv, output=str(out), output_format=fmt)


FNS = ["one", "chunked", "random", "replace"]


def test_an_output_that_is_a_file_of_the_database_is_refused(genome, monkeypatch):
    tmp, db, fa = genome
    model = pm.gsynth_train({"expr": "1", "breaks": [0, 2]}, k=2, iterator=200)

    def check(outs, files):
        before = _md5(files)
        for out in outs:
            for fn in FNS:
                for fmt in ("fasta", "misha"):
                    with pytest.raises(ValueError, match=REFUSED):
                        _run(fn, out, fmt, model)
                    assert _md5(files) == before

    db_files = [db / "chrom_sizes.txt", db / "seq" / "chr1.seq", db / "seq" / "chr2.seq"]
    db_md5 = _md5(db_files)
    os.symlink(db / "seq" / "chr1.seq", tmp / "link.seq")
    os.link(db / "chrom_sizes.txt", tmp / "hard.txt")
    with monkeypatch.context() as m:
        m.chdir(db)
        check(["seq/chr1.seq", "./seq/../chrom_sizes.txt"], db_files)
    check([db_files[1], tmp / "link.seq", tmp / "hard.txt"], db_files)
    # an output whose .fai is a file of the database is refused as a FASTA, written as misha
    os.symlink(db / "seq" / "chr2.seq", tmp / "o.seq.fai")
    with pytest.raises(ValueError, match=REFUSED):
        _run("one", tmp / "o.seq", "fasta", model)
    _run("one", tmp / "o.seq", "misha", model)
    assert os.path.getsize(tmp / "o.seq") == 20000
    assert _md5(db_files) == db_md5

    pm.gsetroot(str(fa))
    fa_files = [fa, tmp / "g.fa.fai"]
    fa_md5 = _md5(fa_files)
    os.symlink(fa, tmp / "link.fa")
    os.symlink(tmp / "g.fa.fai", tmp / "o.fa.fai")
    check([fa, tmp / "link.fa"], fa_files)
    for fn in FNS:
        with pytest.raises(ValueError, match=REFUSED):
            _run(fn, tmp / "o.fa", "fasta", model)
    assert _md5(fa_files) == fa_md5
    assert not os.path.exists(tmp / "o.fa")
    # an output elsewhere is written
    for fn in FNS:
        out = tmp / f"new_{fn}.fa"
        _run(fn, out, "fasta", model)
        assert os.path.getsize(out) > 20000


def test_the_sequence_directory_is_listed_only_when_the_output_can_be_one_of_its_files(genome, monkeypatch):
    from pymisha.gsynth import _check_not_db_file

    tmp, db, _ = genome
    walks = []
    walk = os.walk
    monkeypatch.setattr(os, "walk", lambda *args, **kwargs: walks.append(args) or walk(*args, **kwargs))

    def count(call):
        walks.clear()
        call()
        return len(walks)

    def check(out, fmt="misha"):
        return lambda: _check_not_db_file(str(out), fmt)

    def refused(out):
        def call():
            with pytest.raises(ValueError, match=REFUSED):
                _check_not_db_file(str(out), "misha")
        return call

    # an existing output elsewhere, a link to one, and its .fai: nothing is listed
    out = tmp / "o.fa"
    out.write_text("old\n")
    (tmp / "o.fa.fai").write_text("old\n")
    os.symlink(out, tmp / "l.fa")
    assert count(check(out, "fasta")) == 0
    assert count(check(tmp / "l.fa", "fasta")) == 0
    assert count(check(tmp / "new.fa", "fasta")) == 0
    assert count(refused(db / "chrom_sizes.txt")) == 0

    # an output in the sequence directory, a link into it and a hard link to one of its files
    (db / "seq" / "x.seq").write_text("old\n")
    assert count(refused(db / "seq" / "x.seq")) == 1
    refused(db / "seq" / "chr1.seq")()
    os.symlink(db / "seq" / "chr2.seq", tmp / "l.seq")
    refused(tmp / "l.seq")()
    os.link(db / "seq" / "chr1.seq", tmp / "h.seq")
    refused(tmp / "h.seq")()
    (tmp / "h2.seq").write_text("old\n")
    os.link(tmp / "h2.seq", tmp / "h3.seq")
    assert count(check(tmp / "h2.seq")) == 1

    # a sequence file that is a link to a file elsewhere with the same name
    ext = tmp / "ext"
    ext.mkdir()
    os.rename(db / "seq" / "chr2.seq", ext / "chr2.seq")
    os.symlink(ext / "chr2.seq", db / "seq" / "chr2.seq")
    refused(ext / "chr2.seq")()
