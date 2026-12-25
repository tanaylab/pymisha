"""The files ggenome_implant and the gsynth functions write: a failed call reports its error and
leaves what was there as it was."""
import os
import shutil

import pandas as pd
import pytest

import pymisha as pm

full_disk = pytest.mark.skipif(not os.path.exists("/dev/full"), reason="no /dev/full")

REF = ">chr1\n" + "ACGT" * 50 + "\n>chr2\n" + "GGCC" * 50 + "\n"
FAI = "chr1\t200\t6\t200\t201\nchr2\t200\t213\t200\t201\n"
IV = pd.DataFrame({"chrom": ["chr1"], "start": [10], "end": [14]})


@pytest.fixture
def ref(tmp_path):
    fa = tmp_path / "ref.fa"
    fa.write_text(REF)
    (tmp_path / "ref.fa.fai").write_text(FAI)
    return fa


@pytest.fixture
def db(tmp_path):
    """A database of one chromosome of 2000 bases, the current one of the test."""
    fa = tmp_path / "genome.fa"
    fa.write_text(">chr1\n" + "ACGTTGCAAC" * 200 + "\n")
    root = tmp_path / "db"
    pm.gdb_create(str(root), str(fa))
    pm.gdb_init(str(root))
    return root


def _files(directory):
    return sorted(os.listdir(directory))


@pytest.mark.parametrize("how", ["path", "symlink", "hardlink", "spelling", "index", "output_index"])
def test_implant_refuses_an_output_that_is_the_reference(ref, tmp_path, how):
    link = tmp_path / "link.fa"
    genome, out = ref, ref
    if how == "symlink":
        link.symlink_to(ref)
        out = link
    elif how == "hardlink":
        os.link(ref, link)
        out = link
    elif how == "spelling":
        out = f"{tmp_path}/./ref.fa"
    elif how == "index":
        out = f"{ref}.fai"
    elif how == "output_index":     # the index of the output would be the reference
        genome = tmp_path / "x.fai"
        ref.rename(genome)
        out = tmp_path / "x"
    with pytest.raises(ValueError, match="overwrite"):
        pm.ggenome_implant(IV, ["TTTT"], str(out), genome_fasta=str(genome), overwrite=True)
    assert genome.read_text() == REF
    assert (tmp_path / "ref.fa.fai").read_text() == FAI


@pytest.mark.parametrize("which", ["source", "target"])
def test_transplant_refuses_an_output_it_reads(ref, tmp_path, which):
    other = tmp_path / "other.fa"
    other.write_text(REF.replace("ACGT", "TTTT"))
    before = other.read_text()
    with pytest.raises(ValueError, match="overwrite"):
        pm.ggenome_transplant(IV, str(other), str(other if which == "source" else ref),
                              target_genome=str(ref), overwrite=True)
    assert (ref.read_text(), other.read_text()) == (REF, before)


def test_implant_refuses_an_output_of_the_database(db, ref):
    seq = db / "seq" / "genome.seq"
    before = seq.read_bytes()
    for genome in (str(ref), None):
        with pytest.raises(ValueError, match="a file of the current database"):
            pm.ggenome_implant(IV, ["TTTT"], str(seq), genome_fasta=genome, overwrite=True)
    with pytest.raises(ValueError, match="a file of the current database"):
        pm.gdb_export_fasta(str(seq), overwrite=True)
    assert seq.read_bytes() == before


@pytest.mark.parametrize("bad", ["chrom", "bounds"])
def test_a_failed_implant_keeps_the_output_there(ref, tmp_path, bad):
    out = tmp_path / "out.fa"
    out.write_text("earlier")
    (tmp_path / "out.fa.fai").write_text("earlier index")
    before = _files(tmp_path)
    iv = IV.assign(chrom="chr9") if bad == "chrom" else IV.assign(start=198, end=202)
    with pytest.raises(ValueError, match="not found" if bad == "chrom" else "out of bounds"):
        pm.ggenome_implant(iv, ["TTTT"], str(out), genome_fasta=str(ref), overwrite=True)
    assert (out.read_text(), (tmp_path / "out.fa.fai").read_text()) == ("earlier", "earlier index")
    assert _files(tmp_path) == before
    with pytest.raises(ValueError):
        pm.ggenome_implant(iv, ["TTTT"], str(tmp_path / "new.fa"), genome_fasta=str(ref))
    assert _files(tmp_path) == before


def test_the_errors_name_the_output(db, tmp_path):
    """not the temporary name it is written under"""
    out = tmp_path / "no" / "such"
    out.parent.mkdir()
    out.parent.chmod(0o500)
    try:
        if os.access(out.parent, os.W_OK):
            pytest.skip("read-only directories are writable (root)")
        for fmt in ("fasta", "misha"):
            with pytest.raises(pm.gsynth._pymisha.error, match=f"Failed to open output file: {out}$"):
                pm.gsynth_random(output=str(out), output_format=fmt)
    finally:
        out.parent.chmod(0o700)


def test_a_failed_implant_keeps_the_trackdb_there(ref, tmp_path, monkeypatch):
    out = tmp_path / "out" / "out.fa"
    pm.ggenome_implant(IV, ["TTTT"], str(out), genome_fasta=str(ref), create_trackdb=True)
    tdb = out.parent / "trackdb"
    sizes = (tdb / "chrom_sizes.txt").read_text()
    for held in ("genome_fasta", "donor"):
        inside = tdb / "ref.fa"
        shutil.copy(ref, inside)
        with pytest.raises(ValueError, match="which the call reads"):
            if held == "donor":
                pm.ggenome_implant(IV, str(tdb), str(out), genome_fasta=str(ref), create_trackdb=True, overwrite=True)
            else:
                pm.ggenome_implant(IV, ["TTTT"], str(out), genome_fasta=str(inside), create_trackdb=True,
                                   overwrite=True)
        inside.unlink()

    from pymisha import db_create

    def fail(*args, **kwargs):
        raise OSError("no space")

    with monkeypatch.context() as m:
        m.setattr(db_create, "gdb_create", fail)
        with pytest.raises(OSError, match="no space"):
            pm.ggenome_implant(IV, ["GGGG"], str(out), genome_fasta=str(ref), create_trackdb=True, overwrite=True)
    assert (tdb / "chrom_sizes.txt").read_text() == sizes
    assert _files(out.parent) == ["out.fa", "out.fa.fai", "trackdb"]
    pm.ggenome_implant(IV, ["GGGG"], str(out), genome_fasta=str(ref), create_trackdb=True, overwrite=True)
    assert _files(out.parent) == ["out.fa", "out.fa.fai", "trackdb"]
    pm.gdb_init(str(tdb))
    assert pm.gseq_extract(IV) == ["GGGG"]


def test_implant_replaces_the_file_a_link_leads_to(ref, tmp_path):
    out = tmp_path / "out.fa"
    out.write_text("earlier")
    out.chmod(0o640)
    link = tmp_path / "link.fa"
    link.symlink_to(out)
    assert pm.ggenome_implant(IV, ["tttt"], str(link), genome_fasta=str(ref), line_width=200,
                              overwrite=True) == str(link)
    assert link.is_symlink()
    assert out.read_text() == REF[:16] + "TTTT" + REF[20:]
    assert out.stat().st_mode & 0o777 == 0o640
    assert (tmp_path / "link.fa.fai").read_text() == FAI
    assert _files(tmp_path) == ["link.fa", "link.fa.fai", "out.fa", "ref.fa", "ref.fa.fai"]


WRITERS = {
    "sample": lambda out, fmt: pm.gsynth_sample(pm.gsynth_train(k=2), out, output_format=fmt, seed=60427),
    "chunks": lambda out, fmt: pm.gsynth_sample(
        pm.gsynth_train(k=2), out, output_format=fmt, seed=60427, num_cores=1, max_chunk_size=1000,
        intervals=pm.gintervals(["chr1", "chr1"], [0, 1000], [1000, 2000])),
    "random": lambda out, fmt: pm.gsynth_random(output=out, output_format=fmt, seed=60427),
    "replace_kmer": lambda out, fmt: pm.gsynth_replace_kmer("CG", "GC", output=out, output_format=fmt),
}


@full_disk
@pytest.mark.parametrize("fmt", ["fasta", "misha"])
@pytest.mark.parametrize("fn", list(WRITERS))
def test_gsynth_reports_a_full_disk(db, tmp_path, fn, fmt):
    out = tmp_path / "out"
    out.symlink_to("/dev/full")
    before = _files(tmp_path)
    with pytest.raises(Exception, match="(?i)no space left"):
        WRITERS[fn](str(out), fmt)
    assert _files(tmp_path) == before


@full_disk
@pytest.mark.parametrize("fn", ["sample", "chunks", "random"])
def test_gsynth_reports_a_full_disk_of_the_index(db, tmp_path, fn):
    (tmp_path / "out.fai").symlink_to("/dev/full")
    before = _files(tmp_path)
    with pytest.raises(Exception, match="(?i)no space left"):
        WRITERS[fn](str(tmp_path / "out"), "fasta")
    assert _files(tmp_path) == before


@full_disk
@pytest.mark.parametrize("name", ["out.fa", "out.fa.fai"])
def test_implant_reports_a_full_disk(ref, tmp_path, name):
    (tmp_path / name).symlink_to("/dev/full")
    before = _files(tmp_path)
    with pytest.raises(OSError, match="(?i)no space left"):
        pm.ggenome_implant(IV, ["TTTT"], str(tmp_path / "out.fa"), genome_fasta=str(ref), overwrite=True)
    assert _files(tmp_path) == before


@pytest.mark.parametrize("fmt", ["fasta", "misha"])
@pytest.mark.parametrize("fn", list(WRITERS))
def test_a_failed_gsynth_keeps_the_output_there(db, tmp_path, monkeypatch, fn, fmt):
    """The output is complete, and a file already there replaced, only when the call ends."""
    out = tmp_path / "out"
    WRITERS[fn](str(out), fmt)
    files = _files(tmp_path)
    good = out.read_bytes()
    index = ["out.fai"] if fmt == "fasta" and fn != "replace_kmer" else []
    assert files == ["db", "genome.fa", "out", *index]
    out.write_bytes(b"earlier")

    def fail(*args, **kwargs):
        raise OSError(5, "failed at the end")

    with monkeypatch.context() as m:
        m.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="failed at the end"):
            WRITERS[fn](str(out), fmt)
    assert out.read_bytes() == b"earlier"
    assert _files(tmp_path) == files
    WRITERS[fn](str(out), fmt)
    assert out.read_bytes() == good


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFO")
def test_gsynth_writes_into_a_fifo(db, tmp_path):
    import threading

    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    got = []
    reader = threading.Thread(target=lambda: got.append(fifo.read_bytes()))
    reader.start()
    pm.gsynth_random(output=str(fifo), output_format="misha", seed=60427)
    reader.join(60)
    assert got == [pm.gsynth_random(seed=60427)[0].encode()]
    assert fifo.is_fifo()


@pytest.mark.parametrize("compress", [False, True])
def test_a_failed_gsynth_save_keeps_the_model_there(db, tmp_path, monkeypatch, compress):
    path = tmp_path / "m.gsm"
    model = pm.gsynth_train(k=2)
    pm.gsynth_save(model, str(path), compress=compress)
    files = _files(path) if path.is_dir() else None

    def fail(*args, **kwargs):
        raise OSError(5, "failed at the end")

    with monkeypatch.context() as m:
        m.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="failed at the end"):
            pm.gsynth_save(pm.gsynth_train(k=3), str(path), compress=compress)
    assert pm.gsynth_load(str(path)).k == 2
    assert _files(tmp_path) == ["db", "genome.fa", "m.gsm"]
    if files is not None:
        assert _files(path) == files
    # onto itself, as gsynth_convert(x, x) does
    pm.gsynth_convert(str(path), str(path), compress=compress)
    assert pm.gsynth_load(str(path)).k == 2


def test_a_failed_gsynth_score_keeps_the_track_it_overwrites(db, monkeypatch):
    model = pm.gsynth_train(k=2, iterator=100)
    iv = pm.gintervals("chr1", 0, 2000)
    pm.gsynth_score(model, "s", resolution=100, description="first")
    before = pm.gextract("s", iv)

    from pymisha import tracks

    def fail(*args, **kwargs):
        raise OSError("no space")

    with monkeypatch.context() as m:
        m.setattr(tracks, "_write_attributes_file", fail)
        with pytest.raises(OSError, match="no space"):
            pm.gsynth_score(model, "s", resolution=500, overwrite=True)
    pd.testing.assert_frame_equal(pm.gextract("s", iv), before)
    assert pm.gtrack_ls() == ["s"]

    # a mask on a chromosome the database does not have, and a resolution that is refused
    for kwargs in ({"mask": pd.DataFrame({"chrom": ["chrZ"], "start": [0], "end": [10]})},
                   {"resolution": 0}):
        with pytest.raises((ValueError, Exception)):
            pm.gsynth_score(model, "s", resolution=500, overwrite=True, **kwargs)
        pd.testing.assert_frame_equal(pm.gextract("s", iv), before)

    pm.gsynth_score(model, "s", resolution=500, description="second", overwrite=True)
    assert pm.gtrack_info("s")["bin_size"] == 500
    assert pm.gtrack_attr_get("s", "description") == "second"
    assert pm.gtrack_ls() == ["s"]
    assert [f for f in _files(db / "tracks") if not f.endswith(".lock")] == ["s.track"]
    with pytest.raises(Exception, match="already exists"):
        pm.gsynth_score(model, "s", resolution=500)
    pm.gtrack_rm("s", force=True)
    pm.gsynth_score(model, "s", resolution=500, overwrite=True)     # nothing to replace
    assert pm.gtrack_ls() == ["s"]
    shutil.rmtree(db / "tracks" / "s.track")


def test_gsynth_score_overwrite_leaves_the_track_of_a_dataset(db, tmp_path):
    """The new track is written into the working database, where it hides the dataset's."""
    dataset = tmp_path / "dataset"
    pm.gdb_create(str(dataset), str(tmp_path / "genome.fa"))
    pm.gdb_init(str(dataset))
    iv = pm.gintervals("chr1", 0, 2000)
    pm.gtrack_create_dense("s", "theirs", iv, [5.0], 10)
    pm.gdb_init(str(db))
    pm.gdataset_load(str(dataset))
    model = pm.gsynth_train(k=2, iterator=100)
    for resolution in (100, 500):       # the dataset's only, then both
        pm.gsynth_score(model, "s", resolution=resolution, overwrite=True)
        assert pm.gtrack_dataset("s") == str(db)
        assert pm.gtrack_info("s")["bin_size"] == resolution
    pm.gdb_init(str(dataset))
    assert pm.gtrack_attr_get("s", "description") == "theirs"
    assert set(pm.gextract("s", iv)["s"]) == {5.0}


@pytest.mark.parametrize("text, message", [
    (">  \nACGT\n>chr2\nGGCC\n", "has no name"),
    ("ACGT\n>chr2\nGGCC\n", "bases before its first record")])
def test_implant_refuses_a_record_without_a_name(tmp_path, text, message):
    """Their bases went into the record after them, which moved its every coordinate."""
    ref = tmp_path / "ref.fa"
    ref.write_text(text)
    out = tmp_path / "out.fa"
    with pytest.raises(ValueError, match=message):
        pm.ggenome_implant(pd.DataFrame({"chrom": ["chr2"], "start": [0], "end": [2]}), ["TT"], str(out),
                           genome_fasta=str(ref))
    assert not out.exists()


def test_implant_takes_a_header_with_a_description(tmp_path):
    ref = tmp_path / "ref.fa"
    ref.write_text("> chr1 the first\nACGTACGT\n")
    out = tmp_path / "out.fa"
    pm.ggenome_implant(IV.assign(start=0, end=2), ["TT"], str(out), genome_fasta=str(ref), line_width=80)
    assert out.read_text() == ">chr1\nTTGTACGT\n"
