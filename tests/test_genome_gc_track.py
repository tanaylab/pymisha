"""gdb_install_gc_track, and the lab set names written into a real database."""
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm

SEQS = {"chr1": "ACGTNNgcGGATccA" * 20 + "G", "chr2": "ATATNNNNAT" * 5}


@pytest.fixture(params=["per-chromosome", "indexed"])
def db(request, tmp_path):
    fastas = []
    for chrom, seq in SEQS.items():
        fasta = tmp_path / f"{chrom}.fasta"
        fasta.write_text(f">{chrom}\n{seq}\n")
        fastas.append(str(fasta))
    root = tmp_path / "db"
    pm.gdb_create(str(root), fastas, db_format=request.param)
    yield root
    pm.gdb_init(str(TESTDB_ROOT))


def _gc_positions(chrom):
    return [i for i, b in enumerate(SEQS[chrom]) if b in "GCgc"]


def test_gc_track_is_sparse_with_one_interval_per_g_or_c(db):
    n = pm.gdb_install_gc_track(str(db))
    assert n == len(_gc_positions("chr1"))
    info = pm.gtrack_info("seq.G_or_C")
    assert info["type"] == "sparse"
    got = pm.gextract("seq.G_or_C", pm.gintervals_all())
    assert got["start"].tolist() == _gc_positions("chr1")   # chr2 has no G or C
    assert (got["chrom"] == "chr1").all()
    assert (got["end"] - got["start"] == 1).all()
    assert (got["seq.G_or_C"] == 1).all()

    # the sum of a window is its number of G and C bases
    pm.gvtrack_create("gc_sum", "seq.G_or_C", "sum")
    try:
        win = pm.gextract("gc_sum", pm.gintervals("chr1", 0, 30), iterator=15)
        assert win["gc_sum"].tolist() == [8.0, 8.0]
    finally:
        pm.gvtrack_rm("gc_sum")


def test_gc_track_exists_and_overwrite(db):
    pm.gdb_install_gc_track(str(db), track="gc")
    with pytest.raises(Exception, match="exist"):
        pm.gdb_install_gc_track(str(db), track="gc")
    assert pm.gdb_install_gc_track(str(db), track="gc", overwrite=True) == len(_gc_positions("chr1"))
    assert pm.gtrack_exists("gc")


def test_build_genome_gc_track(tmp_path):
    fasta = tmp_path / "g.fa"
    fasta.write_text(">chr1\nACGTACGTAA\n")
    root = tmp_path / "built"
    try:
        pm.gdb_build_genome({"source": "manual", "content": fasta.read_text()},
                            path=str(root), gc_track=True, verbose=False)
        got = pm.gextract("seq.G_or_C", pm.gintervals_all())
        assert got["start"].tolist() == [1, 2, 5, 6]
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


def test_tgdb_names_in_a_real_database(db, tmp_path, monkeypatch):
    rmsk = (
        b"   SW   perc perc perc  query     position in query    matching  repeat       position in repeat\n"
        b"score   div. del. ins.  sequence  begin end   (left)   repeat    class/family begin end (left) ID\n\n"
        b"  100 1.0 0.0 0.0 chr1 11 20 (0) + L1 LINE/L1 1 10 (0) 1\n"
        b"  100 1.0 0.0 0.0 chr2 5 9 (0) C AT_rich Low_complexity 1 5 (0) 2\n"
    )
    monkeypatch.setattr(
        "pymisha.genome._ucsc._ucsc_fetch_assets",
        lambda recipe, sets, gtf_priority=(): {"chrom_alias": None, "rmsk": rmsk},
    )
    bed = tmp_path / "bl.bed"
    bed.write_text("chr1\t100\t200\tLow Mappability\n")
    out = pm.gdb_install_intervals(
        str(db), {"source": "ucsc", "assembly": "hg38"},
        sets=("rmsk", "blacklist"), naming="tgdb", blacklist=str(bed),
    )
    assert out["installed"] == {
        "intervs.global.rmsk": 2, "intervs.global.rmsk_line": 1,
        "intervs.global.rmsk_low_complexity": 1, "ENCODE.blacklist": 1,
    }
    assert set(out["installed"]) <= set(pm.gintervals_ls())
    pd.testing.assert_frame_equal(
        pm.gintervals_load("ENCODE.blacklist"),
        pd.DataFrame({"chrom": ["chr1"], "start": [100], "end": [200], "type": ["Low Mappability"]}),
        check_dtype=False,
    )
    assert pm.gintervals_load("intervs.global.rmsk_line")["start"].tolist() == [10]


def test_failed_gc_overwrite_keeps_original(db, monkeypatch):
    pm.gdb_install_gc_track(str(db), track="gc")

    def fail_read(*args, **kwargs):
        raise OSError("read failed")

    monkeypatch.setattr(pm, "gseq_extract", fail_read)
    with pytest.raises(OSError, match="read failed"):
        pm.gdb_install_gc_track(str(db), track="gc", overwrite=True)
    assert pm.gextract("gc", pm.gintervals("chr1"))["start"].tolist() == _gc_positions("chr1")


def test_failed_gc_publication_restores_original(db, monkeypatch):
    from pymisha import tracks

    pm.gdb_init(str(db))
    with pm.gtrack_writer("gc", 10) as writer:
        writer.write("chr1", [0], [10], [42])

    def fail_sync(*args):
        raise OSError("publication failed")

    monkeypatch.setattr(tracks, "_fsync_dir", fail_sync)
    with pytest.raises(OSError, match="publication failed"):
        pm.gdb_install_gc_track(str(db), track="gc", overwrite=True)
    assert pm.gextract("gc", pm.gintervals("chr1", 0, 10))["gc"].tolist() == [42]
