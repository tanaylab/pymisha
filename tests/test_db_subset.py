"""gdb_subset: a self-contained database of chosen tracks, interval sets and chromosomes."""
import os
import warnings

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

SIZES = {"chr1": 1000, "chr2": 330, "chr3": 520}
TRACKS = ["dense", "ns.sparse", "other"]


@pytest.fixture(params=["per-chromosome", "indexed"])
def db(request, tmp_path):
    rng = np.random.default_rng(60427)
    fastas = []
    for chrom, size in SIZES.items():
        fasta = tmp_path / f"{chrom}.fasta"
        fasta.write_text(f">{chrom}\n{''.join(rng.choice(list('ACGT'), size))}\n")
        fastas.append(str(fasta))
    root = tmp_path / "db"
    pm.gdb_create(str(root), fastas, db_format=request.param)
    pm.gdb_init(str(root))
    bins = pd.concat([pm.gintervals(c, np.arange(0, s, 10), np.minimum(np.arange(0, s, 10) + 10, s))
                      for c, s in SIZES.items()], ignore_index=True)
    pm.gtrack_create_dense("dense", "a dense track", bins, rng.normal(size=len(bins)), 10, 0)
    pm.gtrack_create_dense("other", "another", bins, rng.normal(size=len(bins)), 10, 0)
    sparse = bins.iloc[::7].reset_index(drop=True)
    pm.gtrack_create_sparse("ns.sparse", "a sparse track", sparse, rng.normal(size=len(sparse)))
    pm.gtrack_attr_set("dense", "color", "red")
    pm.gtrack_var_set("dense", "v", [1, 2, 3])
    pm.gintervals_save(sparse.assign(score=np.arange(len(sparse), dtype=float)), "ns.peaks")
    pm.gintervals_save(pm.gintervals("chr3", 0, 100), "only3")
    yield root
    pm.gdb_unload()


def _snapshot(tracks, chroms):
    out = {t: pm.gextract(t, pm.gintervals(chroms), iterator=t) for t in tracks}
    out["seq"] = pm.gseq_extract(pm.gintervals(chroms))
    return out


def _files(track_dir):
    """The files of a track that a copy of it holds: all but the lock of its attributes."""
    return sorted(set(os.listdir(track_dir)) - {".attributes.lock"})


def _check(sub, before, tracks, chroms):
    pm.gdb_init(str(sub))
    assert list(pm.gintervals_all()["chrom"]) == chroms
    assert sorted(pm.gtrack_ls()) == sorted(tracks)
    after = _snapshot(tracks, chroms)
    for t in tracks:
        pd.testing.assert_frame_equal(after[t], before[t])
    assert after["seq"] == before["seq"]
    hidden = [f for _, dirs, files in os.walk(sub) for f in dirs + files
              if f.startswith(".") and f not in (".attributes", ".ro_attributes", ".pymisha-publish.lock",
                                                  ".db.cache", ".db.cache.stamps")]   # written on open
    assert hidden == []


def test_all_chromosomes_copies_the_files(db, tmp_path, capsys):
    keep = ["dense", "ns.sparse"]
    before = _snapshot(keep, list(SIZES))
    peaks = pm.gintervals_load("ns.peaks")
    sub = pm.gdb_subset(str(tmp_path / "sub"), tracks=keep, intervals="ns.peaks")
    assert sub == str(tmp_path / "sub")
    assert "2 tracks, 1 interval sets, 3 chromosomes" in capsys.readouterr().out
    assert pm.gdb_info()["path"] == str(db)   # the session stays on the source
    assert pm.gdb_info(sub)["format"] == pm.gdb_info(str(db))["format"]
    for t in keep:   # no re-encoding
        rel = t.replace(".", "/") + ".track"
        src, dst = db / "tracks" / rel, tmp_path / "sub" / "tracks" / rel
        assert _files(src) == sorted(os.listdir(dst))
        for f in _files(src):
            if os.path.isfile(src / f):
                assert (src / f).read_bytes() == (dst / f).read_bytes()
                assert not os.path.samefile(src / f, dst / f)
    _check(sub, before, keep, list(SIZES))
    assert pm.gtrack_attr_get("dense", "color") == "red"
    assert pm.gtrack_attr_get("dense", "description") == "a dense track"
    assert pm.gtrack_var_get("dense", "v") == [1, 2, 3]
    assert pm.gintervals_ls() == ["ns.peaks"]
    pd.testing.assert_frame_equal(pm.gintervals_load("ns.peaks"), peaks)


def test_chromosome_subset(db, tmp_path):
    keep, chroms = ["dense", "ns.sparse"], ["chr1", "chr3"]
    before = _snapshot(keep, chroms)
    peaks = pm.gintervals_load("ns.peaks")
    peaks = peaks[peaks["chrom"].isin(chroms)].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sub = pm.gdb_subset(str(tmp_path / "sub"), tracks=keep, intervals=["ns.peaks", "only3"],
                            chroms=["chr3", "chr1"], verbose=False)
    assert pm.gdb_info()["path"] == str(db)
    _check(sub, before, keep, chroms)
    indexed = pm.gdb_info(sub)["format"] == "indexed"
    files = os.listdir(os.path.join(sub, "tracks", "dense.track"))
    assert ("track.idx" in files) == indexed and ("chr1" in files) != indexed and "chr2" not in files
    assert pm.gtrack_attr_get("dense", "color") == "red"
    assert pm.gtrack_var_get("dense", "v") == [1, 2, 3]
    assert sorted(pm.gintervals_ls()) == ["ns.peaks", "only3"]
    got = pm.gintervals_load("ns.peaks")
    assert got["chrom"].astype(str).tolist() == peaks["chrom"].astype(str).tolist()
    for col in ("start", "end", "score"):
        np.testing.assert_array_equal(got[col], peaks[col])
    with pytest.raises(Exception):
        pm.gextract("dense", pm.gintervals("chr2"))
    # the subset is a working database: a track can be created in it
    pm.gtrack_create("twice", "", "dense * 2", iterator=10)
    assert pm.gtrack_exists("twice")


def test_patterns_and_no_tracks(db, tmp_path):
    sub = pm.gdb_subset(str(tmp_path / "sub"), tracks=["*ense", "ns.*"], verbose=False)
    pm.gdb_init(sub)
    assert sorted(pm.gtrack_ls()) == ["dense", "ns.sparse"]
    assert not pm.gintervals_ls()
    pm.gdb_init(str(db))
    empty = pm.gdb_subset(str(tmp_path / "empty"), chroms="chr2", verbose=False)
    pm.gdb_init(empty)
    assert not pm.gtrack_ls()
    assert list(pm.gintervals_all()["chrom"]) == ["chr2"]


def test_link(db, tmp_path):
    sub = pm.gdb_subset(str(tmp_path / "sub"), tracks="dense", link=True, verbose=False)
    src = db / "tracks" / "dense.track"
    for f in _files(src):
        if os.path.isfile(src / f):
            assert os.path.samefile(src / f, os.path.join(sub, "tracks", "dense.track", f))


def test_errors_leave_nothing(db, tmp_path):
    def nothing_left():
        return sorted(os.listdir(tmp_path)) == sorted(["db", *(f"{c}.fasta" for c in SIZES)])

    with pytest.raises(ValueError, match="nosuch"):
        pm.gdb_subset(str(tmp_path / "sub"), tracks=["dense", "nosuch"])
    with pytest.raises(ValueError, match="nosuch"):
        pm.gdb_subset(str(tmp_path / "sub"), intervals="nosuch")
    with pytest.raises(ValueError, match="chr9"):
        pm.gdb_subset(str(tmp_path / "sub"), tracks="dense", chroms=["chr1", "chr9"])
    with pytest.raises(ValueError, match="only3"):   # nothing of it on the kept chromosomes
        pm.gdb_subset(str(tmp_path / "sub"), intervals="only3", chroms="chr1")
    assert nothing_left()
    with pytest.raises(ValueError, match="not empty"):
        pm.gdb_subset(str(db), tracks="dense")
    assert pm.gdb_info()["path"] == str(db)
    assert pm.gtrack_exists("dense")


def test_2d_track_with_chromosome_subset_is_refused(tmp_path):
    pm.gdb_init_examples()
    try:
        with pytest.raises(ValueError, match="rects_track"):
            pm.gdb_subset(str(tmp_path / "sub"), tracks=["dense_track", "rects_track"], chroms="chr1")
        assert os.listdir(tmp_path) == []
        tracks = ["dense_track", "sparse_track", "array_track", "subdir.dense_track2"]
        before = _snapshot(["dense_track", "sparse_track", "subdir.dense_track2"], ["chr1", "chrX"])
        arr = pm.gextract("array_track", pm.gintervals(["chr1", "chrX"]), iterator="array_track")
        sub = pm.gdb_subset(str(tmp_path / "sub"), tracks=tracks, intervals="annotations",
                            chroms=["chr1", "chrX"], verbose=False)
        pm.gdb_init(sub)
        after = _snapshot(["dense_track", "sparse_track", "subdir.dense_track2"], ["chr1", "chrX"])
        for t in before:
            if t != "seq":
                pd.testing.assert_frame_equal(after[t], before[t])
        assert after["seq"] == before["seq"]
        pd.testing.assert_frame_equal(
            pm.gextract("array_track", pm.gintervals(["chr1", "chrX"]), iterator="array_track"), arr)
        assert not pm.gtrack_attr_export().empty
    finally:
        pm.gdb_unload()
