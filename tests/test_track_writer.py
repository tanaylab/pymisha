"""gtrack_writer: Dense tracks written one chromosome at a time, all of them or none."""
import os

import numpy as np
import pytest

import pymisha as pm

SIZES = {"chr1": 1000, "chr2": 330}


class _Boom(Exception):
    pass


@pytest.fixture(params=["per-chromosome", "indexed"])
def db(request, tmp_path):
    fastas = []
    for chrom, size in SIZES.items():
        fasta = tmp_path / f"{chrom}.fasta"
        fasta.write_text(f">{chrom}\n{'A' * size}\n")
        fastas.append(str(fasta))
    root = tmp_path / "db"
    pm.gdb_create(str(root), fastas, db_format=request.param)
    pm.gdb_init(str(root))
    return root


def _values(track, chrom, binsize):
    return pm.gextract(track, pm.gintervals(chrom), iterator=binsize)[track].to_numpy()


def _hidden(root):
    return [f for _, dirs, files in os.walk(root / "tracks") for f in dirs + files
            if f.startswith(".") and f != ".attributes"]


def test_writes_tracks_bin_for_bin(db):
    rng = np.random.default_rng(60427)
    starts = {c: np.arange(0, s, 10) for c, s in SIZES.items()}
    vals = {c: rng.normal(size=(len(st), 2)).astype(np.float32) for c, st in starts.items()}
    with pm.gtrack_writer(["a.t1", "a.t2"], binsize=10, description="two heads") as w:
        for c in SIZES:
            w.write(c, starts[c], starts[c] + 10, vals[c])
    for i, track in enumerate(["a.t1", "a.t2"]):
        info = pm.gtrack_info(track)
        assert info["type"] == "dense"
        assert info["bin_size"] == 10
        assert pm.gtrack_attr_get(track, "description") == "two heads"
        for c in SIZES:
            np.testing.assert_array_equal(_values(track, c, 10), vals[c][:, i])
    assert _hidden(db) == []


def test_one_track_takes_1d_values_and_a_plain_name(db):
    starts = np.arange(0, 1000, 10)
    with pm.gtrack_writer("solo", binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.arange(100))
    np.testing.assert_array_equal(_values("solo", "chr1", 10), np.arange(100, dtype=np.float32))
    assert np.isnan(_values("solo", "chr2", 10)).all()   # never written


def test_rebins_like_gtrack_create_dense(db):
    rng = np.random.default_rng(60427)
    starts = np.arange(5, 965, 32)           # 32 bp model bins, off the 10 bp grid
    vals = rng.normal(size=len(starts)).astype(np.float32)
    vals[3] = np.nan
    with pm.gtrack_writer("rebinned", binsize=10) as w:
        w.write("chr1", starts, starts + 32, vals)
    iv = pm.gintervals(["chr1"] * len(starts), starts, starts + 32)
    pm.gtrack_create_dense("ref", "", iv, vals, 10, np.nan)
    np.testing.assert_allclose(_values("rebinned", "chr1", 10), _values("ref", "chr1", 10),
                               rtol=1e-6, equal_nan=True)


def test_clips_past_the_chromosome_end_and_inf_is_nan(db):
    starts = np.arange(0, 352, 32)           # chr2 is 330 long: one bin over, one outside
    vals = np.arange(len(starts), dtype=np.float32)
    vals[2] = np.inf
    with pm.gtrack_writer("clip", binsize=32) as w:
        w.write("chr2", starts, starts + 32, vals)
    got = _values("clip", "chr2", 32)
    assert len(got) == 11
    assert np.isnan(got[2])
    np.testing.assert_array_equal(np.delete(got, 2), np.delete(vals, 2))


def test_chrom_alias_and_unknown_chrom(db):
    starts = np.arange(0, 1000, 10)
    with pm.gtrack_writer("alias", binsize=10) as w:
        w.write("1", starts, starts + 10, np.ones(100))
        with pytest.warns(UserWarning, match="chrZ"):
            w.write("chrZ", starts, starts + 10, np.ones(100))
    assert (_values("alias", "chr1", 10) == 1).all()


def test_error_in_the_block_leaves_nothing(db):
    starts = np.arange(0, 1000, 10)
    with pytest.raises(_Boom), pm.gtrack_writer(["x1", "x2"], binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.ones((100, 2)))
        raise _Boom
    assert not pm.gtrack_exists("x1")
    assert not pm.gtrack_exists("x2")
    assert _hidden(db) == []


def test_existing_track_needs_overwrite(db):
    starts = np.arange(0, 1000, 10)
    with pm.gtrack_writer("t", binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.ones(100))
    with pytest.raises(ValueError, match="already exists"), pm.gtrack_writer(["new", "t"], binsize=10):
        pass
    assert not pm.gtrack_exists("new")

    # a failed overwrite keeps the old track
    with pytest.raises(_Boom), pm.gtrack_writer("t", binsize=10, overwrite=True) as w:
        w.write("chr1", starts, starts + 10, np.full(100, 2.0))
        raise _Boom
    assert (_values("t", "chr1", 10) == 1).all()

    with pm.gtrack_writer("t", binsize=20, overwrite=True, description="second") as w:
        w.write("chr1", starts, starts + 10, np.full(100, 3.0))
    assert pm.gtrack_info("t")["bin_size"] == 20
    assert (_values("t", "chr1", 20) == 3).all()
    assert pm.gtrack_attr_get("t", "description") == "second"
    assert _hidden(db) == []


def test_old_copy_of_a_killed_overwrite_is_put_back(db):
    starts = np.arange(0, 1000, 10)
    with pm.gtrack_writer(["k1", "k2"], binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.ones((100, 2)))
    path = pm.gtrack_path("k1")
    # as a writer killed between moving the old track aside and renaming the new one in
    os.rename(path, os.path.join(os.path.dirname(path), ".k1.track.replaced.12345"))
    pm.gdb_reload()
    assert not pm.gtrack_exists("k1")
    with pytest.raises(_Boom), pm.gtrack_writer(["k1"], binsize=10, overwrite=True):
        raise _Boom
    assert (_values("k1", "chr1", 10) == 1).all()


def test_attrs_for_all_tracks_or_per_track(db):
    starts = np.arange(0, 1000, 10)
    attrs = {"value.scale": "log2(x+1)", "head": {"h1": "atac", "h2": None}}
    with pm.gtrack_writer(["h1", "h2"], binsize=10, attrs=attrs) as w:
        w.write("chr1", starts, starts + 10, np.ones((100, 2)))
    assert pm.gtrack_attr_get("h1", "value.scale") == "log2(x+1)"
    assert pm.gtrack_attr_get("h2", "value.scale") == "log2(x+1)"
    assert pm.gtrack_attr_get("h1", "head") == "atac"
    assert pm.gtrack_attr_get("h2", "head") == ""


def test_bad_input(db):
    starts = np.arange(0, 1000, 10)
    with pytest.raises(ValueError, match="more than once"), pm.gtrack_writer(["d", "d"], binsize=10):
        pass
    with pytest.raises(ValueError, match="binsize"), pm.gtrack_writer("d", binsize=0):
        pass
    with pytest.raises(ValueError, match="2 tracks"), pm.gtrack_writer(["d1", "d2"], binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.ones((100, 3)))
    with pytest.raises(ValueError, match="already written"), pm.gtrack_writer("d", binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.ones(100))
        w.write("chr1", starts, starts + 10, np.ones(100))
    assert not pm.gtrack_ls()
    assert _hidden(db) == []
