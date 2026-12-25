"""Tests for gdb_info (database inspection metadata)."""

import pandas as pd
import pytest

import pymisha as pm


def test_gdb_info_uses_active_db():
    """Without a path, gdb_info should inspect the active DB."""
    info = pm.gdb_info()
    assert info["is_db"] is True
    assert info["format"] in {"indexed", "per-chromosome"}
    assert info["num_chromosomes"] > 0
    assert info["genome_size"] > 0
    assert isinstance(info["chromosomes"], pd.DataFrame)
    assert list(info["chromosomes"].columns) == ["chrom", "size"]


def test_gdb_info_nonexistent_dir():
    """Nonexistent paths should return is_db=False with an error message."""
    info = pm.gdb_info("/tmp/does_not_exist_pymisha_12345")
    assert info["is_db"] is False
    assert "does not exist" in info["error"]


def test_gdb_info_not_misha_db(tmp_path):
    """Directories without chrom_sizes.txt are not considered misha DBs."""
    root = tmp_path / "notadb"
    root.mkdir()

    info = pm.gdb_info(str(root))
    assert info["is_db"] is False
    assert "chrom_sizes.txt" in info["error"]


def test_gdb_info_per_chromosome_format(tmp_path):
    """DB with chrom_sizes but without seq/genome.idx+seq is per-chromosome."""
    root = tmp_path / "db"
    (root / "seq").mkdir(parents=True)
    (root / "tracks").mkdir(parents=True)
    (root / "chrom_sizes.txt").write_text("chr1\t1000\nchr2\t2000\n", encoding="utf-8")

    info = pm.gdb_info(str(root))
    assert info["is_db"] is True
    assert info["format"] == "per-chromosome"
    assert info["num_chromosomes"] == 2
    assert info["genome_size"] == 3000


def test_gdb_info_indexed_format(tmp_path):
    """DB with seq/genome.idx and seq/genome.seq is indexed."""
    root = tmp_path / "db"
    seq_dir = root / "seq"
    seq_dir.mkdir(parents=True)
    (root / "tracks").mkdir(parents=True)
    (root / "chrom_sizes.txt").write_text("chr1\t1000\n", encoding="utf-8")
    (seq_dir / "genome.idx").write_bytes(b"idx")
    (seq_dir / "genome.seq").write_bytes(b"seq")

    info = pm.gdb_info(str(root))
    assert info["is_db"] is True
    assert info["format"] == "indexed"


def test_gdb_info_requires_active_db_when_path_not_given():
    """If no active DB and no path, function should raise."""
    old_root = pm._shared._GROOT
    try:
        pm._shared._GROOT = None
        with pytest.raises(ValueError, match="No database is currently active"):
            pm.gdb_info()
    finally:
        pm._shared._GROOT = old_root


# ============================================================================
# Tests for gtrack_info (ported from R test-gtrack.info.R)
# ============================================================================

class TestGtrackInfo:
    """Tests for gtrack_info function.

    Ported from R misha test-gtrack.info.R.
    Test DB tracks: dense_track, sparse_track, array_track, rects_track.
    """

    def test_gtrack_info_dense_track(self):
        """gtrack_info returns correct metadata for a dense track."""
        info = pm.gtrack_info("dense_track")
        assert info["type"] == "dense"
        assert info["dimensions"] == 1
        assert info["format"] == "per-chromosome"
        assert info["size_in_bytes"] > 0

    def test_gtrack_info_dense_track_bin_size(self):
        """Dense track has bin_size in gtrack_info result."""
        info = pm.gtrack_info("dense_track")
        assert "bin_size" in info
        assert info["bin_size"] == 50

    def test_gtrack_info_sparse_track(self):
        """gtrack_info returns correct metadata for a sparse track."""
        info = pm.gtrack_info("sparse_track")
        assert info["type"] == "sparse"
        assert info["dimensions"] == 1
        assert info["format"] == "per-chromosome"
        assert info["size_in_bytes"] > 0

    def test_gtrack_info_sparse_track_no_bin_size(self):
        """Sparse track does not have bin_size in gtrack_info result."""
        info = pm.gtrack_info("sparse_track")
        assert "bin_size" not in info

    def test_gtrack_info_array_track(self):
        """gtrack_info returns correct metadata for an array track."""
        info = pm.gtrack_info("array_track")
        assert info["type"] == "array"
        assert info["dimensions"] == 1
        assert info["format"] == "per-chromosome"
        assert info["size_in_bytes"] > 0

    def test_gtrack_info_2d_rects_track(self):
        """gtrack_info returns correct metadata for a 2D rectangles track."""
        info = pm.gtrack_info("rects_track")
        assert info["type"] == "rectangles"
        assert info["dimensions"] == 2
        assert info["format"] == "per-chromosome"

    def test_gtrack_info_dense_track2_in_subdir(self):
        """gtrack_info works for tracks in subdirectories."""
        info = pm.gtrack_info("subdir.dense_track2")
        assert info["type"] == "dense"
        assert info["dimensions"] == 1
        assert "bin_size" in info
        assert info["bin_size"] == 50

    def test_gtrack_info_returns_attributes(self):
        """gtrack_info includes track attributes."""
        info = pm.gtrack_info("dense_track")
        assert "attributes" in info
        assert isinstance(info["attributes"], dict)
        # Dense track should have created.by and created.date
        assert "created.by" in info["attributes"]
        assert "created.date" in info["attributes"]

    def test_gtrack_info_nonexistent_track_raises(self):
        """gtrack_info raises error for non-existent track."""
        with pytest.raises(Exception):
            pm.gtrack_info("nonexistent_track_xyz")


class TestBriefTrackInfo:
    """The brief lookup of a track's type, dimensions, format and bin size that pymisha's own
    functions use where gtrack_info would stat every file of the track."""

    KEYS = ("type", "dimensions", "format", "bin_size")

    @staticmethod
    def _check_all_tracks():
        from pymisha.tracks import _track_core_info

        names = pm.gtrack_ls()
        assert names
        for t in names:
            full = pm.gtrack_info(t)
            brief = _track_core_info(t, brief=True)
            assert brief == {k: full[k] for k in TestBriefTrackInfo.KEYS if k in full}, t
        return names

    def test_brief_info_is_gtrack_info_without_sizes(self):
        self._check_all_tracks()
        from pymisha.tracks import _track_core_info

        assert "size_in_bytes" not in pm._pymisha.pm_track_info("dense_track", False, True)
        with pytest.raises(pm.error) as full:
            pm.gtrack_info("nonexistent_track_xyz")
        with pytest.raises(pm.error) as brief:
            _track_core_info("nonexistent_track_xyz", brief=True)
        assert str(brief.value) == str(full.value)

    def test_brief_info_of_indexed_tracks(self, tmp_path):
        """Indexed tracks, a 2D one included, whose type the Python wrapper reads from the
        header of its track.idx."""
        import shutil

        from _dbpath import TESTDB_ROOT

        root = tmp_path / "test"
        shutil.copytree(TESTDB_ROOT, root, ignore=shutil.ignore_patterns("*.trash.*", ".db.cache*"))
        try:
            pm.gdb_init(str(root))
            pm.gdb_convert_to_indexed(str(root), convert_tracks=True, remove_old_files=True)
            idx = root / "tracks" / "rects_track.track" / "track.idx"
            assert idx.read_bytes()[:8] == b"MISHT2D\x00"
            names = self._check_all_tracks()
            assert {pm.gtrack_info(t)["format"] for t in names} == {"indexed"}
        finally:
            pm.gdb_init(str(TESTDB_ROOT))

    def test_gvtrack_create_reads_no_full_track_info(self, monkeypatch):
        from pymisha import tracks

        def full_info(*args, **kwargs):
            raise AssertionError("gtrack_info called")

        monkeypatch.setattr(tracks, "gtrack_info", full_info)
        pm.gvtrack_create("brief_vt", "dense_track", func="global.percentile")
        try:
            with pytest.raises(ValueError, match="global.percentile is not supported by sparse"):
                pm.gvtrack_create("brief_vt2", "sparse_track", func="global.percentile")
            with pytest.raises(ValueError, match="area is not supported by dense"):
                pm.gvtrack_create("brief_vt2", "dense_track", func="area")
        finally:
            pm.gvtrack_rm("brief_vt")


def test_a_contig_named_as_a_missing_value_is_kept(tmp_path):
    from pymisha.genome._hub import _parse_chrom_sizes, _parse_hub_chrom_alias
    from pymisha.genome._ucsc import _parse_chrom_alias_tsv

    (tmp_path / "x.fa").write_text(">chr1\nACGT\n>NA\nACGTACGT\n>nan\nAC\n")
    pm.gdb_create(str(tmp_path / "db"), str(tmp_path / "x.fa"))
    info = pm.gdb_info(str(tmp_path / "db"))
    assert info["num_chromosomes"] == 3
    assert set(info["chromosomes"]["chrom"]) == {"chr1", "NA", "nan"}

    assert _parse_chrom_sizes("chr1\t10\nNA\t5\n")["name"].tolist() == ["chr1", "NA"]
    wide = "# a\tb\nchr1\t1\nNA\t\n"
    for df in (_parse_hub_chrom_alias(wide), _parse_chrom_alias_tsv(wide)):
        assert df.iloc[1, 0] == "NA" and df.iloc[:, 1].isna().tolist() == [False, True]
    assert "NA" in _parse_chrom_alias_tsv("1\tchr1\tens\nx\tNA\tens\n")["chrom"].tolist()
