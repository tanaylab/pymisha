"""Tests for gdir_* functions (database directory management)."""

import contextlib
import shutil

import pytest

import pymisha as pm

from _dbpath import TESTDB_ROOT
TEST_DB = TESTDB_ROOT


class TestGdirCwd:
    """Tests for gdir_cwd."""

    def test_cwd_returns_tracks_root(self):
        """After gdb_init, cwd should be the tracks directory."""
        cwd = pm.gdir_cwd()
        expected = str(TEST_DB / "tracks")
        assert cwd == expected

    def test_cwd_requires_db(self):
        """gdir_cwd raises if no database is initialized."""
        pm.gdb_unload()
        try:
            with pytest.raises(Exception):
                pm.gdir_cwd()
        finally:
            pm.gdb_init(str(TEST_DB))


class TestGdirCd:
    """Tests for gdir_cd."""

    def test_cd_to_subdir(self):
        """gdir_cd changes to a subdirectory and cwd reflects it."""
        pm.gdir_cd("subdir")
        try:
            cwd = pm.gdir_cwd()
            expected = str(TEST_DB / "tracks" / "subdir")
            assert cwd == expected
        finally:
            pm.gdir_cd("..")

    def test_cd_back_to_parent(self):
        """gdir_cd('..') returns to parent directory."""
        original = pm.gdir_cwd()
        pm.gdir_cd("subdir")
        pm.gdir_cd("..")
        assert pm.gdir_cwd() == original

    def test_cd_affects_track_listing(self):
        """After cd to subdir, track names should be relative to new cwd."""
        pm.gtrack_ls()
        pm.gdir_cd("subdir")
        try:
            subdir_tracks = pm.gtrack_ls()
            # In subdir, 'subdir.dense_track2' should appear as 'dense_track2'
            assert "dense_track2" in subdir_tracks
            # Top-level tracks like 'dense_track' should not be visible
            assert "dense_track" not in subdir_tracks
        finally:
            pm.gdir_cd("..")

    def test_cd_clears_vtracks(self):
        """gdir_cd hides the virtual tracks of the directory left (R keeps them by directory)."""
        pm.gvtrack_create("test_vt", "dense_track", func="avg")
        try:
            assert "test_vt" in pm.gvtrack_ls()
            pm.gdir_cd("subdir")
            assert "test_vt" not in pm.gvtrack_ls()
        finally:
            pm.gdir_cd("..")
            with contextlib.suppress(Exception):
                pm.gvtrack_rm("test_vt")

    def test_cd_nonexistent_dir_raises(self):
        """gdir_cd to a nonexistent directory raises."""
        with pytest.raises(Exception):
            pm.gdir_cd("this_does_not_exist_xyz")

    def test_cd_none_raises(self):
        """gdir_cd(None) raises."""
        with pytest.raises((TypeError, ValueError)):
            pm.gdir_cd(None)


class TestGdirCreate:
    """Tests for gdir_create."""

    def test_create_directory(self):
        """gdir_create creates a new directory in the tracks tree."""
        dirname = "test_gdir_newdir"
        full_path = TEST_DB / "tracks" / dirname
        try:
            pm.gdir_create(dirname)
            assert full_path.is_dir()
        finally:
            if full_path.exists():
                shutil.rmtree(full_path)

    def test_create_nested_fails(self):
        """gdir_create does not allow recursive creation."""
        with pytest.raises(Exception):
            pm.gdir_create("nonexistent_parent/child")

    def test_create_track_dir_fails(self):
        """gdir_create cannot create .track directories."""
        with pytest.raises(Exception):
            pm.gdir_create("bad_name.track")

    def test_create_relative_to_cwd(self):
        """gdir_create is relative to the current working directory."""
        dirname = "test_gdir_subdir_create"
        full_path = TEST_DB / "tracks" / "subdir" / dirname
        pm.gdir_cd("subdir")
        try:
            pm.gdir_create(dirname)
            assert full_path.is_dir()
        finally:
            pm.gdir_cd("..")
            if full_path.exists():
                shutil.rmtree(full_path)


class TestGdirRm:
    """Tests for gdir_rm."""

    def test_rm_empty_directory(self):
        """gdir_rm removes an empty directory."""
        dirname = "test_gdir_rm_empty"
        full_path = TEST_DB / "tracks" / dirname
        full_path.mkdir(exist_ok=True)
        try:
            pm.gdir_rm(dirname)
            assert not full_path.exists()
        finally:
            if full_path.exists():
                shutil.rmtree(full_path)

    def test_rm_nonempty_nonrecursive_fails(self):
        """gdir_rm without recursive=True fails on non-empty dir."""
        dirname = "test_gdir_rm_nonempty"
        full_path = TEST_DB / "tracks" / dirname
        full_path.mkdir(exist_ok=True)
        (full_path / "somefile.txt").write_text("hello")
        try:
            with pytest.raises(Exception):
                pm.gdir_rm(dirname)
        finally:
            if full_path.exists():
                shutil.rmtree(full_path)

    def test_rm_recursive(self):
        """gdir_rm with recursive=True removes non-empty directory."""
        dirname = "test_gdir_rm_recursive"
        full_path = TEST_DB / "tracks" / dirname
        full_path.mkdir(exist_ok=True)
        (full_path / "somefile.txt").write_text("hello")
        try:
            pm.gdir_rm(dirname, recursive=True, force=True)
            assert not full_path.exists()
        finally:
            if full_path.exists():
                shutil.rmtree(full_path)

    def test_rm_nonexistent_raises(self):
        """gdir_rm on nonexistent directory raises."""
        with pytest.raises(Exception):
            pm.gdir_rm("this_does_not_exist_xyz")

    def test_rm_nonexistent_force_silent(self):
        """gdir_rm on nonexistent dir with force=True is silent."""
        # Should not raise
        pm.gdir_rm("this_does_not_exist_xyz", force=True)

    @pytest.mark.parametrize("name", ["alias", "alias/"])
    @pytest.mark.parametrize("recursive", [False, True])
    @pytest.mark.parametrize("outside", [False, True])
    def test_rm_of_a_link_removes_the_link_only(self, tmp_path, outside, recursive, name):
        """R: gdir.rm of a link leaves what it leads to, inside tracks/ or elsewhere."""
        db = tmp_path / "db"
        shutil.copytree(TEST_DB, db)
        real = tmp_path / "elsewhere" if outside else db / "tracks" / "real"
        shutil.copytree(db / "tracks" / "dense_track.track", real / "a.track")
        files = sorted(p.name for p in (real / "a.track").iterdir())
        (db / "tracks" / "alias").symlink_to(real)
        pm.gdb_init(str(db))
        try:
            assert "alias.a" in pm.gtrack_ls()
            pm.gdir_rm(name, recursive=recursive)
            assert not (db / "tracks" / "alias").is_symlink()
            assert sorted(p.name for p in (real / "a.track").iterdir()) == files
            assert "alias.a" not in pm.gtrack_ls() and ("real.a" in pm.gtrack_ls()) != outside
            (db / "tracks" / "gone").symlink_to(tmp_path / "missing")
            with pytest.raises(FileNotFoundError):
                pm.gdir_rm("gone")
        finally:
            pm.gdb_init(str(TEST_DB))

    def test_rm_of_a_directory_with_tracks_needs_force(self, tmp_path):
        """R refuses it (not in an interactive session) without force = TRUE."""
        db = tmp_path / "db"
        shutil.copytree(TEST_DB, db)
        pm.gdb_init(str(db))
        try:
            with pytest.raises(ValueError, match="contains tracks or interval sets"):
                pm.gdir_rm("subdir", recursive=True)
            assert "subdir.dense_track2" in pm.gtrack_ls()
            pm.gdir_rm("subdir", recursive=True, force=True)
            assert "subdir.dense_track2" not in pm.gtrack_ls()
        finally:
            pm.gdb_init(str(TEST_DB))

    def test_removing_a_linked_track_or_set_leaves_what_the_link_leads_to(self, tmp_path):
        db, real = tmp_path / "db", tmp_path / "real"
        shutil.copytree(TEST_DB, db)
        shutil.copytree(db / "tracks" / "dense_track.track", real / "t.track")
        (real / "s.interv").mkdir()
        (real / "s.interv" / "chr1").write_bytes(b"x")
        for name in ("t.track", "s.interv"):
            (db / "tracks" / name).symlink_to(real / name)
        before = sorted(p.name for p in (real / "t.track").iterdir())
        pm.gdb_init(str(db))
        try:
            pm.gtrack_rm("t", force=True)
            pm.gintervals_rm("s")
            assert not [n for n in ("t.track", "s.interv") if (db / "tracks" / n).is_symlink()]
            assert sorted(p.name for p in (real / "t.track").iterdir()) == before
            assert (real / "s.interv" / "chr1").read_bytes() == b"x"
        finally:
            pm.gdb_init(str(TEST_DB))

    def test_rm_relative_to_cwd(self):
        """gdir_rm is relative to the current working directory."""
        dirname = "test_gdir_rm_cwd"
        full_path = TEST_DB / "tracks" / "subdir" / dirname
        full_path.mkdir(exist_ok=True)
        pm.gdir_cd("subdir")
        try:
            pm.gdir_rm(dirname)
            assert not full_path.exists()
        finally:
            pm.gdir_cd("..")
            if full_path.exists():
                shutil.rmtree(full_path)


    def test_rm_refuses_the_working_directory(self):
        """gdir_rm does not remove the working directory or a directory holding it."""
        full_path = TEST_DB / "tracks" / "test_gdir_rm_gwd" / "inner"
        full_path.mkdir(parents=True, exist_ok=True)
        pm.gdir_cd("test_gdir_rm_gwd/inner")
        try:
            with pytest.raises(ValueError, match="working directory"):
                pm.gdir_rm(".", recursive=True, force=True)
            with pytest.raises(ValueError, match="working directory"):
                pm.gdir_rm("..", recursive=True, force=True)
            assert full_path.is_dir()
        finally:
            pm.gdir_cd("../..")
            shutil.rmtree(full_path.parent)


class TestGtrackCreateDirs:
    """Tests for gtrack_create_dirs."""

    def test_creates_namespace_dirs(self):
        """gtrack_create_dirs creates the directory hierarchy for a track name."""
        track_name = "test_ns1.test_ns2.my_track"
        dir1 = TEST_DB / "tracks" / "test_ns1"
        dir2 = dir1 / "test_ns2"
        try:
            pm.gtrack_create_dirs(track_name)
            assert dir1.is_dir()
            assert dir2.is_dir()
        finally:
            if dir1.exists():
                shutil.rmtree(dir1)

    def test_simple_track_name_no_dirs(self):
        """gtrack_create_dirs with no dots does not create directories."""
        # A simple track name like "my_track" has no namespace dirs
        pm.gtrack_create_dirs("simple_track")
        # Should not create anything (no namespace to create)

    def test_relative_to_cwd(self):
        """gtrack_create_dirs creates dirs relative to cwd."""
        pm.gdir_cd("subdir")
        dir_path = TEST_DB / "tracks" / "subdir" / "test_sub_ns"
        try:
            pm.gtrack_create_dirs("test_sub_ns.my_track")
            assert dir_path.is_dir()
        finally:
            pm.gdir_cd("..")
            if dir_path.exists():
                shutil.rmtree(dir_path)
