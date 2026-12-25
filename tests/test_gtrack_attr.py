"""Tests for gtrack_attr_get and gtrack_attr_set functions."""

import os

import pandas as pd
import pytest

import pymisha as pm


class TestGtrackAttrGet:
    """Test gtrack_attr_get function."""

    def test_get_existing_attribute(self):
        """Get an existing track attribute."""
        # dense_track should have created.by attribute
        result = pm.gtrack_attr_get("dense_track", "created.by")
        assert result is not None
        # Should be a string value
        assert isinstance(result, str)

    def test_get_nonexistent_attribute_returns_empty(self):
        """Getting a non-existent attribute returns empty string."""
        result = pm.gtrack_attr_get("dense_track", "nonexistent_attr_xyz")
        assert result == ""

    def test_get_requires_track(self):
        """gtrack_attr_get requires a track argument."""
        with pytest.raises((ValueError, TypeError)):
            pm.gtrack_attr_get(None, "some_attr")

    def test_get_requires_attr(self):
        """gtrack_attr_get requires an attr argument."""
        with pytest.raises((ValueError, TypeError)):
            pm.gtrack_attr_get("dense_track", None)

    def test_get_invalid_track_raises(self):
        """Getting attribute from non-existent track raises error."""
        with pytest.raises(ValueError, match="does not exist"):
            pm.gtrack_attr_get("nonexistent_track", "some_attr")


class TestGtrackAttrSet:
    """Test gtrack_attr_set function."""

    def test_set_new_attribute(self):
        """Set a new track attribute."""
        # Set a new attribute
        pm.gtrack_attr_set("dense_track", "test_attr", "test_value")

        # Verify it was set
        result = pm.gtrack_attr_get("dense_track", "test_attr")
        assert result == "test_value"

        # Clean up - remove attribute by setting empty string
        pm.gtrack_attr_set("dense_track", "test_attr", "")

    def test_set_overwrites_existing(self):
        """Setting an attribute overwrites existing value."""
        # Set initial value
        pm.gtrack_attr_set("dense_track", "test_overwrite", "value1")

        # Overwrite
        pm.gtrack_attr_set("dense_track", "test_overwrite", "value2")

        result = pm.gtrack_attr_get("dense_track", "test_overwrite")
        assert result == "value2"

        # Clean up
        pm.gtrack_attr_set("dense_track", "test_overwrite", "")

    def test_set_empty_removes_attribute(self):
        """Setting attribute to empty string removes it."""
        # Create attribute
        pm.gtrack_attr_set("dense_track", "test_remove", "temp_value")

        # Verify it exists
        assert pm.gtrack_attr_get("dense_track", "test_remove") == "temp_value"

        # Remove by setting empty
        pm.gtrack_attr_set("dense_track", "test_remove", "")

        # Verify it's gone
        assert pm.gtrack_attr_get("dense_track", "test_remove") == ""

    def test_set_requires_track(self):
        """gtrack_attr_set requires a track argument."""
        with pytest.raises((ValueError, TypeError)):
            pm.gtrack_attr_set(None, "attr", "value")

    def test_set_requires_attr(self):
        """gtrack_attr_set requires an attr argument."""
        with pytest.raises((ValueError, TypeError)):
            pm.gtrack_attr_set("dense_track", None, "value")

    def test_set_invalid_track_raises(self):
        """Setting attribute on non-existent track raises error."""
        with pytest.raises(ValueError, match="does not exist"):
            pm.gtrack_attr_set("nonexistent_track", "attr", "value")


class TestGtrackAttrExport:
    """Test gtrack_attr_export function."""

    def test_export_all_tracks(self):
        """Export attributes for all tracks."""
        result = pm.gtrack_attr_export()

        assert result is not None
        assert isinstance(result, pd.DataFrame)
        # Should have rows for tracks
        assert len(result) > 0
        # Row names should be track names
        track_names = pm.gtrack_ls()
        for track in track_names:
            assert track in result.index

    def test_export_specific_tracks(self):
        """Export attributes for specific tracks."""
        result = pm.gtrack_attr_export(tracks=["sparse_track", "dense_track"])

        assert result is not None
        assert len(result) == 2
        assert "sparse_track" in result.index
        assert "dense_track" in result.index

    def test_export_specific_attrs(self):
        """Export specific attributes."""
        result = pm.gtrack_attr_export(attrs=["created.by"])

        assert result is not None
        assert "created.by" in result.columns

    def test_export_invalid_track_raises(self):
        """Export with invalid track raises error."""
        with pytest.raises(ValueError, match="does not exist"):
            pm.gtrack_attr_export(tracks=["nonexistent_track"])

    def test_many_tracks_read_by_threads_give_the_table_of_reading_in_turn(self, monkeypatch):
        """The attributes of many tracks are read by several threads."""
        from pymisha import tracks as tracks_module

        in_turn = pm.gtrack_attr_export()
        filtered = pm.gtrack_ls(created_by=".")
        monkeypatch.setattr(tracks_module, "_ATTRIBUTE_READ_THREADS", (2, 4))
        pd.testing.assert_frame_equal(pm.gtrack_attr_export(), in_turn)
        assert pm.gtrack_ls(created_by=".") == filtered

    def test_many_tracks_read_by_threads_raise_the_error_of_the_first_bad_track(self, monkeypatch):
        """As when the tracks are read in turn."""
        import os

        from pymisha import _pymisha
        from pymisha import tracks as tracks_module

        names = [t for t in pm.gtrack_ls() if os.path.isfile(os.path.join(_pymisha.pm_track_path(t), ".attributes"))]
        assert len(names) >= 3
        bad = names[1:3]
        saved = {}
        monkeypatch.setattr(tracks_module, "_ATTRIBUTE_READ_THREADS", (2, 4))
        try:
            for t in bad:
                path = os.path.join(_pymisha.pm_track_path(t), ".attributes")
                with open(path, "rb") as f:
                    saved[path] = f.read()
                with open(path, "wb") as f:
                    f.write(b"name\x00")      # ends before a value
            with pytest.raises(ValueError, match="Invalid format of attributes file") as err:
                pm.gtrack_attr_export(names)
            assert _pymisha.pm_track_path(bad[0]) in str(err.value)
        finally:
            for path, data in saved.items():
                with open(path, "wb") as f:
                    f.write(data)


@pytest.fixture
def attr_track():
    pm.gtrack_create_sparse("test.attrs", "", pm.gintervals("chr1", 0, 10), [1])
    yield "test.attrs"
    pm.gtrack_rm("test.attrs", force=True)


def test_an_empty_attribute_name_is_refused(attr_track):
    for value in ("x", ""):
        with pytest.raises(ValueError, match="empty"):
            pm.gtrack_attr_set(attr_track, "", value)
    assert pm.gtrack_attr_get(attr_track, "created.by")


def test_remove_others_keeps_an_attribute_whose_cell_is_missing(attr_track):
    pm.gtrack_attr_set(attr_track, "keep", "1")
    pm.gtrack_attr_set(attr_track, "other", "1")
    pm.gtrack_attr_import(pd.DataFrame({"keep": [None], "new": ["n"]}, index=[attr_track]), remove_others=True)
    assert [pm.gtrack_attr_get(attr_track, a) for a in ("keep", "other", "new")] == ["1", "", "n"]


def test_other_attributes_keep_bytes_that_are_not_utf8(attr_track):
    path = os.path.join(pm.gtrack_path(attr_track), ".attributes")
    with open(path, "ab") as f:
        f.write(b"latin\x00caf\xe9\x00")
    pm.gtrack_attr_set(attr_track, "z", "1")
    pm.gtrack_attr_import(pd.DataFrame({"y": ["2"]}, index=[attr_track]))
    with open(path, "rb") as f:
        assert b"latin\x00caf\xe9\x00" in f.read()
    assert pm.gtrack_attr_get(attr_track, "latin") == "caf�"
    with pytest.raises(UnicodeEncodeError):
        pm.gtrack_attr_set(attr_track, "z", "\udce9")
