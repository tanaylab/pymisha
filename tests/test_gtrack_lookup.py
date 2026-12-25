"""Tests for gtrack_lookup: track creation via lookup table."""

import contextlib

import numpy as np
import pytest

import pymisha as pm


@pytest.fixture(autouse=True)
def setup_db():
    """Initialize example database for each test."""
    pm.gdb_init_examples()
    yield
    # Clean up any test tracks
    for t in pm.gtrack_ls():
        if t.startswith("test_lookup_"):
            with contextlib.suppress(Exception):
                pm.gtrack_rm(t, force=True)


class TestGtrackLookupBasic:
    """Basic gtrack_lookup functionality."""

    def test_creates_track_1d(self):
        """gtrack_lookup creates a 1D track from a lookup table."""
        breaks = [0, 0.05, 0.1, 0.15, 0.2]
        table = np.array([10.0, 20.0, 30.0, 40.0])

        pm.gtrack_lookup(
            "test_lookup_1d", "", table,
            "dense_track", breaks,
            iterator=100,
        )

        assert pm.gtrack_exists("test_lookup_1d")
        info = pm.gtrack_info("test_lookup_1d")
        assert info is not None

    def test_track_values_match_glookup(self):
        """Values in created track should match glookup output."""
        breaks = [0, 0.05, 0.1, 0.15, 0.2]
        table = np.array([10.0, 20.0, 30.0, 40.0])
        intervals = pm.gintervals("1", 0, 5000)

        pm.gtrack_lookup(
            "test_lookup_match", "", table,
            "dense_track", breaks,
            iterator=100,
        )

        # Extract values from the created track
        track_vals = pm.gextract("test_lookup_match", intervals, iterator=100)

        # Get values from glookup
        lookup_vals = pm.glookup(table, "dense_track", breaks,
                                 intervals=intervals, iterator=100)

        if track_vals is not None and lookup_vals is not None:
            # Compare the value columns
            track_data = track_vals.iloc[:, 3:-1].to_numpy(dtype=float).ravel()
            lookup_data = lookup_vals["value"].to_numpy(dtype=float)
            # They should match (NaN-equal comparison)
            np.testing.assert_array_equal(
                np.where(np.isnan(track_data), -999, track_data),
                np.where(np.isnan(lookup_data), -999, lookup_data),
            )

    def test_creates_track_2d_lookup(self):
        """gtrack_lookup with 2 expression-breaks pairs creates a track."""
        breaks1 = [0, 0.05, 0.1, 0.15, 0.2]
        breaks2 = [0, 0.1, 0.2]
        table = np.arange(1, 9, dtype=float).reshape((4, 2))

        pm.gtrack_lookup(
            "test_lookup_2d", "", table,
            "dense_track", breaks1,
            "dense_track", breaks2,
            iterator=100,
        )

        assert pm.gtrack_exists("test_lookup_2d")

    def test_include_lowest(self):
        """gtrack_lookup respects include_lowest parameter."""
        breaks = [0, 0.1, 0.2, 0.5]
        table = np.array([100.0, 200.0, 300.0])
        intervals = pm.gintervals("1", 0, 5000)

        pm.gtrack_lookup(
            "test_lookup_il_false", "", table,
            "dense_track", breaks,
            iterator=100,
            include_lowest=False,
        )
        pm.gtrack_lookup(
            "test_lookup_il_true", "", table,
            "dense_track", breaks,
            iterator=100,
            include_lowest=True,
        )

        vals_false = pm.gextract("test_lookup_il_false", intervals, iterator=100)
        vals_true = pm.gextract("test_lookup_il_true", intervals, iterator=100)

        if vals_false is not None and vals_true is not None:
            # With include_lowest=True, fewer NaN values (values at breaks[0]
            # get mapped to first bin instead of NaN)
            n_nan_false = vals_false.iloc[:, 3:-1].isna().sum().sum()
            n_nan_true = vals_true.iloc[:, 3:-1].isna().sum().sum()
            assert n_nan_true <= n_nan_false

    def test_force_binning_false(self):
        """gtrack_lookup with force_binning=False produces NaN for out-of-range."""
        breaks = [0.05, 0.1, 0.15]
        table = np.array([100.0, 200.0])
        intervals = pm.gintervals("1", 0, 5000)

        pm.gtrack_lookup(
            "test_lookup_nofb", "", table,
            "dense_track", breaks,
            iterator=100,
            force_binning=False,
        )

        vals = pm.gextract("test_lookup_nofb", intervals, iterator=100)
        if vals is not None:
            data = vals.iloc[:, 3:-1].to_numpy(dtype=float).ravel()
            # Some values should be NaN (out of range)
            assert np.any(np.isnan(data))
            # Valid values should only be from the table
            valid = data[~np.isnan(data)]
            assert all(v in table for v in valid)

    def test_force_binning_true(self):
        """gtrack_lookup with force_binning=True clamps out-of-range."""
        breaks = [0.05, 0.1, 0.15]
        table = np.array([100.0, 200.0])
        intervals = pm.gintervals("1", 0, 5000)

        pm.gtrack_lookup(
            "test_lookup_fb", "", table,
            "dense_track", breaks,
            iterator=100,
            force_binning=True,
        )

        vals = pm.gextract("test_lookup_fb", intervals, iterator=100)
        if vals is not None:
            data = vals.iloc[:, 3:-1].to_numpy(dtype=float).ravel()
            # With force_binning, only NaN should come from NaN source values
            valid = data[~np.isnan(data)]
            assert all(v in table for v in valid)

    def test_creates_2d_track_from_2d_expression(self):
        """2D source expressions should produce a 2D output track."""
        breaks = np.linspace(0.0, 9000.0, 6)
        table = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        pm.gtrack_lookup(
            "test_lookup_2d_rects", "", table,
            "rects_track", breaks,
        )

        assert pm.gtrack_exists("test_lookup_2d_rects")
        info = pm.gtrack_info("test_lookup_2d_rects")
        assert info.get("dimensions") == 2

        extracted = pm.gextract("test_lookup_2d_rects", pm.gintervals_2d_all())
        assert extracted is not None
        assert len(extracted) > 0

    def test_band_creates_filtered_2d_track(self):
        """band parameter should be accepted and applied for 2D lookup tracks."""
        breaks = np.linspace(0.0, 9000.0, 6)
        table = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        pm.gtrack_lookup(
            "test_lookup_2d_full", "", table,
            "rects_track", breaks,
        )
        pm.gtrack_lookup(
            "test_lookup_2d_band", "", table,
            "rects_track", breaks,
            band=(-100, 100),
        )

        full_res = pm.gextract("test_lookup_2d_full", pm.gintervals_2d_all())
        band_res = pm.gextract("test_lookup_2d_band", pm.gintervals_2d_all())

        assert full_res is not None
        assert band_res is not None
        assert len(band_res) <= len(full_res)


class TestGtrackLookupAttributes:
    """Test that gtrack_lookup sets proper track attributes."""

    def test_sets_description(self):
        """Created track should have the given description."""
        breaks = [0, 0.1, 0.2]
        table = np.array([1.0, 2.0])

        pm.gtrack_lookup(
            "test_lookup_desc", "my test description", table,
            "dense_track", breaks,
            iterator=100,
        )

        desc = pm.gtrack_attr_get("test_lookup_desc", "description")
        assert desc == "my test description"

    def test_sets_created_by(self):
        """Created track should have created.by attribute."""
        breaks = [0, 0.1, 0.2]
        table = np.array([1.0, 2.0])

        pm.gtrack_lookup(
            "test_lookup_cb", "", table,
            "dense_track", breaks,
            iterator=100,
        )

        created_by = pm.gtrack_attr_get("test_lookup_cb", "created.by")
        assert created_by is not None
        assert "gtrack.lookup" in created_by


class TestGtrackLookupValidation:
    """Test argument validation."""

    def test_rejects_existing_track(self):
        """Should reject creating a track that already exists."""
        breaks = [0, 0.1, 0.2]
        table = np.array([1.0, 2.0])

        with pytest.raises(Exception):
            pm.gtrack_lookup(
                "dense_track", "", table,
                "dense_track", breaks,
                iterator=100,
            )

    def test_rejects_bad_table_dimensions(self):
        """Should reject lookup table with wrong dimensions."""
        breaks1 = [0, 0.1, 0.2]
        breaks2 = [0, 0.5, 1.0]
        table = np.array([1.0, 2.0])  # 1D table for 2D lookup

        with pytest.raises(ValueError):
            pm.gtrack_lookup(
                "test_lookup_bad_dim", "", table,
                "dense_track", breaks1,
                "dense_track", breaks2,
                iterator=100,
            )

    def test_rejects_bad_table_shape(self):
        """Should reject lookup table with wrong shape."""
        breaks = [0, 0.1, 0.2, 0.3]  # 3 bins
        table = np.array([1.0, 2.0])  # 2 elements, need 3

        with pytest.raises(ValueError):
            pm.gtrack_lookup(
                "test_lookup_bad_shape", "", table,
                "dense_track", breaks,
                iterator=100,
            )

    def test_rejects_no_args(self):
        """Should reject missing expression arguments."""
        table = np.array([1.0])

        with pytest.raises((ValueError, TypeError)):
            pm.gtrack_lookup("test_lookup_noarg", "", table)

    def test_rejects_odd_args(self):
        """Should reject odd number of expression arguments."""
        table = np.array([1.0, 2.0])

        with pytest.raises(ValueError):
            pm.gtrack_lookup(
                "test_lookup_odd", "", table,
                "dense_track",  # missing breaks
            )


class TestGtrackLookupRParity:
    """R misha parity tests ported from test-gtrack.lookup.R."""

    def test_lookup_default_binning_1d(self):
        """Port of: lookup and extract with default binning (1D dense)."""
        breaks = np.linspace(0, 0.3, 6).tolist()
        table = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        trackname = "test_lookup_r_default"
        try:
            pm.gtrack_lookup(trackname, "", table,
                             "dense_track", breaks, iterator=50)
            r = pm.gextract(trackname, pm.gintervals([1, 2]))
            assert r is not None
            assert len(r) == 16000
            vals = r[trackname].values
            non_nan = vals[~np.isnan(vals)]
            # All non-NaN values should come from the table
            assert set(non_nan).issubset(set(table))
        finally:
            with contextlib.suppress(Exception):
                pm.gtrack_rm(trackname, force=True)

    def test_lookup_no_force_binning(self):
        """Port of: lookup and extract without force binning."""
        breaks = np.linspace(0.1, 0.2, 6).tolist()
        table = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        trackname = "test_lookup_r_nofb"
        try:
            pm.gtrack_lookup(trackname, "", table,
                             "dense_track", breaks,
                             force_binning=False, iterator=50)
            r = pm.gextract(trackname, pm.gintervals([1, 2]))
            assert r is not None
            vals = r[trackname].values
            non_nan = vals[~np.isnan(vals)]
            nan_count = np.isnan(vals).sum()
            # Without force_binning, values outside range should be NaN
            assert nan_count > 0
            assert set(non_nan).issubset(set(table))
        finally:
            with contextlib.suppress(Exception):
                pm.gtrack_rm(trackname, force=True)

    def test_lookup_2d_dense_dimensions(self):
        """Port of: lookup with 2D expressions creates correct track."""
        m1 = np.arange(1, 16, dtype=float).reshape((5, 3), order='F')
        breaks1 = np.linspace(0.1, 0.2, 6).tolist()
        breaks2 = np.linspace(0.1, 0.5, 4).tolist()
        trackname = "test_lookup_r_2d"
        try:
            pm.gtrack_lookup(trackname, "", m1,
                             "dense_track", breaks1,
                             "dense_track", breaks2,
                             iterator=50)
            assert pm.gtrack_exists(trackname)
            r = pm.gextract(trackname, pm.gintervals([1, 2]))
            assert r is not None
            assert len(r) > 0
            vals = r[trackname].values
            non_nan = vals[~np.isnan(vals)]
            # Values should come from the matrix entries
            assert len(non_nan) > 0
            assert all(1 <= v <= 15 for v in non_nan)
        finally:
            with contextlib.suppress(Exception):
                pm.gtrack_rm(trackname, force=True)


class TestTrackType:
    """The type follows the iterator, as R's gtrack.lookup; the files are its bytes."""

    @pytest.mark.parametrize("expr,iterator,want", [
        ("dense_track", None, ("dense", 50)),
        ("dense_track", "dense_track", ("dense", 50)),
        ("vt_lookup", None, ("dense", 50)),
        ("dense_track", 100, ("dense", 100)),
        ("sparse_track", "dense_track", ("dense", 50)),
        ("sparse_track", None, ("sparse", None)),
        ("dense_track", "sparse_track", ("sparse", None)),
    ])
    def test_type(self, expr, iterator, want):
        table, breaks, name = np.array([1.0, 2.0, 3.0]), [0, 0.05, 0.1, 0.2], "test_lookup_type"
        pm.gvtrack_create("vt_lookup", "dense_track", "avg")
        try:
            pm.gtrack_lookup(name, "", table, expr, breaks, iterator=iterator)
            info = pm.gtrack_info(name)
            assert (info["type"], info.get("bin_size")) == want
            track = pm.gextract(name, pm.gintervals_all(), iterator=iterator)
            ref = pm.glookup(table, expr, breaks, intervals=pm.gintervals_all(), iterator=iterator)
            np.testing.assert_array_equal(track[name], ref["value"].astype(np.float32))
        finally:
            pm.gvtrack_rm("vt_lookup")
            if pm.gtrack_exists(name):
                pm.gtrack_rm(name, force=True)


@pytest.mark.parametrize("iterator", [-1, -1.0, np.int64(-1), -1.5, -7, 0, 0.5, np.nan, np.inf, True, "no_such_track"])
def test_an_invalid_iterator_is_refused(iterator):
    """As R's gtrack.lookup. -1 made an empty Sparse track."""
    with pytest.raises((pm.error, ValueError), match="must be positive|finite|Invalid"):
        pm.gtrack_lookup("test_lookup_bad", "", np.array([1.0, 2.0]), "dense_track", [0, 0.1, 0.2], iterator=iterator)
    assert not pm.gtrack_exists("test_lookup_bad")


def _track_files(track):
    import os

    d = pm.gtrack_path(track)
    return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d)) if not f.startswith(".")}


@pytest.mark.parametrize("kids", [False, True])
@pytest.mark.parametrize("case", ["one", "unbinned", "two", "track_iterator", "implicit"])
def test_dense_track_is_the_one_of_glookup_table(case, kids, monkeypatch):
    """A Dense track of gtrack_lookup is written as the genome is scanned: its files are those
    gtrack_create_dense writes from glookup's table over the genome, in one process and in
    several."""
    monkeypatch.setitem(pm.CONFIG, "multitasking", kids)
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 0)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 4)
    table = np.arange(10, dtype=float) / 7
    args = ["dense_track", np.linspace(0, 0.5, 11)]
    kwargs = {"iterator": 30}
    if case == "unbinned":
        kwargs["force_binning"] = False
    elif case == "two":
        table = np.arange(20, dtype=float).reshape(4, 5) / 11
        args = ["dense_track", np.linspace(0, 1, 5), "dense_track * 2", np.linspace(0, 1, 6)]
    elif case == "track_iterator":
        kwargs = {"iterator": "dense_track", "include_lowest": True}
    elif case == "implicit":
        kwargs = {}

    pm.gtrack_lookup("test_lookup_scanned", "d", table, *args, **kwargs)
    values = pm.glookup(table, *args, intervals=pm.gintervals_all(), **kwargs)
    binsize = pm.gtrack_info("test_lookup_scanned")["bin_size"]
    pm.gtrack_create_dense("test_lookup_table", "d", values[["chrom", "start", "end"]], values["value"].to_numpy(),
                           binsize)

    assert _track_files("test_lookup_scanned") == _track_files("test_lookup_table")
    if case == "unbinned":
        assert np.isnan(pm.gextract("test_lookup_scanned", pm.gintervals_all())["test_lookup_scanned"]).any()
    info = pm.gtrack_info("test_lookup_scanned")
    assert info["type"] == "dense"
    assert info["attributes"]["created.by"].startswith(
        'gtrack.lookup("test_lookup_scanned", description, lookup_table, ')
    assert info["attributes"]["description"] == "d"
    assert info["attributes"]["binsize"] == str(binsize)


def test_a_track_whose_attributes_cannot_be_written_is_not_left_behind(monkeypatch):
    """Written as the genome is scanned, the track is in place before its attributes are set."""
    from pathlib import Path

    from pymisha import tracks

    track_dir = Path(pm.gtrack_path("dense_track")).parent / "test_lookup_failed.track"

    def fail(*args, **kwargs):
        assert (track_dir / "chr1").exists() or (track_dir / "track.idx").exists()
        raise OSError("no attributes")

    monkeypatch.setattr(tracks, "_gtrack_create_finish", fail)
    with pytest.raises(OSError, match="no attributes"):
        pm.gtrack_lookup("test_lookup_failed", "d", np.arange(2.0), "dense_track", [0, 0.5, 1], iterator=50)
    monkeypatch.undo()
    assert not pm.gtrack_exists("test_lookup_failed")
    assert not track_dir.exists()
    pm.gtrack_lookup("test_lookup_failed", "d", np.arange(2.0), "dense_track", [0, 0.5, 1], iterator=50)
    pm.gtrack_rm("test_lookup_failed", force=True)
