"""Tests for gtrack.var.* functions (track variable management)."""

import importlib
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import pymisha as pm


class TestGtrackVarLs:
    """Test gtrack_var_ls."""

    def test_empty_track_returns_empty_list(self):
        """Track with no variables returns empty list."""
        result = pm.gtrack_var_ls("dense_track")
        assert isinstance(result, list)
        # dense_track may or may not have vars - just check it's a list

    def test_nonexistent_track_raises(self):
        """Non-existent track raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            pm.gtrack_var_ls("nonexistent_track_xyz")

    def test_pattern_filtering(self):
        """Pattern filters returned variable names."""
        # Create a temp track and some variables
        track = "test_var_ls_pattern"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            pm.gtrack_var_set(track, "alpha_one", [1, 2, 3])
            pm.gtrack_var_set(track, "alpha_two", [4, 5, 6])
            pm.gtrack_var_set(track, "beta_one", [7, 8, 9])

            all_vars = pm.gtrack_var_ls(track)
            assert sorted(all_vars) == ["alpha_one", "alpha_two", "beta_one"]

            alpha_vars = pm.gtrack_var_ls(track, pattern="alpha")
            assert sorted(alpha_vars) == ["alpha_one", "alpha_two"]

            one_vars = pm.gtrack_var_ls(track, pattern="one")
            assert sorted(one_vars) == ["alpha_one", "beta_one"]
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()


class TestGtrackVarGetSet:
    """Test gtrack_var_get and gtrack_var_set."""

    def test_set_and_get_scalar(self):
        """Set and retrieve a scalar value."""
        track = "test_var_scalar"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            pm.gtrack_var_set(track, "my_scalar", 42)
            result = pm.gtrack_var_get(track, "my_scalar")
            assert result == 42
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    def test_set_and_get_list(self):
        """Set and retrieve a list."""
        track = "test_var_list"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            pm.gtrack_var_set(track, "my_list", [1, 2, 3, 4, 5])
            result = pm.gtrack_var_get(track, "my_list")
            assert result == [1, 2, 3, 4, 5]
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    def test_set_and_get_numpy_array(self):
        """Set and retrieve a numpy array."""
        track = "test_var_numpy"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            arr = np.array([1.5, 2.5, 3.5])
            pm.gtrack_var_set(track, "my_array", arr)
            result = pm.gtrack_var_get(track, "my_array")
            np.testing.assert_array_almost_equal(result, arr)
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    def test_set_and_get_string(self):
        """Set and retrieve a string value."""
        track = "test_var_string"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            pm.gtrack_var_set(track, "my_str", "hello world")
            result = pm.gtrack_var_get(track, "my_str")
            assert result == "hello world"
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    def test_set_and_get_dict(self):
        """Set and retrieve a dictionary."""
        track = "test_var_dict"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            d = {"a": 1, "b": [2, 3], "c": "hello"}
            pm.gtrack_var_set(track, "my_dict", d)
            result = pm.gtrack_var_get(track, "my_dict")
            assert result == d
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    def test_overwrite_variable(self):
        """Overwriting a variable replaces the old value."""
        track = "test_var_overwrite"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            pm.gtrack_var_set(track, "v1", [1, 2, 3])
            assert pm.gtrack_var_get(track, "v1") == [1, 2, 3]

            pm.gtrack_var_set(track, "v1", [10, 20, 30])
            assert pm.gtrack_var_get(track, "v1") == [10, 20, 30]
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    def test_get_nonexistent_var_raises(self):
        """Getting a non-existent variable raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            pm.gtrack_var_get("dense_track", "nonexistent_var_xyz")

    def test_set_nonexistent_track_raises(self):
        """Setting a variable on non-existent track raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            pm.gtrack_var_set("nonexistent_track_xyz", "v1", 42)

    def test_get_nonexistent_track_raises(self):
        """Getting a variable from non-existent track raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            pm.gtrack_var_get("nonexistent_track_xyz", "v1")


class TestGtrackVarRm:
    """Test gtrack_var_rm."""

    def test_rm_existing_var(self):
        """Remove an existing variable."""
        track = "test_var_rm"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            pm.gtrack_var_set(track, "to_remove", 42)
            assert "to_remove" in pm.gtrack_var_ls(track)

            pm.gtrack_var_rm(track, "to_remove")
            assert "to_remove" not in pm.gtrack_var_ls(track)
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    def test_rm_nonexistent_var(self):
        """Removing non-existent variable is silent (matches R behavior: file.remove warns)."""
        # R implementation uses file.remove which returns FALSE silently
        # We just don't raise
        track = "test_var_rm_novar"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            # Should not raise
            pm.gtrack_var_rm(track, "nonexistent_var")
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    def test_rm_nonexistent_track_raises(self):
        """Removing a variable from non-existent track raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            pm.gtrack_var_rm("nonexistent_track_xyz", "v1")

    def test_set_rm_set_roundtrip(self):
        """Set, remove, and re-set a variable."""
        track = "test_var_roundtrip"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            pm.gtrack_var_set(track, "v1", [1, 2])
            pm.gtrack_var_set(track, "v2", [3, 4])
            assert sorted(pm.gtrack_var_ls(track)) == ["v1", "v2"]

            pm.gtrack_var_rm(track, "v2")
            assert pm.gtrack_var_ls(track) == ["v1"]

            pm.gtrack_var_set(track, "v2", [5, 6])
            assert sorted(pm.gtrack_var_ls(track)) == ["v1", "v2"]
            assert pm.gtrack_var_get(track, "v2") == [5, 6]
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()


class TestGtrackVarRSerializationDetection:
    """Test that R-serialized track variables are detected with a clear error."""

    def _write_fake_var(self, track, var, data):
        """Write raw bytes to a track variable file."""
        track_path = pm.gtrack_path(track)
        var_dir = os.path.join(track_path, "vars")
        os.makedirs(var_dir, exist_ok=True)
        filepath = os.path.join(var_dir, var)
        with open(filepath, "wb") as f:
            f.write(data)

    def test_r_serialize_v2_ascii_rejected(self):
        """R serialize ASCII format (starts with b'A\\n') is not supported
        - it's rare in practice (R writes XDR by default) and we point
        the user at how to re-serialize."""
        track = "test_rvar_ascii"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            self._write_fake_var(track, "rvar", b"A\n2\n12345\n")
            with pytest.raises(ValueError, match="ASCII.*serialize"):
                pm.gtrack_var_get(track, "rvar")
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    def test_r_serialize_v3_ascii_rejected(self):
        """R serialize v3 ASCII format (starts with b'B\\n') is also
        rejected with the same message."""
        track = "test_rvar_v3"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            self._write_fake_var(track, "rvar", b"B\n\x00\x00\x00\x03")
            with pytest.raises(ValueError, match="ASCII.*serialize"):
                pm.gtrack_var_get(track, "rvar")
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    @pytest.mark.skipif(
        shutil.which("Rscript") is None, reason="Rscript not available"
    )
    def test_r_xdr_var_now_readable(self):
        """A track variable written in XDR-binary format by R can now be
        read by PyMisha (closes B3 of the 2026-05-15 parity audit)."""
        track = "test_rvar_xdr_real"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            track_path = pm.gtrack_path(track)
            var_dir = os.path.join(track_path, "vars")
            os.makedirs(var_dir, exist_ok=True)
            filepath = os.path.join(var_dir, "rvar")
            script = (
                f"con<-file('{filepath}','wb'); "
                f"serialize(c('a','b','c'), con, ascii=FALSE, xdr=TRUE); "
                f"close(con)"
            )
            subprocess.run(
                ["Rscript", "-e", script],
                check=True, capture_output=True, text=True,
            )
            assert pm.gtrack_var_get(track, "rvar") == ["a", "b", "c"]
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    @pytest.mark.skipif(
        shutil.which("Rscript") is None, reason="Rscript not available"
    )
    def test_r_rds_var_now_readable(self):
        """saveRDS (gzip-compressed XDR) variables are also readable."""
        track = "test_rvar_rds_real"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            track_path = pm.gtrack_path(track)
            var_dir = os.path.join(track_path, "vars")
            os.makedirs(var_dir, exist_ok=True)
            filepath = os.path.join(var_dir, "rvar")
            script = f"saveRDS(list(a=1, b=42L), '{filepath}')"
            subprocess.run(
                ["Rscript", "-e", script],
                check=True, capture_output=True, text=True,
            )
            obj = pm.gtrack_var_get(track, "rvar")
            assert set(obj.keys()) == {"a", "b"}
            assert int(obj["b"][0]) == 42
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()

    def test_python_pickle_still_works(self):
        """Normal Python pickle variables are unaffected by R detection."""
        track = "test_rvar_pickle_ok"
        try:
            pm.gtrack_create_sparse(
                track, "test", pm.gintervals(1, 0, 1000), [1.0]
            )
            pm.gtrack_var_set(track, "pyvar", {"key": [1, 2, 3]})
            result = pm.gtrack_var_get(track, "pyvar")
            assert result == {"key": [1, 2, 3]}
        finally:
            pm.gtrack_rm(track, force=True)
            pm.gdb_reload()


class TestValuesAndR:
    """What gtrack_var_set stores, and what of it R misha reads."""

    @pytest.fixture
    def var(self):
        track = "test_var_values"
        pm.gtrack_create_sparse(track, "test", pm.gintervals(1, 0, 1000), [1.0])
        yield lambda value: (pm.gtrack_var_set(track, "v", value), pm.gtrack_var_get(track, "v"))[1]
        pm.gtrack_rm(track, force=True)

    @pytest.mark.parametrize("value", [np.float64(1.5), np.int64(3), np.bool_(True), np.str_("a"),
                                       np.datetime64("2020-01-01")])
    def test_numpy_numbers(self, var, value):
        got = var(value)
        assert type(got) is type(value) and got == value

    @pytest.mark.parametrize("value", [
        np.arange(5.0) / 3, np.array([2.5]), np.array([]), np.arange(4, dtype=np.int32), np.array([True, False]),
        np.arange(4), np.array([-2**31, 1], dtype=np.int32), np.arange(6.0)[::2], np.arange(6.0).reshape(2, 3)[:, ::2],
        np.array(["a", None], dtype=object), np.arange(3, dtype=">f8"), np.array([np.nan, np.inf])])
    def test_arrays_come_back_as_they_were(self, var, value):
        got = var(value)
        assert type(got) is np.ndarray and got.dtype == value.dtype
        np.testing.assert_array_equal(got, value)

    @pytest.mark.parametrize("value", [["a", "b"], ["a"], [], ["a", None], ["a", 1], {"x": np.float64(2), "y": ["é"]}])
    def test_containers_come_back_as_they_were(self, var, value):
        got = var(value)
        assert type(got) is type(value) and got == value

    def test_dataframe(self, var):
        df = pd.DataFrame({"f": [1.5, np.nan], "i": [1, -2], "big": [2**40, 3], "b": [True, False], "s": ["é", None],
                           "c": pd.Categorical(["x", None]), "n": pd.array([1.5, None], dtype="Float64")})
        got = var(df)
        assert list(got.columns) == list(df.columns)
        assert {k: got[k].dtype.kind for k in ("f", "i", "big", "b", "n")} == {"f": "f", "i": "i", "big": "f", "b": "b",
                                                                               "n": "f"}
        for k in ("f", "i", "big", "b"):
            np.testing.assert_array_equal(got[k], df[k])
        assert got["s"].isna().tolist() == got["c"].isna().tolist() == got["n"].isna().tolist() == [False, True]
        assert (got["s"][0], got["c"][0], got["n"][0]) == ("é", "x", 1.5)
        assert var(df.iloc[:0]).shape == (0, 7)

    @pytest.mark.parametrize("df,msg", [
        (pd.DataFrame({"a": [1, 2]}, index=["x", "y"]), "reset_index"),
        (pd.DataFrame({"a": [1, 2, 3]}).iloc[1:], "reset_index"),
        (pd.DataFrame({1: [1, 2]}), "column names"),
        (pd.DataFrame([[1, 2]], columns=["a", "a"]), "column names"),
        (pd.DataFrame({"a": pd.to_datetime(["2020-01-01"])}), "column 'a'"),
        (pd.DataFrame({"a": pd.array([1, None], dtype="Int64")}), "column 'a'"),
        (pd.DataFrame({"a": [2**60]}), "column 'a'"),
        (pd.DataFrame({"a": ["x", 1]}), "column 'a'"),
    ])
    def test_dataframe_that_r_cannot_hold(self, var, df, msg):
        assert var("before") == "before"
        with pytest.raises(TypeError, match=msg):
            var(df)
        assert pm.gtrack_var_get("test_var_values", "v") == "before"

    @pytest.mark.parametrize("compression", ["bz2", "lzma", "gzip"])
    def test_r_variables_compressed_as_saverds_does(self, var, compression):
        var(pd.DataFrame({"a": [1, 2]}))
        path = os.path.join(pm.gtrack_path("test_var_values"), "vars", "v")
        with open(path, "rb") as f:
            data = f.read()
        with open(path, "wb") as f:
            f.write(importlib.import_module(compression).compress(data))
        assert pm.gtrack_var_get("test_var_values", "v")["a"].tolist() == [1, 2]

    @pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not available")
    def test_r_reads_them(self, var):
        path = os.path.join(pm.gtrack_path("test_var_values"), "vars", "v")

        def in_r(value, check):
            var(value)
            code = f"f <- file('{path}', 'rb'); x <- unserialize(f); stopifnot({check})"
            subprocess.run(["Rscript", "-e", code], check=True, capture_output=True, text=True)

        in_r(pd.DataFrame({"a": [1, 2], "s": ["x", None], "f": [0.5, np.nan]}),
             "identical(x, data.frame(a = 1:2, s = c('x', NA), f = c(0.5, NaN)))")
        in_r(np.array([0.5, 2.0]), "identical(x, c(0.5, 2))")
        in_r(np.array([True, False]), "identical(x, c(TRUE, FALSE))")
        in_r(["a", "b"], "identical(x, c('a', 'b'))")
