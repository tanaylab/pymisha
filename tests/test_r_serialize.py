"""Tests for the native R-serialize reader (`pymisha._r_serialize`).

Drops the Rscript hard-dependency for legacy bigset metadata and for
R-written track variables. Fixtures are generated on the fly via
``saveRDS`` when an Rscript is available; the test is skipped otherwise
so CI machines without R still pass.
"""

from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymisha import _r_serialize

_RSCRIPT = shutil.which("Rscript")


def _save_with_r(r_expr: str, out_path: Path) -> None:
    if _RSCRIPT is None:
        pytest.skip("Rscript not available; cannot build R-serialize fixtures")
    script = f"saveRDS({r_expr}, '{out_path}')"
    subprocess.run(
        [_RSCRIPT, "-e", script], check=True, capture_output=True, text=True
    )


def _save_xdr_with_r(r_expr: str, out_path: Path) -> None:
    """Write *r_expr* to *out_path* in uncompressed XDR (no gzip)."""
    if _RSCRIPT is None:
        pytest.skip("Rscript not available; cannot build R-serialize fixtures")
    script = (
        f"con<-file('{out_path}','wb'); "
        f"serialize({r_expr}, con, ascii=FALSE, xdr=TRUE); close(con)"
    )
    subprocess.run(
        [_RSCRIPT, "-e", script], check=True, capture_output=True, text=True
    )


class TestRSerializeReader:
    def test_character_scalar(self, tmp_path):
        _save_with_r('"hello"', tmp_path / "x.rds")
        assert _r_serialize.read(tmp_path / "x.rds") == ["hello"]

    def test_character_vector(self, tmp_path):
        _save_with_r('c("a","b","c")', tmp_path / "x.rds")
        assert _r_serialize.read(tmp_path / "x.rds") == ["a", "b", "c"]

    def test_named_integer_vector(self, tmp_path):
        _save_with_r('c(x=1L, y=2L, z=3L)', tmp_path / "x.rds")
        val = _r_serialize.read(tmp_path / "x.rds")
        assert list(val) == [1, 2, 3]
        assert val.names == ["x", "y", "z"]

    def test_real_vector(self, tmp_path):
        _save_with_r('c(1.5, 2.5, 3.5)', tmp_path / "x.rds")
        np.testing.assert_array_equal(
            _r_serialize.read(tmp_path / "x.rds"), [1.5, 2.5, 3.5]
        )

    def test_logical_vector(self, tmp_path):
        _save_with_r('c(TRUE, FALSE, TRUE)', tmp_path / "x.rds")
        val = _r_serialize.read(tmp_path / "x.rds")
        assert val.dtype == bool
        np.testing.assert_array_equal(val, [True, False, True])

    def test_vector_preserves_extra_attributes(self, tmp_path):
        # A numeric vector with non-structural attributes (as in a track's
        # pv.percentiles table: bins + a `breaks` value-threshold attribute)
        # must keep those attributes so global.percentile* can read them.
        _save_with_r(
            'structure(c(0.1, 0.4, 0.9), breaks=c(0.2, 0.5, 1.0), '
            'minval=0, maxval=1)',
            tmp_path / "x.rds",
        )
        val = _r_serialize.read(tmp_path / "x.rds")
        np.testing.assert_array_equal(np.asarray(val), [0.1, 0.4, 0.9])
        attrs = getattr(val, "attributes", None)
        assert attrs is not None
        np.testing.assert_array_equal(np.asarray(attrs["breaks"]), [0.2, 0.5, 1.0])

    def test_null(self, tmp_path):
        _save_with_r('NULL', tmp_path / "x.rds")
        assert _r_serialize.read(tmp_path / "x.rds") is None

    def test_named_list(self, tmp_path):
        _save_with_r('list(a=1, b="hi")', tmp_path / "x.rds")
        val = _r_serialize.read(tmp_path / "x.rds")
        assert set(val.keys()) == {"a", "b"}
        assert val["b"] == ["hi"]

    def test_data_frame(self, tmp_path):
        _save_with_r(
            'data.frame(x=1:3, y=c("a","b","c"), stringsAsFactors=FALSE)',
            tmp_path / "x.rds",
        )
        df = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["x", "y"]
        assert list(df["y"]) == ["a", "b", "c"]
        assert list(df["x"]) == [1, 2, 3]

    def test_raw_bytes(self, tmp_path):
        _save_with_r('as.raw(c(1,2,3,255))', tmp_path / "x.rds")
        assert _r_serialize.read(tmp_path / "x.rds") == b"\x01\x02\x03\xff"

    def test_factor_vector_decodes_to_categorical(self, tmp_path):
        """R factors must come back as pandas.Categorical, not bare int codes.

        Regression: legacy 1D `intervs.global.*` files store chrom as a
        factor; if the reader hands back the INTSXP code array, downstream
        `astype(str)` yields "1".."N" instead of "chr1".."chrN".
        """
        _save_with_r('factor(c("a","b","a","c","b"))', tmp_path / "x.rds")
        val = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(val, pd.Categorical)
        assert list(val) == ["a", "b", "a", "c", "b"]
        assert list(val.categories) == ["a", "b", "c"]

    def test_factor_with_na(self, tmp_path):
        _save_with_r('factor(c("a", NA, "b"))', tmp_path / "x.rds")
        val = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(val, pd.Categorical)
        assert list(val.categories) == ["a", "b"]
        assert int(val.codes[1]) == -1

    def test_ordered_factor(self, tmp_path):
        _save_with_r(
            'factor(c("lo","hi","mid"), levels=c("lo","mid","hi"), ordered=TRUE)',
            tmp_path / "x.rds",
        )
        val = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(val, pd.Categorical)
        assert val.ordered is True
        assert list(val.categories) == ["lo", "mid", "hi"]
        assert list(val) == ["lo", "hi", "mid"]

    def test_logical_with_na(self, tmp_path):
        """LGLSXP NA must surface as pandas NA, not silently become True.

        Regression: R's NA_LOGICAL is the int sentinel -INT_MAX; an
        unconditional astype(bool) treated it as truthy.
        """
        _save_with_r('c(TRUE, NA, FALSE)', tmp_path / "x.rds")
        val = _r_serialize.read(tmp_path / "x.rds")
        # Has NA -> nullable BooleanDtype, NA preserved.
        assert isinstance(val, pd.arrays.BooleanArray)
        assert bool(val[0]) is True
        assert val[1] is pd.NA
        assert bool(val[2]) is False

    def test_logical_no_na_stays_bool_ndarray(self, tmp_path):
        """No NAs: keep the existing bool ndarray contract."""
        _save_with_r('c(TRUE, FALSE, TRUE)', tmp_path / "x.rds")
        val = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(val, np.ndarray) and val.dtype == bool
        np.testing.assert_array_equal(val, [True, False, True])

    def test_integer_with_na(self, tmp_path):
        """INTSXP NA must surface as pandas NA, not the -INT_MAX sentinel."""
        _save_with_r('c(1L, NA_integer_, 3L)', tmp_path / "x.rds")
        val = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(val, pd.arrays.IntegerArray)
        assert int(val[0]) == 1
        assert val[1] is pd.NA
        assert int(val[2]) == 3
        # The sentinel must not leak.
        assert -2_147_483_648 not in val.to_numpy(dtype="float", na_value=np.nan).tolist()

    def test_integer_no_na_stays_int32_ndarray(self, tmp_path):
        """No NAs: keep the existing int32 ndarray contract."""
        _save_with_r('c(1L, 2L, 3L)', tmp_path / "x.rds")
        val = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(val, np.ndarray) and val.dtype == np.int32
        np.testing.assert_array_equal(val, [1, 2, 3])

    def test_data_frame_with_integer_na_column(self, tmp_path):
        """A data.frame integer column with NAs becomes a nullable Int32 column."""
        _save_with_r(
            'data.frame(x=c(1L, NA_integer_, 3L), y=c("a","b","c"), stringsAsFactors=FALSE)',
            tmp_path / "x.rds",
        )
        df = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(df, pd.DataFrame)
        assert str(df["x"].dtype) == "Int32"
        assert int(df["x"].iloc[0]) == 1
        assert df["x"].isna().tolist() == [False, True, False]
        assert int(df["x"].iloc[2]) == 3

    def test_named_integer_with_na(self, tmp_path):
        """Named integer vector with NA: NA correctness wins.

        Returns a pandas IntegerArray (NA preserved); the R-side names
        attribute is dropped in this rare case because pandas extension
        arrays cannot carry a custom .names attribute. Named atomic
        vectors with NAs do not appear in any misha read path today.
        """
        _save_with_r('c(x=1L, y=NA_integer_, z=3L)', tmp_path / "x.rds")
        val = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(val, pd.arrays.IntegerArray)
        assert int(val[0]) == 1
        assert val[1] is pd.NA
        assert int(val[2]) == 3

    def test_data_frame_with_logical_na_column(self, tmp_path):
        _save_with_r(
            'data.frame(flag=c(TRUE, NA, FALSE), x=1:3)',
            tmp_path / "x.rds",
        )
        df = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(df, pd.DataFrame)
        assert str(df["flag"].dtype) == "boolean"
        assert df["flag"].isna().tolist() == [False, True, False]
        assert bool(df["flag"].iloc[0]) is True
        assert bool(df["flag"].iloc[2]) is False

    def test_data_frame_with_factor_column(self, tmp_path):
        """The actual failure mode: data.frame(chrom=factor(...), ...)
        must decode chrom to a Categorical of labels, not integer codes.
        """
        _save_with_r(
            'data.frame(chrom=factor(c("chr1","chr2","chr1","chr10")), x=1:4)',
            tmp_path / "x.rds",
        )
        df = _r_serialize.read(tmp_path / "x.rds")
        assert isinstance(df, pd.DataFrame)
        assert list(df["chrom"].astype(str)) == ["chr1", "chr2", "chr1", "chr10"]
        assert isinstance(df["chrom"].dtype, pd.CategoricalDtype)
        # R factor() sorts levels lexicographically by default.
        assert list(df["chrom"].cat.categories) == ["chr1", "chr10", "chr2"]

    def test_xdr_uncompressed(self, tmp_path):
        """The misha `.meta` and `.colnames` files are written via
        `serialize(con, ascii=FALSE)`, NOT saveRDS - i.e. uncompressed.
        The reader must handle that too.
        """
        _save_xdr_with_r('c("col0","col1","col2")', tmp_path / "raw.bin")
        val = _r_serialize.read(tmp_path / "raw.bin")
        assert val == ["col0", "col1", "col2"]

    def test_meta_like_list_of_dataframes(self, tmp_path):
        """The legacy bigset .meta shape that drove the Rscript dep."""
        _save_xdr_with_r(
            'list(stats=data.frame(chrom="1", n=10L, stringsAsFactors=FALSE),'
            '     zeroline=data.frame(chrom="1", zero=0L, stringsAsFactors=FALSE))',
            tmp_path / "meta.bin",
        )
        obj = _r_serialize.read(tmp_path / "meta.bin")
        assert set(obj.keys()) == {"stats", "zeroline"}
        assert isinstance(obj["stats"], pd.DataFrame)
        assert list(obj["stats"].columns) == ["chrom", "n"]
        assert obj["stats"]["n"].iloc[0] == 10


class TestArrayTrackColnames:
    """The bundled array_track ships a .colnames file in R-serialize
    format. Reading it must not require Rscript."""

    def test_bundled_colnames_decodes(self):
        path = Path(
            "pymisha/examples/trackdb/test/tracks/array_track.track/.colnames"
        )
        assert path.exists()
        names = _r_serialize.read_named_vector(path)
        assert names == [f"col{i}" for i in range(10)]


# A column with missing values: its Series, the R type of the column and its values (None: NA)
_MISSING = {
    "Int8": (pd.Series([5, None, -7], dtype="Int8"), "integer", [5, None, -7]),
    "Int32": (pd.Series([5, None, 2**31 - 1], dtype="Int32"), "integer", [5, None, 2**31 - 1]),
    "Int64": (pd.Series([5, None, 7], dtype="Int64"), "integer", [5, None, 7]),
    "Int64_wide": (pd.Series([2**40, None, 7], dtype="Int64"), "double", [2.0**40, None, 7.0]),
    "Int64_min": (pd.Series([-2**31, None, 7], dtype="Int64"), "double", [-2.0**31, None, 7.0]),
    "UInt32": (pd.Series([2**32 - 1, None, 7], dtype="UInt32"), "double", [2.0**32 - 1, None, 7.0]),
    "UInt64": (pd.Series([2**63, None, 7], dtype="UInt64"), "double", [2.0**63, None, 7.0]),
    "Int64_all": (pd.Series([None, None], dtype="Int64"), "integer", [None, None]),
    "boolean": (pd.Series([True, None, False], dtype="boolean"), "logical", [True, None, False]),
    "object_bool": (pd.Series([True, None, False, pd.NA, np.nan], dtype=object), "logical",
                    [True, None, False, None, None]),
    "object_bool_text": (pd.Series([True, None, "x"], dtype=object), "character", ["True", None, "x"]),
    "Float32": (pd.Series([1.5, None, -2.0], dtype="Float32"), "double", [1.5, None, -2.0]),
    "Float64": (pd.Series([1.5, None, -2.0], dtype="Float64"), "double", [1.5, None, -2.0]),
    "string": (pd.Series(["a", None, "NA"], dtype="string"), "character", ["a", None, "NA"]),
    "string_long": (pd.Series(["a", None, "b", "<NA>"] * 2000, dtype="string"), "character",
                    ["a", None, "b", "<NA>"] * 2000),
    "string_long_distinct": (pd.Series([None, *map(str, range(5000))], dtype="string"), "character",
                             [None, *map(str, range(5000))]),
    "object": (pd.Series(["a", None, pd.NA, np.nan, np.float32("nan"), pd.NaT, "nan"], dtype=object), "character",
               ["a", None, None, None, None, None, "nan"]),
    "categorical": (pd.Series(pd.Categorical(["x", None, "nan"])), "character", ["x", None, "nan"]),
    "categorical_long": (pd.Series(pd.Categorical(["x", None, "nan"] * 2000)), "character", ["x", None, "nan"] * 2000),
    "categorical_int": (pd.Series(pd.Categorical([3, None, 1])), "character", ["3", None, "1"]),
    "categorical_all": (pd.Series(pd.Categorical([None, None], categories=["x"])), "character", [None, None]),
    "datetime": (pd.Series(pd.to_datetime(["2020-01-02", None])), "character", ["2020-01-02 00:00:00", None]),
    "timedelta": (pd.Series(pd.to_timedelta(["1 days", None])), "character", ["1 days 00:00:00", None]),
}

_ARROW = {
    "arrow_string": ("string", ["a", None, "b"], "character", ["a", None, "b"]),
    "arrow_int64": ("int64", [5, None, 2**31 - 1], "integer", [5, None, 2**31 - 1]),
    "arrow_int64_wide": ("int64", [2**40, None, 1], "double", [2.0**40, None, 1.0]),
    "arrow_uint64": ("uint64", [2**63, None, 1], "double", [2.0**63, None, 1.0]),
    "arrow_double": ("float64", [1.5, None, 2.0], "double", [1.5, None, 2.0]),
    "arrow_bool": ("bool_", [True, None, False], "logical", [True, None, False]),
}


def _missing_case(name):
    if name in _MISSING:
        return _MISSING[name]
    pa = pytest.importorskip("pyarrow")
    if name == "string_pyarrow":
        return pd.Series(["a", None, "b"], dtype="string[pyarrow]"), "character", ["a", None, "b"]
    kind, values, r_type, expected = _ARROW[name]
    return pd.Series(values, dtype=pd.ArrowDtype(getattr(pa, kind)())), r_type, expected


_MISSING_NAMES = [*_MISSING, "string_pyarrow", *_ARROW]


@pytest.mark.parametrize("name", _MISSING_NAMES)
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_missing_values_are_written_as_na(name, tmp_path):
    series, r_type, expected = _missing_case(name)
    _r_serialize.write_dataframe(tmp_path / "x.rds", pd.DataFrame({"v": series}))
    back = _r_serialize.read(tmp_path / "x.rds")["v"]
    assert [None if pd.isna(v) else v for v in back] == expected
    if r_type != "character":
        assert back.dtype.kind == {"integer": "i", "double": "f", "logical": "b"}[r_type]


@pytest.mark.parametrize("n", [4, 4095, 4096, 20000])   # from 4096 rows repeated strings are written as codes
@pytest.mark.parametrize("distinct", [True, False])
@pytest.mark.parametrize("dtype, missing", [("string", pd.NA), (object, pd.NA), (object, None), (object, np.nan),
                                            ("str", None), ("category", None), ("Int32", pd.NA)])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_missing_values_at_every_length(n, distinct, dtype, missing, tmp_path):
    values = [i if distinct else i % 3 for i in range(n)]
    if dtype != "Int32":
        values = [f"g{i}" for i in values]
    lost = [1, n // 2, n - 1]
    expected = [None if i in lost else v for i, v in enumerate(values)]
    if dtype == "str" and int(pd.__version__.split(".")[0]) < 3:
        dtype = object   # pandas 2's "str" makes None the text "None"
    column = pd.Series([missing if v is None else v for v in expected], dtype=dtype)
    _r_serialize.write_dataframe(tmp_path / "x.rds", pd.DataFrame({"v": column}))
    back = _r_serialize.read(tmp_path / "x.rds")["v"]
    assert back.isna().to_numpy().nonzero()[0].tolist() == sorted(set(lost))
    assert [None if pd.isna(v) else v for v in back] == expected


@pytest.mark.parametrize("ordered", [False, True])
def test_missing_values_of_a_factor(ordered, tmp_path):
    values = pd.Categorical(["x", None, "y"], categories=["y", "x"], ordered=ordered)
    _r_serialize.write_dataframe(tmp_path / "x.rds", pd.DataFrame({"v": values}), factors=True)
    back = _r_serialize.read(tmp_path / "x.rds")["v"]
    assert list(back.cat.codes) == [1, -1, 0] and list(back.cat.categories) == ["y", "x"]


@pytest.mark.parametrize("dtype, value", [("int32", -2**31), ("uint32", 2**32 - 1), ("uint64", 2**64 - 1),
                                          ("int64", -2**31)])
def test_integers_that_r_has_no_integer_for_become_double(dtype, value, tmp_path):
    # -2**31 is R's NA_integer_
    _r_serialize.write_dataframe(tmp_path / "x.rds", pd.DataFrame({"v": np.array([value, 3], dtype=dtype)}))
    back = _r_serialize.read(tmp_path / "x.rds")["v"]
    assert back.dtype == np.float64 and back.tolist() == [float(value), 3.0]


def test_missing_values_are_na_in_r(tmp_path):
    """The columns above in one call of R: type, is.na and values."""
    if _RSCRIPT is None:
        pytest.skip("Rscript not available")
    pytest.importorskip("pyarrow")
    cases = {name: _missing_case(name) for name in _MISSING_NAMES}
    for name, (series, _, _) in cases.items():
        _r_serialize.write_dataframe(tmp_path / f"{name}.rds", pd.DataFrame({"v": series}))
    script = (
        f"for (f in list.files('{tmp_path}', full.names = TRUE)) {{ v <- readRDS(f)$v; "
        "cat(sub('.rds', '', basename(f), fixed = TRUE), typeof(v), if (is.numeric(v)) sum(is.nan(v)) else 0, "
        "ifelse(is.na(v), 'missing', paste0('=', if (is.numeric(v)) sprintf('%.17g', v) else v)), sep = '\\t'); "
        "cat('\\n') }"
    )
    out = subprocess.run([_RSCRIPT, "-e", script], check=True, capture_output=True, text=True).stdout

    def text(v):
        if v is None:
            return "missing"
        return "=" + (v if isinstance(v, str) else str(v).upper() if isinstance(v, bool) else f"{v:.17g}")

    got = {line.split("\t")[0]: line.split("\t")[1:] for line in out.splitlines()}
    for name, (_, r_type, expected) in cases.items():
        # no NaN: a missing number is R's NA_real_, not NaN
        assert got[name] == [r_type, "0", *map(text, expected)], name


@pytest.mark.parametrize(("r_expr", "expected"), [
    ("sort(as.numeric(3:1))", [1.0, 2.0, 3.0]),
    ("sort(c(3L, 1L, 2L))", [1, 2, 3]),
    ("sort(c('b', 'a'))", ["a", "b"]),
    ("as.character(1:3)", ["1", "2", "3"]),
    ("as.character(c(3L, NA))", ["3", None]),
    ("as.character(c(1, 0.5, 100000, 123456.7, 0.1 + 0.2, NA, NaN, -Inf))",
     ["1", "0.5", "1e+05", "123456.7", "0.3", None, "NaN", "-Inf"]),
    (".Internal(wrap_meta(factor(c('x', NA, 'y')), 0L, FALSE))", ["x", None, "y"]),
])
def test_vectors_r_writes_as_altrep(r_expr, expected, tmp_path):
    """sort() and as.character() of numbers give R vectors that it writes as a wrapper of another vector."""
    out = tmp_path / "x.rds"
    _save_with_r(r_expr, out)
    got = _r_serialize.read(out)
    assert [None if v is None or v is pd.NA or (v != v) else v for v in got] == expected  # noqa: PLR0124
    _save_with_r(f"data.frame(v = {r_expr}, w = 1)", out)   # the item after it is read too
    df = _r_serialize.read(out)
    assert list(df.columns) == ["v", "w"]
    assert (df["w"] == 1).all()


def test_an_altrep_factor_and_names(tmp_path):
    out = tmp_path / "x.rds"
    _save_with_r("{x <- sort(c(b = 2, a = 1)); x}", out)
    got = _r_serialize.read(out)
    assert got.tolist() == [1.0, 2.0]
    assert got.names == ["a", "b"]


def test_a_matrix_keeps_its_shape_and_rows():
    buf = io.BytesIO()
    _r_serialize._write_header(buf)
    _r_serialize._write_realsxp(buf, np.arange(6.0), attrs={"dim": np.array([2, 3], dtype=np.int32)})
    got = _r_serialize.read_bytes(buf.getvalue())
    assert type(got) is np.ndarray and got.tolist() == [[0, 2, 4], [1, 3, 5]]


@pytest.mark.parametrize(("expr", "dtype", "want"), [
    ("matrix(c(1.5, 2, NA, 4, 5, 6), 2, dimnames = list(c('a', 'b'), NULL))", "float64", [[1.5, None, 5], [2, 4, 6]]),
    ("matrix(1:6, 2)", "int32", [[1, 3, 5], [2, 4, 6]]),
    ("matrix(1:6, 2, byrow = TRUE)", "int32", [[1, 2, 3], [4, 5, 6]]),
    ("matrix(c(1L, NA, 3L, 4L), 2)", "float64", [[1, 3], [None, 4]]),
    ("matrix(c(TRUE, FALSE, TRUE, TRUE), 2)", "bool", [[True, True], [False, True]]),
    ("matrix(c(TRUE, NA, FALSE, TRUE), 2)", "object", [[True, False], [None, True]]),
    ("matrix(c('a', NA, 'c', 'd'), 2)", "object", [["a", "c"], [None, "d"]]),
    ("matrix(list(1, 'a', NULL, 2:3), 2)", "object", [[[1], None], [["a"], [2, 3]]]),
    ("array(1:24, c(2, 3, 4))", "int32", (np.arange(24).reshape(2, 3, 4, order="F") + 1).tolist()),
    ("matrix(0, 0, 3)", "float64", []),
    ("array(1:3)", "int32", [1, 2, 3]),
    ("structure(matrix(1:4, 2), note = 'x')", "int32", [[1, 3], [2, 4]]),
])
def test_matrices_of_r(tmp_path, expr, dtype, want):
    """x[i, j] is R's x[i + 1, j + 1], also of a matrix in a list."""
    _save_with_r(f"list(m = {expr})", tmp_path / "x.rds")
    got = _r_serialize.read(tmp_path / "x.rds")["m"]
    assert isinstance(got, np.ndarray) and got.dtype == dtype
    if expr.startswith("matrix(0"):
        assert got.shape == (0, 3)

    def plain(x):
        if isinstance(x, (list, np.ndarray)):
            return [plain(y) for y in x]
        return None if isinstance(x, float) and np.isnan(x) else x

    assert plain(got) == want
