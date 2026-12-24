"""The comparisons, logical operators and ^ of a track expression follow R: the values are those R
gives, computed by hand. Every path is checked: the C++ scan in one process and in forked ones,
Python (vars=, a virtual track with a filter), torch (device=) and 2D."""
import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _safe_eval

NAN = np.nan
#      bin:  0    1    2    3
A = [0.0, 0.5, NAN, 2.0]
B = [NAN, 1.0, NAN, 0.0]

# expression over the tracks a and b, and its value in each bin
VALUES = [
    # ^ : power, above unary minus, right associative, of doubles
    ("a^2", [0, 0.25, NAN, 4]),
    ("-a^2", [0, -0.25, NAN, -4]),
    ("2^a^2", [1, 2 ** 0.25, NAN, 16]),
    ("(2^a)^2", [1, 2, NAN, 16]),
    ("2^-1 + 0 * START", [0.5] * 4),
    ("(a > 0) * 10^3", [0, 1000, NAN, 1000]),
    ("a * (2^3)", [0, 4, NAN, 16]),
    ("(START + 10)^20 / 1e20", [1, 1.1 ** 20, 1.2 ** 20, 1.3 ** 20]),
    ("a^0", [1, 1, 1, 1]),              # NA^0 is 1
    ("1^a", [1, 1, 1, 1]),              # 1^NA is 1
    ("(a - 2)^0.5", [NAN, NAN, NAN, 0]),
    # comparisons: missing where a side is
    ("a > 0.1", [0, 1, NAN, 1]),
    ("a >= 0.5", [0, 1, NAN, 1]),
    ("a < 0.5", [1, 0, NAN, 0]),
    ("a <= 0.5", [1, 1, NAN, 0]),
    ("a == 0.5", [0, 1, NAN, 0]),
    ("a != 0.5", [1, 0, NAN, 1]),
    ("a < b", [NAN, 1, NAN, 0]),
    ("a != b", [NAN, 1, NAN, 1]),
    ("a > np.nan", [NAN] * 4),
    # logical operators
    ("~(a > 0.1)", [1, 0, NAN, 0]),
    ("~(a != 0.5)", [0, 1, NAN, 0]),
    ("(a > 0.1) & (b > 0.5)", [0, 1, NAN, 0]),
    ("(a < 0.1) & (b > 0.5)", [NAN, 0, NAN, 0]),
    ("(a < 0.1) | (b > 0.5)", [1, 1, NAN, 0]),
    ("(a > 0.1) | (b > 0.5)", [NAN, 1, NAN, 1]),
    ("a > 0.1 & b > 0.5", [0, 1, NAN, 0]),
    ("~((a < 0.1) & (b > 0.5))", [NAN, 1, NAN, 1]),
    ("~((a > 0.1) | (b > 0.5))", [NAN, 0, NAN, 0]),
    ("(a > 0.1) & (1 > 2)", [0, 0, 0, 0]),
    ("(a > 0.1) | (1 < 2)", [1, 1, 1, 1]),
    ("(a > 0.1) & np.isnan(a)", [0, 0, NAN, 0]),
    ("(a > 0.1) | np.isnan(a)", [0, 1, 1, 1]),
    ("~np.isnan(a) & a < 1", [1, 1, 0, 0]),
    ("(a > 0.1) == (b > 0.5)", [NAN, 1, NAN, 0]),
    # a logical as a number: 1, 0 and NA
    ("(a > 0.1) + (a > 1)", [0, 1, NAN, 2]),
    ("(a > 0.1) * (b > 0.5)", [NAN, 1, NAN, 0]),
    ("1 - (a > 0.1)", [1, 0, NAN, 0]),
    ("np.isnan(a > 0.1) * 1", [0, 0, 1, 0]),
    ("np.nan_to_num(a > 0.1, nan=5)", [0, 1, 5, 1]),
    ("np.log2(1 + (a > 0.1))", [0, 1, NAN, 1]),
    ("np.logical_not(a > 0.1)", [1, 0, NAN, 0]),
    ("np.maximum(a > 0.1, 0.5)", [0.5, 1, NAN, 1]),
    # np.where is numpy's: its third argument where the condition is missing; ifelse is R's
    ("np.where(a > 0.1, 3, 4)", [4, 3, 4, 3]),
    ("np.where(~(a > 0.1), 3, 4)", [3, 4, 4, 4]),
    ("np.where(b == b, a > 0.1, a > 1)", [0, 1, NAN, 1]),
    ("np.where(np.isnan(b), a > 0.1, b)", [0, 1, NAN, 0]),
    ("ifelse(a > 0.1, 3, 4)", [4, 3, NAN, 3]),
    # a compound test: NA & FALSE is FALSE, NA | TRUE is TRUE, the rest of NA is NA
    ("ifelse(a > 0.1 & b > 0.5, 3, 4)", [4, 3, NAN, 4]),
    ("ifelse(a < 0.1 & b > 0.5, 3, 4)", [NAN, 4, NAN, 4]),
    ("ifelse(a < 0.1 | b > 0.5, 3, 4)", [3, 3, NAN, 4]),
    ("ifelse(a > 0.1 | b > 0.5, 3, 4)", [NAN, 3, NAN, 3]),
    ("ifelse(a > 0.1 && b > 0.5, 3, 4)", [4, 3, NAN, 4]),
    ("ifelse(~(a > 0.1 & b > 0.5), 3, b)", [3, 1, NAN, 3]),
    ("ifelse((a > 0.1 | b > 0.5) & START < 3, a, ifelse(b == 0 & a > 1, 7, 8))", [NAN, 0.5, NAN, 7]),
    ("ifelse(np.isnan(a) | np.isnan(b), 0, a + b)", [0, 1.5, 0, 2]),
    ("ifelse((a > 0.1) + (b > 0.5), 3, 4)", [NAN, 3, NAN, 3]),
]


@pytest.fixture(scope="module", autouse=True)
def tracks(_init_db):
    pm.gvtrack_clear()
    names = {"a": A, "b": B}
    for name, vals in names.items():
        at = [i for i, v in enumerate(vals) if not np.isnan(v)]
        pm.gtrack_create_sparse(name, "", pm.gintervals("chr1", at, [i + 1 for i in at]), [vals[i] for i in at])
    yield
    pm.gvtrack_clear()
    for name in names:
        pm.gtrack_rm(name, force=True)


IV = {"chrom": ["chr1"], "start": [0], "end": [4]}


@pytest.fixture(params=["scan", "python", "torch"])
def call(request):
    """f(function, expression): the function over the four bins, on one path."""
    if request.param == "torch":
        pytest.importorskip("torch")

    def f(func, expr):
        kw = {"device": "cpu"} if request.param == "torch" else {}
        if request.param == "python":
            # a variable makes the expression one that Python evaluates
            kw["vars"] = {"zero": 0}
            logical = func is pm.gscreen
            expr = f"({expr}) & (zero < 1)" if logical else f"({expr}) + zero"
        return func(expr, pd.DataFrame(IV), iterator=1, progress=False, **kw), expr
    return f


@pytest.mark.parametrize("expr,want", VALUES)
def test_values(call, expr, want):
    out, name = call(pm.gextract, expr)
    np.testing.assert_allclose(out[name].to_numpy(float), want, rtol=1e-12)
    assert out[name].dtype == np.float64


LOGICAL = [(e, w) for e, w in VALUES if set(np.nan_to_num(w)) <= {0, 1}
           and not any(x in e for x in ("*", "+", "^", " - ", "nan_to", "log2", "a > 0.1, b)"))]


@pytest.mark.parametrize("expr,want", LOGICAL)
def test_gscreen_keeps_the_bins_where_it_is_true(call, expr, want):
    out, _ = call(pm.gscreen, expr)
    got = [] if out is None else [i for s, e in zip(out["start"], out["end"], strict=True) for i in range(s, e)]
    assert got == [i for i, w in enumerate(want) if w == 1]


@pytest.mark.parametrize("expr,want", VALUES)
def test_gsummary_counts(call, expr, want):
    if expr.startswith("ifelse"):
        pytest.skip("ifelse is taken by gextract, gscreen and gextract_variants")
    out, _ = call(pm.gsummary, expr)
    assert out["NaN intervals"] == np.isnan(want).sum()
    np.testing.assert_allclose(out["Sum"], np.nansum(want) if not np.isnan(want).all() else NAN)


def test_ifelse_on_the_chromosome():
    expr = "ifelse(CHROM == 'chr1' & a > 0.1, 3, 4)"     # (CHROM is not on torch)
    np.testing.assert_array_equal(pm.gextract(expr, pd.DataFrame(IV), iterator=1)[expr], [4, 3, NAN, 3])
    expr = "ifelse(CHROM == 'chr2', 3, 4)"
    np.testing.assert_array_equal(pm.gextract(expr, pd.DataFrame(IV), iterator=1)[expr], [4] * 4)


def test_numbers_are_not_logical(call):
    for expr in ("a^2", "(a > 0.1) + (a > 1)", "np.where(a > 0.1, 1.5, 0)"):
        with pytest.raises(pm.error, match="logical"):
            call(pm.gscreen, expr)


def test_gscreen_of_a_product_of_comparisons(call):
    out, _ = call(pm.gscreen, "(a > 0.1) * (b > 0.5)")
    assert out[["start", "end"]].values.tolist() == [[1, 2]]
    out, _ = call(pm.gscreen, "(a > 0.1) * np.isnan(b - 1)")
    assert out is None


def test_filtered_virtual_track_is_evaluated_as_the_others():
    pm.gvtrack_create("af", "dense_track", "avg")
    pm.gvtrack_filter("af", pm.gintervals("chr1", 100, 200))
    iv = pm.gintervals("chr1", 0, 400)
    out = pm.gextract(["af", "af > 0", "~(af > 0)", "(af > 0) * 10^3"], iv, iterator=100, progress=False)
    v = out["af"].to_numpy()
    assert np.isnan(v).tolist() == [False, True, False, False]
    np.testing.assert_array_equal(out["af > 0"], np.where(np.isnan(v), NAN, v > 0))
    np.testing.assert_array_equal(out["~(af > 0)"], np.where(np.isnan(v), NAN, v <= 0))
    np.testing.assert_array_equal(out["(af > 0) * 10^3"], np.where(np.isnan(v), NAN, 1000.0 * (v > 0)))
    hits = pm.gscreen("~(af > 1e9)", iv, iterator=100, progress=False)
    assert hits[["start", "end"]].values.tolist() == [[0, 100], [200, 400]]


@pytest.mark.parametrize("expr", [
    "~(sparse_track > 0.4)", "sparse_track != 0.4", "(sparse_track > 0.4) & (dense_track > 0.1)",
    "(sparse_track > 0.4) | (dense_track > 0.1)", "~((sparse_track > 0.4) | (dense_track > 0.1))",
    "np.where(sparse_track > 0.4, dense_track > 0.1, sparse_track < 0.2)",
    "np.where(~(sparse_track > 0.4), dense_track > 0.1, sparse_track < 0.2)",
    "(sparse_track > 0.4) & ~(dense_track > 0.1) | np.isnan(sparse_track)"])
def test_forked_processes_evaluate_as_one(monkeypatch, expr):
    iv = pm.gintervals_all()
    kw = {"iterator": 50, "progress": False}
    funcs = (pm.gextract, pm.gscreen, pm.gsummary)
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    one = [f(expr, iv, **kw) for f in funcs]
    assert np.isnan(one[0][expr]).any()
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    monkeypatch.setitem(pm.CONFIG, "min_processes", 3)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 3)
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 1)
    kids = [f(expr, iv, **kw) for f in funcs]
    pd.testing.assert_frame_equal(one[0], kids[0])
    pd.testing.assert_frame_equal(one[1], kids[1])
    pd.testing.assert_series_equal(one[2], kids[2])
    # gscreen's bins are those where gextract gives 1
    v = one[0][one[0][expr] == 1]
    assert (one[1]["end"] - one[1]["start"]).sum() == (v["end"] - v["start"]).sum()


def test_2d():
    iv = pm.gintervals_2d("chr1", 0, 100000, "chr1", 0, 100000)
    for it in (None, (20000, 20000)):
        out = pm.gextract(["rects_track", "~(rects_track > 5)", "(rects_track > 5) * 10^2"], iv, iterator=it)
        v = out["rects_track"].to_numpy()
        np.testing.assert_array_equal(out["~(rects_track > 5)"], np.where(np.isnan(v), NAN, v <= 5))
        np.testing.assert_array_equal(out["(rects_track > 5) * 10^2"], np.where(np.isnan(v), NAN, 100.0 * (v > 5)))
        hits = pm.gscreen("~(rects_track > 5)", iv, iterator=it)
        assert (0 if hits is None else len(hits)) == int((v <= 5).sum())
        hits = pm.gscreen("rects_track != 5", iv, iterator=it)
        assert len(hits) == int((~np.isnan(v) & (v != 5)).sum())
    assert np.isnan(v).any()


def test_chromosome_names_and_strings():
    out = pm.gextract("(CHROM == 'chr1') + 0", pd.DataFrame(IV), iterator=1)
    assert out.iloc[:, 3].tolist() == [1, 1, 1, 1]
    out = pm.gextract("(CHROM != 'a^b') + 0", pd.DataFrame(IV), iterator=1)
    assert out.iloc[:, 3].tolist() == [1, 1, 1, 1]


def test_variables_of_the_caller():
    keep = np.array([True, True, True, False])
    k = 3
    iv = pd.DataFrame(IV)
    out = pm.gextract(["(a > 0.1) & (k > 5)", "(a > 0.1) | (k > 1)", "a^k", "(a > 0.1) & (k > np.nan)",
                       "1 if k > 5 else 2"], iv, iterator=1, vars={"k": k})
    np.testing.assert_array_equal(out.iloc[:, 3:8].to_numpy(float).T, [
        [0, 0, 0, 0], [1, 1, 1, 1], [0, 0.125, NAN, 8], [0, NAN, NAN, NAN], [2, 2, 2, 2]])
    # a boolean array of the caller, over a chunk of its length
    code = _safe_eval.compile_safe_expression("(t > 0.1) & keep", {"t", "keep"})
    got = eval(code, *_safe_eval._eval_namespaces({"t": np.array(A), "keep": keep}))
    np.testing.assert_array_equal(got, [0, 1, NAN, 0])


def test_double_star_stays_pythons():
    """x ** y keeps the integers of numpy; x^y is of doubles, as R's."""
    out = pm.gextract(["START ** 2", "2 ** 3 ** 2 + 0 * START"], pd.DataFrame(IV), iterator=1)
    assert out.iloc[:, 3].tolist() == [0, 1, 4, 9]
    assert out.iloc[:, 4].tolist() == [512] * 4


def test_functions_of_the_caller_get_booleans(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    seen = []

    def mine(m):
        seen.append(m.dtype)
        return m * 1
    out = pm.gextract(["mine(a > 0.1)", "(lambda x: x > 0.1)(a)"], pd.DataFrame(IV), iterator=1)
    assert out.iloc[:, 3].tolist() == [0, 1, 0, 1]
    np.testing.assert_array_equal(out.iloc[:, 4], [0, 1, NAN, 1])
    assert set(seen) == {np.dtype(bool)}
