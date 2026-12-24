"""The memos of the work an expression's text costs at every call (pymisha.expr, _safe_eval,
extract, _gpu): results equal those computed without them, and a changed virtual track, track,
database or caller variable is seen at the next call."""

import ast
import shutil

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _safe_eval, expr, extract, vtracks

IV = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [0, 4000, 1000], "end": [2000, 6000, 3000]})
WIN = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [1000, 5000], "end": [1001, 5001]})


class _Forget(dict):
    """A memo that keeps nothing: every lookup misses."""

    def __setitem__(self, key, value):
        pass


MEMOS = [(expr, "_EXPR_TOKENS"), (expr, "_VTRACK_TOKENS"), (expr, "_PARSED"), (expr, "_USER_NAMES"),
         (_safe_eval, "_COMPILED"), (_safe_eval, "_SCAN_NAMES"), (_safe_eval, "_SCAN_VALID"), (extract, "_ELEMENTWISE")]


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    yield
    pm.gvtrack_clear()


def _without_memos(monkeypatch, f):
    with monkeypatch.context() as m:
        for mod, name in MEMOS:
            m.setattr(mod, name, _Forget())
        return f()


def _calls(exprs, ns):
    return {
        "gextract": lambda: pm.gextract(exprs, IV, iterator=50, vars=ns),
        # gextract_matrix with the caller's namespace it takes
        "gextract_matrix": lambda: extract._gextract_matrix(exprs, IV.assign(end=IV["start"] + 1000), 50, None,
                                                            dict(ns)),
        "gextract_windows": lambda: pm.gextract_windows(WIN, exprs, width=1000, binsize=50, sequence=False,
                                                        vars=ns).y,
    }


def _same(a, b):
    if isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b)
    elif isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    else:
        np.testing.assert_array_equal(a, b)


EXPRS = [
    ["np.where(np.isnan(mv), 0.0, mv)", "np.nan_to_num(mv2) * k"],
    ["dense_track - np.nanmean(dense_track)", "dense_track > 0.1 & dense_track < 0.5"],
    ["ifelse(dense_track > 0.2, dense_track, 0)", "subdir.dense_track2 + mv", "mv.x + 1"],
]


@pytest.mark.parametrize("exprs", EXPRS, ids=["np.where", "nanmean", "r-and-dotted"])
@pytest.mark.parametrize("call", ["gextract", "gextract_matrix", "gextract_windows"])
def test_results_equal_those_without_memos(monkeypatch, exprs, call):
    pm.gvtrack_create("mv", "dense_track", func="avg", sshift=-30, eshift=30)
    pm.gvtrack_create("mv2", "sparse_track", func="max")
    pm.gvtrack_create("mv.x", "dense_track", func="sum")
    f = _calls(exprs, {"k": 3})[call]
    ref = _without_memos(monkeypatch, f)
    _same(f(), ref)
    _same(f(), ref)     # from the memos


def test_a_repeated_call_parses_nothing(monkeypatch):
    for i in range(4):
        pm.gvtrack_create(f"mv{i}", "dense_track", func="sum", sshift=-10 * i)
    exprs = [f"np.where(np.isnan(mv{i}), 0.0, mv{i})" for i in range(4)]
    for f in _calls(exprs, {}).values():
        f()
        parses = []
        real = ast.parse
        monkeypatch.setattr(ast, "parse", lambda *a, **k: (parses.append(a[0]), real(*a, **k))[1])
        f()
        monkeypatch.setattr(ast, "parse", real)
        assert not parses


def test_set_source_check_lists_no_track_path(monkeypatch):
    def track_path(name):
        raise AssertionError("pm_track_path called")

    monkeypatch.setattr(pm._pymisha, "pm_track_path", track_path)
    assert not vtracks._is_set_source("dense_track")
    assert vtracks._is_set_source("annotations")
    assert not vtracks._is_set_source(IV)


def test_vtrack_redefined_or_named_like_a_variable():
    mv = 5      # noqa: F841 - read by the expressions
    pm.gvtrack_create("mv", "dense_track", func="avg")
    a = pm.gextract("mv * 2", IV, iterator=50, colnames="v")
    pm.gvtrack_create("mv", "dense_track", func="max", sshift=-100, eshift=100)
    b = pm.gextract("mv * 2", IV, iterator=50, colnames="v")
    pm.gvtrack_create("ref", "dense_track", func="max", sshift=-100, eshift=100)
    _same(b, pm.gextract("ref * 2", IV, iterator=50, colnames="v"))
    assert not a["v"].equals(b["v"])
    pm.gvtrack_rm("mv")
    c = pm.gextract("dense_track + mv", IV, iterator=50, colnames="v")
    _same(c, pm.gextract("dense_track + 5", IV, iterator=50, colnames="v"))


def test_track_created_then_removed():
    memo_tr = 3      # noqa: F841 - read by the expressions
    before = pm.gextract("dense_track + memo_tr", IV, iterator=50, colnames="v")
    _same(before, pm.gextract("dense_track + 3", IV, iterator=50, colnames="v"))
    pm.gtrack_create("memo_tr", "", "dense_track * 10", iterator=50)
    try:
        now = pm.gextract("dense_track + memo_tr", IV, iterator=50, colnames="v")
        _same(now, pm.gextract("dense_track + dense_track * 10", IV, iterator=50, colnames="v"))
    finally:
        pm.gtrack_rm("memo_tr", force=True)
    _same(pm.gextract("dense_track + memo_tr", IV, iterator=50, colnames="v"), before)


def test_database_changed(tmp_path):
    other = tmp_path / "test"
    shutil.copytree(TESTDB_ROOT, other, ignore=shutil.ignore_patterns("*.trash.*", ".db.cache*"))
    memo_db = 1      # noqa: F841 - read by the expressions
    here = pm.gextract("dense_track + memo_db", IV, iterator=50, colnames="v")
    try:
        pm.gdb_init(str(other))
        pm.gtrack_create("memo_db", "", "dense_track * 100", iterator=50)
        there = pm.gextract("dense_track + memo_db", IV, iterator=50, colnames="v")
        _same(there, pm.gextract("dense_track + dense_track * 100", IV, iterator=50, colnames="v"))
    finally:
        pm.gdb_init(str(TESTDB_ROOT))
    _same(pm.gextract("dense_track + memo_db", IV, iterator=50, colnames="v"), here)


@pytest.mark.parametrize("call", ["gextract", "gextract_matrix", "gextract_windows"])
def test_caller_variable_changed(monkeypatch, call):
    out = []
    for k in (2, 3.5, np.float32(-1)):
        out.append(_calls(["dense_track * k"], {"k": k})[call]())
        _same(out[-1], _without_memos(monkeypatch, _calls(["dense_track * k"], {"k": k})[call]))
    assert not np.array_equal(np.asarray(out[0], dtype=object), np.asarray(out[1], dtype=object))


def test_matrix_buffer_follows_the_variables():
    """The larger evaluation buffer of the matrix extract needs every variable a number."""
    exprs = ["dense_track * k"]
    assert extract._matrix_eval_buf_size(exprs, {"k": 2}) == extract._MATRIX_EVAL_BUF_SIZE
    assert extract._matrix_eval_buf_size(exprs, {"k": np.array([1.0, 2.0])}) is None
    assert extract._matrix_eval_buf_size(exprs, {"k": 2}) == extract._MATRIX_EVAL_BUF_SIZE
    assert extract._matrix_eval_buf_size(["dense_track - np.nanmean(dense_track)"], {}) is None
    assert extract._matrix_eval_buf_size(["dense_track - np.nanmean(dense_track)"], {}) is None
    pm.gvtrack_create("mvs", "dense_track", func="sample")
    assert extract._matrix_eval_buf_size(["mvs"], {}) is None
    pm.gvtrack_create("mvs", "dense_track", func="avg")
    assert extract._matrix_eval_buf_size(["mvs"], {}) == extract._MATRIX_EVAL_BUF_SIZE


def test_unsafe_expression_refused_each_time():
    for _ in range(2):
        with pytest.raises(ValueError, match="Unsafe expression"):
            pm.gextract("dense_track.__class__", IV, iterator=50)
        with pytest.raises(_safe_eval.UnsafeExpressionError):
            _safe_eval.compile_safe_expression("open('x')", set())


def test_the_validation_switched_between_calls(monkeypatch):
    """Code compiled with CONFIG['validate_expressions'] False is not served to a call that
    validates, nor the reverse: each setting gives what it gives without the memos."""
    unsafe = "(lambda x: x * 2)(dense_track)"
    safe = "dense_track * np.float64(2) + 1"

    def outcome(f):
        try:
            return f()
        except ValueError as ex:
            return str(ex)

    calls = {
        "gextract": lambda e: pm.gextract(e, IV, iterator=50, colnames="v", vars={"memo_unused": 1}),
        "gextract (C++ scan)": lambda e: pm.gextract(e, IV, iterator=50, colnames="v"),
        "gscreen": lambda e: pm.gscreen(f"{e} > 0.2", IV, iterator=50),
        "gsummary": lambda e: pm.gsummary(e, IV, iterator=50),
        "gextract_matrix": lambda e: pm.gextract_matrix(e, IV, iterator=50),
    }
    for name, call in calls.items():
        for first in (True, False):
            for mod, memo in MEMOS:
                getattr(mod, memo).clear()
            for validate in (first, not first, first, not first):
                monkeypatch.setitem(pm.CONFIG, "validate_expressions", validate)
                for e in (unsafe, safe):
                    got = outcome(lambda: call(e))      # noqa: B023 - called at once
                    if e is unsafe and validate:
                        assert isinstance(got, str) and got.startswith("Unsafe expression"), name
                    else:
                        _same(got, _without_memos(monkeypatch, lambda: call(e)))    # noqa: B023
    # the paths that always validate (always=True) take no code compiled unvalidated either
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    _safe_eval._COMPILED.clear()
    _safe_eval.compile_safe_expression(unsafe, {"dense_track"})
    with pytest.raises(_safe_eval.UnsafeExpressionError):
        _safe_eval.compile_safe_expression(unsafe, {"dense_track"}, always=True)


def test_a_name_the_scan_no_longer_knows_is_refused():
    """The scan's check of an expression is kept with the names it was allowed: a virtual track
    removed, or a variable of another caller, is not allowed by an earlier call."""
    pm.gvtrack_create("mv", "dense_track", func="avg")

    def with_variable():
        memo_scan = 2.0     # noqa: F841 - read by the expression
        return pm.gquantiles("mv * memo_scan", 0.5, IV, iterator=50)

    want = with_variable()
    for _ in range(2):
        _same(with_variable(), want)
        with pytest.raises(ValueError, match="Track memo_scan does not exist"):
            pm.gquantiles("mv * memo_scan", 0.5, IV, iterator=50)
    pm.gquantiles("dense_track + mv", 0.5, IV, iterator=50)
    pm.gvtrack_rm("mv")
    with pytest.raises(ValueError, match="Track mv does not exist"):
        pm.gquantiles("dense_track + mv", 0.5, IV, iterator=50)


def test_a_dunder_name_of_the_caller_follows_the_switch(monkeypatch):
    """The memo of an expression's names holds __x__ names; they are taken from the caller only
    with the validation off."""
    ns = {"__k__": 3.0, "k": 2.0}
    for validate, names in ((True, {"k"}), (False, {"__k__", "k"}), (True, {"k"})):
        monkeypatch.setitem(pm.CONFIG, "validate_expressions", validate)
        assert set(expr._resolve_user_vars("t * __k__ + k", ns)) == names


def test_memos_are_bounded(monkeypatch):
    monkeypatch.setattr(expr, "_MEMO_MAX", 8)
    monkeypatch.setattr(expr, "_PARSED", {})
    for i in range(50):
        expr._parse_expr_vars(f"dense_track + {i}", {"dense_track"}, set())
        assert len(expr._PARSED) <= 8


def _find_vtracks_reference(text):
    """_find_vtracks_in_expr as it was before its memo."""
    from pymisha import _shared

    if not _shared._VTRACKS:
        return []
    known = set(_shared._VTRACKS)
    matched = set()
    for token in set(expr._IDENTIFIER_TOKEN_RE.findall(text)):
        if token in known:
            matched.add(token)
            continue
        if "." in token:
            parts = token.split(".")
            for i in range(len(parts) - 1, 0, -1):
                prefix = ".".join(parts[:i])
                if prefix in known:
                    matched.add(prefix)
                    break
    return [name for name in _shared._VTRACKS if name in matched]


def test_vtracks_of_an_expression_as_before():
    for name in ("a.b", "vt", "a", "e5", "a.b.c", "x1"):
        pm.gvtrack_create(name, "dense_track", func="avg")
    texts = ["a.b.c.d + vt", "1e5 + x1", "np.a.b", "a..b * a", "vt.x.y", "x1 + a + vt + a.b", "e5", "",
             "dense_track", "a.b.c + a.b + a", "unknown.name + 2"]
    for _ in range(2):      # computed, then from the memo
        for text in texts:
            assert expr._find_vtracks_in_expr(text) == _find_vtracks_reference(text), text
    pm.gvtrack_rm("a.b")
    pm.gvtrack_create("b", "dense_track", func="avg")
    for text in texts + ["b + a.b"]:
        assert expr._find_vtracks_in_expr(text) == _find_vtracks_reference(text), text
