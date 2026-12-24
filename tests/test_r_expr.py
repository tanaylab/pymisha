"""Numeric R calls on both evaluators."""
import numpy as np
import pytest

import pymisha as pm
from pymisha._r_expr import translate


@pytest.fixture(params=[None, "cpu"])
def device(request):
    if request.param:
        pytest.importorskip("torch")
    return request.param


def test_conditional(device):
    iv = pm.gintervals("chr1", 0, 5)
    a = "np.where(START == 0, np.nan, START - 2.0)"
    b = "np.where(START == 1, np.nan, 0.0)"
    score = f"10 * plogis(0 + ifelse({a} >= {b}, 1000.0, -1000.0))"
    exprs = [score, f"ifelse({a}, 2, 3)", f"ifelse(START > 0, 4, {a})"]
    out = pm.gextract(exprs, iv, iterator=1, device=device)
    np.testing.assert_allclose(out[score], [np.nan, np.nan, 10, 10, 10])
    np.testing.assert_allclose(out[exprs[1]], [np.nan, 2, 3, 2, 2])
    np.testing.assert_allclose(out[exprs[2]], [np.nan, 4, 4, 4, 4])
    hits = pm.gscreen(f"{score} >= 6", iv, iterator=1, device=device)
    assert hits[["start", "end"]].values.tolist() == [[2, 5]]


def test_parallel_extrema(device):
    a = "np.where(START == 0, np.nan, START)"
    b = "np.where(START < 2, np.nan, -START)"
    exprs = [f"pmax({a}, {b}, na.rm = TRUE)", f"pmin({a}, {b}, 1, na.rm=FALSE)",
             f"pmin({a}, {b}, 0, na.rm=TRUE)", f"pmax({a}, {b})"]
    out = pm.gextract(exprs, pm.gintervals("chr1", 0, 3), iterator=1, device=device)
    np.testing.assert_allclose(out[exprs].values.T, [[np.nan, 1, 2], [np.nan, np.nan, -2],
                                                     [0, 0, -2], [np.nan, np.nan, 2]])


@pytest.mark.parametrize("expr", ["pmax(x, na.rm=foo)", "ifelse(a < b < c, x, y)", "plogis(x, 1)",
                                  "ifelse((a < b < c) & (a > 0), x, y)", "ifelse(a > 0 and b > 0, x, y)"])
def test_invalid_calls(expr):
    with pytest.raises(ValueError):
        translate(expr)


def test_no_substring_rewrites():
    for expr in ("my.plogis", "foo_ifelse(x)", "my.pmin(x)", "np.where(x, a, b)"):
        assert translate(expr) == expr
