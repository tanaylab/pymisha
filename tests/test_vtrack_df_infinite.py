"""Virtual tracks of a DataFrame source that holds Inf and -Inf, with and without a filter, against
the function of the values that the window holds outside the filter: Inf and -Inf are values, NaN is
none. A part of the window whose values include both used to count as a part without a value."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import extract as _extract

INF = np.inf
FUNCS = ["sum", "avg", "mean", "nearest", "weighted.sum", "stddev", "lse", "min", "max", "first", "last", "size",
         "exists", "quantile", "sample", "first.pos.abs", "last.pos.abs", "min.pos.abs", "max.pos.abs",
         "min.pos.relative", "max.pos.relative", "sample.pos.abs"]


def _expected(func, items, s, base):
    """func over items, the (value, bp outside the filter, first such base, start of its last
    unmasked stretch) of the window, NaN values left out"""
    v = np.array([i[0] for i in items], dtype=float)
    if func in ("size", "exists"):
        return float(len(v)) if func == "size" else float(len(v) > 0)
    if not len(v):
        return np.nan
    with np.errstate(invalid="ignore", over="ignore"):
        if func == "sum":
            return v.sum()
        if func in ("avg", "mean", "nearest"):
            return v.mean()
        if func == "weighted.sum":
            return sum(x * i[1] for x, i in zip(v, items, strict=True))
        if func == "stddev":
            return v.std(ddof=1) if len(v) > 1 and np.isfinite(v).all() else np.nan
        if func == "lse":
            return np.log(np.exp(v).sum()) if (v > -INF).any() else -INF
        if func in ("min", "max"):
            return getattr(v, func)()
        if func in ("first", "last"):
            return v[0] if func == "first" else v[-1]
        if func == "quantile":
            return np.sort(v)[(len(v) - 1) // 2] if len(v) % 2 else None    # an even count: interpolated
    kind, how = func.split(".pos.")
    pos = {"first": lambda: items[0][2], "last": lambda: items[-1][3], "min": lambda: items[int(v.argmin())][2],
           "max": lambda: items[int(v.argmax())][2]}[kind]()
    return pos - (s if how == "relative" else 0)


def _window(src, mask, s, e):
    free = np.zeros(20_000, dtype=bool)
    free[s:e] = True
    for a, b in mask:
        free[a:b] = False
    items = []
    for a, b, v in src:
        at = np.flatnonzero(free[a:b]) + a
        if len(at) and not np.isnan(v):
            last = at[-1]
            while last > max(a, s) and free[last - 1]:
                last -= 1
            items.append((v, len(at), at[0], last))
    return items, free.any()


@pytest.mark.parametrize("path", ["scanner", "python"])
@pytest.mark.parametrize("filtered", [True, False])
def test_infinite_values_of_a_dataframe_source_count_as_values(filtered, path, monkeypatch):
    if path == "python":
        monkeypatch.setattr(_extract, "_can_vtracks_use_cpp", lambda names: False)
    rng = np.random.default_rng(60427)
    pools = [[INF], [-INF], [INF, -INF], [INF, 1.5, 2.0], [-INF, 1.5, -3.0], [INF, -INF, 0.5, 2.25, np.nan], [np.nan],
             [np.nan, INF]]
    starts = np.arange(0, 18_000, 30)
    ends = starts + rng.integers(5, 31, len(starts))
    # a pool of values for each 600 bp, so that windows of every mixture occur
    vals = np.array([rng.choice(pools[(s // 600) % len(pools)]) for s in starts])
    src = list(zip(starts.tolist(), ends.tolist(), vals.tolist(), strict=True))
    m = np.sort(rng.integers(0, 18_000, 150))
    mask = [(int(a), int(a) + int(n)) for a, n in zip(m, rng.integers(1, 50, len(m)), strict=True)] if filtered else []
    s = rng.integers(0, 17_500, 600)
    windows = pd.DataFrame({"chrom": "chr1", "start": s, "end": s + rng.integers(5, 400, len(s))})
    windows = windows.sort_values(["start", "end"]).drop_duplicates("start").reset_index(drop=True)

    pm.gvtrack_clear()
    try:
        for i, func in enumerate(FUNCS):
            pm.gvtrack_create(f"v{i}", pd.DataFrame({"chrom": "chr1", "start": starts, "end": ends, "value": vals}),
                              func, params=0.5 if func == "quantile" else None)
            if filtered:
                pm.gvtrack_filter(f"v{i}", pd.DataFrame(mask, columns=["start", "end"]).assign(chrom="chr1")[
                    ["chrom", "start", "end"]])
        got = pm.gextract([f"v{i}" for i in range(len(FUNCS))], windows, iterator=windows)
    finally:
        pm.gvtrack_clear()
    assert got["start"].tolist() == windows["start"].tolist()

    mixed = 0
    for row, (a, b) in enumerate(zip(windows["start"], windows["end"], strict=True)):
        items, free = _window(src, mask, a, b)
        held = [i[0] for i in items]
        mixed += INF in held and -INF in held
        for i, func in enumerate(FUNCS):
            value = got[f"v{i}"][row]
            what = f"{func} of {items} in [{a}, {b})"
            if not free:
                assert np.isnan(value), what
            elif func == "nearest" and not items:
                continue        # the nearest value outside the window
            elif func == "sample":
                assert value in held if held else np.isnan(value), what
            elif func == "sample.pos.abs":
                assert np.isnan(value) if not held else a <= value < b, what
            else:
                expected = _expected(func, items, a, b)
                if expected is not None:
                    np.testing.assert_allclose(value, expected, rtol=1e-6, err_msg=what)
    assert mixed > 50
