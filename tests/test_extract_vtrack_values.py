"""Values of scans and virtual tracks: the implicit iterator with the "tracks" strategy, repeated
expressions of a 2D gextract, the sum of a sliding window after a huge value left it, and parts of
a filtered interval that cannot hold a motif."""
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

import pymisha as pm


@pytest.fixture(autouse=True)
def _clean():
    pm.gvtrack_clear()
    with pm.gwith_config(progress=False):
        yield
    pm.gvtrack_clear()


@pytest.mark.parametrize("exprs", [["sparse_track", "cov"], ["1", "dense_track"], ["dense_track", "avg"]])
def test_strategy_tracks_without_an_iterator(exprs):
    pm.gvtrack_create("cov", pm.gintervals("chr1", 0, 1000), "coverage")
    pm.gvtrack_create("avg", "dense_track", "avg")
    scope = pm.gintervals("chr1", [0, 5000], [2000, 7000])
    with pm.gwith_config(multitasking=False):
        expected = pm.gextract(exprs, scope)
    with pm.gwith_config(multitasking_strategy="tracks", max_processes=2):
        pdt.assert_frame_equal(pm.gextract(exprs, scope), expected)


def test_strategy_tracks_refuses_two_implicit_iterators():
    with pm.gwith_config(multitasking_strategy="tracks", max_processes=2), pytest.raises(Exception, match="iterator"):
        pm.gextract(["sparse_track", "dense_track"], pm.gintervals("chr1", 0, 2000))


SCOPE_2D = ("chr1", 0, 500000, "chr1", 0, 500000)


@pytest.mark.parametrize("iterator", [None, (50000, 50000)])
@pytest.mark.parametrize("expr", ["rects_track", "rects_track * 2"])
def test_a_2d_expression_given_twice_has_two_columns(tmp_path, expr, iterator):
    scope = pm.gintervals_2d(*SCOPE_2D)
    one = pm.gextract(expr, scope, iterator=iterator)
    df = pm.gextract([expr, expr], scope, iterator=iterator)
    assert list(df.columns[6:]) == [expr, expr + "_", "intervalID"]
    pdt.assert_series_equal(df[expr], one[expr])
    pdt.assert_series_equal(df[expr + "_"], one[expr], check_names=False)
    pm.gextract([expr, expr], scope, iterator=iterator, file=str(tmp_path / "x.tsv"))
    with open(tmp_path / "x.tsv") as f:
        assert f.readline().rstrip("\n").split("\t")[6:8] == [expr, expr + "_"]


def test_the_columns_of_a_2d_result_do_not_share_memory():
    df = pm.gextract(["(rects_track)", "( rects_track )"], pm.gintervals_2d(*SCOPE_2D), colnames=["a", "b"])
    before = df["b"].copy()
    df.loc[:, "a"] = 0.0
    pdt.assert_series_equal(df["b"], before)


def test_a_2d_average_is_in_single_precision():
    v = pm.gextract("rects_track", pm.gintervals_2d(*SCOPE_2D), iterator=(40000, 33333))["rects_track"].dropna()
    assert len(v)
    np.testing.assert_array_equal(v, v.astype(np.float32))


@pytest.mark.parametrize("multitasking", [False, True])
def test_a_power_with_an_infinite_exponent_or_base_is_r_s(multitasking):
    scope = pm.gintervals("chr1", 0, 100)
    inf = "(dense_track / 0)"
    with pm.gwith_config(multitasking=multitasking):
        for expr, value in {f"(dense_track - 5) ^ {inf}": np.nan, f"(dense_track - 5) ^ (-{inf})": np.nan,
                            f"(-{inf}) ^ 0.5": np.nan, f"(-{inf}) ^ 2": np.inf, f"(-{inf}) ^ 3": -np.inf,
                            f"(-{inf}) ^ (-1)": 0, f"(dense_track + 5) ^ {inf}": np.inf,
                            f"(dense_track - dense_track + 1) ^ {inf}": 1, "(dense_track - 5) ^ 2 > 0": 1}.items():
            got = pm.gextract(expr, scope, iterator=50, colnames=["x"])["x"]
            np.testing.assert_array_equal(got, np.full(2, value), err_msg=expr)


@pytest.mark.parametrize("func", ["avg", "sum"])
@pytest.mark.parametrize("path", ["alone", "with_other"])
def test_a_huge_value_that_left_the_window_leaves_no_error(func, path):
    starts = np.arange(0, 60000, 20)
    rng = np.random.default_rng(60427)
    for size in (1e12, 1e18, 1e37):
        values = rng.uniform(0.5, 1.5, len(starts)).astype(np.float32)
        values[[100, 105, 1500]] = [size, -size, size]
        values[2000:2050] = np.nan
        pm.gtrack_create_dense("spike", "x", pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + 20}),
                               values, 20)
        try:
            pm.gvtrack_create("v", "spike", func, sshift=-200, eshift=200)
            pm.gvtrack_create("e", "spike", "size", sshift=-200, eshift=200)
            scope = pm.gintervals("chr1", 0, 60000)
            got = pm.gextract(["v", "e"] if path == "with_other" else ["v"], scope, iterator=20)["v"].to_numpy()
        finally:
            pm.gtrack_rm("spike", force=True)
            pm.gvtrack_clear()
        f = np.nansum if func == "sum" else np.nanmean
        v = values.astype(float)
        with np.errstate(all="ignore"):
            expected = np.array([f(w) if np.isfinite(w := v[max(i - 10, 0):i + 11]).any() else np.nan
                                 for i in range(len(v))])
        # a window that holds both of the opposite spikes loses the rest in a double
        both = np.zeros(len(v), dtype=bool)
        both[95:111] = True
        np.testing.assert_allclose(got[~both], expected[~both], rtol=1e-6, err_msg=str(size))


def test_filtered_max_edit_distance_of_a_part_that_cannot_hold_the_motif():
    pssm = np.full((8, 4), 0.05)
    pssm[range(8), [0, 1, 2, 3, 0, 1, 2, 3]] = 0.85
    starts = np.arange(1000, 50000, 200)
    iv = pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + 100})
    pm.gvtrack_create("a", None, "pwm.max.edit_distance", pssm=pssm, score_thresh=-5.0, max_edits=2, extend=False)
    pm.gvtrack_filter("a", pd.DataFrame({"chrom": "chr1", "start": starts + 5, "end": starts + 20}))
    cpp = pm.gextract("a", iv, iterator=iv)["a"]
    python = pm.gextract("a + z * 0", iv, iterator=iv, vars={"z": 0}, colnames=["a"])["a"]
    assert cpp.notna().any()
    pdt.assert_series_equal(python, cpp)


def test_a_pwm_function_name_in_any_case():
    iv = pm.gintervals("chr1", [1000, 5000], [1500, 5600])
    pssm = np.random.default_rng(1).dirichlet([1] * 4, 6)
    got = []
    for func in ("pwm.count", "PWM.COUNT"):
        with pytest.raises(ValueError, match="score_thresh"):
            pm.gvtrack_create("a", None, func, pssm=pssm)
        pm.gvtrack_create("a", None, func, pssm=pssm, score_thresh=-6, bidirect=False)
        got.append(pm.gextract("a", iv, iterator=iv)["a"].tolist())
    assert got[0] == got[1]
    assert sum(got[0]) > 0


def test_gvtrack_info_hands_out_copies():
    iv = pm.gintervals("chr1", 1000, 1500)
    pm.gvtrack_create("a", pd.DataFrame({"chrom": "chr1", "start": [1000], "end": [1100], "value": [1.0]}), "avg")
    pm.gvtrack_create("p", None, "pwm", pssm=np.random.default_rng(1).dirichlet([1] * 4, 6))
    before = pm.gextract(["a", "p"], iv, iterator=iv)
    src = pm.gvtrack_info("a")["src"]
    src.loc[0, "value"] = 9.0
    pssm = pm.gvtrack_info("p")["pssm"]
    if isinstance(pssm, pd.DataFrame):
        pssm.iloc[:, :] = 0.25
    else:
        pssm[:] = 0.25
    pdt.assert_frame_equal(pm.gextract(["a", "p"], iv, iterator=iv), before)
