"""Multitasking as R misha does it: the scope is split into a run of intervals per kid (whole
chromosomes, or ranges cut at bin boundaries with an explicit bin iterator), each kid hands its
result over in shared memory, and the parent puts the kids' results together in kid order. The
rows of gextract and the like are then the rows of one process, in the same order.

R misha's plan gives the 1 Mb, 3-chromosome test database at most 2 kids by range (500 kb each)
and 3 by chromosome, so these tests build a database of 12 chromosomes (2.9 Mb) of their own, in
both formats. Each multitasked call is checked to have forked: its kids' page faults count in
the parent's RUSAGE_CHILDREN once they are reaped.
"""
import os
import re
import resource
import warnings
from pathlib import Path

import _pymisha
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared

SIZES = [350_000, 320_000, 300_000, 280_000, 260_000, 240_000, 230_000, 220_000, 200_000, 180_000, 160_000, 150_000]
CHROMS = [f"chr{i + 1}" for i in range(len(SIZES))]
PSSM = pd.DataFrame({"A": [0.7, 0.1, 0.1, 0.1], "C": [0.1, 0.7, 0.1, 0.1],
                     "G": [0.1, 0.1, 0.7, 0.1], "T": [0.1, 0.1, 0.1, 0.7]})


def _random_intervals(rng, n, min_len, max_len, spacing):
    rows = []
    for chrom, size in zip(CHROMS, SIZES, strict=True):
        starts = np.sort(rng.choice(size // spacing - 1, size=n, replace=False)) * spacing
        rows.append(pd.DataFrame({"chrom": chrom, "start": starts,
                                  "end": starts + rng.integers(min_len, max_len + 1, size=n)}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module", params=["indexed", "per-chromosome"])
def db(request, tmp_path_factory):
    rng = np.random.default_rng(7)
    root = tmp_path_factory.mktemp(f"mt_{request.param}")
    fasta = root / "genome.fa"
    with open(fasta, "w") as f:
        for chrom, size in zip(CHROMS, SIZES, strict=True):
            seq = rng.choice(list("ACGTN"), size=size, p=[0.28, 0.22, 0.22, 0.27, 0.01])
            f.write(f">{chrom}\n" + "".join(seq) + "\n")
    groot = root / "db"
    pm.gdb_create(str(groot), str(fasta), db_format=request.param, verbose=False)
    pm.gdb_init(str(groot))
    try:
        pm.CONFIG["progress"] = False
        dense = _random_intervals(rng, 250, 50, 400, 500)
        pm.gtrack_create_dense("dense", "dense", dense, rng.normal(size=len(dense)), 50)
        sparse = _random_intervals(rng, 200, 20, 300, 600)
        pm.gtrack_create_sparse("sparse", "sparse", sparse, rng.normal(size=len(sparse)))
        yield {"mask": _random_intervals(rng, 40, 100, 2000, 2500),
               "source": _random_intervals(rng, 100, 50, 500, 1000).assign(score=lambda d: rng.normal(size=len(d)))}
    finally:
        pm.gvtrack_clear()
        pm.gdb_init(str(TESTDB_ROOT))


def _vtracks(db):
    pm.gvtrack_create("v_avg", "dense", func="avg")
    pm.gvtrack_create("v_filt", "dense", func="avg")
    pm.gvtrack_filter("v_filt", db["mask"])
    pm.gvtrack_create("v_shift", "dense", func="max")
    pm.gvtrack_iterator("v_shift", sshift=-300, eshift=300)
    pm.gvtrack_create("v_sparse", "sparse", func="sum")
    pm.gvtrack_filter("v_sparse", db["mask"])
    pm.gvtrack_create("v_df", db["source"], func="avg")
    pm.gvtrack_create("v_kmer", None, func="kmer.count", kmer="CA")
    pm.gvtrack_create("v_pwm", None, func="pwm.max", pssm=PSSM)


def _run(call, multitask, **cfg):
    """call() with multitasking on (min_scope4process 0, up to 8 kids) or off, and whether it forked.
    max_data_size is one a small host can map the kids' results for."""
    saved = dict(pm.CONFIG)
    cfg = {"max_data_size": 10_000_000, "max_processes": 8, "min_scope4process": 0, **cfg}
    pm.CONFIG.update({"multitasking": multitask, "progress": False, **cfg})
    try:
        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt
        res = call()
        return res, resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt > before
    finally:
        pm.CONFIG.clear()
        pm.CONFIG.update(saved)


def _both(call, forks=True, **cfg):
    single, forked = _run(call, False, **cfg)
    assert not forked
    multi, forked = _run(call, True, **cfg)
    assert forked == forks, "the multitasked call should have forked" if forks else "it should not fork"
    return single, multi


def _scope_with_gaps():
    """Several intervals per chromosome, starts off the bin grid, in the database's order"""
    rows = []
    for chrom, size in zip(pm.gintervals_all()["chrom"].astype(str), pm.gintervals_all()["end"], strict=True):
        for s in range(1037, size - 30_000, 47_000):
            rows.append((chrom, s, s + 29_011))
    return pd.DataFrame(rows, columns=["chrom", "start", "end"])


# R misha's plan gives a kid at least 50000 bins: 2.9 Mb in bins of 10 bp make 6 kids
EXTRACT_CASES = [
    ("dense", 10), ("dense", None), ("sparse", None), ("sparse", 10),
    ("v_avg", 10), ("v_filt", 10), ("v_shift", 7), ("v_sparse", 9), ("v_df", 10),
    ("v_kmer", 10), ("v_pwm", 10), (["dense", "v_filt", "sparse", "v_kmer"], 10),
]


@pytest.mark.parametrize(("expr", "iterator"), EXTRACT_CASES)
@pytest.mark.parametrize("scope", ["all", "gaps"])
def test_gextract_rows_are_those_of_one_process(db, expr, iterator, scope):
    _vtracks(db)
    intervals = pm.gintervals_all() if scope == "all" else _scope_with_gaps()
    single, multi = _both(lambda: pm.gextract(expr, intervals, iterator=iterator))
    assert len(single) > 1000
    pdt.assert_frame_equal(single, multi)


def test_gextract_dataframe_iterator_and_join(db):
    _vtracks(db)
    itr = _random_intervals(np.random.default_rng(3), 30, 100, 3000, 4000)
    scope = _scope_with_gaps().assign(tag=lambda d: [f"s{i}" for i in range(len(d))])
    for kw in ({}, {"intervals_join": "intervals"}, {"colnames": ["a", "b"]}):
        single, multi = _both(lambda kw=kw: pm.gextract(["v_filt", "dense"], scope, iterator=itr, **kw))
        pdt.assert_frame_equal(single, multi)


def test_unsorted_scope(db):
    _vtracks(db)
    scope = _scope_with_gaps().iloc[::-1].reset_index(drop=True)
    # the scope is scanned in genome order: cut into ranges, and by chromosome (a sparse iterator)
    single, multi = _both(lambda: pm.gextract(["dense", "v_kmer"], scope, iterator=10))
    pdt.assert_frame_equal(single, multi)
    single, multi = _both(lambda: pm.gextract("sparse", scope))
    pdt.assert_frame_equal(single, multi)


def test_unsorted_scope_of_per_interval_results(db):
    # each interval's quantiles go to its row, whatever the order: the kids take runs of a
    # chromosome's intervals, the same chromosome in several runs
    scope = _scope_with_gaps().sample(frac=1, random_state=3).reset_index(drop=True)
    single, multi = _both(lambda: pm.gintervals_quantiles("dense", [0.2, 0.5, 0.9], scope, iterator=10))
    pdt.assert_frame_equal(single, multi)


@pytest.mark.parametrize("expr", [
    "dense * 2 + v_avg", "-dense / 3 - 1.5e-1", "(dense > 0.5) & (v_kmer >= 1) | (sparse != sparse)",
    "dense - v_shift * (v_df + 2)", ["dense + 1", "v_filt < 0", "dense"],
])
def test_an_expression_a_kid_evaluates(db, expr):
    # arithmetic and comparisons of numbers, which a kid evaluates in C++ as numpy does
    _vtracks(db)
    single, multi = _both(lambda: pm.gextract(expr, pm.gintervals_all(), iterator=10))
    pdt.assert_frame_equal(single, multi)


# np.where of a boolean condition, np.isnan, np.isinf, np.isfinite, np.nan_to_num, ~ of booleans,
# np.nan and np.inf, which a kid evaluates in C++ as numpy does (dense / 0 gives NaN and both
# infinities). np.where of two integers gives numpy's int64, whose zero has no sign.
FILL_EXPRS = [
    "np.where(np.isnan(dense), 0, dense)",
    "np.where(np.isnan(v_filt), 0.0, v_filt)",
    "numpy.where(~np.isnan(sparse), sparse, -1.5)",
    "np.nan_to_num(dense / 0)",
    "np.nan_to_num(v_shift / 0, nan=-1, posinf=7.5, neginf=-np.inf)",
    "np.where(np.isinf(dense / 0), 1, 2) * 3 - np.where(np.isfinite(dense), 1, 0)",
    "np.where(dense > 0, 1, 0) * -1",
    "1 / -np.where(dense > 0, 0, 1)",
    "np.where(np.isnan(dense), np.where(np.isnan(sparse), np.nan, sparse), dense) + v_kmer",
    "np.where(dense > 0, v_kmer > 1, sparse != sparse)",
    "np.where(v_kmer > 1, np.inf, -0.0) * dense",
    ["np.where(np.isnan(v_df), 0, v_df)", "np.nan_to_num(v_sparse)", "dense"],
]


def _assert_same_bits(single, multi):
    """The frames are equal, their numbers to the bit (the sign of a zero, a NaN's bits)"""
    pdt.assert_frame_equal(single, multi)
    for col in single.columns:
        if single[col].dtype == np.float64:
            np.testing.assert_array_equal(single[col].to_numpy().view(np.int64),
                                          multi[col].to_numpy().view(np.int64), err_msg=col)


@pytest.mark.parametrize("expr", FILL_EXPRS)
def test_a_kid_fills_missing_values_as_numpy(db, expr):
    _vtracks(db)
    single, multi = _both(lambda: pm.gextract(expr, pm.gintervals_all(), iterator=10))
    _assert_same_bits(single, multi)


def _python_values(expr, variables):
    """The values numpy gives expr, a track expression of the columns of variables, as the scan
    evaluates it in Python (the code of _safe_eval, with R's comparisons and logical operators)"""
    from pymisha import _logic, _safe_eval

    code = _safe_eval._compile_expression(_safe_eval._normalize_logical_precedence(expr))
    names = {"np": np, "numpy": np, **_logic.HELPERS, **{name: variables[name].to_numpy() for name in variables}}
    with np.errstate(all="ignore"):
        return np.asarray(eval(code, {}, names), dtype=np.float64)


CPP_EXPRS = [
    "dense * 2 + v_avg", "-dense / 3 - 1.5e-1", "(dense > 0.5) & (v_kmer >= 1) | (sparse != sparse)",
    "dense - v_shift * (v_df + 2)", "v_filt < 0", "~(dense > 0) | (v_avg == dense)", "dense != sparse",
    "dense * (1 / 3) + 2 * 3 - 7 / 2", "+dense - -1e3 * .5",
    *(e for e in FILL_EXPRS if isinstance(e, str)),
]


@pytest.mark.parametrize("multitask", [False, True])
def test_expressions_evaluated_in_cpp_are_numpy_s(db, multitask):
    """An expression of the form a kid evaluates is evaluated in C++ in the calling process too:
    its values, in one process and in several, are to the bit those of the Python evaluation."""
    _vtracks(db)
    scope = pm.gintervals_all()
    names = ["dense", "sparse", "v_avg", "v_filt", "v_shift", "v_sparse", "v_df", "v_kmer"]
    variables, _ = _run(lambda: pm.gextract(names, scope, iterator=10), False)
    got, forked = _run(lambda: pm.gextract(CPP_EXPRS, scope, iterator=10), multitask)
    assert forked == multitask
    assert len(got) == len(variables) > 100_000
    for expr in CPP_EXPRS:
        expected = _python_values(expr, variables[names])
        np.testing.assert_array_equal(got[expr].to_numpy().view(np.int64), expected.view(np.int64), err_msg=expr)


def test_gscreen_and_gsummary_of_one_process_are_python_s(db):
    """gscreen and gsummary of an expression evaluated in C++, in one process: the intervals and
    the statistics of the values Python gives."""
    _vtracks(db)
    scope = pm.gintervals_all()
    variables, _ = _run(lambda: pm.gextract(["dense", "sparse", "v_kmer"], scope, iterator=10), False)
    for expr in ["(dense > 0.5) & (v_kmer >= 1) | (sparse != sparse)", "~(dense > 0)", "dense != sparse",
                 "np.isnan(sparse) & (dense <= 0)"]:
        values = _python_values(expr, variables[["dense", "sparse", "v_kmer"]])
        screened, _ = _run(lambda expr=expr: pm.gscreen(expr, scope, iterator=10), False)
        hits = variables[values == 1]
        assert int((screened["end"] - screened["start"]).sum()) == int((hits["end"] - hits["start"]).sum()) > 0
        summary, _ = _run(lambda expr=expr: pm.gsummary(expr, scope, iterator=10), False)
        assert summary["Total intervals"] == len(values)
        assert summary["NaN intervals"] == np.isnan(values).sum()
        assert summary["Sum"] == np.nansum(values)


@pytest.mark.parametrize("expr", [
    # numbers of Python alone, which Python computes: a division by zero is its error, and its
    # integers are exact beyond 2^53
    "dense + 1 / 0", "dense * (2 / (3 - 3))",
])
def test_a_division_by_zero_of_python_numbers_is_python_s_error(db, expr):
    for multitask in (False, True):
        with pytest.raises(Exception, match="division by zero"):
            _run(lambda: pm.gextract(expr, pm.gintervals_all(), iterator=10), multitask)


def test_integers_of_python_beyond_2_53_are_exact(db):
    exprs = ["dense + (9007199254740993 - 9007199254740992)", "dense + 3 * 6004799503160661 - 18014398509481983"]
    variables, _ = _run(lambda: pm.gextract("dense", pm.gintervals_all(), iterator=10), False)
    single, multi = _both(lambda: pm.gextract(exprs, pm.gintervals_all(), iterator=10), forks=False)
    pdt.assert_frame_equal(single, multi)
    for expr in exprs:
        np.testing.assert_array_equal(single[expr].to_numpy(), _python_values(expr, variables[["dense"]]))


def test_a_mix_of_expressions_evaluated_in_cpp_and_in_python(db):
    """One process evaluates each expression where it can be: those of C++'s form there, the
    others (a numpy function, START) in Python, in one scan."""
    _vtracks(db)
    scope = pm.gintervals_all()
    exprs = ["dense * 2 + v_avg", "np.log2(dense + 2)", "dense > 0.5", "START + dense", "np.where(dense > 0, 1, 0)"]
    variables, _ = _run(lambda: pm.gextract(["dense", "v_avg"], scope, iterator=10), False)
    variables["START"] = variables["start"]
    got, forked = _run(lambda: pm.gextract(exprs, scope, iterator=10), True)
    assert not forked
    for expr in exprs:
        expected = _python_values(expr, variables[["dense", "v_avg", "START"]])
        np.testing.assert_array_equal(got[expr].to_numpy().view(np.int64), expected.view(np.int64), err_msg=expr)


def test_a_kid_writes_the_file_of_one_process(db, tmp_path):
    _vtracks(db)
    exprs = ["np.where(np.isnan(dense), 0, dense)", "np.nan_to_num(v_shift / 0, nan=-1)", "~np.isnan(sparse)"]
    files = []
    for multitask in (False, True):
        out = tmp_path / f"fill_{int(multitask)}.parquet"
        _, forked = _run(lambda out=out: pm.gextract(exprs, pm.gintervals_all(), iterator=10, file=str(out)),
                         multitask)
        assert forked == multitask
        files.append(out.read_bytes())
    assert files[0] == files[1]


def test_the_check_of_expressions_comes_before_the_kids(db, monkeypatch):
    """An expression a kid could evaluate in C++ is refused all the same when the check of
    expressions refuses it: every function checks it before it forks."""
    from pymisha import _safe_eval

    _vtracks(db)
    scope, expr = pm.gintervals_all(), "np.nan_to_num(v_filt)"
    calls = [
        lambda: pm.gextract(expr, scope, iterator=10),
        lambda: pm.gscreen(f"{expr} > 0", scope, iterator=10),
        lambda: pm.gsummary(expr, scope, iterator=10),
        lambda: pm.gquantiles(expr, [0.5], scope, iterator=10),
        lambda: pm.gdist(expr, [-1, 0, 1], intervals=scope, iterator=10),
        lambda: pm.gcor(expr, "dense", intervals=scope, iterator=10),
        lambda: pm.gtrack_create("refused", "", expr, iterator=10),
    ]
    assert _run(calls[0], True)[1]      # forks
    monkeypatch.setattr(_safe_eval, "_DENIED_ATTR_NAMES", _safe_eval._DENIED_ATTR_NAMES | {"nan_to_num"})
    for memo in ("_COMPILED", "_SCAN_VALID"):
        monkeypatch.setattr(_safe_eval, memo, {})
    for call in calls:
        for multitask in (False, True):
            with pytest.raises(ValueError, match="^Unsafe expression .*'nan_to_num' is not allowed"):
                _run(call, multitask)
    assert not pm.gtrack_exists("refused")


@pytest.mark.parametrize("expr", [
    "np.log2(dense + 2)", "dense ** 2", "START + dense", "(dense > 0) + 1", "abs(dense)",
    # a condition of numbers, a boolean and a number, integers beyond 2^53 (numpy's int64 are not a
    # double's there), arguments a kid does not take, isnan of booleans
    "np.where(dense, 1, 0)", "np.where(dense > 0, dense > 1, 0)", "np.where(dense > 0, 9007199254740993, dense)",
    "np.where(dense > 0, 3, 5) * 4503599627370496", "np.nan_to_num(dense, copy=True)",
    "np.nan_to_num(dense, nan=dense)", "np.isnan(dense > 0)", "np.isnan(dense, where=True)",
])
def test_an_expression_only_python_evaluates_runs_in_one_process(db, expr):
    # a kid's scan does not call into Python
    _vtracks(db)
    single, multi = _both(lambda: pm.gextract(expr, pm.gintervals_all(), iterator=10), forks=False)
    pdt.assert_frame_equal(single, multi)


@pytest.mark.parametrize(("expr", "iterator"), [("dense", 10), ("dense", None), ("v_filt", 10), ("v_kmer", 10),
                                                 ("sparse", None), ("v_df", 7),
                                                 ("np.where(np.isnan(dense), 0, dense)", 10),
                                                 ("np.nan_to_num(v_df / 0, posinf=2)", 7)])
def test_gsummary(db, expr, iterator):
    _vtracks(db)
    single, multi = _both(lambda: pm.gsummary(expr, pm.gintervals_all(), iterator=iterator))
    # counts, min and max as one process; the sums merged in kid order, as R misha
    np.testing.assert_array_equal(single.iloc[:4].to_numpy(), multi.iloc[:4].to_numpy())
    np.testing.assert_allclose(single.iloc[4:6].to_numpy(), multi.iloc[4:6].to_numpy(), rtol=1e-12)
    # one process adds the squared deviations of the standard deviation one at a time, a relative
    # error of up to N times a double's epsilon (2e-11 for the 289,000 values of the filled dense
    # track), which the kids' shorter sums do not reach
    np.testing.assert_allclose(single.iloc[6], multi.iloc[6], rtol=1e-10)


@pytest.mark.parametrize(("expr", "iterator"), [("dense", 10), ("v_filt", 10), ("v_kmer", 10), ("sparse", None),
                                                 ("np.where(np.isnan(v_filt), -1, v_filt)", 10),
                                                 ("np.nan_to_num(sparse)", None)])
def test_gquantiles(db, expr, iterator):
    _vtracks(db)
    p = [0, 0.1, 0.5, 0.77, 0.99, 1]
    state = np.random.get_state()[1].copy()
    single, multi = _both(lambda: pm.gquantiles(expr, p, pm.gintervals_all(), iterator=iterator))
    pdt.assert_series_equal(single, multi)
    # nothing sampled: numpy's generator is not drawn from
    np.testing.assert_array_equal(np.random.get_state()[1], state)


@pytest.mark.parametrize("multitask", [False, True])
def test_gquantiles_sampled(db, multitask):
    # More values than max_data_size: the quantiles are estimates, the same for the same numpy seed,
    # except those among the 100,000 lowest and highest values, which are exact, as in R
    p = [0, 0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 1]

    def call():
        np.random.seed(5)
        with pytest.warns(RuntimeWarning, match="approximate"):
            return pm.gquantiles("dense", p, pm.gintervals_all(), iterator=1)

    exact, _ = _run(lambda: pm.gquantiles("dense", p, pm.gintervals_all(), iterator=1), False)
    a, forked = _run(call, multitask, max_data_size=20_000)
    b, _ = _run(call, multitask, max_data_size=20_000)
    assert forked == multitask
    pdt.assert_series_equal(a, b)
    n = np.isfinite(pm.gextract("dense", pm.gintervals_all(), iterator=1)["dense"]).sum()
    ranks = np.array(p) * (n - 1)
    edge = (ranks < 99_999) | (ranks > n - 100_000)
    assert 4 <= edge.sum() < len(p)
    np.testing.assert_array_equal(a[edge], exact[edge])
    assert (a[~edge] != exact[~edge]).any()
    np.testing.assert_allclose(a.to_numpy(), exact.to_numpy(), atol=0.1)
    assert a.is_monotonic_increasing


@pytest.mark.parametrize(("expr", "iterator"), [("dense", 1), ("dense", None), ("v_filt", 1)])
def test_gquantiles_is_exact_up_to_max_data_size(db, expr, iterator):
    # the kids' values together fit the limit, though a kid has more than its share of it
    _vtracks(db)
    p = np.linspace(0, 1, 101)
    values = pm.gextract(expr, pm.gintervals_all(), iterator=iterator)[expr]
    n = int(np.isfinite(values).sum())
    exact, _ = _run(lambda: pm.gquantiles(expr, p, pm.gintervals_all(), iterator=iterator), False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        multi, forked = _run(lambda: pm.gquantiles(expr, p, pm.gintervals_all(), iterator=iterator), True,
                             max_data_size=n)
    assert forked
    pdt.assert_series_equal(multi, exact)


def test_gquantiles_of_more_values_than_fit_in_the_ram(db):
    # CONFIG['max_mem_usage'] at its floor (16 MB, 2M values) for 2.9M values: each kid hands over
    # its share of it
    p = [0, 0.5, 1]

    # dense's own values, which are fewer, fit
    small, _ = _run(lambda: pm.gquantiles("dense", p, pm.gintervals_all(), iterator=1), False)
    for limit in (10_000_000, None):
        res, forked = _run(lambda: pm.gquantiles("dense", p, pm.gintervals_all(), iterator=1), True,
                           max_data_size=limit, max_mem_usage=1)
        assert forked
        pdt.assert_series_equal(res, small)

    exact, _ = _run(lambda: pm.gquantiles("np.nan_to_num(dense)", p, pm.gintervals_all(), iterator=1), False)
    with pytest.warns(RuntimeWarning, match="approximate"):
        res, forked = _run(lambda: pm.gquantiles("np.nan_to_num(dense)", p, pm.gintervals_all(), iterator=1), True,
                           max_mem_usage=1)
    assert forked
    np.testing.assert_allclose(res, exact, atol=0.05)


@pytest.mark.parametrize(("expr", "iterator"), [("dense > -100", 10), ("dense > 0.2", 10), ("v_filt <= 0", 10),
                                                 ("sparse > 0", None), ("(v_kmer > 1) & (dense < 1)", 10),
                                                 ("np.where(np.isnan(dense), 0, dense) > 0.2", 10),
                                                 ("~np.isnan(sparse)", None),
                                                 ("np.where(dense > 0, v_kmer > 1, np.isnan(v_filt))", 10)])
def test_gscreen(db, expr, iterator):
    # "dense > -100" holds wherever dense has a value, in runs that cross the cuts between kids,
    # which one process merges
    _vtracks(db)
    single, multi = _both(lambda: pm.gscreen(expr, pm.gintervals_all(), iterator=iterator))
    pdt.assert_frame_equal(single, multi)


@pytest.mark.parametrize("expr", ["dense * 2", "v_kmer + 0", "np.where(dense > 0, 1, 0)", "np.nan_to_num(dense)"])
def test_gscreen_of_numbers_is_an_error_in_the_kids_too(db, expr):
    # a kid read a number as true where nonzero, as one process did; R misha's error in both
    _vtracks(db)
    for multitask in (False, True):
        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt
        with pytest.raises(pm.error, match=f'^Expression "{re.escape(expr)}" does not produce a logical result'):
            _run(lambda: pm.gscreen(expr, pm.gintervals_all(), iterator=10), multitask)
        assert (resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt > before) == multitask


def test_gdist_glookup_gintervals_quantiles_gcor(db):
    _vtracks(db)
    scope = pm.gintervals_all()
    breaks = [-3, -1, 0, 0.5, 1, 3]
    calls = [
        lambda: pm.gdist("dense", breaks, intervals=scope, iterator=10),
        lambda: pm.gdist("dense", breaks, "v_kmer", [0, 1, 2, 5], intervals=scope, iterator=10),
        lambda: pm.glookup(np.arange(5.0), "dense", breaks, intervals=scope, iterator=10),
        lambda: pm.gintervals_quantiles("dense", [0.2, 0.5], _scope_with_gaps(), iterator=50),
        lambda: pm.gcor("dense", "v_filt", intervals=scope, iterator=10, method="spearman.exact"),
    ]
    for call in calls:
        single, multi = _both(call)
        if isinstance(single, pd.DataFrame):
            pdt.assert_frame_equal(single, multi)
        else:
            np.testing.assert_array_equal(single, multi)
    single, multi = _both(lambda: pm.gcor("dense", "v_filt", "dense", "sparse", intervals=scope, iterator=10))
    np.testing.assert_allclose(single, multi, rtol=1e-12)


def test_gdist_glookup_gintervals_quantiles_gcor_of_filled_values(db):
    _vtracks(db)
    scope = pm.gintervals_all()
    breaks = [-3, -1, 0, 0.5, 1, 3]
    filled = "np.where(np.isnan(dense), 0, dense)"
    calls = [
        lambda: pm.gdist(filled, breaks, intervals=scope, iterator=10),
        lambda: pm.gdist(filled, breaks, "np.nan_to_num(v_kmer)", [0, 1, 2, 5], intervals=scope, iterator=10),
        lambda: pm.glookup(np.arange(5.0), filled, breaks, intervals=scope, iterator=10),
        lambda: pm.gintervals_quantiles("np.nan_to_num(dense)", [0.2, 0.5], _scope_with_gaps(), iterator=50),
        lambda: pm.gintervals_summary(filled, _scope_with_gaps(),
                                      iterator=_random_intervals(np.random.default_rng(60427), 40, 100, 3000, 3500)),
        lambda: pm.gcor(filled, "np.nan_to_num(v_filt)", intervals=scope, iterator=10, method="spearman.exact"),
    ]
    for call in calls:
        single, multi = _both(call)
        if isinstance(single, pd.DataFrame):
            pdt.assert_frame_equal(single, multi)
        else:
            np.testing.assert_array_equal(single, multi)
    single, multi = _both(lambda: pm.gcor(filled, "v_filt", "dense", "np.nan_to_num(sparse)", intervals=scope,
                                          iterator=10))
    np.testing.assert_allclose(single, multi, rtol=1e-12)


# With a DataFrame iterator the scope is cut into the iterator's intervals; the kids take whole
# chromosomes of them, as R misha's take whole chromosomes of the scope
DF_ITERATOR_CALLS = {
    "gsummary": lambda itr: pm.gsummary("v_filt", pm.gintervals_all(), iterator=itr),
    "gquantiles": lambda itr: pm.gquantiles("dense", [0, 0.1, 0.5, 0.9, 1], pm.gintervals_all(), iterator=itr),
    "gdist": lambda itr: pm.gdist("dense", [-3, -1, 0, 0.5, 1, 3], intervals=pm.gintervals_all(), iterator=itr),
    "gscreen": lambda itr: pm.gscreen("v_kmer > 1", pm.gintervals_all(), iterator=itr),
    "glookup": lambda itr: pm.glookup(np.arange(4.0), "dense", [-3, -1, 0, 1, 3], intervals=pm.gintervals_all(),
                                      iterator=itr),
    "gintervals_quantiles": lambda itr: pm.gintervals_quantiles("dense", [0.2, 0.5], _scope_with_gaps(),
                                                                iterator=itr),
    "gintervals_summary": lambda itr: pm.gintervals_summary("v_filt", _scope_with_gaps(), iterator=itr),
    "gextract": lambda itr: pm.gextract(["dense", "v_df"], _scope_with_gaps(), iterator=itr),
}


@pytest.mark.parametrize("name", DF_ITERATOR_CALLS)
@pytest.mark.parametrize("order", ["sorted", "shuffled"])
def test_dataframe_iterator(db, name, order):
    _vtracks(db)
    itr = _random_intervals(np.random.default_rng(5), 40, 100, 3000, 3500)
    if order == "shuffled":
        itr = itr.sample(frac=1, random_state=1).reset_index(drop=True)
    single, multi = _both(lambda: DF_ITERATOR_CALLS[name](itr))
    if name == "gsummary":
        # sums merged in kid order, as R misha
        np.testing.assert_array_equal(single.iloc[:4].to_numpy(), multi.iloc[:4].to_numpy())
        np.testing.assert_allclose(single.iloc[4:].to_numpy(), multi.iloc[4:].to_numpy(), rtol=1e-12)
    elif isinstance(single, pd.DataFrame):
        pdt.assert_frame_equal(single, multi)
    elif isinstance(single, pd.Series):
        pdt.assert_series_equal(single, multi)
    else:
        np.testing.assert_array_equal(single, multi)


def _create_both(expr, iterator, forks=True):
    """The data files of the track gtrack_create makes in one process and multitasked (the
    attributes, which hold the date, aside)"""
    return _track_both(lambda name: pm.gtrack_create(name, "", expr, iterator=iterator), forks)


def _track_both(make, forks=True):
    """The data files of the track make(name) writes in one process and multitasked"""
    files = {}
    for multitask in (False, True):
        name = f"mt_create_{int(multitask)}"
        if pm.gtrack_exists(name):
            pm.gtrack_rm(name, force=True)
        _, forked = _run(lambda name=name: make(name), multitask)
        assert forked == (multitask and forks)
        path = Path(_pymisha.pm_track_path(name))
        files[multitask] = {f.name: f.read_bytes() for f in sorted(path.iterdir()) if f.name != ".attributes"}
        pm.gtrack_rm(name, force=True)
    assert files[False], "no file"
    return files[False], files[True]


# As R misha's gtrack.create: the kids take whole chromosomes and write their files
@pytest.mark.parametrize(("expr", "iterator"), [("dense * 2", 10), ("dense", None), ("sparse", None), ("v_filt", 50),
                                                 ("v_kmer", 25), ("dense + v_df", 10), ("dense > 0", 10),
                                                 ("np.where(np.isnan(dense), 0, dense)", 10),
                                                 ("np.nan_to_num(sparse / 0, posinf=1)", None),
                                                 ("np.where(dense > 0, v_kmer > 1, ~np.isnan(v_filt))", 10)])
def test_gtrack_create_writes_the_files_of_one_process(db, expr, iterator):
    _vtracks(db)
    single, multi = _create_both(expr, iterator)
    assert single == multi


@pytest.mark.parametrize("expr", ["dense", "v_filt", "sparse * 2"])
def test_gtrack_create_with_a_dataframe_iterator(db, expr):
    _vtracks(db)
    itr = _random_intervals(np.random.default_rng(5), 40, 100, 3000, 3500)
    single, multi = _create_both(expr, itr)
    assert single == multi


def test_gtrack_create_of_an_expression_only_python_evaluates_runs_in_one_process(db):
    single, multi = _create_both("np.log2(dense + 2)", 10, forks=False)
    assert single == multi


# As R misha's gtrack.smooth: the kids take whole chromosomes and smooth them into their files
@pytest.mark.parametrize(("expr", "iterator", "kw"), [
    ("dense", None, {}), ("dense", 10, {"alg": "MEAN", "smooth_nans": True}),
    ("v_filt", 20, {"weight_thr": 0.5}), ("dense * 2 + v_avg", 10, {"alg": "MEAN"}),
    ("np.where(np.isnan(dense), 0, dense)", 10, {"alg": "MEAN"}), ("np.nan_to_num(v_filt)", 20, {}),
])
def test_gtrack_smooth_writes_the_files_of_one_process(db, expr, iterator, kw):
    _vtracks(db)
    single, multi = _track_both(lambda name: pm.gtrack_smooth(name, "", expr, 500, iterator=iterator, **kw))
    assert single == multi


def test_gtrack_smooth_of_an_expression_only_python_evaluates_runs_in_one_process(db):
    single, multi = _track_both(lambda name: pm.gtrack_smooth(name, "", "np.log2(dense + 2)", 500, iterator=10),
                                forks=False)
    assert single == multi


def _create_with_progress(cb):
    if pm.gtrack_exists("mt_progress"):
        pm.gtrack_rm("mt_progress", force=True)
    with _shared._progress_context(cb):
        pm.gtrack_create("mt_progress", "", "dense * 2", iterator=10)
    pm.gtrack_rm("mt_progress", force=True)


PROGRESS_CALLS = {
    "gextract": lambda cb: pm.gextract("dense", pm.gintervals_all(), iterator=10, progress=cb),
    "gscreen": lambda cb: pm.gscreen("dense > 0", pm.gintervals_all(), iterator=10, progress=cb),
    "gsummary": lambda cb: pm.gsummary("dense", pm.gintervals_all(), iterator=10, progress=cb),
    "gquantiles": lambda cb: pm.gquantiles("dense", [0.5], pm.gintervals_all(), iterator=10, progress=cb),
    "gintervals_quantiles": lambda cb: pm.gintervals_quantiles("dense", [0.5], _scope_with_gaps(), iterator=10,
                                                                progress=cb),
    "gtrack_create": _create_with_progress,
    # these two never handed their progress callback to the C++ layer, in one process either
    "gdist": lambda cb: pm.gdist("dense", [0, 0.5, 1], intervals=pm.gintervals_all(), iterator=10, progress=cb),
    "glookup": lambda cb: pm.glookup(np.array([1.0, 2.0]), "dense", [0, 0.5, 1], intervals=pm.gintervals_all(),
                                     iterator=10, progress=cb),
}


@pytest.mark.parametrize("name", PROGRESS_CALLS)
def test_a_multitasked_call_reports_its_progress(db, name):
    # A progress callback was called at least once in one process, at the end, and never when the
    # call multitasked: the default bar never completed
    for multitask in (False, True):
        calls = []
        _, forked = _run(lambda: PROGRESS_CALLS[name](lambda done, total, pct: calls.append((done, total, pct))),
                         multitask)
        assert forked == multitask
        assert calls and calls[-1][2] == 100 and calls[-1][0] == calls[-1][1], calls


@pytest.fixture
def quick_progress(monkeypatch):
    # progress is reported every 3 s, as R misha does it; every millisecond here, so that a scan of
    # the test database reports it too
    monkeypatch.setattr(_shared, "_PROGRESS_INTERVAL_MS", 1)


def _create_twice(name):
    for _ in range(2):   # the second call replaces the first one's track
        if pm.gtrack_exists(name):
            pm.gtrack_rm(name, force=True)
        pm.gtrack_create(name, "", "dense * 2", iterator=1)
    pm.gtrack_rm(name, force=True)


TEXT_PROGRESS = re.compile(r"\d+%\.\.\.")


@pytest.mark.parametrize("multitask", [False, True])
def test_progress_false_prints_nothing(db, capfd, quick_progress, multitask):
    # progress=False, CONFIG's or the call's, printed "N%..." on stderr all the same: the C++ scan
    # in one process, and the parent of the processes of a multitasked call, when no callback took
    # the progress
    capfd.readouterr()
    # a call without a progress argument reports its progress as text, as R misha does
    _, forked = _run(lambda: _create_twice("mt_progress_text"), multitask, progress=True)
    assert forked == multitask
    err = capfd.readouterr().err
    assert TEXT_PROGRESS.search(err) and "100%" in err, err
    _, forked = _run(lambda: _create_twice("mt_progress_off"), multitask, progress=False)
    assert forked == multitask
    _, forked = _run(lambda: pm.gsummary("dense * 2", pm.gintervals_all(), iterator=1, progress=False),
                     multitask, progress=True)
    assert forked == multitask
    assert "%" not in capfd.readouterr().err


@pytest.mark.parametrize("multitask", [False, True])
def test_a_progress_callback_takes_the_whole_progress(db, capfd, quick_progress, multitask):
    # Where a callback took the progress, a scan in one process still printed its "100%" on stderr
    calls = []
    capfd.readouterr()
    _, forked = _run(lambda: pm.gsummary("dense * 2", pm.gintervals_all(), iterator=1,
                                         progress=lambda done, total, pct: calls.append(pct)),
                     multitask, progress=True)
    assert forked == multitask
    assert calls and calls[-1] == 100    # how many reports come before it depends on the load
    assert "%" not in capfd.readouterr().err


@pytest.mark.parametrize("value", [8.0, 8.7, np.int64(8), np.float32(8)])
def test_numeric_settings_of_any_number_type(db, value):
    # The C++ layer took these from a Python int only: as a float or a numpy number, max_processes
    # was one process, min_scope4process 10,000 bp and eval_buf_size 1000. R misha reads any number
    # and truncates it.
    def call():
        return pm.gextract("dense", pm.gintervals_all(), iterator=10)

    assert _run(call, True, max_processes=value)[1]
    # a kid's range is at least min_scope4process bp: one process
    assert not _run(call, True, min_scope4process=value * 10**9)[1]
    res, _ = _run(lambda: pm.gextract("np.size(START) + dense * 0", pm.gintervals_all(), iterator=10), False,
                  eval_buf_size=value)
    sizes = res.iloc[:, 3].dropna()   # NaN where dense is
    assert len(sizes) and (sizes == 8).all()


def test_a_multitasked_call_makes_no_file_in_tmp(db):
    # Every multitasked call made a FIFO, /tmp/pymisha-fifo-<pid>, which nothing read: a session that
    # was killed left it behind, and where /tmp could not be written to, the call failed. A directory
    # of that name, which the FIFO could not replace, stands for the latter.
    path = Path(f"/tmp/pymisha-fifo-{os.getpid()}")
    if os.path.lexists(path):
        pytest.skip(f"{path} exists")
    path.mkdir()
    try:
        res, forked = _run(lambda: pm.gextract("dense", pm.gintervals_all(), iterator=10), True)
        assert forked and len(res) > 1000
    finally:
        path.rmdir()


def test_a_forked_python_worker_does_not_multitask(db):
    # The workers of _run_forked and _map_forked (track-parallel gextract, gsynth, gdb_create)
    # ran their C++ calls multitasked, each forking kids of its own
    from pymisha._shared import _run_forked

    def work(_):
        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt
        pm.gextract("dense", pm.gintervals_all(), iterator=10)
        return resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt > before

    (res, dead), forked = _run(lambda: _run_forked(work, [None, None]), True)
    assert forked and not dead
    assert res == [False, False]


def test_gcor_spearman_exact_limits_each_pair(db):
    # As in one process, max_data_size limits the value pairs of each pair of expressions; with
    # multitasking it limited those of all the pairs together (as R misha does when it multitasks)
    summary = pm.gsummary("dense", pm.gintervals_all(), iterator=10)
    n = int(summary["Total intervals"] - summary["NaN intervals"])

    def call():
        return pm.gcor("dense", "dense * 2", "dense", "dense + 1", intervals=pm.gintervals_all(), iterator=10,
                       method="spearman.exact")

    single, multi = _both(call, max_data_size=int(1.5 * n))
    np.testing.assert_allclose(single, [1, 1])
    np.testing.assert_array_equal(single, multi)
    for multitask in (False, True):
        with pytest.raises(pm.error, match=r"Result size \(at least \d+ records\) exceeded the maximum allowed"):
            _run(call, multitask, max_data_size=n - 1)


def test_max_data_size_counts_the_rows_of_all_the_kids(db):
    for multitask in (False, True):
        with pytest.raises(pm.error, match=r"Result size \(at least \d+ .*\) exceeded the maximum allowed"):
            _run(lambda: pm.gextract("dense", pm.gintervals_all(), iterator=10), multitask, max_data_size=20_000)
    # a limit that each kid's rows fit but not all of them together
    rows = len(pm.gextract("dense", pm.gintervals_all(), iterator=10))
    with pytest.raises(pm.error, match="exceeded the maximum allowed"):
        _run(lambda: pm.gextract("dense", pm.gintervals_all(), iterator=10), True, max_data_size=rows - 1)
    res, forked = _run(lambda: pm.gextract("dense", pm.gintervals_all(), iterator=10), True, max_data_size=rows)
    assert forked and len(res) == rows
