"""edits= with a row table: a library of edited versions, one per iterator row.

``row`` is the 0-based position of a row of the query's iterator; gextract's ``intervalID`` is
1-based, so the values of row ``r`` are those with ``intervalID - 1 == r``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _fake_models import GcModel, ProbedGcModel
from _potts_oracle import potts_ref_model

import pymisha as pm
from pymisha import _shared, _vt_edits

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

SEED = 60427
PSSM = np.array([
    [0.7, 0.1, 0.1, 0.1],
    [0.1, 0.7, 0.1, 0.1],
    [0.1, 0.1, 0.1, 0.7],
    [0.4, 0.1, 0.4, 0.1],
    [0.1, 0.1, 0.7, 0.1],
])
POTTS = potts_ref_model(6, npair_mode="full", seed=3)
REPEATS = 5


@pytest.fixture(autouse=True)
def _clean():
    config = {k: pm.CONFIG[k] for k in ("multitasking", "max_processes", "min_scope4process")}
    pm.gvtrack_clear()
    yield
    pm.CONFIG.update(config)
    pm.gvtrack_clear()


def _peaks() -> pd.DataFrame:
    """Peaks out of genome order and on two chromosomes, so that the scan sorts the rows and a
    forked scan gives the chromosomes to different processes."""
    return pd.DataFrame({"chrom": ["chr2", "chr1", "chr1", "chr2"], "start": [5200, 3000, 1000, 9000],
                         "end": [5400, 3200, 1260, 9100]})


def _library(anchor_free: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A library of REPEATS rows per peak and a row table: per peak, a shuffle, a shuffle and an
    implant, an implant with (unless ``anchor_free``) an insertion and a deletion, an implant
    alone, and a row without edits."""
    lib = pm.gintervals_repeat(_peaks(), REPEATS)
    kind = np.arange(len(lib)) % REPEATS
    rng = np.random.default_rng(SEED)

    def spans(rows, lo, width):
        rows = np.asarray(rows)
        s = lib.start.to_numpy()[rows] + lo
        return pd.DataFrame({"chrom": lib.chrom.to_numpy()[rows], "start": s, "end": s + width})

    def bases(n, width):
        return ["".join(rng.choice(list("ACGT"), width)) for _ in range(n)]

    shuffled = np.flatnonzero(kind <= 1)
    two = np.flatnonzero(kind == 1)
    three = np.flatnonzero(kind == 2)
    one = np.flatnonzero(kind == 3)
    parts = [
        # shuffles need torch; without it the same spans get the motif's consensus (ACTAG) repeated
        pm.gseq_edit_shuffle(spans(shuffled, 10, 40), row=shuffled, k=2, seed=SEED) if _HAS_TORCH
        else pm.gseq_edit_implant(spans(shuffled, 10, 40), ["ACTAG" * 8] * len(shuffled), row=shuffled),
        pm.gseq_edit_implant(spans(two, 60, 8), bases(len(two), 8), row=two),
        pm.gseq_edit_implant(spans(three, 20 + three % 7, 12), bases(len(three), 12), row=three),
        # ending in the motif's consensus, so that pwm.max changes whatever the shuffles draw
        pm.gseq_edit_implant(spans(one, 5, 30), [b + "ACTAG" for b in bases(len(one), 25)], row=one),
    ]
    if not anchor_free:
        parts += [
            pm.gseq_edit_insert(spans(three, 50, 0), bases(len(three), 7), row=three),
            pm.gseq_edit_delete(spans(three, 70, 9), row=three),
        ]
    return lib, pd.concat(parts, ignore_index=True)


def _model() -> GcModel:
    return ProbedGcModel(256, 4, 32)


def _create(name: str, family: str, **edits) -> None:
    if family == "pwm.max":
        pm.gvtrack_create(name, None, "pwm.max", pssm=PSSM, bidirect=True, extend=True, prior=0.01, **edits)
        pm.gvtrack_iterator(name, sshift=-7, eshift=4)
    elif family == "kmer.count":
        pm.gvtrack_create(name, None, "kmer.count", kmer="AC", extend=True, strand=0, **edits)
    elif family == "masked.count":
        pm.gvtrack_create(name, None, "masked.count", **edits)
    elif family == "potts.max":
        pm.gvtrack_create(name, None, "potts.max", params=dict(POTTS, bidirect=False, strand=-1), **edits)
    elif family == "model":
        pm.gvtrack_create(name, _model(), head="gc", func="sum", **edits)
    else:
        raise AssertionError(family)


FAMILIES = ("pwm.max", "kmer.count", "masked.count", "potts.max", "model")


def _chrom_table(literal: pd.DataFrame, r: int) -> pd.DataFrame | None:
    """The literal edits of row r as a chrom table."""
    sub = literal[literal.row == r]
    if not len(sub):
        return None
    return pd.DataFrame({"chrom": sub.chrom.to_numpy(), "start": sub.start.to_numpy(), "end": sub.end.to_numpy(),
                         "op": "seq", "seq": sub.seq.to_numpy()})


def _by_row(df: pd.DataFrame, name: str, n: int) -> np.ndarray:
    """The values of a gextract result by iterator row: row r is intervalID r + 1."""
    out = np.full(n, np.nan)
    assert sorted(df.intervalID) == list(range(1, n + 1))
    out[df.intervalID.to_numpy() - 1] = df[name].to_numpy()
    return out


def _per_row_expected(lib: pd.DataFrame, literal: pd.DataFrame, family: str, anchor) -> np.ndarray:
    want = np.full(len(lib), np.nan)
    for r in range(len(lib)):
        one = lib.iloc[[r]].reset_index(drop=True)
        table = _chrom_table(literal, r)
        _create("c", family, **({} if table is None else {"edits": table, "anchor": anchor}))
        want[r] = pm.gextract("c", one, iterator=one)["c"].iloc[0]
        pm.gvtrack_rm("c")
    return want


@pytest.mark.parametrize("anchor", ["center", "left", None])
@pytest.mark.parametrize("family", FAMILIES)
def test_library_equals_per_row_chrom(family, anchor):
    lib, ed = _library(anchor_free=anchor is None)
    # the bases the row table writes, with the shuffles as it draws them
    literal = _vt_edits.literal_rows(ed, lib, anchor, "v")
    assert set(literal.row) == set(np.flatnonzero(np.arange(len(lib)) % REPEATS != REPEATS - 1))
    pm.CONFIG["multitasking"] = False
    want = _per_row_expected(lib, literal, family, anchor)

    _create("v", family, edits=ed, anchor=anchor)
    _create("p", family)
    got = {}
    pm.CONFIG["multitasking"] = False
    got["one process"] = pm.gextract("v", lib, iterator=lib)
    pm.CONFIG.update(multitasking=True, max_processes=4, min_scope4process=0)
    got["forked"] = pm.gextract("v", lib, iterator=lib)
    # an equal frame that is not the iterator object, and an expression Python evaluates
    got["equal frame"] = pm.gextract("v", lib[["chrom", "start", "end"]].copy(), iterator=lib)
    got["python"] = pm.gextract("v * one", lib, iterator=lib, colnames=["v"], vars={"one": np.float64(1)})
    pm.CONFIG["multitasking"] = False
    for key, df in got.items():
        np.testing.assert_array_equal(_by_row(df, "v", len(lib)), want, err_msg=key)
        pd.testing.assert_frame_equal(df[["chrom", "start", "end"]],
                                      lib.iloc[df.intervalID.to_numpy() - 1][["chrom", "start", "end"]]
                                      .reset_index(drop=True), check_dtype=False, obj=key)

    # the library differs from the reference on edited rows, and between the rows of a peak
    plain = _by_row(pm.gextract("p", lib, iterator=lib), "p", len(lib))
    edited = np.isin(np.arange(len(lib)), literal.row)
    np.testing.assert_array_equal(want[~edited], plain[~edited])
    if family != "masked.count":    # an edit that keeps the length keeps the mask
        assert (want[edited] != plain[edited]).any()


@pytest.mark.parametrize("family", FAMILIES)
def test_rows_without_edits_are_reference(family):
    lib, ed = _library()
    ed = ed[ed.row % REPEATS == 2].reset_index(drop=True)      # one row of each peak
    _create("v", family, edits=ed)
    _create("p", family)
    for mt in (False, True):
        pm.CONFIG.update(multitasking=mt, max_processes=4, min_scope4process=0)
        res = pm.gextract(["v", "p"], lib, iterator=lib)
        v, p = _by_row(res, "v", len(lib)), _by_row(res, "p", len(lib))
        plain = np.arange(len(lib)) % REPEATS != 2
        np.testing.assert_array_equal(v[plain], p[plain])
        assert (v[~plain] != p[~plain]).any()


def test_filtered_row_edits():
    """Under a filter each unmasked part of a row reads that row's edits."""
    lib, ed = _library()
    literal = _vt_edits.literal_rows(ed, lib, "center", "v")
    mask = pm.gintervals(["chr1", "chr1", "chr2"], [1030, 3100, 5290], [1050, 3110, 5300])
    for family in ("pwm.max", "kmer.count", "potts.max"):
        want = np.full(len(lib), np.nan)
        for r in range(len(lib)):
            one = lib.iloc[[r]].reset_index(drop=True)
            table = _chrom_table(literal, r)
            _create("c", family, **({} if table is None else {"edits": table}))
            pm.gvtrack_filter("c", mask)
            want[r] = pm.gextract("c", one, iterator=one)["c"].iloc[0]
            pm.gvtrack_rm("c")
        _create("v", family, edits=ed)
        pm.gvtrack_filter("v", mask)
        for expr in ("v", "v * one"):
            res = pm.gextract(expr, lib, iterator=lib, colnames=["v"], vars={"one": np.float64(1)})
            got = _by_row(res, "v", len(lib))
            np.testing.assert_array_equal(got, want, err_msg=f"{family} {expr}")
        pm.gvtrack_rm("v")


def test_file_output(tmp_path):
    lib, ed = _library()
    _create("v", "kmer.count", edits=ed)
    want = pm.gextract("v", lib, iterator=lib)
    path = tmp_path / "lib.tsv"
    pm.gextract("v", lib, iterator=lib, file=str(path))
    got = pd.read_csv(path, sep="\t")
    np.testing.assert_array_equal(got["v"].to_numpy(), want["v"].to_numpy())


@pytest.mark.parametrize("family", ["kmer.count", "model"])
def test_row_table_refusals(family):
    lib, ed = _library()
    _create("v", family, edits=ed)
    named = "Virtual track v"
    with pytest.raises(ValueError, match=named):       # a bin-size iterator
        pm.gextract("v", lib, iterator=32)
    with pytest.raises(ValueError, match=named):       # no iterator
        pm.gextract("v", lib)
    with pytest.raises(ValueError, match=named):       # a row past the iterator
        pm.gextract("v", lib.iloc[:7], iterator=lib.iloc[:7])
    # intervals that are not the iterator: they cut and merge its rows
    with pytest.raises(ValueError, match=named):
        pm.gextract("v", pm.gintervals_all(), iterator=lib)
    with pytest.raises(ValueError, match=named):
        pm.gextract("v", None, iterator=lib)
    with pytest.raises(ValueError, match=named):
        pm.gextract("v", lib.iloc[::-1].reset_index(drop=True), iterator=lib)
    with pytest.raises(ValueError, match=named):
        pm.gextract("v", lib.assign(end=lib.end - 1), iterator=lib)
    with pytest.raises(ValueError, match=named):       # an expression Python evaluates
        pm.gextract("v * one", pm.gintervals_all(), iterator=lib, vars={"one": np.float64(1)})


@pytest.mark.parametrize("family", ["kmer.count", "model"])
def test_row_table_refused_where_the_scope_is_merged(family, tmp_path):
    lib, ed = _library()
    _create("v", family, edits=ed)
    named = "Virtual track v"
    breaks = [-1e9, 0, 1e9]
    calls = {
        "gsummary": lambda: pm.gsummary("v", lib, iterator=lib),
        "gquantiles": lambda: pm.gquantiles("v", [0.5], lib, iterator=lib),
        "gdist": lambda: pm.gdist("v", breaks, intervals=lib, iterator=lib),
        "gscreen": lambda: pm.gscreen("v > 0", lib, iterator=lib),
        "gintervals_summary": lambda: pm.gintervals_summary("v", lib, iterator=lib),
        "gintervals_quantiles": lambda: pm.gintervals_quantiles("v", [0.5], lib, iterator=lib),
        "gbins_summary": lambda: pm.gbins_summary("v", breaks, expr="v", intervals=lib, iterator=lib),
        "gbins_quantiles": lambda: pm.gbins_quantiles("v", breaks, expr="v", percentiles=[0.5], intervals=lib,
                                                      iterator=lib),
        "gcor": lambda: pm.gcor("v", "v", intervals=lib, iterator=lib),
        "gsample": lambda: pm.gsample("v", 3, lib, iterator=lib),
        "gtrack_create": lambda: pm.gtrack_create("test.vt_edits_rows_refused", "", "v", iterator=lib),
        "gtrack_create_sparse_like": lambda: pm.gtrack_create("test.vt_edits_rows_refused", "", "v", iterator=50),
    }
    passed = []
    for what, call in calls.items():
        try:
            call()
            passed.append(what)
        except ValueError as exc:
            assert named in str(exc), what
        assert not pm.gtrack_exists("test.vt_edits_rows_refused"), what
    assert not passed


def test_unresolved_rows_never_reach_the_scan():
    """The spec of the C++ scan refuses a row table that the query did not make literal."""
    from pymisha.extract import _build_vtracks_dict
    from pymisha.vtracks import _compute_vtrack_values

    lib, ed = _library()
    _create("v", "kmer.count", edits=ed)
    with pytest.raises(ValueError, match="Virtual track v"):
        _build_vtracks_dict(["v"])
    with pytest.raises(ValueError, match="Virtual track v"):
        _compute_vtrack_values("v", lib)
    assert _shared._VTRACKS["v"]["edits_by"] == "row"


def test_overlapping_row_edits_refused_at_query():
    lib, _ = _library()
    ed = pd.concat([pm.gseq_edit_implant(0, 5210, "ACGTACGT"), pm.gseq_edit_implant(0, 5214, "TT")],
                   ignore_index=True)
    _create("v", "kmer.count", edits=ed)
    with pytest.raises(ValueError, match="Virtual track v: edits of row 0 overlap"):
        pm.gextract("v", lib, iterator=lib)


def test_several_tables_in_one_query():
    """Virtual tracks with different row tables, a chrom table and none, in one scan and on one
    model, each equal to itself alone."""
    lib, ed = _library()
    kind = ed.row % REPEATS
    tables = {"a": ed[kind <= 1].reset_index(drop=True), "b": ed[kind >= 2].reset_index(drop=True)}
    chrom = pm.gseq_edit_implant(pm.gintervals(["chr1", "chr2"], [1040, 5250], [1052, 5262]), ["ACGTACGTACGT"] * 2)
    model = _model()
    names = []
    for prefix in ("k", "m"):
        for suffix, edits in (("p", None), ("a", tables["a"]), ("b", tables["b"]), ("c", chrom)):
            name = prefix + suffix
            kw = {} if edits is None else {"edits": edits}
            if prefix == "k":
                pm.gvtrack_create(name, None, "kmer.count", kmer="AC", extend=True, strand=0, **kw)
            else:
                pm.gvtrack_create(name, model, head="gc", func="sum", **kw)
            names.append(name)
    for mt in (False, True):
        pm.CONFIG.update(multitasking=mt, max_processes=4, min_scope4process=0)
        together = pm.gextract(names, lib, iterator=lib)
        for name in names:
            alone = pm.gextract(name, lib, iterator=lib)
            np.testing.assert_array_equal(together[name].to_numpy(), alone[name].to_numpy(), err_msg=name)
    for prefix in ("k", "m"):
        assert len({tuple(together[prefix + s]) for s in "pabc"}) == 4


def test_model_scores_only_the_windows_that_touch_a_row_edit():
    lib, ed = _library()
    ed = ed[ed.row % REPEATS == 3].reset_index(drop=True)      # one implant in one row of each peak
    model = _model()
    pm.gvtrack_create("p", model, head="gc", func="sum")
    pm.gvtrack_create("v", model, head="gc", func="sum", edits=ed)

    def windows(names, rows):
        model.windows = 0
        pm.gextract(names, rows, iterator=rows)
        return model.windows

    windows("p", lib.iloc[[0]])     # the first query also probes the model's geometry
    reference = windows("p", lib)
    of_edited_rows = sum(windows("p", lib.iloc[[r]]) for r in sorted(set(ed.row)))
    assert 0 < of_edited_rows == reference      # the windows of repeated rows are scored once
    both = windows(["p", "v"], lib)
    assert reference < both <= reference + of_edited_rows
    # alone: the reference windows of the other rows of each peak, and the edited ones
    assert windows("v", lib) == both


def test_library_without_repeated_rows():
    """Rows that do not overlap: a model still reads each frame with its row's edits."""
    lib = _peaks()
    ed = pm.gseq_edit_implant(lib.assign(start=lib.start + 40, end=lib.start + 52).iloc[[0, 2]],
                              ["ACGTACGTACGT", "GGGGGGCCCCCC"], row=[0, 2])
    literal = _vt_edits.literal_rows(ed, lib, "center", "v")
    for family in ("kmer.count", "model"):
        want = _per_row_expected(lib, literal, family, "center")
        _create("v", family, edits=ed)
        got = _by_row(pm.gextract("v", lib, iterator=lib), "v", len(lib))
        np.testing.assert_array_equal(got, want, err_msg=family)
        pm.gvtrack_rm("v")


def test_device_refused():
    pytest.importorskip("torch")
    lib, ed = _library()
    _create("k", "kmer.count", edits=ed)
    _create("m", "model", edits=ed)
    with pytest.raises(NotImplementedError, match="edits"):
        pm.gextract("k", lib, iterator=lib, device="cpu")
    with pytest.raises(ValueError, match="Virtual track m"):
        pm.gextract("m", lib, iterator=lib, device="cpu")


def test_variants_refuse_vtrack_with_edits():
    lib, ed = _library()
    chrom = pm.gseq_edit_implant(pm.gintervals("chr1", 1040, 1052), ["ACGTACGTACGT"])
    variants = pd.DataFrame({"chrom": ["chr1"], "start": [1045], "ref": ["A"], "alt": ["C"]})
    for family in ("kmer.count", "model"):
        for edits in (ed, chrom):
            _create("v", family, edits=edits)
            with pytest.raises(ValueError, match="virtual track v has edits"):
                pm.gextract_variants("v", lib.iloc[[10]], variants=variants, iterator=lib.iloc[[10]])
            pm.gvtrack_rm("v")


def test_variants_score_a_row_window_without_the_substitution_once():
    """gextract_variants on a model: a row's windows that do not hold its substitution are those
    of the row on the reference, and are not scored again."""
    model = ProbedGcModel(256, 4, 32, stride=128)
    pm.gvtrack_create("gc", model, head="gc", func="sum")
    row = pd.DataFrame({"chrom": ["chr1"], "start": [3000], "end": [4280]})
    pm.gextract("gc", row, iterator=row)        # also probes the model's geometry
    model.windows = 0
    ref = pm.gextract("gc", row, iterator=row)["gc"].iloc[0]
    per_row = model.windows
    assert per_row >= 8
    seq = pm.gseq_extract(row)[0].upper()
    pos = [3010, 3500, 4000, 4270]
    alt = ["C" if seq[p - 3000] in "AT" else "A" for p in pos]     # each changes the G/C count
    variants = pd.DataFrame({"chrom": "chr1", "start": pos, "ref": [seq[p - 3000] for p in pos], "alt": alt})
    model.windows = 0
    res = pm.gextract_variants("gc", row, variants=variants, iterator=row)
    assert len(res) == 4
    np.testing.assert_array_equal(res["gc.ref"], ref)
    np.testing.assert_array_equal(res["gc.alt"] - res["gc.ref"],
                                  [1 if a == "C" else -1 for a in alt])
    # the reference windows once, and per substitution only the windows whose input holds it
    holding = 256 // 128 + 1
    assert per_row < model.windows <= per_row + len(pos) * holding
