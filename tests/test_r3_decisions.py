"""Behaviour decided in the third review round: gextract colnames, band with 1D intervals,
RepeatMasker class sets, float iterators in gextract_torch."""

import os

import pandas as pd
import pytest

import pymisha as pm

torch = pytest.importorskip("torch")

SCOPE = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [300]})
_RESERVED = ["chrom", "start", "end", "chrom1", "start1", "end1", "chrom2", "start2", "end2", "intervalID"]


def _paths():
    """gextract on the C++ path, the Python path (vars=) and torch (device="cpu")."""
    return {
        "cpp": lambda exprs, **kw: pm.gextract(exprs, SCOPE, iterator=50, **kw),
        "python": lambda exprs, **kw: pm.gextract(
            [f"{e} * k" for e in ([exprs] if isinstance(exprs, str) else exprs)], SCOPE, iterator=50,
            vars={"k": 1}, **kw),
        "device": lambda exprs, **kw: pm.gextract(exprs, SCOPE, iterator=50, device="cpu", **kw),
    }


# 1. gextract colnames: no repeated names, no names of the columns gextract adds (as R)

@pytest.mark.parametrize("path", ["cpp", "python", "device"])
def test_gextract_refuses_repeated_colnames(path):
    f = _paths()[path]
    with pytest.raises(ValueError, match='colnames would give two columns named "x"'):
        f(["dense_track", "sparse_track"], colnames=["x", "x"])


@pytest.mark.parametrize("path", ["cpp", "python", "device"])
@pytest.mark.parametrize("name", _RESERVED)
def test_gextract_refuses_added_column_names(path, name):
    f = _paths()[path]
    with pytest.raises(ValueError, match=f'cannot have a value column named "{name}"'):
        f("dense_track", colnames=[name])


@pytest.mark.parametrize("name", _RESERVED)
def test_gextract_2d_refuses_added_column_names(name):
    iv = pm.gintervals_2d("chr1", 0, 100000, "chr1", 0, 100000)
    with pytest.raises(ValueError, match=f'cannot have a value column named "{name}"'):
        pm.gextract("rects_track", iv, colnames=[name])
    with pytest.raises(ValueError, match='two columns named "a"'):
        pm.gextract(["rects_track", "rects_track"], iv, colnames=["a", "a"])


@pytest.mark.parametrize("out", ["file", "intervals_set_out"])
def test_gextract_refuses_colnames_before_writing(tmp_path, out):
    target = str(tmp_path / "o.tsv") if out == "file" else "r3_colnames_out"
    for names in (["a", "a"], ["chrom", "b"]):
        with pytest.raises(ValueError, match="colnames would give|cannot have a value column"):
            pm.gextract(["dense_track", "sparse_track"], SCOPE, iterator=50, colnames=names, **{out: target})
    assert not os.path.exists(str(tmp_path / "o.tsv"))
    assert not pm.gintervals_exists("r3_colnames_out")


def test_gextract_accepts_other_names_and_renames_joined_columns():
    iv = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [100], "strand": [1], "val": [3]})
    df = pm.gextract("dense_track", iv, iterator=50, colnames="strand")
    assert list(df.columns) == ["chrom", "start", "end", "strand", "intervalID"]
    # a joined column of the same name is renamed, as in R
    df = pm.gextract("dense_track", iv, iterator=50, colnames="strand", intervals_join="intervals")
    assert list(df.columns) == ["chrom", "start", "end", "strand", "chrom1", "start1", "end1", "strand1", "val"]
    # without colnames, a repeated expression still gets "_"
    df = pm.gextract(["dense_track * k", "dense_track * k"], SCOPE, iterator=50, vars={"k": 3})
    assert list(df.columns) == ["chrom", "start", "end", "dense_track * k", "dense_track * k_", "intervalID"]


@pytest.mark.parametrize("names", [["x", "x"], ["start"], ["chrom2"], ["intervalID"]])
def test_gextract_torch_refuses_colnames_as_gextract(names):
    exprs = ["dense_track"] * len(names)
    with pytest.raises(ValueError, match="colnames would give|cannot have a value column"):
        pm.gextract_torch(exprs, SCOPE, iterator=50, colnames=names, device="cpu")


# 2. band with 1D intervals raises in every function that takes it (R ignores it)

_BAND = (-1000, 1000)
_BAND_1D = "band parameter is only supported with 2D intervals"


@pytest.mark.parametrize("mode", ["cpp", "python", "device"])
def test_gscreen_band_with_1d_intervals_raises(mode):
    kw = {"cpp": {}, "python": {"vars": {"k": 1}}, "device": {"device": "cpu"}}[mode]
    expr = "dense_track * k > 0" if mode == "python" else "dense_track > 0"
    with pytest.raises(ValueError, match="band"):
        pm.gscreen(expr, SCOPE, iterator=50, band=_BAND, **kw)


def test_gscreen_band_with_1d_intervals_message():
    with pytest.raises(ValueError, match=_BAND_1D):
        pm.gscreen("dense_track > 0", SCOPE, iterator=50, band=_BAND)
    pm.gvtrack_create("r3_vt_avg", "dense_track", func="avg")
    try:
        with pytest.raises(ValueError, match=_BAND_1D):
            pm.gscreen("r3_vt_avg > 0", SCOPE, iterator=50, band=_BAND)
    finally:
        pm.gvtrack_rm("r3_vt_avg")


@pytest.mark.parametrize("mode", ["cpp", "vtrack", "device"])
def test_gtrack_create_band_with_1d_expression_raises(mode):
    kw = {"device": "cpu"} if mode == "device" else {}
    expr = "r3_vt_avg" if mode == "vtrack" else "dense_track"
    pm.gvtrack_create("r3_vt_avg", "dense_track", func="avg")
    try:
        with pytest.raises(ValueError, match=_BAND_1D if mode != "device" else "band"):
            pm.gtrack_create("r3_band_track", "d", expr, iterator=50, band=_BAND, **kw)
        assert not pm.gtrack_exists("r3_band_track")
    finally:
        pm.gvtrack_rm("r3_vt_avg")


def test_giterator_intervals_band_with_1d_intervals_raises():
    with pytest.raises(ValueError, match=_BAND_1D):
        pm.giterator_intervals("dense_track", SCOPE, iterator=50, band=_BAND)
    with pytest.raises(ValueError, match=_BAND_1D):
        pm.giterator_intervals(None, SCOPE, iterator=50, band=_BAND)
    with pytest.raises(ValueError, match=_BAND_1D):
        pm.giterator_intervals("sparse_track", SCOPE, band=_BAND)


def test_band_with_2d_intervals_still_works():
    iv = pm.gintervals_2d("chr1", 0, 200000, "chr1", 0, 200000)
    band = (-100000, 0)
    full = pm.gextract("rects_track", iv)
    banded = pm.gextract("rects_track", iv, band=band)
    assert banded is not None and 0 < len(banded) <= len(full)
    assert pm.gscreen("rects_track > 0", iv, band=band) is not None
    assert pm.giterator_intervals("rects_track", iv, band=band) is not None
    pm.gtrack_create("r3_band_2d", "d", "rects_track", band=band)
    try:
        assert pm.gtrack_info("r3_band_2d")["dimensions"] == 2
    finally:
        pm.gtrack_rm("r3_band_2d", force=True)


# 3. RepeatMasker: a set per class of the file, named as R names them

_RMSK_ROWS = [
    ("chr1", 101, 200, "+", "Charlie1", "DNA/hAT-Charlie"),
    ("chr1", 301, 400, "C", "MER5?", "DNA?/hAT?"),
    ("chr1", 501, 600, "+", "L1ME1", "LINE/L1"),
    ("chr1", 701, 800, "+", "AluSx", "SINE/Alu"),
    ("chr1", 901, 1000, "C", "HERVH-int", "LTR/ERV1"),
    ("chr1", 1101, 1200, "+", "Helitron1", "RC/Helitron"),
    ("chr2", 101, 200, "+", "ALR/Alpha", "Satellite/centr"),
    ("chr2", 301, 400, "+", "(TG)n", "Simple_repeat"),
    ("chr2", 501, 600, "+", "AT_rich", "Low_complexity"),
    ("chr2", 701, 800, "C", "UnknownX", "Unknown"),
    ("chr2", 901, 1000, "+", "LSU-rRNA", "rRNA"),
    ("chrX", 101, 200, "+", "LTR12?", "LTR?"),
    ("chrX", 301, 400, "+", "SVA_A", "Retroposon/SVA"),
    ("chrX", 501, 600, "+", "tRNA-Ala", "tRNA"),
    ("chrX", 701, 800, "+", "Charlie2", "DNA/hAT"),
]


def _rmsk_out() -> bytes:
    hdr = ("   SW   perc perc perc  query     position in query           matching       repeat"
           "              position in repeat\n"
           "score   div. del. ins.  sequence  begin    end          (left)   repeat         class/family"
           "    begin  end    (left)  ID\n\n")
    lines = [f"  100  10.0  0.0  0.0  {c:<8} {s:>8} {e:>8} (0) {st} {n:<14} {cf:<18} 1 100 (0) {i + 1}"
             for i, (c, s, e, st, n, cf) in enumerate(_RMSK_ROWS)]
    return (hdr + "\n".join(lines) + "\n").encode()


def _install_rmsk_names(monkeypatch, **kw):
    from pymisha.genome._install_sets import _install_rmsk

    saved: dict[str, pd.DataFrame] = {}
    monkeypatch.setattr(pm, "gintervals_save", lambda df, name: saved.__setitem__(name, df.copy()))
    installed = _install_rmsk(_rmsk_out(), lambda c: c, **kw)
    assert set(installed) == set(saved)
    return installed, saved


def test_rmsk_tgdb_names_every_class_as_r(monkeypatch):
    # the names R's misha:::.install_rmsk_set gives for this file with prefix "intervs.global."
    r_names = {
        "rmsk", "rmsk_dna", "rmsk_dna_qmark", "rmsk_line", "rmsk_low_complexity", "rmsk_ltr",
        "rmsk_ltr_qmark", "rmsk_rc", "rmsk_retroposon", "rmsk_rrna", "rmsk_satellite",
        "rmsk_simple_repeat", "rmsk_sine", "rmsk_trna", "rmsk_unknown",
    }
    installed, saved = _install_rmsk_names(monkeypatch, prefix="intervs.global.")
    assert set(installed) == {f"intervs.global.{n}" for n in r_names}
    assert installed["intervs.global.rmsk"] == len(_RMSK_ROWS)
    assert installed["intervs.global.rmsk_dna"] == 2
    assert saved["intervs.global.rmsk_dna_qmark"]["start"].tolist() == [300]


def test_rmsk_default_naming_lower_cases_the_class_as_r(monkeypatch):
    installed, _ = _install_rmsk_names(monkeypatch)
    assert set(installed) == {
        "rmsk", "rmsk_dna", "rmsk_dna_qmark", "rmsk_line", "rmsk_low_complexity", "rmsk_ltr",
        "rmsk_ltr_qmark", "rmsk_rc", "rmsk_retroposon", "rmsk_rrna", "rmsk_satellite",
        "rmsk_simple_repeat", "rmsk_sine", "rmsk_trna", "rmsk_unknown",
    }


def test_rmsk_remove_called_with_the_names_written(monkeypatch):
    removed: list[str] = []
    installed, _ = _install_rmsk_names(monkeypatch, remove=removed.extend)
    assert set(installed) <= set(removed)


# 4. gextract_torch takes a float iterator as gextract does: truncated to an integer

def test_gextract_torch_float_iterator_truncated():
    v = pm.gextract_torch("dense_track", SCOPE, iterator=100.7, device="cpu")
    ref = pm.gextract("dense_track", SCOPE, iterator=100.7)
    assert v["start"].tolist() == ref["start"].tolist() == [0, 100, 200]
    assert v["end"].tolist() == ref["end"].tolist()
    assert v["dense_track"].tolist() == pytest.approx(ref["dense_track"].tolist())
    dev = pm.gextract("dense_track", SCOPE, iterator=100.7, device="cpu")
    assert dev["start"].tolist() == [0, 100, 200]
    with pytest.raises(pm.error, match="Bin size of a fixed bin iterator .nan. must be positive"):
        pm.gextract_torch("dense_track", SCOPE, iterator=float("nan"), device="cpu")


# 6. the import hint sends the user to the database's chrom_aliases.tsv, as R's, and to gdb_init
#    (not gdb_reload, which does not read the file again)

def test_alias_hint_names_the_chrom_aliases_file():
    from pymisha import _shared
    from pymisha.tracks import _alias_hint

    hint = _alias_hint()
    assert f"{_shared._GROOT}/chrom_aliases.tsv if present" in hint
    assert "canonical<TAB>alias<TAB>source" in hint and "gdb_init" in hint
    assert "gdb_reload" not in hint
    assert "chr1 <-> 1" in hint and "rename the chromosomes" in hint
