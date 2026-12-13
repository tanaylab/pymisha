"""RepeatMasker interval sets as R misha writes them (misha:::.parse_rm_out and
misha:::.install_rmsk_set): the class in lower case in every set name, and the
columns chrom, start, end, strand, name, class, family."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import pymisha as pm
from pymisha.genome._install_sets import _install_rmsk

TEST_DB = Path(__file__).resolve().parent / "testdb" / "trackdb" / "test"

# chrom, begin (1-based), end, strand, name, class/family; unsorted, with overlaps,
# "C" strand rows, classes with and without a family, a trailing "?" and a chrom
# the database does not have
_ROWS = [
    ("chr2", 5001, 5300, "+", "L1PA2", "LINE/L1"),
    ("chr1", 9001, 9500, "C", "AluY", "SINE/Alu"),
    ("chr1", 101, 400, "+", "L1MA1", "LINE/L1"),
    ("chr1", 301, 700, "C", "MER5A", "DNA/hAT-Charlie"),
    ("chr1", 301, 700, "+", "MER5A", "DNA/hAT-Charlie"),
    ("chr1", 1001, 1100, "+", "(CA)n", "Simple_repeat"),
    ("chrX", 151, 260, "+", "Tigger", "DNA?/hAT?"),
    ("chr2", 801, 900, "C", "LTR33", "LTR?/ERVL?"),
    ("chr2", 10, 50, "+", "HSATII", "Satellite"),
    ("chrUn_x", 1, 100, "+", "AluSx", "SINE/Alu"),
    ("chr2", 6001, 6100, "+", "X1_LINE", "LINE/CR1/sub"),
]

_HEADER = (
    "   SW   perc perc perc  query     position in query           matching       repeat"
    "              position in repeat\n"
    "score   div. del. ins.  sequence  begin    end          (left)   repeat         class/family"
    "         begin  end    (left)  ID\n\n"
)


def _rmsk_out() -> bytes:
    lines = [
        f"  100  10.0  0.0  0.0  {c:<8} {s:>8} {e:>8} (0) {st} {n:<14} {cf:<18} 1 100 (0) {i + 1}"
        + (" *" if i % 3 == 0 else "")
        for i, (c, s, e, st, n, cf) in enumerate(_ROWS)
    ]
    return (_HEADER + "\n".join(lines) + "\n").encode()


def _translator(chrom: str) -> str | None:
    return chrom if chrom in ("chr1", "chr2", "chrX") else None


# gintervals.load() of the sets R's misha:::.install_rmsk_set writes for this file
# (rows sorted by chrom, file order within a chrom), with the row names dropped
_R_RMSK = pd.DataFrame(
    [
        ("chr1", 9000, 9500, -1, "AluY", "SINE", "Alu"),
        ("chr1", 100, 400, 1, "L1MA1", "LINE", "L1"),
        ("chr1", 300, 700, -1, "MER5A", "DNA", "hAT-Charlie"),
        ("chr1", 300, 700, 1, "MER5A", "DNA", "hAT-Charlie"),
        ("chr1", 1000, 1100, 1, "(CA)n", "Simple_repeat", None),
        ("chr2", 5000, 5300, 1, "L1PA2", "LINE", "L1"),
        ("chr2", 800, 900, -1, "LTR33", "LTR?", "ERVL?"),
        ("chr2", 9, 50, 1, "HSATII", "Satellite", None),
        ("chr2", 6000, 6100, 1, "X1_LINE", "LINE", "CR1/sub"),
        ("chrX", 150, 260, 1, "Tigger", "DNA?", "hAT?"),
    ],
    columns=["chrom", "start", "end", "strand", "name", "class", "family"],
)
_R_SETS = {
    "rmsk": None,
    "rmsk_dna": "DNA",
    "rmsk_dna_qmark": "DNA?",
    "rmsk_line": "LINE",
    "rmsk_ltr_qmark": "LTR?",
    "rmsk_satellite": "Satellite",
    "rmsk_simple_repeat": "Simple_repeat",
    "rmsk_sine": "SINE",
}


def _expected(name: str) -> pd.DataFrame:
    cls = _R_SETS[name]
    df = _R_RMSK if cls is None else _R_RMSK[_R_RMSK["class"] == cls]
    return df.reset_index(drop=True)


def _comparable(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    df["chrom"] = df["chrom"].astype(str)
    df["family"] = df["family"].astype(object).where(df["family"].notna(), None)
    return df


def test_rmsk_sets_named_and_filled_as_r(monkeypatch):
    saved: dict[str, pd.DataFrame] = {}
    monkeypatch.setattr(pm, "gintervals_save", lambda df, name: saved.__setitem__(name, df.copy()))
    installed = _install_rmsk(_rmsk_out(), _translator)
    assert set(saved) == set(_R_SETS)
    assert installed == {n: len(_expected(n)) for n in _R_SETS}
    for name, df in saved.items():
        assert list(df.columns) == ["chrom", "start", "end", "strand", "name", "class", "family"]
        assert df["strand"].dtype.kind == "i"
        # gintervals_save sorts by chrom; compare in that order
        got = df.sort_values("chrom", kind="stable")
        pd.testing.assert_frame_equal(_comparable(got), _comparable(_expected(name)), check_dtype=False)


def test_rmsk_sets_load_back_as_r(tmp_path):
    groot = tmp_path / "db"
    shutil.copytree(TEST_DB, groot)
    pm.gdb_init(str(groot))
    _install_rmsk(_rmsk_out(), _translator)
    for name in _R_SETS:
        got = pm.gintervals_load(name)
        assert list(got.columns) == ["chrom", "start", "end", "strand", "name", "class", "family"]
        assert np.issubdtype(got["strand"].dtype, np.integer)
        pd.testing.assert_frame_equal(_comparable(got), _comparable(_expected(name)), check_dtype=False)


def test_rmsk_remove_also_gets_the_old_cased_names(monkeypatch):
    # earlier pymisha releases kept the class case in default naming (rmsk_LINE)
    monkeypatch.setattr(pm, "gintervals_save", lambda df, name: None)
    removed: list[str] = []
    installed = _install_rmsk(_rmsk_out(), _translator, prefix="p.", remove=removed.extend)
    assert "p.rmsk_line" in installed
    old = {"p.rmsk_DNA", "p.rmsk_DNA_qmark", "p.rmsk_LINE", "p.rmsk_LTR_qmark", "p.rmsk_Satellite",
           "p.rmsk_Simple_repeat", "p.rmsk_SINE"}
    assert set(removed) == set(installed) | old
    assert len(removed) == len(set(removed))
