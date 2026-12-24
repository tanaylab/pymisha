"""Chromosome names resolved through <groot>/chrom_aliases.tsv, as R misha's .compute_chrom_aliases
reads it: the file's format, its precedence against the built-in aliases (1 for chr1, M/MT/chrM),
the functions that resolve a name, the names they return, and the files gdb_build_genome writes."""

import io
import json
import os
import shutil
import stat
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _pymisha

ALIAS = {"chr1": "NC_000001.11", "chr2": "NC_000002.12", "chrX": "NC_000023.11"}
TSV = "canonical\talias\tsource\n" + "".join(f"{c}\t{a}\taccession\n" for c, a in ALIAS.items()) \
    + "chr1\tCM000663.2\tgenbank\n"


def _copy_db(dst, tsv=TSV):
    shutil.copytree(TESTDB_ROOT, dst, symlinks=True)
    for f in dst.rglob(".db.cache*"):
        f.unlink()
    if tsv is not None:
        (dst / "chrom_aliases.tsv").write_text(tsv)
    return dst


@pytest.fixture(scope="module")
def alias_db(tmp_path_factory):
    """A copy of the test database with a chrom_aliases.tsv, the current one in this module."""
    db = _copy_db(tmp_path_factory.mktemp("alias") / "db")
    pm.gdb_init(str(db))
    yield db
    pm.gdb_init(str(TESTDB_ROOT))


def _names(form):
    """The chromosomes chr1, chr2 and chrX by their names, their built-in aliases or the file's."""
    return {"canonical": {c: c for c in ALIAS}, "toggle": {c: c[3:] for c in ALIAS}, "alias": ALIAS}[form]


def _iv(n):
    return pd.DataFrame({"chrom": [n["chr1"], n["chr2"], n["chrX"]], "start": [0, 1000, 500],
                         "end": [20000, 30000, 9000]})


def _iv2(n):
    return pd.DataFrame({"chrom1": [n["chr1"], n["chr1"]], "start1": [0, 0], "end1": [100000, 50000],
                         "chrom2": [n["chr1"], n["chr2"]], "start2": [0, 0], "end2": [100000, 50000]})


def _ids(names):
    return dict(zip(names, _pymisha.pm_chrom_ids(list(names)), strict=True))


# ------------------------------------------------------------------ the file's format, as R reads it

# Each case was run through R misha's .compute_chrom_aliases (data.table::fread) for chromosomes
# chr1, chr2 and chrX: the aliases it adds, and whether reading the file warns.
FORMAT_CASES = {
    "long": ("canonical\talias\tsource\nchr1\tNC_1\tx\nchr2\tNC_2\tx\n", {"NC_1": "chr1", "NC_2": "chr2"}, False),
    "spaces around fields": ("canonical\talias\tsource\n chr1 \t NC_1 \tx\n", {"NC_1": "chr1"}, False),
    "quoted": ('canonical\talias\tsource\n"chr1"\t"NC_1"\tx\nchr2\t"NC 2"\tx\n', {"NC_1": "chr1", "NC 2": "chr2"},
               False),
    "tab in quotes": ('canonical\talias\tsource\nchr1\t"a\tb"\tx\nchr2\tNC_2\tx\n', {"a\tb": "chr1", "NC_2": "chr2"},
                      False),
    "quote not closed": ('canonical\talias\tsource\nchr1\t"NC_1\tx\nchr2\tNC_2\tx\n',
                         {'"NC_1': "chr1", "NC_2": "chr2"}, True),
    "a row with more fields": ("canonical\talias\tsource\nchr1\tNC_1\tx\nchr2\tNC_2\tx\textra\nchrX\tNC_X\tx\n",
                               {"NC_1": "chr1"}, True),
    "a row with fewer fields": ("canonical\talias\tsource\nchr1\tNC_1\tx\nchr2\tNC_2\nchrX\tNC_X\tx\n",
                                {"NC_1": "chr1"}, True),
    "a blank line": ("canonical\talias\tsource\nchr1\tNC_1\tx\n\nchrX\tNC_X\tx\n", {"NC_1": "chr1"}, True),
    "blank lines at the end": ("canonical\talias\tsource\nchr1\tNC_1\tx\n\n\n", {"NC_1": "chr1"}, False),
    "blank lines first": ("\n\ncanonical\talias\tsource\nchr1\tNC_1\tx\n", {"NC_1": "chr1"}, False),
    "empty": ("", {}, True),
    "header only": ("canonical\talias\tsource\n", {}, False),
    "no canonical column": ("chrom\talias\tsource\nchr1\tNC_1\tx\n", {}, False),
    "columns named in another case": ("Canonical\tAlias\tSource\nchr1\tNC_1\tx\n", {}, False),
    "alias without source is no alias column": ("canonical\talias\nchr1\tNC_1\n", {}, False),
    "alias without source, a wide column": ("canonical\talias\trefseqAccession\nchr1\tNC_1\tR_1\n",
                                            {"R_1": "chr1"}, False),
    "columns in another order": ("source\talias\tcanonical\nx\tNC_1\tchr1\n", {"NC_1": "chr1"}, False),
    "more columns": ("canonical\talias\tsource\tnote\nchr1\tNC_1\tx\thello\n", {"NC_1": "chr1"}, False),
    "crlf": ("canonical\talias\tsource\r\nchr1\tNC_1\tx\r\nchr2\tNC_2\tx\r\n", {"NC_1": "chr1", "NC_2": "chr2"},
             False),
    "byte order mark": ("﻿canonical\talias\tsource\nchr1\tNC_1\tx\n", {"NC_1": "chr1"}, False),
    "no line end": ("canonical\talias\tsource\nchr1\tNC_1\tx", {"NC_1": "chr1"}, False),
    "a comment line first": ("#comment\ncanonical\talias\tsource\nchr1\tNC_1\tx\n", {"NC_1": "chr1"}, False),
    "a first line with as many fields": ("a\tb\tc\ncanonical\talias\tsource\nchr1\tNC_1\tx\n", {}, False),
    "the first alias wins": ("canonical\talias\tsource\nchr1\tA\tx\nchr2\tA\tx\nchr2\tB\tx\nchr1\tB\tx\n",
                             {"A": "chr1", "B": "chr2"}, False),
    "names and built-in aliases win": ("canonical\talias\tsource\nchr2\t1\tx\nchr2\tchr1\tx\nchrX\tchrX\tx\n"
                                       "chr2\tM\tx\n", {"M": "chr2"}, False),
    "a canonical name not in the database": ("canonical\talias\tsource\n1\tNC_1\tx\nchr7\tNC_7\tx\nCHR2\tNC_2\tx\n",
                                             {}, False),
    "NA and empty": ("canonical\talias\tsource\nchr1\tNA\tx\nchr2\t\tx\nchrX\t   \tx\n", {"NA": "chr1"}, False),
    "numbers are names": ("canonical\talias\tsource\nchr1\t00123\tx\nchr2\t1e5\tx\n",
                          {"00123": "chr1", "1e5": "chr2"}, False),
    "lines ended by a carriage return alone": ("canonical\talias\tsource\rchr1\tNC_1\tx\rchr2\tNC_2\tx\r",
                                               {"NC_1": "chr1", "NC_2": "chr2"}, False),
    "a carriage return alone, then newlines": ("canonical\talias\tsource\rchr1\tNC_1\tx\nchr2\tNC_2\tx\r",
                                               {"NC_1": "chr1", "NC_2": "chr2"}, False),
    "carriage returns alone after a first newline are in the field": (
        "canonical\talias\tsource\nchr1\tN\rC\tx\nchr2\tNC_2\tx\n", {"N\rC": "chr1", "NC_2": "chr2"}, False),
    "carriage returns alone after a first crlf are in the field": (
        "canonical\talias\tsource\r\nchr1\tNC_1\tx\rchr2\tNC_2\tx\r\n", {}, False),
    "ragged with carriage returns alone": ("canonical\talias\tsource\rchr1\tNC_1\tx\rchr2\tNC_2\rchrX\tNC_X\tx\r",
                                           {"NC_1": "chr1"}, True),
    "a quoted field over two lines": ('canonical\talias\tsource\nchr1\t"NC_1\nmore"\tx\nchr2\tNC_2\tx\n',
                                      {"NC_1\nmore": "chr1", "NC_2": "chr2"}, False),
    "a quoted field over lines with a blank one": (
        'canonical\talias\tsource\nchr1\t"NC_1\n\nmore"\tx\nchr2\tNC_2\tx\n', {"NC_1\n\nmore": "chr1", "NC_2": "chr2"},
        False),
    "a quoted field over crlf lines": ('canonical\talias\tsource\r\nchr1\t"NC_1\r\nmore"\tx\r\nchr2\tNC_2\tx\r\n',
                                       {"NC_1\r\nmore": "chr1", "NC_2": "chr2"}, False),
    "a quoted field over lines ended by a carriage return alone": (
        'canonical\talias\tsource\rchr1\t"NC_1\rmore"\tx\rchr2\tNC_2\tx\r',
        {"NC_1\rmore": "chr1", "NC_2": "chr2"}, False),
    "a quoted last field over two lines": ('canonical\talias\tsource\nchr1\tNC_1\t"x\ny"\nchr2\tNC_2\tx\n',
                                           {"NC_1": "chr1", "NC_2": "chr2"}, False),
    "a quote that a later line does not close first": (
        'canonical\talias\tsource\nchr1\t"NC_1\tx\nchr2\tNC_2\tx\nchrX\t"NC_X"\tx\n',
        {'"NC_1': "chr1", "NC_2": "chr2", "NC_X": "chrX"}, True),
    "wide, the earlier column wins": ("canonical\tchrName\tgenbankAccession\trefseqAccession\nchr1\tP\tQ\tR\n"
                                      "chr2\tR\tP\tS\n", {"R": "chr1", "S": "chr2", "Q": "chr1", "P": "chr2"}, False),
    "wide, as R's NCBI builds before 5.6.30": (
        "canonical\tsequenceName\trefseqAccession\tgenbankAccession\tchrName\trole\tlength\n"
        "chr1\t1\tNC_1\tCM_1\tchr1\tassembled-molecule\t1000\nchr2\tCM_1\tNC_2\tNC_1x\tchr2\tassembled-molecule\t1000\n",
        {"NC_1": "chr1", "NC_2": "chr2", "CM_1": "chr1", "NC_1x": "chr2"}, False),
}


@pytest.mark.parametrize("case", list(FORMAT_CASES))
def test_file_format_as_r_reads_it(case, tmp_path):
    text, want, warns = FORMAT_CASES[case]
    db = tmp_path / "db"
    (db / "tracks").mkdir(parents=True)
    (db / "chrom_sizes.txt").write_text("chr1\t1000\nchr2\t1000\nchrX\t1000\n")
    (db / "chrom_aliases.tsv").write_bytes(text.encode())
    tokens = {t.strip(' "') for t in text.replace("\r", "\t").replace("\n", "\t").split("\t")}
    tokens |= set(want) | {"NC_1", "NC_2", "NC_X", "NC_7", "CM_1", "M", "A", "B", "P", "Q", "R", "S", "NA"}
    tokens -= {"", "chr1", "chr2", "chrX", "1", "2", "X"}
    try:
        pm.gdb_init(str(db))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ids = _ids(sorted(tokens))
        got = {name: ["chr1", "chr2", "chrX"][i] for name, i in ids.items() if i >= 0}
        assert got == want
        assert any("chrom_aliases.tsv" in str(x.message) for x in w) == warns
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


def test_canonical_names_are_the_database_names_with_the_chr_prefix(tmp_path):
    # the test database lists 1, 2 and X in chrom_sizes.txt and names them chr1, chr2 and chrX
    db = _copy_db(tmp_path / "db", "canonical\talias\tsource\n1\tFROM_1\tx\nchr2\tFROM_CHR2\tx\n")
    try:
        pm.gdb_init(str(db))
        assert _ids(["FROM_1", "FROM_CHR2"]) == {"FROM_1": -1, "FROM_CHR2": 1}
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


def test_the_file_is_read_when_a_name_is_not_a_chromosome(tmp_path):
    # a file that warns tells when it is read: not by gdb_init, nor by a database name or built-in alias
    db = _copy_db(tmp_path / "db", "canonical\talias\tsource\nchr1\tNC_1\tx\nchr2\tNC_2\tx\textra\n")
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pm.gdb_init(str(db))
            pm.gintervals(["chr1", "2"], 0, 10)
            pm.gextract("dense_track", pm.gintervals("1", 0, 100))
        assert not [x for x in w if "chrom_aliases" in str(x.message)]
        with pytest.warns(UserWarning, match=r"chrom_aliases.tsv: line 3 has 4 fields where the header line has 3"):
            assert pm.gintervals("NC_1", 0, 10)["chrom"].tolist() == ["chr1"]
        with warnings.catch_warnings(record=True) as w:   # once
            warnings.simplefilter("always")
            assert pm.gintervals("NC_1", 0, 10)["chrom"].tolist() == ["chr1"]
        assert not w
        with pytest.raises(Exception, match='Chromosome "NC_2" does not exist'):
            pm.gintervals("NC_2", 0, 10)
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


def test_gdb_init_reads_the_file_again_and_a_directory_is_no_file(tmp_path):
    db = _copy_db(tmp_path / "db", None)
    try:
        (db / "chrom_aliases.tsv").mkdir()
        pm.gdb_init(str(db))
        assert _ids(["NC_1"]) == {"NC_1": -1}
        (db / "chrom_aliases.tsv").rmdir()
        (db / "chrom_aliases.tsv").write_text("canonical\talias\tsource\nchr1\tNC_1\tx\n")
        pm.gdb_reload()     # as R's gdb.reload, which keeps the aliases
        assert _ids(["NC_1"]) == {"NC_1": -1}
        pm.gdb_init(str(db))
        assert _ids(["NC_1"]) == {"NC_1": 0}
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


# ------------------------------------------------------------------ the functions that resolve a name

def test_unknown_name_error_is_unchanged(alias_db):
    with pytest.raises(Exception, match='Chromosome "NC_999" does not exist'):
        pm.gintervals("NC_999", 0, 5)
    with pytest.raises(Exception, match='Chromosome "NC_999" does not exist'):
        pm.gextract("dense_track", pd.DataFrame({"chrom": ["NC_999"], "start": [0], "end": [100]}))


def test_intervals_by_aliases_are_the_chromosomes(alias_db):
    # R: gintervals("NC_000001.11", 0, 5) is chr1 0 5
    assert pm.gintervals(["NC_000001.11", "CM000663.2"], 0, 5)["chrom"].tolist() == ["chr1", "chr1"]
    iv = pm.gintervals_2d(ALIAS["chr1"], 0, 100, ALIAS["chr2"], 0, 50)
    assert iv[["chrom1", "chrom2"]].values.tolist() == [["chr1", "chr2"]]
    assert pm.gintervals_from_strings("NC_000023.11:100-200")["chrom"].tolist() == ["chrX"]
    assert pm.gintervals_window("NC_000002.12", [100], 10)["chrom"].tolist() == ["chr2"]
    assert pm.gintervals_load("annotations", chrom="NC_000001.11").equals(pm.gintervals_load("annotations",
                                                                                             chrom="chr1"))


def _torch_values(iv):
    pytest.importorskip("torch")
    out = pm.gextract_torch("dense_track", iv, iterator=1000, device="cpu")
    return {k: v.numpy() if hasattr(v, "numpy") else v for k, v in out.items()}


@pytest.mark.parametrize("call", [
    lambda iv, iv2: pm.gextract("dense_track", iv),
    lambda iv, iv2: pm.gextract("sparse_track", iv),
    lambda iv, iv2: pm.gextract("array_track", iv),
    lambda iv, iv2: pm.gextract("dense_track", pm.gintervals_all(), iterator=iv),
    lambda iv, iv2: pm.gextract("rects_track", iv2),
    lambda iv, iv2: pm.gscreen("dense_track > 0.2", iv),
    lambda iv, iv2: pm.gscreen("rects_track > 0", iv2),
    lambda iv, iv2: pm.gsummary("dense_track", iv),
    lambda iv, iv2: pm.gquantiles("dense_track", [0.5], iv),
    lambda iv, iv2: pm.gintervals_summary("dense_track", iv),
    lambda iv, iv2: pm.gpartition("dense_track", [0, 0.2, 1], iv),
    lambda iv, iv2: pm.gdist("dense_track", [0, 0.2, 0.5, 1], intervals=iv),
    lambda iv, iv2: pm.giterator_intervals("dense_track", iv, iterator=5000),
    lambda iv, iv2: pm.gseq_extract(iv.assign(end=iv["start"] + 20)),
    lambda iv, iv2: pm.gintervals_union(iv, iv),
    lambda iv, iv2: pm.gintervals_diff(iv, iv.iloc[:1]),
    lambda iv, iv2: pm.gintervals_canonic(iv),
    lambda iv, iv2: pm.gintervals_neighbors(iv, iv),
    lambda iv, iv2: pm.gintervals_force_range(iv.assign(end=iv["end"] * 100)),
    lambda iv, iv2: pm.gintervals_covered_bp(iv),
    lambda iv, iv2: _torch_values(iv),
], ids=["gextract", "sparse", "array", "iterator", "2d", "gscreen", "gscreen 2d", "gsummary", "gquantiles",
        "gintervals_summary", "gpartition", "gdist", "giterator_intervals", "gseq_extract", "union", "diff",
        "canonic", "neighbors", "force_range", "covered_bp", "gextract_torch"])
def test_a_raw_dataframe_by_aliases_is_its_chromosomes(alias_db, call):
    want = call(_iv(_names("canonical")), _iv2(_names("canonical")))
    got = call(_iv(ALIAS), _iv2(ALIAS))
    if isinstance(want, pd.DataFrame):
        pd.testing.assert_frame_equal(got, want)
    elif isinstance(want, pd.Series):
        pd.testing.assert_series_equal(got, want)
    else:
        np.testing.assert_equal(got, want)


def test_2d_boundaries_and_iterator_checks_know_the_aliases(alias_db):
    past = _iv2(ALIAS).assign(end1=[600000, 50000])
    with pytest.raises(ValueError, match="end coordinate exceeds chromosome boundaries"):
        pm.gextract("rects_track", past)
    with pytest.raises(Exception, match="end coordinate exceeds chromosome boundaries"):
        pm.gextract("dense_track", pm.gintervals_all(), iterator=_iv(ALIAS).assign(end=[600000, 30000, 9000]))
    shifted = pm.gextract("rects_track", _iv2(ALIAS), band=None)
    assert shifted is not None


def test_tracks_and_sets_from_aliases(alias_db, tmp_path):
    sp = pd.DataFrame({"chrom": [ALIAS["chr1"], ALIAS["chr2"]], "start": [10, 20], "end": [100, 200]})
    try:
        pm.gtrack_create_sparse("al_sparse", "", sp, [1.0, 2.0])
        got = pm.gextract("al_sparse", pm.gintervals_all())
        assert got["chrom"].tolist() == ["chr1", "chr2"] and got["al_sparse"].tolist() == [1.0, 2.0]

        rects = pd.DataFrame({"chrom1": [ALIAS["chr1"]], "start1": [100], "end1": [200],
                              "chrom2": [ALIAS["chr2"]], "start2": [300], "end2": [400]})
        pm.gtrack_2d_create("al_2d", "", rects, [5.0])
        assert pm.gextract("al_2d", pm.gintervals_2d_all())[["chrom1", "chrom2"]].values.tolist() == [["chr1", "chr2"]]

        pm.gintervals_save(_iv(ALIAS), "al_set")
        assert pm.gintervals_load("al_set")["chrom"].tolist() == ["chr1", "chr2", "chrX"]
        pm.gintervals_update("al_set", pm.gintervals("chr1", 5, 50), chrom=ALIAS["chr1"])
        assert pm.gintervals_load("al_set", chrom="chr1")[["start", "end"]].values.tolist() == [[5, 50]]

        with pm.gtrack_writer("al_writer", 100) as w:
            w.write(ALIAS["chr1"], np.array([0]), np.array([500]), np.array([1.0]))
        assert pm.gextract("al_writer", pm.gintervals("chr1", 0, 500))["al_writer"].tolist() == [1.0] * 5

        pm.gvtrack_create("al_vt", pd.DataFrame({"chrom": [ALIAS["chr1"]], "start": [5000], "end": [6000]}),
                          "distance")
        assert pm.gextract("al_vt", pm.gintervals("chr1", 5000, 6000), iterator=1000)["al_vt"].tolist() == [0.0]
    finally:
        pm.gvtrack_clear()
        for t in ("al_sparse", "al_2d", "al_writer"):
            if pm.gtrack_exists(t):
                pm.gtrack_rm(t, force=True)
        if pm.gintervals_exists("al_set"):
            pm.gintervals_rm("al_set", force=True)


def test_imports_by_aliases(alias_db, tmp_path):
    bg = tmp_path / "a.bedgraph"
    bg.write_text(f"{ALIAS['chr1']}\t0\t100\t1.5\n{ALIAS['chr2']}\t100\t200\t2.5\n")
    sam = tmp_path / "a.sam"
    sam.write_text(f"r1\t0\t{ALIAS['chr1']}\t100\t60\t10M\t*\t0\t0\tACGTACGTAC\t*\n")
    contacts = tmp_path / "c.txt"
    contacts.write_text("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tobs\n"
                        f"{ALIAS['chr1']}\t100\t200\t{ALIAS['chr2']}\t300\t400\t5\n")
    bed = tmp_path / "a.bed"
    bed.write_text(f"{ALIAS['chrX']}\t0\t100\n")
    try:
        pm.gtrack_import("al_bg", "", str(bg), binsize=0)
        assert pm.gextract("al_bg", pm.gintervals_all())["chrom"].tolist() == ["chr1", "chr2"]
        pm.gtrack_import_mappedseq("al_ms", "", str(sam), pileup=0, binsize=-1, cols_order=None)
        assert pm.gextract("al_ms", pm.gintervals_all())["chrom"].tolist() == ["chr1"]
        pm.gtrack_2d_import_contacts("al_ct", "", [str(contacts)])
        assert len(pm.gextract("al_ct", pm.gintervals_2d_all())) == 2
        assert pm.gintervals_import_bed(str(bed))["chrom"].tolist() == ["chrX"]
    finally:
        for t in ("al_bg", "al_ms", "al_ct"):
            if pm.gtrack_exists(t):
                pm.gtrack_rm(t, force=True)


def test_liftover_chain_targets_by_aliases(alias_db, tmp_path):
    chain = tmp_path / "c.chain"
    chain.write_text(f"chain 1000 srcA 100000 + 0 1000 {ALIAS['chr1']} 500000 + 0 1000 1\n1000\n\n")
    lifted = pm.gintervals_liftover(pd.DataFrame({"chrom": ["srcA"], "start": [10], "end": [20]}),
                                    pm.gintervals_load_chain(str(chain)))
    assert lifted[["chrom", "start", "end"]].values.tolist() == [["chr1", 10, 20]]


def test_edited_windows_masks_and_transplant_sources_by_aliases(alias_db):
    torch = pytest.importorskip("torch")

    def windows(n):
        return pd.DataFrame({"chrom": [n["chr1"], n["chr2"]], "start": [100, 200], "end": [120, 220]})

    def mask(n):
        return pd.DataFrame({"chrom": [n["chr1"], n["chr2"]], "start": [105, 210], "end": [110, 212]})

    def transplant(n):
        return pm.gseq_edit_transplant(row=0, start=102, end=106,
                                       source=pd.DataFrame({"chrom": [n["chrX"]], "start": [300], "end": [304]}))

    canonical = _names("canonical")
    for form in ("toggle", "alias"):
        n = _names(form)
        want = pm.gseq_extract_edited(windows(canonical), mask=mask(canonical), device="cpu")
        assert torch.equal(pm.gseq_extract_edited(windows(n), mask=mask(n), device="cpu"), want)
        assert not torch.equal(pm.gseq_extract_edited(windows(n), device="cpu"), want)
        want = pm.gseq_extract_edited(windows(canonical), transplant(canonical), device="cpu")
        assert torch.equal(pm.gseq_extract_edited(windows(canonical), transplant(n), device="cpu"), want)

        gw = pm.GpuWindows(device="cpu")
        iv = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 64], "end": [64, 128]})
        got = list(gw.batches(iv, 2, mask=pd.DataFrame({"chrom": [n["chr1"]], "start": [70], "end": [80]})))
        want = list(gw.batches(iv, 2, mask=pd.DataFrame({"chrom": ["chr1"], "start": [70], "end": [80]})))
        assert len(got) == len(want) == 1
        assert torch.equal(got[0][0], want[0][0])
        assert not torch.equal(next(iter(gw.batches(iv, 2)))[0], want[0][0])


def test_the_file_is_written_with_the_permissions_of_the_database(tmp_path):
    from pymisha.genome._chrom_alias import _merge_chrom_aliases_tsv

    # as R writes it (.gwith_umask): with a umask of 077 the other users of the database could not
    # read the file, and had no aliases
    old = os.umask(0o077)
    try:
        _merge_chrom_aliases_tsv(tmp_path, pd.DataFrame({"ucsc": ["chr1"], "genbank": ["CM_1"]}), "ucsc")
    finally:
        os.umask(old)
    assert stat.S_IMODE(os.stat(tmp_path / "chrom_aliases.tsv").st_mode) == 0o666 & ~pm.CONFIG["permissions_umask"]


# ------------------------------------------------------------------ the names a function returns

@pytest.mark.parametrize("form", ["toggle", "alias"])
def test_returned_names_are_the_database_names_as_r(alias_db, form):
    # R returns the database's names here for an alias such as 1 for chr1
    n = _names(form)
    joined = pm.gextract("dense_track", _iv(n), intervals_join="intervals")
    assert joined["chrom1"].unique().tolist() == ["chr1", "chr2", "chrX"]
    assert pm.gintervals_chrom_sizes(_iv(n))["chrom"].tolist() == ["chr1", "chr2", "chrX"]
    assert pm.gintervals_chrom_sizes(_iv2(n))[["chrom1", "chrom2"]].values.tolist() == [["chr1", "chr1"],
                                                                                        ["chr1", "chr2"]]
    for out in (pm.gintervals_intersect(_iv2(n), _iv2(n)), pm.gintervals_2d_union(_iv2(n), _iv2(n))):
        assert sorted(set(out["chrom1"]) | set(out["chrom2"])) == ["chr1", "chr2"]
    band = pm.gintervals_2d_band_intersect(_iv2(n), (-50000, 50000))
    assert band[["chrom1", "chrom2"]].values.tolist() == [["chr1", "chr1"]]
    assert pm.gtrack_array_extract("array_track", None, _iv(n))["chrom"].unique().tolist() == ["chr1", "chr2", "chrX"]
    hits = pm.gintervals_pwm_hits(_iv(n).iloc[:1].assign(end=300),
                                  pd.DataFrame({"A": [0.9], "C": [0.05], "G": [0.03], "T": [0.02]}), score_thresh=-0.2)
    assert hits["chrom"].unique().tolist() == ["chr1"]


def test_names_of_a_mixed_2d_set_are_one_chromosome(alias_db):
    a = _iv2(_names("toggle"))
    b = _iv2(ALIAS)
    pd.testing.assert_frame_equal(pm.gintervals_intersect(a, b), pm.gintervals_intersect(_iv2(_names("canonical")),
                                                                                         _iv2(_names("canonical"))))


@pytest.mark.parametrize("form", ["toggle", "alias"])
def test_returned_rows_keep_the_input_names_as_r(alias_db, form):
    # R returns the rows of the input here, with the names they have
    n = _names(form)
    assert pm.gintervals_mark_overlaps(_iv(n))["chrom"].tolist() == [n["chr1"], n["chr2"], n["chrX"]]
    assert pm.gintervals_rbind(_iv(n), _iv(n))["chrom"].tolist() == [n["chr1"], n["chr2"], n["chrX"]] * 2


# ------------------------------------------------------------------ the files gdb_build_genome writes

def _read(path):
    return path.read_text()


def test_merge_writes_the_file_as_r(tmp_path):
    from pymisha.genome._chrom_alias import _merge_chrom_aliases_tsv

    # each expected text is what R's .merge_chrom_aliases_tsv wrote for the same input
    df = pd.DataFrame({"accession": ["NC_1", "NC_2", "NW_3"], "genbank": ["CM_1", "", None],
                       "sequence_name": ["1", "2", "NW_3"]})
    df[".canonical"] = df["accession"]
    _merge_chrom_aliases_tsv(tmp_path, df, ".canonical")
    first = ("canonical\talias\tsource\nNC_1\tNC_1\taccession\nNC_2\tNC_2\taccession\nNW_3\tNW_3\taccession\n"
             "NC_1\tCM_1\tgenbank\nNC_1\t1\tsequence_name\nNC_2\t2\tsequence_name\nNW_3\tNW_3\tsequence_name\n")
    assert _read(tmp_path / "chrom_aliases.tsv") == first
    df2 = pd.DataFrame({"ucsc": ["chr1", "chr2", "chrUn"], "genbank": ["CM_1", "CM_2", "CM_9"]})
    df2[".canonical"] = ["NC_1", "NC_X", "NW_3"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _merge_chrom_aliases_tsv(tmp_path, df2, ".canonical")
    assert _read(tmp_path / "chrom_aliases.tsv") == first + (
        "NC_1\tchr1\tucsc\nNC_X\tchr2\tucsc\nNW_3\tchrUn\tucsc\nNC_X\tCM_2\tgenbank\nNW_3\tCM_9\tgenbank\n")


def test_merge_keeps_the_file_rows_and_counts_conflicts(tmp_path):
    from pymisha.genome._chrom_alias import _merge_chrom_aliases_tsv

    (tmp_path / "chrom_aliases.tsv").write_text(
        "canonical\talias\tsource\nNC_1\tCM_1\tgenbank\nNC_1\tA\tx\nNC_2\tA\tx\n")
    df = pd.DataFrame({"g": ["CM_1", "A", "B"], ".canonical": ["NC_2", "NC_1", np.nan]})
    with pytest.warns(UserWarning, match=r"1 alias->canonical conflict\(s\) preserved as existing"):
        _merge_chrom_aliases_tsv(tmp_path, df, ".canonical")
    assert _read(tmp_path / "chrom_aliases.tsv") == (
        "canonical\talias\tsource\nNC_1\tCM_1\tgenbank\nNC_1\tA\tx\nNC_2\tA\tx\nNA\tB\tg\n")


def test_merge_rewrites_a_wide_file_in_the_long_format(tmp_path):
    from pymisha.genome._chrom_alias import _merge_chrom_aliases_tsv

    (tmp_path / "chrom_aliases.tsv").write_text(
        "canonical\trefseqAccession\tgenbankAccession\tsequenceName\tchrName\trole\tlength\n"
        "chr1\tNC_1\tCM_1\t1\tchr1\tassembled-molecule\t100\nchr2\tNC_2\t\t2\tchr2\tassembled-molecule\t50\n")
    _merge_chrom_aliases_tsv(tmp_path, pd.DataFrame({"ucsc": ["chr1", "chr2"], "ensembl": ["1", "E2"]}), "ucsc")
    assert _read(tmp_path / "chrom_aliases.tsv") == (
        "canonical\talias\tsource\nchr1\tNC_1\trefseqAccession\nchr2\tNC_2\trefseqAccession\n"
        "chr1\tCM_1\tgenbankAccession\nchr1\t1\tsequenceName\nchr2\t2\tsequenceName\nchr2\tE2\tensembl\n")


def _ncbi_zip(contigs, report):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("ncbi_dataset/data/GCF_1.1/genome.fna",
                    "".join(f">{name} some description\n{'ACGT' * (size // 4)}\n" for name, size in contigs))
        zf.writestr("ncbi_dataset/data/GCF_1.1/sequence_report.jsonl",
                    "".join(json.dumps(r) + "\n" for r in report))
    return buf.getvalue()


def test_ncbi_build_writes_the_aliases_of_the_sequence_report(tmp_path, monkeypatch):
    from pymisha.genome._build_seq import _build_seq_ncbi

    report = [
        {"refseqAccession": "NC_1.1", "genbankAccession": "CM_1.1", "chrName": "1", "role": "assembled-molecule",
         "length": 400},
        {"refseqAccession": "NW_2.1", "genbankAccession": "GL_2.1", "chrName": "Un", "role": "unplaced-scaffold",
         "length": 200},
    ]
    asked = []

    def fake_download(accession, include):
        asked.append(include)
        return _ncbi_zip([("NC_1.1", 400), ("NW_2.1", 200)], report)

    monkeypatch.setattr("pymisha.genome._ncbi._ncbi_post_download", fake_download)
    groot = tmp_path / "g"
    try:
        _build_seq_ncbi({"source": "ncbi", "accession": "GCF_000001405.40"}, groot, None, False)
        assert "SEQUENCE_REPORT" in asked[0]
        rows = [line.split("\t") for line in _read(groot / "chrom_aliases.tsv").splitlines()]
        assert rows[0] == ["canonical", "alias", "source"]
        assert ["NC_1.1", "CM_1.1", "genbank"] in rows and ["NW_2.1", "GL_2.1", "genbank"] in rows
        assert ["NC_1.1", "chr1", "ucsc"] in rows and ["NC_1.1", "1", "sequence_name"] in rows
        pm.gdb_init(str(groot))
        assert pm.gintervals(["chr1", "CM_1.1", "GL_2.1"], 0, 10)["chrom"].tolist() == ["NC_1.1", "NC_1.1", "NW_2.1"]
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


def _install(groot, monkeypatch, src, fetch_module):
    from pymisha.genome import gdb_install_intervals

    groot.mkdir()
    (groot / "seq").mkdir()
    (groot / "tracks").mkdir()
    (groot / "chrom_sizes.txt").write_text("1\t5000\n2\t3000\n")
    alias = pd.DataFrame({"ucsc": ["chr1", "chr2"], "ensembl": ["1", "2"], "genbank": ["CM_1", "CM_2"],
                          "length": [5000, 3000]})
    assets = {"chrom_alias": alias, "genes": None, "rmsk": None, "cgi": None, "cytoband": None,
              "genes_source": None}
    monkeypatch.setattr(f"pymisha.genome.{fetch_module}", lambda recipe, sets, gtf_priority=(): assets)
    inits = []
    monkeypatch.setattr(pm, "gdb_init", lambda p, *a, **kw: inits.append(p))
    with pytest.warns(UserWarning, match="Skipping sets"):
        gdb_install_intervals(str(groot), source=src, sets=("cgi",), force=True, verbose=False)
    return inits


def test_install_intervals_writes_the_aliases_and_reloads(tmp_path, monkeypatch):
    inits = _install(tmp_path / "g", monkeypatch, {"source": "ucsc-hub", "accession": "GCA_009914755.4"},
                     "_hub._hub_fetch_assets")
    assert _read(tmp_path / "g" / "chrom_aliases.tsv") == (
        "canonical\talias\tsource\n1\tchr1\tucsc\n2\tchr2\tucsc\n1\t1\tensembl\n2\t2\tensembl\n"
        "1\tCM_1\tgenbank\n2\tCM_2\tgenbank\n")
    assert inits == [str(tmp_path / "g")] * 2


def test_install_intervals_from_ucsc_writes_no_aliases_as_r(tmp_path, monkeypatch):
    _install(tmp_path / "g", monkeypatch, {"source": "ucsc", "assembly": "hg38"}, "_ucsc._ucsc_fetch_assets")
    assert not (tmp_path / "g" / "chrom_aliases.tsv").exists()
