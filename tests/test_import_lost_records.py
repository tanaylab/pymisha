"""Text and Parquet imports: records keep their chromosome, and a damaged file is an error."""

import subprocess
import warnings

import pytest
from test_gtrack_import_bigwig import make_db

import pymisha as pm

WANT = [["chr1", 0, 10, 5.0], ["chr2", 100, 110, 7.0]]
# names that pandas reads as missing values
NAMES = ["", "NA", "N/A", "null", "NULL", "None", "nan", "NaN", "<NA>", "n/a"]


@pytest.fixture
def db(tmp_path):
    root = pm.gdb_info()["path"]
    make_db(tmp_path / "db", {"chr1": 1000, "chr2": 500})
    yield tmp_path
    pm.gdb_init(root)


def _bed(name):
    return f"chr1\t0\t10\ta\t5\n{name}\t50\t60\tb\t1000\nchr2\t100\t110\tc\t7\n"


def _table(name):
    return f"chrom\tstart\tend\tv\nchr1\t0\t10\t5\n{name}\t50\t60\t1000\nchr2\t100\t110\t7\n"


def _table_chrom_last(name):
    return f"start\tend\tv\tchrom\n0\t10\t5\tchr1\n50\t60\t1000\t{name}\n100\t110\t7\tchr2\n"


TEXTS = [(_bed, "bed"), (_table, "txt"), (_table_chrom_last, "txt")]


def _records(track):
    return pm.gextract(track, pm.gintervals_all(), colnames=["v"]).dropna().iloc[:, :4].to_numpy().tolist()


@pytest.mark.parametrize("name", ["chrU", *NAMES])
@pytest.mark.parametrize("text, ext", TEXTS)
def test_a_name_that_reads_as_missing_is_an_unknown_chromosome(db, name, text, ext):
    path = db / f"a.{ext}"
    path.write_text(text(name))
    for binsize in (0, 10):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pm.PymishaWarning)
            pm.gtrack_import(f"t{binsize}", "", str(path), binsize)
        assert _records(f"t{binsize}") == WANT


@pytest.mark.parametrize("name", ["NA", "null", "nan"])
def test_a_chromosome_named_as_a_missing_value(tmp_path, name):
    root = pm.gdb_info()["path"]
    make_db(tmp_path / "db", {"chr1": 1000, "chr2": 500, name: 300})
    try:
        for i, (text, ext) in enumerate(TEXTS):
            path = tmp_path / f"{i}.{ext}"
            path.write_text(text(name))
            pm.gtrack_import(f"t{i}", "", str(path), 0)
            assert sorted(_records(f"t{i}")) == sorted([*WANT, [name, 50, 60, 1000.0]])
        for read in (pm.gintervals_import_bed, pm.gintervals_from_bed):
            assert sorted(read(tmp_path / "0.bed")["chrom"]) == sorted(["chr1", "chr2", name])
        pm.gtrack_array_import("arr", "", str(tmp_path / "1.txt"))
        assert len(pm.gextract("arr", pm.gintervals_all())) == 3
    finally:
        pm.gdb_init(root)


def test_array_import_skips_a_name_that_reads_as_missing(db):
    path = db / "a.txt"
    path.write_text(_table("NA"))
    pm.gtrack_array_import("arr", "", str(path))
    assert pm.gextract("arr", pm.gintervals_all())["start"].tolist() == [0, 100]


def test_an_empty_value_next_to_a_row_of_too_many_fields(db):
    """The row makes the file one that is read a line at a time; an empty value is NaN there too."""
    path = db / "a.txt"
    path.write_text("chrom\tstart\tend\tv\nchr1\t0\t10\t5\nchr1\t20\t30\t\nchr2\t100\t110\t7\t8\n")
    pm.gtrack_import("t", "", str(path), 0)
    assert _records("t") == WANT
    assert len(pm.gextract("t", pm.gintervals_all())) == 3


def _bgzip(data):
    try:
        return subprocess.run(["bgzip", "-c"], input=data, stdout=subprocess.PIPE, check=True).stdout
    except FileNotFoundError:
        pytest.skip("bgzip not available")


def test_a_bgzipped_file_without_its_end_block_is_imported_with_a_warning(db):
    n = 20000
    make_db(db / "long", {"chr1": 1_000_000})

    def warned(run, cut):
        """What run(cut) returns; it warns once, naming the file."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = run(str(cut))
        messages = [str(w.message) for w in caught if "BGZF" in str(w.message)]
        assert messages == [f"File {cut} does not end with the BGZF end-of-file block: it may be cut short"]
        return res

    bed = "".join(f"chr1\t{i * 30}\t{i * 30 + 10}\t{i}\n" for i in range(n))
    table = "chrom\tstart\tend\tv\n" + bed
    for i, (name, text) in enumerate([("a.bedgraph.gz", bed), ("a.bed.gz", bed), ("a.txt.gz", table)]):
        # as a copy cut at the end of a block that ends a line: whole lines and no end-of-file block
        whole_lines = text[:text.index("\n", len(text) // 2) + 1]
        cut = db / name
        cut.write_bytes(_bgzip(whole_lines.encode())[:-28])
        warned(lambda path, i=i: pm.gtrack_import(f"t{i}", "", path, 0), cut)
        got = len(pm.gextract(f"t{i}", pm.gintervals_all()))
        assert got == whole_lines.count("\n") - text.startswith("chrom") < n
        if name == "a.bed.gz":
            assert len(warned(pm.gintervals_import_bed, cut)) == len(warned(pm.gintervals_from_bed, cut)) == got

    cells = {f"BC{i}": "a" for i in range(7)}
    frags = "".join(f"chr1\t{i * 30 + 1}\t{i * 30 + 20}\tBC{i % 7}\t1\n" for i in range(n))
    sam = "@SQ\tSN:chr1\tLN:1000000\n" + "".join(
        f"r{i}\t0\tchr1\t{i * 30 + 1}\t9\t20M\t*\t0\t0\t{'A' * 20}\t*\n" for i in range(n))
    for name, text, run in (
        ("a.sam.gz", sam, lambda f: pm.gtrack_import_mappedseq("s", "", f, cols_order=None)["total"]["total"]),
        ("f.tsv.gz", frags, lambda f: pm.gtrack_import_fragments("fr", f, cells)["fragments"]),
    ):
        path = db / name
        path.write_bytes(_bgzip(text.encode())[:-28])
        assert warned(run, path) == n


@pytest.mark.parametrize("name", ["a.bedgraph.gz", "a.bed.gz"])
def test_a_bgzipped_file_cut_within_a_block_is_refused(db, name):
    raw = _bgzip("".join(f"chr1\t{i}\t{i + 1}\t{i}\n" for i in range(900)).encode())
    path = db / name
    path.write_bytes(raw[:len(raw) // 2])
    with pytest.warns(pm.PymishaWarning, match="may be cut short"), pytest.raises(ValueError, match="Failed to unzip"):
        pm.gtrack_import("t", "", str(path), 0)
    assert not pm.gtrack_ls()


GOOD = "".join(f"chr1\t{i * 3}\t{i * 3 + 2}\t{i + 1}\n" for i in range(300)).encode()


@pytest.mark.parametrize("name, data, match", [
    ("nul_tail.bedgraph", GOOD[:2000] + b"\0" * 1000, "NUL"),
    ("nul_middle.bedgraph", GOOD[:1000] + b"\0" * 500 + GOOD[1500:], "NUL"),
    ("six_fields.txt", b"chr1\t0\t10\t123\t7\t+\n", "line 1: more than 4 fields"),
    ("short.txt", b"chrom\tstart\tend\tv\nchr1\t0\t10\t5\nchr1\t20\t30\n", "line 3: expecting 4 columns, read 3"),
    ("short_spaces.txt", b"chrom start end v\nchr1 0 10 5\nchr1 20 30\n", "line 3: expecting 4 columns, read 3"),
    ("fraction.txt", b"chrom\tstart\tend\tv\nchr1\t0\t10\t5\nchr1\t10.9\t20\t5\n", "line 3: invalid start coordinate"),
    ("fraction_spaces.txt", b"chrom start end v\nchr1 0 9.5 5\n", "line 2: invalid end coordinate 9.5"),
], ids=lambda v: v if isinstance(v, str) and "." in v and " " not in v else "")
def test_a_damaged_text_file_is_refused(db, name, data, match):
    path = db / name
    path.write_bytes(data)
    with pytest.raises(ValueError, match=match):
        pm.gtrack_import("t", "", str(path), 0)
    assert not pm.gtrack_ls()


def test_parquet_names_that_are_not_utf8(db):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = str(db / "a.parquet")
    pq.write_table(pa.table({"chrom": pa.array([b"chr1", b"\xff\xfe"], pa.binary()), "start": [0, 0], "end": [20, 20],
                             "v": [1.0, 2.0]}), path)
    pm.gtrack_import("t", "", path, 20)
    assert _records("t") == [["chr1", 0, 20, 1.0]]
