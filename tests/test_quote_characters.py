"""A " in a BED or tab-delimited file is a character like any other, as in R misha: a field that starts
with one does not run on to the next one, over the lines between them."""

import re
import shutil
from pathlib import Path

import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha.genome import _hub, _install_sets, _ucsc


@pytest.fixture(scope="module", autouse=True)
def db(tmp_path_factory):
    root = tmp_path_factory.mktemp("quotes") / "db"
    shutil.copytree(TESTDB_ROOT, root, symlinks=True)
    pm.gdb_init(str(root))
    yield root
    pm.gdb_init(str(TESTDB_ROOT))


def _file(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _track_values(track):
    df = pm.gextract(track, pm.gintervals_all(), iterator=track, colnames=["v"])
    pm.gtrack_rm(track, force=True)
    return df[["start", "end", "v"]].to_numpy().tolist()


BED = ('chr1\t0\t10\t"a\t1\t+\n'
       "chr1\t20\t30\tb\t2\t+\n"
       'chr1\t40\t50\tc"\t3\t-\n'
       'chr1\t60\t70\t5"\t4\t+\n')
BED_RECORDS = [[0, 10, 1], [20, 30, 2], [40, 50, 3], [60, 70, 4]]


@pytest.mark.parametrize("sep", ["\t", " "])
@pytest.mark.parametrize("text", [BED, BED.replace('c"', "c").replace('5"', "5")], ids=["paired", "unpaired"])
def test_gtrack_import_bed(tmp_path, text, sep):
    pm.gtrack_import("q_bed", "", _file(tmp_path, "x.bed", text.replace("\t", sep)))
    assert _track_values("q_bed") == BED_RECORDS


def test_gintervals_import_bed(tmp_path):
    df = pm.gintervals_import_bed(_file(tmp_path, "x.bed", BED))
    assert df[["start", "end", "score"]].to_numpy().tolist() == BED_RECORDS
    assert df["name"].tolist() == ['"a', "b", 'c"', '5"']


def test_gtrack_import_tab_delimited(tmp_path):
    text = 'chrom\tstart\tend\t"v\n"q\t0\t10\t1\nchr1\t20\t30\t2\nq"\t0\t10\t3\nchr1\t40\t50\t4\n'
    pm.gtrack_import("q_tsv", "", _file(tmp_path, "x.tsv", text))
    assert _track_values("q_tsv") == [[20, 30, 2], [40, 50, 4]]


def test_gtrack_import_header_in_quotes_is_not_a_header(tmp_path):
    """As in R misha, which does not take the quotes off."""
    path = _file(tmp_path, "x.tsv", '"chrom"\t"start"\t"end"\t"v"\n"chr1"\t0\t10\t1\n')
    with pytest.raises(ValueError, match="Unrecognized format"):
        pm.gtrack_import("q_header", "", path)
    with pytest.raises(ValueError, match="invalid format"):
        pm.gtrack_array_import("q_header", "", path)


def test_gtrack_array_import(tmp_path):
    text = 'chrom\tstart\tend\ta\tb"\n"q\t0\t10\t1\t2\nchr1\t20\t30\t3\t4\nq"\t0\t10\t1\t2\nchr1\t40\t50\t5\t6\n'
    plain, latin = _file(tmp_path, "x.tsv", text), tmp_path / "latin.tsv"
    latin.write_bytes(text.encode().replace(b"\tb\"", b"\tb\"\xe9"))   # not UTF-8: read again, escaped
    for path, col in ((plain, 'b"'), (str(latin), 'b"\\xe9')):
        pm.gtrack_array_import("q_array", "", path)
        df = pm.gtrack_array_extract("q_array", None, pm.gintervals_all())
        assert df[["start", "a", col]].to_numpy().tolist() == [[20, 3, 4], [40, 5, 6]]
        pm.gtrack_rm("q_array", force=True)


def test_gtrack_import_fragments(tmp_path):
    path = _file(tmp_path, "x.tsv", 'chr1\t100\t200\t"AA\t1\nchr1\t300\t400\tCC\t1\nchr1\t500\t600\tAA"\t1\n')
    res = pm.gtrack_import_fragments("q_frag", path, {'"AA': "g", "CC": "g", 'AA"': "g"}, binsize=100, pooled=False)
    assert (res["fragments"], res["used"]) == (3, 3)


def test_gintervals_import_gff_and_vcf(tmp_path):
    gff = _file(tmp_path, "x.gff", "".join(f"chr1\t{a}\tgene\t{s}\t{s + 9}\t.\t+\t.\tID=x\n"
                                           for a, s in (('"a', 1), ("b", 21), ('c"', 41))))
    assert pm.gintervals_import_gff(gff)["start"].tolist() == [0, 20, 40]
    vcf = _file(tmp_path, "x.vcf", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n" +
                "".join(f"chr1\t{s}\t{i}\tA\tC\t.\t.\t.\n" for i, s in (('"a', 1), ("b", 21), ('c"', 41))))
    assert pm.gintervals_import_vcf(vcf)["start"].tolist() == [0, 20, 40]


def test_gtrack_import_mappedseq(tmp_path):
    qual = {1: '"IIIIIIIII', 21: "I" * 10, 41: 'IIIIIIIII"'}
    sam = _file(tmp_path, "x.sam", "".join(f'"r{s}\t0\tchr1\t{s}\t60\t10M\t*\t0\t0\tACGTACGTAC\t{q}\n'
                                           for s, q in qual.items()))
    pm.gtrack_import_mappedseq("q_sam", "", sam, pileup=0, binsize=-1, cols_order=None)
    assert [r[0] for r in _track_values("q_sam")] == [0, 20, 40]


def test_2d_imports(tmp_path):
    rows = [(100, 200), (300, 400), (500, 600)]
    text = 'chrom1\tstart1\tend1\tchrom2\tstart2\tend2\t"v\n'
    text += "".join(f"chr1\t{s}\t{e}\tchr2\t{s}\t{e}\t1\n" for s, e in rows)
    pm.gtrack_2d_import("q_2d", "", _file(tmp_path, "x.tsv", text))
    pm.gtrack_2d_import_contacts("q_contacts", "", _file(tmp_path, "c.tsv", text.replace('"v', "obs")))
    pairs = "".join(f"{r}\tchr1\t{s}\tchr2\t{e}\t+\t-\n" for r, (s, e) in zip(['"r1', "r2", 'r3"'], rows, strict=True))
    pm.gtrack_2d_import_contacts("q_pairs", "", _file(
        tmp_path, "x.pairs", "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n" + pairs))
    scope = pm.gintervals_2d("chr1", chroms2="chr2")
    for track in ("q_2d", "q_contacts", "q_pairs"):
        assert len(pm.gextract(track, scope)) == 3, track
        pm.gtrack_rm(track, force=True)


def test_gintervals_load_chain(tmp_path):
    chain = _file(tmp_path, "x.chain", "".join(f"chain 1 {src} 1000 + 0 10 chr1 500000 + {s} {s + 10} {i}\n10\n\n"
                                               for i, (src, s) in enumerate((('"a', 0), ("b", 20), ('c"', 40)), 1)))
    df = pm.gintervals_load_chain(chain)
    assert df["chromsrc"].tolist() == ['"a', "b", 'c"']


ALIASES = [('"a', "chr1"), ("b", "chr2"), ('c"', "chr3")]


@pytest.mark.parametrize("parse", [_ucsc._parse_chrom_alias_tsv, _hub._parse_hub_chrom_alias])
def test_chromosome_alias_tables(parse):
    wide = parse("# sequenceName\tother\n" + "".join(f"{c}\t{a}\n" for a, c in ALIASES))
    assert wide.to_numpy().tolist() == [[c, a] for a, c in ALIASES]
    long = parse("".join(f"{a}\t{c}\tsrc\n" for a, c in ALIASES))
    assert long[["src", "chrom"]].to_numpy().tolist() == [list(r) for r in ALIASES]


def test_chromosome_sizes(tmp_path):
    text = '"a\t10\nb\t20\nc"\t30\n'
    assert _hub._parse_chrom_sizes(text)["length"].tolist() == [10, 20, 30]
    (tmp_path / "seq").mkdir()
    (tmp_path / "tracks").mkdir()
    (tmp_path / "chrom_sizes.txt").write_text(text)
    info = pm.gdb_info(str(tmp_path))
    assert (info["num_chromosomes"], info["genome_size"]) == (3, 60)


def test_gdb_install_intervals_sources(monkeypatch):
    """The tables that gdb_install_intervals installs."""
    saved = {}
    monkeypatch.setattr(pm, "gintervals_save", lambda df, name: saved.__setitem__(name, df))
    names = ['"a', "b", 'c"']
    _install_sets._install_cgi("".join(f"1\tchr1\t{i * 10}\t{i * 10 + 5}\t{n}\t5\t1\t1\t1\t1\t1\n"
                                       for i, n in enumerate(names)).encode(), str)
    _install_sets._install_cytoband("".join(f"chr1\t{i * 10}\t{i * 10 + 5}\t{n}\tgneg\n"
                                            for i, n in enumerate(names)).encode(), str)
    assert saved["cgi"]["name"].tolist() == saved["cytoband"]["name"].tolist() == names
    bed = "".join(f"chr1\t{i * 10}\t{i * 10 + 5}\t{n}\n" for i, n in enumerate(names)).encode()
    assert _install_sets._parse_blacklist_bed(bed, "x.bed")["type"].tolist() == names


def test_every_pandas_reader_takes_quotes_as_characters():
    """read_csv() joins the lines between two quotes by default."""
    missing = []
    for path in Path(pm.__file__).parent.rglob("*.py"):
        text = path.read_text()
        for m in re.finditer(r"\.read_(csv|table)\(", text):
            depth, end = 1, m.end()
            while depth:
                depth += {"(": 1, ")": -1}.get(text[end], 0)
                end += 1
            if "quoting=csv.QUOTE_NONE" not in text[m.start():end]:
                missing.append(f"{path.name}:{text.count(chr(10), 0, m.start()) + 1}")
    assert missing == []
