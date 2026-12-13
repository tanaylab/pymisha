"""A per-chromosome database with a missing .seq file, FASTA root markers ending in CR, and text
imports holding chromosome names that are not UTF-8."""
import gzip
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared

SEED = 60427
PSSM = np.full((3, 4), 0.25)
FUNCS = {
    "kmer.count": {"kmer": "AAC"},
    "kmer.count1": {"kmer": "AAC", "strand": 1},
    "kmer.frac": {"kmer": "AAC"},
    "masked.count": {},
    "masked.frac": {},
    "pwm": {"pssm": PSSM},
    "pwm.max": {"pssm": PSSM},
    "pwm.count": {"pssm": PSSM, "score_thresh": -10},
}
# what a row of a chromosome without a sequence file gives: a failed read counts 0 k-mers
MISSING = {"kmer.count": 0.0, "kmer.count1": 0.0, "kmer.frac": 0.0}


@pytest.fixture
def db_copy(tmp_path):
    dst = tmp_path / "db"
    shutil.copytree(TESTDB_ROOT, dst, symlinks=True)
    for f in dst.rglob(".db.cache*"):
        f.unlink()
    pm.gdb_init(str(dst))
    yield dst
    pm.gvtrack_clear()
    pm.gdb_init(str(TESTDB_ROOT))


def _vtrack(func):
    pm.gvtrack_create("v", None, func.rstrip("1"), **FUNCS[func])


def _extract(iv, iterator):
    return pm.gextract("v", iv, iterator=iterator)


# ------------------------------------------------------------------ 1. a missing .seq file

@pytest.mark.parametrize("multitasking", [False, True])
@pytest.mark.parametrize("func", list(FUNCS))
def test_missing_seq_every_row_on_its_own(db_copy, monkeypatch, func, multitasking):
    monkeypatch.setitem(pm.CONFIG, "multitasking", multitasking)
    # rows at 0 used to read a closed file (a crash), later rows read as empty (0)
    iv = pm.gintervals(["chr1", "chr2", "chr2", "chr2", "chr2", "chrX"],
                       [0, 0, 10, 100, 200, 0], [100, 10, 20, 110, 210, 100])
    _vtrack(func)
    want = _extract(iv, iv)["v"].to_numpy()       # the healthy database
    (db_copy / "seq" / "chr2.seq").unlink()
    got = _extract(iv, iv)
    chr2 = (got["chrom"] == "chr2").to_numpy()
    np.testing.assert_array_equal(got["v"].to_numpy()[~chr2], want[~chr2])
    np.testing.assert_array_equal(got["v"].to_numpy()[chr2], MISSING.get(func, np.nan))
    # each row as it is alone
    for i in range(len(iv)):
        one = iv.iloc[[i]].reset_index(drop=True)
        np.testing.assert_array_equal(_extract(one, one)["v"].to_numpy(), got["v"].to_numpy()[[i]])


@pytest.mark.parametrize("multitasking", [False, True])
@pytest.mark.parametrize("func", ["kmer.count", "masked.count", "pwm"])
def test_missing_seq_whole_genome(db_copy, monkeypatch, func, multitasking):
    monkeypatch.setitem(pm.CONFIG, "multitasking", multitasking)
    _vtrack(func)
    want = _extract(pm.gintervals_all(), 1000)
    (db_copy / "seq" / "chr2.seq").unlink()
    got = _extract(pm.gintervals_all(), 1000)
    chr2 = (got["chrom"] == "chr2").to_numpy()
    assert chr2.any()
    np.testing.assert_array_equal(got["v"].to_numpy()[~chr2], want["v"].to_numpy()[~chr2])
    np.testing.assert_array_equal(got["v"].to_numpy()[chr2], MISSING.get(func, np.nan))


def test_missing_seq_read_again_once_back(db_copy):
    iv = pm.gintervals(["chr2", "chr2"], [0, 100], [10, 110])
    pm.gvtrack_create("v", None, "masked.count")
    want = _extract(iv, iv)["v"].tolist()
    seq = db_copy / "seq" / "chr2.seq"
    seq.rename(seq.with_name("away"))
    assert np.isnan(_extract(iv, iv)["v"]).all()
    seq.with_name("away").rename(seq)
    assert _extract(iv, iv)["v"].tolist() == want


# ------------------------------------------------------------------ 2. a marker ending in CR

@pytest.mark.parametrize("end", [b"\n", b"\r\n", b"\r", b"\r\r\n", b""])
def test_fasta_marker_line_end(tmp_path, end):
    rng = np.random.default_rng(SEED)
    fa = tmp_path / "g.fa"
    seq = "".join(rng.choice(list("ACGT"), 200))
    fa.write_text(f">chr1\n{seq[:100]}\n{seq[100:]}\n")
    (tmp_path / "g.fa.fai").write_text("chr1\t200\t6\t100\t101\n")
    try:
        pm.gsetroot(str(fa))
        root = Path(_shared._GROOT)
        keep = tmp_path / "root"
        shutil.copytree(root, keep, symlinks=True)
        (keep / "seq" / "fasta_genome").write_bytes(os.fsencode(str(fa)) + end)
        pm.gsetroot(str(keep))
        assert str(fa) == _shared._FASTA
        fa.rename(tmp_path / "away.fa")
        with pytest.raises(pm.error) as cpu:
            pm.gseq_extract(pm.gintervals("chr1", 0, 10))
        assert "\r" not in str(cpu.value)
        with pytest.raises(ValueError, match=f"genome is the FASTA {fa},") as wr:
            pm.gtrack_create("x", "d", "1", iterator=10)
        assert "\r" not in str(wr.value)
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


# ------------------------------------------------------------------ 3. chromosome names not UTF-8

def _files(tmp_path, name):
    def w(fn, data, gz=False):
        p = tmp_path / fn
        with (gzip.open if gz else open)(p, "wb") as fh:
            fh.write(data)
        return str(p)
    c = name
    return {
        "bedgraph_gz": lambda: pm.gtrack_import(
            f"t_{tmp_path.name}_bgz", "d", w("b.bedgraph.gz", b"chr1\t0\t10\t1\n" + c + b"\t0\t10\t1\n", gz=True),
            binsize=10),
        "bedgraph": lambda: pm.gtrack_import(
            f"t_{tmp_path.name}_bg", "d", w("a.bedgraph", c + b"\t0\t10\t1\n"), binsize=10),
        "wig": lambda: pm.gtrack_import(
            f"t_{tmp_path.name}_wig", "d", w("a.wig", b"fixedStep chrom=" + c + b" start=1 step=1\n1\n2\n"),
            binsize=10),
        "bed": lambda: pm.gintervals_import_bed(w("a.bed", c + b"\t0\t10\n")),
        "bed_gz": lambda: pm.gintervals_import_bed(w("b.bed.gz", b"chr1\t0\t10\n" + c + b"\t0\t10\n", gz=True)),
        "gff": lambda: pm.gintervals_import_gff(w("a.gff", c + b"\tsrc\tgene\t1\t10\t.\t+\t.\tID=a\n")),
        "vcf": lambda: pm.gintervals_import_vcf(w(
            "a.vcf", b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n" + c
            + b"\t5\t.\tA\tC\t.\t.\t.\n")),
        "genes": lambda: pm.gintervals_import_genes(
            w("a.genes", b"g1\t" + c + b"\t+\t10\t100\t10\t100\t1\t10,\t100,\tP1\tA1\n")),
        "fragments": lambda: pm.gtrack_import_fragments(
            f"t_{tmp_path.name}_fr", w("a.frag.tsv", c + b"\t0\t100\tAAA\t1\n"), cells={"g": ["AAA"]}, binsize=20),
        "chain": lambda: pm.gintervals_load_chain(
            w("a.chain", b"chain 1 " + c + b" 100 + 0 10 chr1 500000 + 0 10 1\n10\n\n")),
        "liftover": lambda: pm.gintervals_liftover(
            pm.gintervals("chr1", 0, 10), w("b.chain", b"chain 1 " + c + b" 100 + 0 10 chr1 500000 + 0 10 1\n10\n\n")),
        "2d": lambda: pm.gtrack_2d_import(f"t_{tmp_path.name}_2d", "d", w(
            "a.2d", b"chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tv\n" + c + b"\t0\t10\tchr1\t0\t10\t1\n")),
        "contacts": lambda: pm.gtrack_2d_import_contacts(f"t_{tmp_path.name}_2dc", "d", w(
            "a.cont", b"chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tv\n" + c + b"\t5\t6\tchr1\t5\t6\t1\n")),
    }


def _outcome(f):
    try:
        r = f()
    except Exception as e:
        return type(e), str(e)
    return "ok", len(r) if hasattr(r, "__len__") else None


@pytest.mark.parametrize("entry", list(_files(Path("."), b"").keys()))
def test_non_utf8_chrom_name_is_an_unknown_chromosome(db_copy, tmp_path, entry, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    (tmp_path / "l1").mkdir()
    (tmp_path / "u8").mkdir()
    l1 = _outcome(_files(tmp_path / "l1", b"chr\xe9")[entry])
    u8 = _outcome(_files(tmp_path / "u8", "chré".encode())[entry])
    # the same outcome as a UTF-8 name the database does not have, its message naming the bytes
    assert l1[0] == u8[0], (l1, u8)
    if l1[0] == "ok":
        assert l1 == u8
    else:
        assert not issubclass(l1[0], UnicodeError)
        # the name as its bytes escaped, followed by the space that keeps it from every database name
        norm_l1 = l1[1].replace(str(tmp_path / "l1"), "D").replace("chr\\xe9 ", "C").replace("chr\\xe9", "C")
        norm_u8 = u8[1].replace(str(tmp_path / "u8"), "D").replace("chr\u00e9", "C")
        assert norm_l1 == norm_u8, (l1, u8)


# A database chromosome whose name spells the escape of a byte (chr\xe9 in ASCII, with a backslash),
# and one named with the replacement character: a file naming the raw byte 0xe9 reaches neither, a
# file spelling the escape in ASCII reaches the first.
@pytest.fixture
def escape_db(tmp_path):
    d = tmp_path / "escdb"
    (d / "seq").mkdir(parents=True)
    (d / "tracks").mkdir()
    (d / "chrom_sizes.txt").write_text("chr1\t1000\nchr\\xe9\t1000\nchr\ufffd\t1000\n", encoding="utf-8")
    for name in ("chr1", "chr\\xe9", "chr\ufffd"):
        (d / "seq" / f"{name}.seq").write_text("A" * 1000)
    pm.gdb_init(str(d))
    yield d
    pm.gvtrack_clear()
    pm.gdb_init(str(TESTDB_ROOT))


def _escape_entries(tmp_path, c, tag):
    def w(fn, data, gz=False):
        p = tmp_path / f"{tag}_{fn}"
        with (gzip.open if gz else open)(p, "wb") as fh:
            fh.write(data)
        return str(p)

    def track(name, fn, data, binsize=10):
        pm.gtrack_import(f"{name}_{tag}", "d", w(fn, data), binsize=binsize)
        return pm.gextract(f"{name}_{tag}", pm.gintervals_all(), iterator=100).iloc[:, :4].values.tolist()

    def liftover(env):
        def f():
            os.environ["PYMISHA_FORCE_PY_CHAIN_PARSER"] = env
            try:
                return pm.gintervals_liftover(pm.gintervals("chr\\xe9", 0, 10), w(
                    "l.chain", b"chain 1 " + c + b" 1000 + 0 10 chr1 1000 + 0 10 1\n10\n\n"))
            finally:
                os.environ.pop("PYMISHA_FORCE_PY_CHAIN_PARSER", None)
        return f

    def chainsrc(env):
        def f():
            os.environ["PYMISHA_FORCE_PY_CHAIN_PARSER"] = env
            try:
                return list(pm.gintervals_load_chain(w(
                    "c.chain", b"chain 1 " + c + b" 1000 + 0 10 chr1 1000 + 0 10 1\n10\n\n"))["chromsrc"] == "chr\\xe9")
            finally:
                os.environ.pop("PYMISHA_FORCE_PY_CHAIN_PARSER", None)
        return f

    rows = b"chr1\t0\t100\t1\n" + c + b"\t0\t100\t7\n"
    return {
        "bedgraph": lambda: track("bg", "a.bedgraph", rows),
        "bedgraph_sparse": lambda: track("bgs", "a.bedgraph", rows, binsize=0),
        "wig": lambda: track("wig", "a.wig", b"fixedStep chrom=chr1 start=1 step=1\n1\nfixedStep chrom=" + c
                             + b" start=1 step=1\n7\n"),
        "tabular": lambda: track("tab", "a.tsv", b"chrom\tstart\tend\tv\n" + rows),
        "tabular_spaces": lambda: track("tabs", "a.tsv", b"start end v chrom\n0 100 1 chr1\n0 100 7 " + c + b"\n"),
        # a name holding a space: the fields are still split at tabs only
        "bed_track": lambda: track("bed", "a.bed", b"chr1\t0\t100\ta b\t5\n" + c + b"\t0\t100\tn\t7\n"),
        "bed_track_spaces": lambda: track("beds", "a.bed", b"chr1 0 100 n 1\n" + c + b" 0 100 n 7\n"),
        "array": lambda: (pm.gtrack_array_import(f"arr_{tag}", "d", w("a.arr", b"chrom\tstart\tend\tv\n" + rows)),
                          pm.gextract(f"arr_{tag}", pm.gintervals_all()).iloc[:, :4].values.tolist())[1],
        "import_bed": lambda: pm.gintervals_import_bed(w("a.bed", b"chr1\t0\t10\n" + c + b"\t0\t10\n")),
        "from_bed": lambda: pm.gintervals_from_bed(w("b.bed", b"chr1 0 10\n" + c + b" 0 10\n")),
        "gff": lambda: pm.gintervals_import_gff(w("a.gff", b"chr1\ts\tg\t1\t10\t.\t+\t.\tID=a\n" + c
                                                 + b"\ts\tg\t1\t10\t.\t+\t.\tID=b\n")),
        "vcf": lambda: pm.gintervals_import_vcf(w(
            "a.vcf", b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n" + c
            + b"\t5\t.\tA\tC\t.\t.\t.\n")),
        "genes": lambda: pm.gintervals_import_genes(w(
            "a.genes", b"g1\t" + c + b"\t+\t10\t100\t10\t100\t1\t10,\t100,\tP1\tA1\n"))["tss"],
        "fragments": lambda: pm.gtrack_import_fragments(
            f"fr_{tag}", w("a.frag", b"chr1\t0\t100\tAAA\t1\n" + c + b"\t0\t100\tAAA\t1\n"),
            cells={"AAA": "g"}, binsize=20)["skipped_chrom"],
        "chain": chainsrc("0"),
        "chain_python": chainsrc("1"),
        "liftover": liftover("0"),
        "liftover_python": liftover("1"),
        "2d": lambda: (pm.gtrack_2d_import(f"t2_{tag}", "d", w(
            "a.2d", b"chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tv\nchr1\t0\t10\tchr1\t0\t10\t1\n" + c
            + b"\t0\t10\tchr1\t0\t10\t1\n")), pm.gextract(f"t2_{tag}", pm.gintervals_2d_all()).shape)[1],
    }


def _escape_outcome(f, name):
    try:
        r = f()
    except Exception as e:
        return type(e), str(e).replace(name, "N")
    if hasattr(r, "to_dict"):
        r = r.to_dict("list")
    return "ok", repr(r).replace(repr(name)[1:-1], "N")


@pytest.mark.parametrize("entry", list(_escape_entries(Path("."), b"", "").keys()))
def test_non_utf8_chrom_name_never_matches_a_name_spelling_its_escape(escape_db, tmp_path, entry, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    raw = _escape_outcome(_escape_entries(tmp_path, b"chr\xe9", "raw")[entry], "chr\\xe9 ")
    unknown = _escape_outcome(_escape_entries(tmp_path, b"chrZZ", "zz")[entry], "chrZZ")
    spelled = _escape_outcome(_escape_entries(tmp_path, b"chr\\xe9", "asc")[entry], "chr\\xe9")
    # the raw byte is an unknown chromosome, as any other name the database does not have
    assert raw == unknown, (raw, unknown)
    assert spelled != unknown, spelled


def test_import_text_helpers():
    assert _shared._import_chrom("chr1") == "chr1"
    assert _shared._import_chrom("chré") == "chré"
    assert _shared._import_chrom(b"chr\xe9".decode("utf-8", "surrogateescape")) == "chr\\xe9 "
    assert _shared._import_text(b"n\xe9\xc3\xa9".decode("utf-8", "surrogateescape")) == "n\\xe9é"
    assert _shared._import_fields(b"chr\xe9\tn\xe9".decode("utf-8", "surrogateescape"), "\t", (0,)) == \
        ["chr\\xe9 ", "n\\xe9"]
    assert _shared._import_chrom_lines(b"chrom\tv\nchr\xe9\tn\xe9\nchr1\t1\n") == \
        b"chrom\tv\nchr\\xe9 \tn\xe9\nchr1\t1\n"
