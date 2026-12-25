"""Regressions from the third review: FASTA genomes, sequence functions and some writers."""
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared

SEED = 60427


def _write_fasta(path, records, width=60):
    """A FASTA of (name, sequence) records, *width* bases a line, and its .fai."""
    fai, off = [], 0
    with open(path, "w") as f:
        for name, s in records:
            head = f">{name}\n"
            body = "".join(s[i:i + width] + "\n" for i in range(0, len(s), width))
            f.write(head + body)
            fai.append(f"{name}\t{len(s)}\t{off + len(head)}\t{width}\t{width + 1}\n")
            off += len(head) + len(body)
    path.with_name(path.name + ".fai").write_text("".join(fai))
    return path


@pytest.fixture
def db_copy(tmp_path):
    """A copy of the test database, the current one while the test runs."""
    dst = tmp_path / "db"
    shutil.copytree(TESTDB_ROOT, dst, symlinks=True)
    for f in dst.rglob(".db.cache*"):
        f.unlink()
    pm.gdb_init(str(dst))
    yield dst
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture
def restore_db():
    yield
    pm.gdb_init(str(TESTDB_ROOT))


# ------------------------------------------------------------------ 1. FASTA beside a database

def test_database_with_a_fasta_in_seq_reads_its_own_files(db_copy, tmp_path):
    iv = pm.gintervals(["chr1", "chr2"], [1000, 0], [1100, 50])
    want = pm.gseq_extract(iv)
    pm.gvtrack_create("gc", None, "kmer.frac", kmer="G")
    want_gc = pm.gextract("gc", iv, iterator=50)
    _write_fasta(db_copy / "seq" / "genome.fa", [("chr1", "A" * 5000), ("chr2", "C" * 5000)])
    pm.gdb_init(str(db_copy))
    assert _shared._FASTA is None
    assert pm.gseq_extract(iv) == want
    pm.gvtrack_create("gc", None, "kmer.frac", kmer="G")
    pd.testing.assert_frame_equal(pm.gextract("gc", iv, iterator=50), want_gc)
    out = tmp_path / "out.fa"
    pm.gdb_export_fasta(str(out))
    assert out.read_text().startswith(">chr1\n")
    linked = pm.gdb_create_linked(str(tmp_path / "linked"), parent=str(db_copy))
    assert linked
    pm.gdb_convert_to_indexed()
    assert (db_copy / "seq" / "genome.idx").exists()
    pm.gdb_init(str(db_copy))
    assert pm.gseq_extract(iv) == want


def test_database_with_a_fasta_in_seq_device(db_copy):
    torch = pytest.importorskip("torch")
    iv = pm.gintervals(["chr1"], [1000], [1032])
    want = torch.tensor([["ACGTN".index(c) for c in pm.gseq_extract(iv)[0].upper()]], dtype=torch.uint8)
    _write_fasta(db_copy / "seq" / "genome.fa", [("chr1", "A" * 5000), ("chr2", "C" * 5000)])
    pm.gdb_init(str(db_copy))
    assert torch.equal(pm.gseq_extract_edited(iv, device="cpu"), want)


# ------------------------------------------------------------------ 2. .fai checks

@pytest.mark.parametrize("row, why", [
    ("chrA\t10\t6\t0\t0", "line bases must be positive"),
    ("chrA\t10\t6", "5 tab-separated columns"),
    ("chrA\t10\t6\t10\t11\textra", "5 tab-separated columns"),
    ("chrA\tten\t6\t10\t11", "integers"),
    ("chrA\t-1\t6\t10\t11", "must not be negative"),
    ("chrA\t10\t-6\t10\t11", "must not be negative"),
    ("chrA\t10\t6\t10\t9", "plus 0, 1 or 2"),
    ("chrA\t10\t6\t10\t14", "plus 0, 1 or 2"),
    ("chrA\t10\t100\t10\t11", "runs past the end"),
    ("chrA\t10\t6\t10\t11\nchrA\t10\t6\t10\t11", "more than once"),
])
def test_bad_fai_is_refused_at_open(tmp_path, restore_db, row, why):
    fa = tmp_path / "a.fa"
    fa.write_text(">chrA\nACGTACGTAC\n")
    (tmp_path / "a.fa.fai").write_text(row + "\n")
    before = _shared._GROOT
    with pytest.raises(pm.error, match=rf"a\.fa\.fai, contig chrA: .*{why}"):
        pm.gsetroot(str(fa))
    assert before == _shared._GROOT


def test_zero_length_record(tmp_path, restore_db):
    fa = tmp_path / "e.fa"
    fa.write_text(">chrA\nACGTACGTAC\n>chrE\n>chrB\nACGT\n")
    (tmp_path / "e.fa.fai").write_text("chrA\t10\t6\t10\t11\nchrE\t0\t23\t0\t0\nchrB\t4\t29\t4\t5\n")
    pm.gsetroot(str(fa))
    assert pm.gintervals_all()["end"].tolist() == [10, 0, 4]
    iv = pm.gintervals(["chrA", "chrB"], [0, 0], [4, 4])
    assert pm.gseq_extract(iv) == ["ACGT", "ACGT"]
    pytest.importorskip("torch")
    x = pm.gseq_extract_edited(iv, device="cpu")
    assert x.tolist() == [[0, 1, 2, 3], [0, 1, 2, 3]]


# ------------------------------------------------------------------ 3. stale .fai

def test_stale_fai_line_width(tmp_path, restore_db):
    seq = "".join(np.random.default_rng(SEED).choice(list("ACGT"), 300))
    fa = _write_fasta(tmp_path / "s.fa", [("chr1", seq), ("chr2", seq[::-1])], width=60)
    fai = (tmp_path / "s.fa.fai").read_text()
    pm.gsetroot(str(fa))
    _write_fasta(fa, [("chr1", seq), ("chr2", seq[::-1])], width=50)
    (tmp_path / "s.fa.fai").write_text(fai)      # the index of the 60-base file kept
    pm.gsetroot(str(fa))
    with pytest.raises(pm.error, match="does not match"):
        pm.gseq_extract(pm.gintervals("chr2", 0, 200))
    pytest.importorskip("torch")
    with pytest.raises(pm.error, match="does not match"):
        pm.gseq_extract_edited(pm.gintervals("chr2", 0, 200), device="cpu")


def test_device_short_read(tmp_path, restore_db):
    pytest.importorskip("torch")
    fa = _write_fasta(tmp_path / "t.fa", [("chr1", "ACGT" * 30)])
    pm.gsetroot(str(fa))
    fa.write_text(fa.read_text()[:50])          # cut after the root was opened
    with pytest.raises(pm.error, match="runs past the end"):
        pm.gseq_extract(pm.gintervals("chr1", 0, 120))
    with pytest.raises(pm.error, match="runs past the end"):
        pm.gseq_extract_edited(pm.gintervals("chr1", 0, 120), device="cpu")


# ------------------------------------------------------------------ 4. compressed FASTA

@pytest.mark.parametrize("name", ["bgz.fa", "x.FA.GZ"])
def test_gzip_fasta_refused(tmp_path, restore_db, name):
    import gzip

    plain = _write_fasta(tmp_path / "p.fa", [("chr1", "ACGT" * 30)])
    fa = tmp_path / name
    fa.write_bytes(gzip.compress(plain.read_bytes()))
    shutil.copy(tmp_path / "p.fa.fai", f"{fa}.fai")
    with pytest.raises(ValueError, match="compressed"):
        pm.gsetroot(str(fa))


# ------------------------------------------------------------------ 7. forked child

def test_forked_child_leaves_the_fasta_root(tmp_path, restore_db):
    fa = _write_fasta(tmp_path / "f.fa", [("chr1", "ACGT" * 30)])
    pm.gsetroot(str(fa))
    root = _shared._GROOT
    import subprocess
    code = (
        "import os, sys, pymisha as pm\n"
        f"pm.gsetroot({str(fa)!r})\n"
        "from pymisha import _shared\n"
        "root = _shared._GROOT\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    sys.exit(0)\n"
        "os.waitpid(pid, 0)\n"
        "print(os.path.exists(root), pm.gseq_extract(pm.gintervals('chr1', 0, 4))[0])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, check=True)
    assert out.stdout.split() == ["True", "ACGT"]
    assert os.path.exists(root)


# ------------------------------------------------------------------ 8. writes on a FASTA root

def test_more_writes_refused_on_a_fasta(tmp_path, restore_db):
    fa = _write_fasta(tmp_path / "w.fa", [("chr1", "ACGT" * 30), ("chr2", "GGCC" * 10)])
    pm.gsetroot(str(fa))
    msg = "the genome is the FASTA"
    with pytest.raises(ValueError, match=msg):
        pm.gtrack_create_dirs("a.b.c")
    with pytest.raises(ValueError, match=msg):
        pm.gdb_convert_to_indexed()
    with pytest.raises(ValueError, match=msg):
        pm.gdb_subset(str(tmp_path / "sub"), verbose=False)
    root = _shared._GROOT
    with pytest.raises(ValueError, match=msg):
        pm.gdb_install_gc_track(root)
    with pytest.raises(ValueError, match=msg):
        pm.gdb_install_gc_track(str(fa))
    pm.gsetroot(str(fa))
    genes = tmp_path / "genes.txt"
    genes.write_text("g1\tchr1\t+\t10\t100\t20\t90\t2\t10,50,\t30,100,\tP1\tuc1\n")
    got = pm.gintervals_import_genes(str(genes))
    assert got["exons"]["end"].tolist() == [30, 100]


# ------------------------------------------------------------------ 5. genome rewritten in place

def _codes(s):
    return ["ACGTN".index(c) for c in s.upper()]


def test_device_reads_a_rewritten_fasta_again(tmp_path, restore_db):
    pytest.importorskip("torch")
    seq = "".join(np.random.default_rng(SEED).choice(list("ACGT"), 200))
    fa = _write_fasta(tmp_path / "r.fa", [("chr1", seq)])
    pm.gsetroot(str(fa))
    iv = pm.gintervals("chr1", 10, 20)
    assert pm.gseq_extract_edited(iv, device="cpu")[0].tolist() == _codes(seq[10:20])
    pm.gvtrack_create("m", None, "masked.count")
    pm.gextract_torch("m", iv, iterator=iv, device="cpu")
    new = seq[:10] + "aaaaaaaaaa" + seq[20:]
    st = os.stat(fa)
    _write_fasta(fa, [("chr1", new)])
    os.utime(fa, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert pm.gseq_extract(iv) == ["aaaaaaaaaa"]
    assert pm.gseq_extract_edited(iv, device="cpu")[0].tolist() == _codes(new[10:20])
    got = pm.gextract_torch("m", iv, iterator=iv, device="cpu")
    assert float(got["m"][0]) == 10


def test_device_reads_rewritten_database_sequence_again(db_copy):
    pytest.importorskip("torch")
    iv = pm.gintervals("chr1", 10, 20)
    pm.gseq_extract_edited(iv, device="cpu")
    f = db_copy / "seq" / "chr1.seq"
    b = bytearray(f.read_bytes())
    b[10:20] = b"GGGGGGGGGG"
    st = f.stat()
    f.write_bytes(bytes(b))
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert pm.gseq_extract_edited(iv, device="cpu")[0].tolist() == [2] * 10


# ------------------------------------------------------------------ 6. GpuWindows and strand

def test_gpuwindows_minus_strand(restore_db):
    torch = pytest.importorskip("torch")
    pm.gdb_init(str(TESTDB_ROOT))
    pm.gvtrack_create("vt_r3_dense", "dense_track", "avg")
    targets = {"a": "dense_track", "b": "2 * vt_r3_dense + 1"}
    w = pm.GpuWindows(targets, binsize=32, device="cpu", dtype="float32")
    iv = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2", "chr1"], "start": [1024, 3200, 640, 6400],
                       "end": [1152, 3328, 768, 6528]})
    plus, minus = iv.assign(strand=1), iv.assign(strand=-1)
    mixed = iv.assign(strand=[1, -1, -1, 1])
    lut = "ACGT"

    def seqs(x):
        return ["".join(lut[i] if v.sum() else "N" for i, v in zip(r.argmax(0).tolist(), r.T, strict=True))
                for r in x]

    x, y = next(w.batches(mixed, 4, shuffle=False))
    assert seqs(x) == [s.upper() for s in pm.gseq_extract(mixed)]
    want = pm.gextract(list(targets.values()), iv, iterator=32)
    for j in range(4):
        rows = want[want["intervalID"] == j + 1]
        vals = rows[list(targets.values())].to_numpy().T
        if mixed["strand"][j] == -1:
            vals = vals[:, ::-1]
        np.testing.assert_allclose(y[j].numpy(), vals, rtol=1e-6)

    # with rc draws and strand pairs: a minus window is its plus window reverse complemented
    for kw in ({"rc": True}, {"rc": True, "strand_pairs": [("a", "b")], "crop": 1}, {"strand_pairs": [("a", "b")]}):
        xp, yp = next(w.batches(plus, 4, shuffle=False, **kw))
        xm, ym = next(w.batches(minus, 4, shuffle=False, **kw))
        assert torch.equal(xm, xp.flip(1).flip(2))
        pairs = kw.get("strand_pairs")
        assert torch.equal(ym, (yp.flip(1) if pairs else yp).flip(2))


# ------------------------------------------------------------------ 9. mask rows with NaN or inf

def _mask_readers():
    """Each mask reader as f(windows, mask) -> the windows' sequences as uppercase strings."""
    torch = pytest.importorskip("torch")

    def onehot(iv, m):
        x = pm.gseq_onehot(iv, mask=m)
        return ["".join("ACGT"[c.argmax()] if c.sum() else "N" for c in r.T) for r in x]

    def edited(iv, m):
        return ["".join("ACGTN"[v] for v in r) for r in pm.gseq_extract_edited(iv, mask=m, device="cpu").tolist()]

    def windows(iv, m):
        x, _ = next(pm.GpuWindows(None, binsize=16, device="cpu").batches(iv, len(iv), shuffle=False, mask=m))
        return ["".join("ACGT"[c.argmax()] if c.sum() else "N" for c in r.T) for r in x.to(torch.float32)]

    def ism(iv, m):     # the bases that get A, C and G (T, and N or masked) read as N
        ed = pm.gseq_edit_ism(iv, mask=m)
        alts = ed.groupby(["window", "start"])["seq"].apply("".join)
        ref = {"CGT": "A", "AGT": "C", "ACT": "G", "ACG": "T"}
        return ["".join(ref[alts[(w, p)]] if alts[(w, p)] != "ACG" else "N"
                        for p in range(s, e)) for w, (s, e) in enumerate(zip(iv["start"], iv["end"], strict=True))]

    return {"extract": lambda iv, m: [s.upper() for s in pm.gseq_extract(iv, mask=m)],
            "onehot": onehot, "edited": edited, "windows": windows, "ism": ism}


@pytest.mark.parametrize("reader", ["extract", "onehot", "edited", "windows", "ism"])
def test_mask_nan_and_inf_rows(reader):
    f = _mask_readers()[reader]
    iv = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [1024, 0], "end": [1056, 32]})
    plain = f(iv, None)
    assert reader == "ism" or "N" not in "".join(plain)
    for col in ("start", "end"):
        m = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0.0, 1030.0], "end": [10.0, 1040.0]})
        m.loc[1, col] = np.nan
        with pytest.raises(ValueError, match=f"NaN {col}"):
            f(iv, m)
    m = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [1040.0, -np.inf], "end": [np.inf, 8.0]})
    got = f(iv, m)
    assert got == [plain[0][:16] + "N" * 16, "N" * 8 + plain[1][8:]]
    m = pd.DataFrame({"chrom": ["chr1"], "start": [1050.0], "end": [1030.0]})       # start > end: ignored
    assert f(iv, m) == plain



# ------------------------------------------------------------------ 10. gtrack_array_create as R

# The files R's gtrack.array.create writes for _array_input() on the test database, per-chromosome
# and indexed (R misha 5.22.1)
_R_ARRAY_FILES = {
    "chr1": (
        "f8ffffff2800000000000000030000000000404000000000cdcccc3d010000000000807f020000000100000000000000"
        "6400000000000000c8000000000000000c00000000000000"
    ),
    "chr2": (
        "f8ffffff3400000000000000020000000000e040010000000000004102000000020000000000c03f00000000000080bf"
        "0200000002000000000000000a0000000000000014000000000000000c00000000000000f40100000000000058020000"
        "000000002000000000000000"
    ),
    "chrX": (
        "f8ffffff2800000000000000030000000000884000000000caf249710100000000000040020000000100000000000000"
        "000000000000000032000000000000000c00000000000000"
    ),
    "track.idx": (
        "4d4953484154445801000000020000000300000001000000000000000aa4713f72286cf1000000000000000000000000"
        "4800000000000000000000000100000048000000000000006c000000000000000000000002000000b400000000000000"
        "480000000000000000000000"
    ),
    "track.dat": (
        "f8ffffff2800000000000000030000000000404000000000cdcccc3d010000000000807f020000000100000000000000"
        "6400000000000000c8000000000000000c00000000000000f8ffffff3400000000000000020000000000e04001000000"
        "0000004102000000020000000000c03f00000000000080bf0200000002000000000000000a0000000000000014000000"
        "000000000c00000000000000f40100000000000058020000000000002000000000000000f8ffffff2800000000000000"
        "030000000000884000000000caf249710100000000000040020000000100000000000000000000000000000032000000"
        "000000000c00000000000000"
    ),
}


def _array_input():
    iv = pd.DataFrame({"chrom": ["chr2", "chr1", "chr1", "chrX", "chr2"], "start": [500, 3000, 100, 0, 10],
                       "end": [600, 3100, 200, 50, 20]})
    v = np.array([[1.5, np.nan, 3, 4.25, np.nan], [np.nan, np.nan, 0.1, 1e30, 7], [-1, np.nan, np.inf, 2, 8]]).T
    return iv, v


@pytest.mark.parametrize("indexed", [False, True])
def test_gtrack_array_create_writes_what_r_writes(db_copy, indexed):
    if indexed:
        pm.gdb_convert_to_indexed()
        pm.gdb_init(str(db_copy))
    iv, v = _array_input()
    pm.gtrack_array_create("arr_r3", "", iv, v, ["a", "b", "c"])
    d = db_copy / "tracks" / "arr_r3.track"
    names = ["track.idx", "track.dat"] if indexed else ["chr1", "chr2", "chrX"]
    assert sorted(p.name for p in d.iterdir() if p.suffix != ".lock") == sorted([".attributes", ".colnames", *names])
    for n in names:
        assert (d / n).read_bytes().hex() == _R_ARRAY_FILES[n], n
    got = pm.gtrack_array_extract("arr_r3")
    assert len(got) == 4          # the interval with only NaN values is not stored
    assert pm.gtrack_array_get_colnames("arr_r3") == ["a", "b", "c"]


def test_gtrack_array_create_refuses_overlaps(db_copy):
    with pytest.raises(ValueError, match=r"Intervals \(chr1, 0, 100\) and \(chr1, 50, 300\) overlap"):
        pm.gtrack_array_create("arr_ov", "", pm.gintervals("chr1", [50, 0], [300, 100]),
                               np.array([[1.0], [2.0]]), ["x"])
    assert not pm.gtrack_exists("arr_ov")


# ------------------------------------------------------------------ 11. gdb_subset keeps what it needs

def test_gdb_subset_indexed_array_aliases_pssms(db_copy, tmp_path):
    pm.gdb_convert_to_indexed()
    pm.gdb_init(str(db_copy))
    iv, v = _array_input()
    pm.gtrack_array_create("arr_sub", "", iv, v, ["a", "b", "c"])
    (db_copy / "chrom_aliases.tsv").write_text("canonical\talias\tsource\nchr1\tfoo\tmanual\nchr2\tbar\tmanual\n")
    out = tmp_path / "sub"
    pm.gdb_subset(str(out), tracks="arr_sub", chroms=["chr1", "chrX"], verbose=False)
    assert (out / "tracks" / "arr_sub.track" / ".colnames").exists()
    assert (out / "chrom_aliases.tsv").read_text() == "canonical\talias\tsource\nchr1\tfoo\tmanual\n"
    assert sorted(p.name for p in (out / "pssms").iterdir()) == sorted(p.name for p in (db_copy / "pssms").iterdir())
    want = pm.gtrack_array_extract("arr_sub", intervals=pm.gintervals(["chr1", "chrX"]))
    pm.gdb_init(str(out))
    assert pm.gtrack_array_get_colnames("arr_sub") == ["a", "b", "c"]
    got = pm.gtrack_array_extract("arr_sub", intervals=pm.gintervals(["chr1", "chrX"]))
    pd.testing.assert_frame_equal(got, want)
    pm.gdb_init(str(db_copy))
    pm.gdb_subset(str(tmp_path / "all"), tracks="arr_sub", verbose=False)
    assert (tmp_path / "all" / "chrom_aliases.tsv").read_text() == (db_copy / "chrom_aliases.tsv").read_text()


# ------------------------------------------------------------------ 12. gtrack_writer and start > end

def test_gtrack_writer_refuses_start_after_end(db_copy):
    with pm.gtrack_writer("w_r3", binsize=10) as w:
        with pytest.raises(ValueError, match=r"Interval \(chr1, 50, 40\): start coordinate must be lesser"):
            w.write("chr1", np.array([0, 50]), np.array([10, 40]), np.array([1.0, 2.0]))
        w.write("chr1", np.array([0, 20]), np.array([10, 20]), np.array([1.0, 2.0]))   # zero-length: dropped
    got = pm.gextract("w_r3", pm.gintervals("chr1", 0, 30), iterator=10)["w_r3"].tolist()
    assert got[0] == 1.0 and np.isnan(got[1:]).all()


# ------------------------------------------------------------------ 13. gdb_build_genome checks first

@pytest.mark.parametrize("kw, err", [
    ({"naming": "tgbd"}, "naming must be"),
    ({"naming": "tgdb", "prefix": "x."}, "fixes the set names"),
    ({"prefix": "1bad."}, "Invalid interval set name"),
    ({"gene_sets": {"tss": "has space"}}, "Invalid interval set name"),
    ({"sets": ("genes", "blacklist"), "blacklist": "/nonexistent/bl.bed"}, "blacklist file does not exist"),
])
def test_gdb_build_genome_checks_options_before_the_build(monkeypatch, tmp_path, kw, err):
    from pymisha.genome import _build_seq

    def no_build(*args, **kwargs):
        raise AssertionError("the genome was built before the options were checked")

    monkeypatch.setattr(_build_seq, "_build_seq", no_build)
    kw = {"sets": ("genes",), **kw}
    with pytest.raises((ValueError, FileNotFoundError), match=err):
        pm.gdb_build_genome("hg38", path=str(tmp_path / "g"), **kw)
