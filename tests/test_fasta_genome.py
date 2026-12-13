"""gsetroot on a FASTA: the genome is read from the FASTA through its .fai, with no tracks."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _shared

SEED = 60427


@pytest.fixture
def fasta(tmp_path):
    """The example genome written as a FASTA (60 bases a line, as the case is stored) and its .fai."""
    pm.gdb_init_examples()
    chroms = pm.gintervals_all()
    seqs = pm.gseq_extract(chroms)
    fa, fai, off = tmp_path / "g.fa", [], 0
    with open(fa, "w") as f:
        for name, s in zip(chroms["chrom"], seqs, strict=True):
            head = f">{name} a description\n"
            f.write(head)
            off += len(head)
            fai.append(f"{name}\t{len(s)}\t{off}\t60\t61\n")
            body = "".join(s[i:i + 60] + "\n" for i in range(0, len(s), 60))
            f.write(body)
            off += len(body)
    (tmp_path / "g.fa.fai").write_text("".join(fai))
    yield fa
    pm.gdb_init_examples()


def _random_intervals(chroms, n, width):
    rng = np.random.default_rng(SEED)
    c = rng.integers(0, len(chroms), n)
    size = chroms["end"].to_numpy()[c]
    s = (rng.random(n) * (size - width)).astype(np.int64)
    w = rng.integers(0, width + 1, n)
    iv = pd.DataFrame({"chrom": chroms["chrom"].to_numpy()[c], "start": s, "end": s + w})
    iv["strand"] = rng.choice([1, -1], n)
    return iv


def test_sequence_functions_read_the_fasta(fasta):
    chroms = pm.gintervals_all()
    iv = _random_intervals(chroms, 300, 500)
    iv.loc[0, ["chrom", "start", "end"]] = ["chr1", 0, 61]                                 # line edges
    iv.loc[1, ["chrom", "start", "end"]] = ["chr1", chroms["end"][0] - 7, chroms["end"][0]]  # chromosome end
    want = pm.gseq_extract(iv)
    windows = pm.gintervals(["chr1", "chr2"], [100, 2000], [300, 2200])
    want_hot = pm.gseq_onehot(windows)
    pm.gvtrack_create("k", None, "kmer.count", kmer="ACG", extend=True, strand=0)
    want_k = pm.gextract("k", windows, iterator=50)
    torch = pytest.importorskip("torch")
    ed = pm.gseq_edit_implant(0, 120, "ACGT")
    want_gpu = pm.gseq_extract_edited(windows, ed, device="cpu")

    pm.gsetroot(str(fasta))
    assert pm.gintervals_all()[["chrom", "start", "end"]].equals(chroms[["chrom", "start", "end"]])
    assert pm.gseq_extract(iv) == want
    assert np.array_equal(pm.gseq_onehot(windows), want_hot)
    pm.gvtrack_create("k", None, "kmer.count", kmer="ACG", extend=True, strand=0)
    pd.testing.assert_frame_equal(pm.gextract("k", windows, iterator=50), want_k)
    assert torch.equal(pm.gseq_extract_edited(windows, ed, device="cpu"), want_gpu)


def test_no_writes(fasta):
    iv = pm.gintervals(["chr1"], [0], [5000])
    pm.gsetroot(str(fasta))
    assert not pm.gtrack_ls()
    with pytest.raises(ValueError, match="no tracks directory"):
        pm.gtrack_create("t", "", "1", iterator=100)
    with pytest.raises(ValueError, match="no tracks directory"):
        pm.gintervals_save(iv, "s")
    with pytest.raises(ValueError, match="no tracks directory"):
        pm.gdir_create("d")
    pm.gdb_init_examples()
    assert _shared._FASTA is None


def test_fasta_errors(tmp_path, fasta):
    (tmp_path / "x.fa").write_text(">a\nACGT\n")
    with pytest.raises(FileNotFoundError, match="samtools faidx"):
        pm.gsetroot(str(tmp_path / "x.fa"))
    (tmp_path / "x.fa.gz").write_bytes(b"")
    with pytest.raises(ValueError, match="compressed"):
        pm.gsetroot(str(tmp_path / "x.fa.gz"))
    with pytest.raises(ValueError, match="subdir"):
        pm.gsetroot(str(fasta), subdir="a")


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


def test_one_base_a_line(tmp_path):
    torch = pytest.importorskip("torch")
    fa = _write_fasta(tmp_path / "w1.fa", [("chr1", "ACGTTGCA"), ("chr2", "GGCA")], width=1)
    pm.gsetroot(str(fa))
    try:
        iv = pm.gintervals(["chr1", "chr2"], [0, 0], [4, 4])
        assert pm.gseq_extract(iv) == ["ACGT", "GGCA"]
        x = pm.gseq_extract_edited(iv, device="cpu")
        assert torch.equal(x, torch.tensor([[0, 1, 2, 3], [2, 2, 1, 0]], dtype=torch.uint8))
    finally:
        pm.gdb_init_examples()


def test_device_chromosome_names_as_the_database(tmp_path):
    """The device functions accept the names the database accepts: the chr alias, and M, MT and
    chrM for the mitochondrial contig; no chr alias when there are more than 1000 contigs."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(SEED)
    seq = "".join(rng.choice(list("ACGT"), 100))
    fa = _write_fasta(tmp_path / "m.fa", [("chr1", seq), ("chrM", seq[::-1])])
    pm.gsetroot(str(fa))
    try:
        want = pm.gseq_extract_edited(pm.gintervals("chrM", 0, 20), device="cpu")
        for name in ("M", "MT", "chrM"):
            iv = pd.DataFrame({"chrom": [name], "start": [0], "end": [20]})
            assert torch.equal(pm.gseq_extract_edited(iv, device="cpu"), want)
            masked = pm.gseq_extract_edited(pm.gintervals("chrM", 0, 20), device="cpu",
                                            mask=pd.DataFrame({"chrom": [name], "start": [0], "end": [5]}))
            assert (masked[0, :5] == 4).all() and torch.equal(masked[0, 5:], want[0, 5:])
        one = pd.DataFrame({"chrom": ["1"], "start": [0], "end": [20]})
        assert pm.gseq_extract_edited(one, device="cpu").tolist() == [["ACGT".index(c) for c in seq[:20]]]

        many = [(str(i), "ACGT") for i in range(1, 1002)]
        pm.gsetroot(str(_write_fasta(tmp_path / "many.fa", many)))
        five = pd.DataFrame({"chrom": ["5"], "start": [0], "end": [4]})
        assert pm.gseq_extract_edited(five, device="cpu").tolist() == [[0, 1, 2, 3]]
        with pytest.raises(_shared._pymisha.error, match="does not exist"):
            pm.gseq_extract(five.assign(chrom="chr5"))
        with pytest.raises(ValueError, match="not in the genome"):
            pm.gseq_extract_edited(five.assign(chrom="chr5"), device="cpu")
    finally:
        pm.gdb_init_examples()


def test_index_next_to_a_link(tmp_path):
    """A FASTA given through a link: its .fai next to the link, or next to the file it points to."""
    (tmp_path / "dir").mkdir()
    real = _write_fasta(tmp_path / "dir" / "real.fa", [("chr1", "ACGTACGT")])
    link = tmp_path / "link.fa"
    link.symlink_to(real)
    try:
        pm.gsetroot(str(link))          # the index next to the target
        assert pm.gseq_extract(pm.gintervals("chr1", 0, 4)) == ["ACGT"]
        (tmp_path / "link.fa.fai").write_text((tmp_path / "dir" / "real.fa.fai").read_text())
        (tmp_path / "dir" / "real.fa.fai").unlink()
        pm.gsetroot(str(link))          # the index next to the link
        assert pm.gseq_extract(pm.gintervals("chr1", 2, 6)) == ["GTAC"]
        (tmp_path / "link.fa.fai").unlink()
        with pytest.raises(FileNotFoundError, match="samtools faidx"):
            pm.gsetroot(str(link))
    finally:
        pm.gdb_init_examples()
