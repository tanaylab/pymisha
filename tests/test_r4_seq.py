"""Regressions from the fourth review: FASTA genomes, sequence functions, GpuWindows and writers."""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared

try:
    import torch
    DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
except ImportError:
    DEVICES = ["cpu"]


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param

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


def _codes(s):
    return ["ACGTN".index(c) for c in s.upper()]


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


# ------------------------------------------------------------------ 1. per-call check of the genome files

@pytest.fixture
def many_contigs(tmp_path):
    """A per-chromosome database of 200 contigs of 100 bp, the current one while the test runs."""
    rng = np.random.default_rng(SEED)
    recs = [(f"ctg{i}", "".join(rng.choice(list("ACGT"), 100))) for i in range(200)]
    fa = _write_fasta(tmp_path / "many.fa", recs)
    pm.gdb_create(str(tmp_path / "many"), str(fa), db_format="per-chromosome", verbose=False)
    pm.gdb_init(str(tmp_path / "many"))
    yield tmp_path / "many", dict(recs)
    pm.gdb_init(str(TESTDB_ROOT))


def _count_seq_stats(monkeypatch, seq_dir):
    """Counters of os.stat calls on paths under seq_dir and of os.path.realpath calls."""
    n = {"stat": 0, "realpath": 0}
    stat, realpath = os.stat, os.path.realpath
    prefix = str(seq_dir)

    def counting_stat(p, *a, **k):
        if str(p).startswith(prefix):
            n["stat"] += 1
        return stat(p, *a, **k)

    def counting_realpath(p, *a, **k):
        n["realpath"] += 1
        return realpath(p, *a, **k)

    monkeypatch.setattr(os, "stat", counting_stat)
    monkeypatch.setattr(os.path, "realpath", counting_realpath)
    return n


def test_device_call_stats_only_the_files_it_reads(many_contigs, monkeypatch, device):
    pytest.importorskip("torch")
    from pymisha import _gpu

    root, recs = many_contigs
    iv = pd.DataFrame({"chrom": ["ctg5"], "start": [10], "end": [42]})
    pm.gvtrack_create("km", None, "kmer.count", kmer="CG", strand=1)
    pm.gvtrack_create("lc", None, "masked.count")
    assert pm.gseq_extract_edited(iv, device=device)[0].tolist() == _codes(recs["ctg5"][10:42])
    pm.gextract_torch(["km", "lc"], iv, iterator=iv, device=device)

    def no_resolve(*a, **k):
        raise AssertionError("the genome's file list was resolved again")

    monkeypatch.setattr(_gpu, "_seq_files", no_resolve)
    n = _count_seq_stats(monkeypatch, root / "seq")
    for _ in range(3):
        pm.gseq_extract_edited(iv, device=device)
    assert n["stat"] <= 3 * 2 and n["realpath"] == 0
    n["stat"] = 0
    for _ in range(3):
        pm.gextract_torch(["km", "lc"], iv, iterator=iv, device=device)
    assert n["stat"] <= 3 * 2 and n["realpath"] == 0


def test_device_reads_a_rewritten_contig_of_many(many_contigs, device):
    pytest.importorskip("torch")
    root, recs = many_contigs
    iv = pd.DataFrame({"chrom": ["ctg7"], "start": [0], "end": [10]})
    pm.gseq_extract_edited(iv, device=device)
    pm.gvtrack_create("lc", None, "masked.count")
    pm.gextract_torch("lc", iv, iterator=iv, device=device)
    f = root / "seq" / "ctg7.seq"
    st = f.stat()
    f.write_bytes(b"gggggggggg" + f.read_bytes()[10:])
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert pm.gseq_extract_edited(iv, device=device)[0].tolist() == [2] * 10
    assert float(pm.gextract_torch("lc", iv, iterator=iv, device=device)["lc"][0]) == 10
    # a transplant source on a rewritten contig
    f2 = root / "seq" / "ctg9.seq"
    st = f2.stat()
    f2.write_bytes(b"TTTT" + f2.read_bytes()[4:])
    os.utime(f2, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    ed = pm.gseq_edit_transplant(0, 0, 4, pd.DataFrame({"chrom": ["ctg9"], "start": [0], "end": [4]}))
    assert pm.gseq_extract_edited(iv, ed, device=device)[0].tolist()[:4] == [3] * 4
    # a contig file replaced by a rename (the directory changes)
    f3 = root / "seq" / "ctg8.seq"
    tmp = root / "seq" / "tmp.part"
    tmp.write_bytes(b"CCCCC" + f3.read_bytes()[5:])
    os.replace(tmp, f3)
    iv8 = pd.DataFrame({"chrom": ["ctg8"], "start": [0], "end": [5]})
    assert pm.gseq_extract_edited(iv8, device=device)[0].tolist() == [1] * 5


# ------------------------------------------------------------------ 3. .fai lines: gsetroot, CPU and device agree

_FA1 = ">chrA\nACGTACGTAC\n"
_FA2 = ">chrA\nACGTACGTAC\n>chrB\nGGGG\n"
_ROW = "chrA\t10\t6\t10\t11"
# (FASTA, .fai, the bases of each contig or None when gsetroot refuses the index); R reads the
# same files the same way, except "six_columns" (R's strsplit drops the empty last field)
_FAI_CASES = {
    "space_line": (_FA1, _ROW + "\n \n", ["ACGTACGTAC"]),
    "tab_line": (_FA1, _ROW + "\n\t\t\n", ["ACGTACGTAC"]),
    "crlf": (_FA1, _ROW + "\r\n", ["ACGTACGTAC"]),
    "blank_crlf": (_FA1, _ROW + "\n\r\n", ["ACGTACGTAC"]),
    "space_cr_line": (_FA1, _ROW + "\n \r\n", ["ACGTACGTAC"]),
    "lone_cr_end": (_FA1, _ROW + "\r", ["ACGTACGTAC"]),
    "cr_first": (_FA1, "\r\n" + _ROW + "\n", ["ACGTACGTAC"]),
    "empty_lines": (_FA1, _ROW + "\n\n\n", ["ACGTACGTAC"]),
    "no_final_newline": (_FA1, _ROW, ["ACGTACGTAC"]),
    "two_by_lone_cr": (_FA2, _ROW + "\rchrB\t4\t23\t4\t5\n", ["ACGTACGTAC", "GGGG"]),
    "trailing_space": (_FA1, _ROW + " \n", None),
    "six_columns": (_FA1, _ROW + "\t\n", None),
    "vtab_line": (_FA1, _ROW + "\n\v\n", None),
    "formfeed_line": (_FA1, _ROW + "\n\f\n", None),
    "spaces_not_tabs": (_FA1, "chrA 10 6 10 11\n", None),
    "only_blank": (_FA1, " \n\n", None),
}


@pytest.mark.parametrize("case", sorted(_FAI_CASES))
def test_fai_lines_read_alike_by_gsetroot_cpu_and_device(case, tmp_path, restore_db, device):
    torch = pytest.importorskip("torch")
    fa_text, fai_text, want = _FAI_CASES[case]
    fa = tmp_path / "a.fa"
    with open(fa, "w", newline="") as f:
        f.write(fa_text)
    with open(f"{fa}.fai", "w", newline="") as f:
        f.write(fai_text)
    if want is None:
        with pytest.raises(Exception, match="FASTA index"):
            pm.gsetroot(str(fa))
        return
    pm.gsetroot(str(fa))
    names = ["chrA", "chrB"][:len(want)]
    for n, w in zip(names, want, strict=True):
        iv = pm.gintervals(n, 0, len(w))
        assert pm.gseq_extract(iv) == [w]
        assert pm.gseq_extract_edited(iv, device=device)[0].tolist() == _codes(w)
    pm.gvtrack_create("gc_fai", None, "kmer.frac", kmer="G")
    iv = pm.gintervals(names[-1], 0, len(want[-1]))
    cpu = pm.gextract("gc_fai", iv, iterator=iv)["gc_fai"].to_numpy()
    dev = pm.gextract_torch("gc_fai", iv, iterator=iv, device=device)["gc_fai"]
    assert np.allclose(cpu, np.asarray(torch.as_tensor(dev).cpu()))


# ------------------------------------------------------------------ 4. messages name the user's FASTA

def _fasta_genome(tmp_path, records=(("chrA", "ACGT" * 30),)):
    fa = _write_fasta(tmp_path / "user.fa", list(records))
    pm.gsetroot(str(fa))
    return fa


def _device_and_cpu_errors(device, iv):
    errs = []
    with pytest.raises(Exception) as cpu:
        pm.gseq_extract(iv)
    errs.append(str(cpu.value))
    with pytest.raises(Exception) as dev:
        pm.gseq_extract_edited(iv, device=device)
    errs.append(str(dev.value))
    pm.gvtrack_create("lc_msg", None, "masked.count")
    with pytest.raises(Exception) as dev_vt:
        pm.gextract_torch("lc_msg", iv, iterator=iv, device=device)
    errs.append(str(dev_vt.value))
    return errs


def test_stale_index_errors_name_the_users_files(tmp_path, restore_db, device):
    pytest.importorskip("torch")
    fa = _fasta_genome(tmp_path)
    fa.write_text(">chrA\nACGT\n")     # the index now runs past the end of the file
    for e in _device_and_cpu_errors(device, pm.gintervals("chrA", 0, 10)):
        assert f"{fa}.fai" in e, e
        assert "pymisha-fasta-" not in e, e


def test_moved_fasta_errors_name_the_users_fasta(tmp_path, restore_db, device):
    pytest.importorskip("torch")
    fa = _fasta_genome(tmp_path)
    fa.rename(tmp_path / "moved.fa")
    for e in _device_and_cpu_errors(device, pm.gintervals("chrA", 0, 10)):
        assert str(fa) in e and "pymisha-fasta-" not in e, e


def test_line_width_error_names_the_users_files(tmp_path, restore_db, device):
    pytest.importorskip("torch")
    fa = tmp_path / "w.fa"
    fa.write_text(">chrA\nACGTACGTAC\nACGTACGTAC\nACG\n")
    (tmp_path / "w.fa.fai").write_text("chrA\t23\t6\t12\t13\n")
    pm.gsetroot(str(fa))
    for e in _device_and_cpu_errors(device, pm.gintervals("chrA", 0, 23)):
        assert str(fa) in e and "pymisha-fasta-" not in e, e


def test_device_names_a_contig_missing_from_a_rewritten_fasta(tmp_path, restore_db, device):
    pytest.importorskip("torch")
    fa = _fasta_genome(tmp_path)
    _write_fasta(fa, [("q", "ACGT" * 30)])
    st = os.stat(fa)
    os.utime(fa, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    errs = _device_and_cpu_errors(device, pm.gintervals("chrA", 0, 10))
    for e in errs:
        assert "Chromosome chrA is not in the FASTA index" in e, e


def test_gsetroot_refuses_a_fasta_path_with_a_line_break(tmp_path, restore_db):
    for brk in ("\n", "\r"):
        d = tmp_path / f"a{brk}b"
        d.mkdir()
        fa = _write_fasta(d / "g.fa", [("chrA", "ACGT" * 5)])
        root = _shared._GROOT
        with pytest.raises(ValueError, match="line break"):
            pm.gsetroot(str(fa))
        assert root == _shared._GROOT


# ------------------------------------------------------------------ 2. GpuWindows and a saved set's strand

def test_gpuwindows_reads_the_strand_of_a_saved_set(db_copy, device):
    torch = pytest.importorskip("torch")
    pm.CONFIG["progress"] = False
    ivs = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [1000, 2000, 500], "end": [1500, 2500, 1000],
                        "strand": [-1, 1, -1]})
    pm.gintervals_save(ivs, "stranded_r4")
    gw = pm.GpuWindows({"d": "dense_track"}, binsize=50, device=device, dtype="float32")
    x_df, y_df = next(gw.batches(ivs, 3, shuffle=False))
    x_set, y_set = next(gw.batches("stranded_r4", 3, shuffle=False))
    assert torch.equal(x_df, x_set)
    assert torch.equal(torch.nan_to_num(y_df, -1), torch.nan_to_num(y_set, -1))
    lut = "ACGT"
    seqs = ["".join(lut[i] if v.sum() else "N" for i, v in zip(r.argmax(0).tolist(), r.T, strict=True)) for r in x_set]
    assert seqs == [s.upper() for s in pm.gseq_extract("stranded_r4")]


# ------------------------------------------------------------------ 5. gsynth mask_copy checked as on the CPU

@pytest.fixture(scope="module")
def gsynth_model():
    pm.gdb_init(str(TESTDB_ROOT))
    pm.gvtrack_create("g_r4", None, "kmer.frac", kmer="G", strand=1)
    return pm.gsynth_train({"expr": "g_r4", "breaks": [0, 0.25, 1.0]}, iterator=200, k=2)


@pytest.mark.parametrize("start,end", [(1100.0, np.inf), (-np.inf, 1200.0), (1100.0, 1e300), (1100.0, np.nan),
                                       (1200, 1100), (1200, 1200), (-5, 1200), (1100, 10**9), (1100.0, 1200.0)])
def test_gsynth_mask_copy_refused_alike_on_cpu_and_device(gsynth_model, start, end, device):
    pytest.importorskip("torch")
    pm.gdb_init(str(TESTDB_ROOT))
    pm.gvtrack_create("g_r4", None, "kmer.frac", kmer="G", strand=1)
    iv = pm.gintervals("chr1", 1000, 1400)
    mc = pd.DataFrame({"chrom": ["chr1"], "start": [start], "end": [end]})
    got = []
    for dev in (None, device):
        try:
            pm.gsynth_sample(gsynth_model, intervals=iv, mask_copy=mc, n_samples=1, seed=SEED, device=dev)
            got.append("ok")
        except Exception as ex:      # noqa: BLE001
            got.append(str(ex))
    assert got[0] == got[1]
    assert (got[0] == "ok") == ((start, end) == (1100.0, 1200.0))


def test_gseq_mask_keeps_an_infinite_end(restore_db, device):
    torch = pytest.importorskip("torch")
    pm.gdb_init(str(TESTDB_ROOT))
    iv = pm.gintervals("chr1", 1000, 1010)
    m = pd.DataFrame({"chrom": ["chr1"], "start": [1005.0], "end": [np.inf]})
    got = pm.gseq_extract_edited(iv, mask=m, device=device)[0].tolist()
    assert got[5:] == [4] * 5
    assert torch.is_tensor(pm.gseq_extract_edited(iv, mask=m, device=device))


# ------------------------------------------------------------------ 6. sets checked before any build or fetch

@pytest.fixture
def no_build(monkeypatch):
    """_build_seq and the asset fetchers raise if reached; returns the calls made."""
    from pymisha.genome import _build_seq, _ucsc

    calls = []

    def build(recipe, groot, **k):
        calls.append(("build", groot))
        raise RuntimeError("reached _build_seq")

    def fetch(*a, **k):
        calls.append(("fetch",))
        raise RuntimeError("reached the asset fetch")

    monkeypatch.setattr(_build_seq, "_build_seq", build)
    monkeypatch.setattr(_ucsc, "_ucsc_fetch_assets", fetch)
    return calls


@pytest.mark.parametrize("sets,bad", [(("genez",), "genez"), (("genes", "rmskk"), "rmskk"), ("c", "c"),
                                      ((1,), "1")])
def test_build_genome_refuses_unknown_sets_before_building(tmp_path, no_build, sets, bad):
    with pytest.raises(ValueError, match=f"unknown.*{bad}"):
        pm.gdb_build_genome("hg38", path=str(tmp_path / "g"), sets=sets)
    with pytest.raises(ValueError, match=f"unknown.*{bad}"):
        pm.gdb_install_intervals(str(tmp_path / "g"), "hg38", sets=sets)
    assert no_build == []


def test_build_genome_takes_a_string_as_one_set(tmp_path, no_build):
    with pytest.raises(RuntimeError, match="reached _build_seq"):
        pm.gdb_build_genome("hg38", path=str(tmp_path / "g"), sets="genes")
    with pytest.raises(RuntimeError, match="reached the asset fetch"):
        pm.gdb_install_intervals(str(TESTDB_ROOT), "hg38", sets="genes")
    pm.gdb_init(str(TESTDB_ROOT))


def test_build_genome_refuses_sets_the_source_never_provides(tmp_path, no_build):
    recipe = {"source": "ncbi", "accession": "GCF_000001405.40"}
    with pytest.raises(ValueError, match=r"does not provide sets \['cgi'\]"):
        pm.gdb_build_genome(recipe, path=str(tmp_path / "g"), sets=("genes", "cgi"))
    with pytest.raises(ValueError, match=r"does not provide sets \['cytoband'\]"):
        pm.gdb_build_genome({"source": "ucsc-hub", "accession": "GCA_000001405.29"}, path=str(tmp_path / "g"),
                            sets=("cytoband",))
    with pytest.raises(ValueError, match=r"does not provide sets \['cgi', 'cytoband'\]"):
        pm.gdb_install_intervals(str(tmp_path / "g"), recipe, sets=("cytoband", "cgi"))
    assert no_build == []


# ------------------------------------------------------------------ 7. writers refuse up front on a FASTA root

def test_writers_refuse_on_a_fasta_root(tmp_path, restore_db):
    fa = _write_fasta(tmp_path / "w.fa", [("chr1", "ACGT" * 50)])
    bed = tmp_path / "x.bedgraph"
    bed.write_text("chr1\t0\t100\t1\n")
    pm.gsetroot(str(fa))
    msg = f"the genome is the FASTA {fa}, which has no tracks directory, so pymisha cannot"
    calls = {
        "gtrack_import_set": lambda: pm.gtrack_import_set("d", str(bed), 10),
        "gtrack_create_pwm_energy": lambda: pm.gtrack_create_pwm_energy("t5", "", "pssm", 1, 0.01, 100),
        "gdb_set_readonly_attrs": lambda: pm.gdb_set_readonly_attrs(["x"]),
        "gdb_set_readonly_attrs(None)": lambda: pm.gdb_set_readonly_attrs(None),
    }
    for name, f in calls.items():
        with pytest.raises(ValueError, match="so pymisha cannot") as e:
            f()
        assert msg in str(e.value), name
    root = Path(_shared._GROOT)
    assert sorted(p.name for p in root.iterdir()) == ["chrom_sizes.txt", "seq", "tracks"]
    assert not any((root / "tracks").iterdir())


def test_install_intervals_refuses_on_a_fasta_genome(tmp_path, restore_db, no_build):
    fa = _write_fasta(tmp_path / "w.fa", [("chr1", "ACGT" * 50)])
    pm.gsetroot(str(fa))
    for groot in (str(_shared._GROOT), str(fa)):
        with pytest.raises(ValueError, match=f"the genome is the FASTA {fa}, .*cannot install interval sets"):
            pm.gdb_install_intervals(groot, "hg38", sets=("genes",))
    assert no_build == []


# ------------------------------------------------------------------ 8. gdb_subset and chrom_aliases.tsv line ends

@pytest.mark.parametrize("src,chroms,want", [
    (b"alias\tcanonical\r\n1\tchr1\r\nchr2_alt\tchr2\r\nX\tchrX\r\nweird\r\n", ["chr1", "chrX"],
     b"alias\tcanonical\n1\tchr1\nX\tchrX\n"),
    (b"alias\tcanonical\r1\tchr1\rX\tchrX", ["chrX"], b"alias\tcanonical\nX\tchrX\n"),
    (b"alias\tcanonical\r\n1\tchr1\r\nweird\r\n", None, None),          # copied whole: bytes unchanged
    (b"alias\tother\r\n1\tchr1\r\n", ["chr1"], None),                    # no canonical column: copied
])
def test_subset_chrom_aliases_line_ends_as_r(db_copy, tmp_path, src, chroms, want):
    (db_copy / "chrom_aliases.tsv").write_bytes(src)
    pm.gdb_init(str(db_copy))
    out = tmp_path / "sub"
    pm.gdb_subset(str(out), tracks=["dense_track"], chroms=chroms, verbose=False)
    assert (out / "chrom_aliases.tsv").read_bytes() == (src if want is None else want)


# ------------------------------------------------------------------ 9. gtrack_writer, gdir_cd and gsetroot

def _wr(w, v=1.5):
    w.write("chr1", np.array([0]), np.array([100]), np.array([v]))


def _val(track):
    return float(pm.gextract(track, pm.gintervals("chr1", 0, 100))[track].iloc[0])


@pytest.fixture(params=[False, True], ids=["per_chrom", "indexed"])
def writer_db(request, db_copy):
    if request.param:
        pm.gdb_convert_to_indexed(force=True)
        pm.gdb_init(str(db_copy))
    pm.gdir_create("wdir")
    yield db_copy, request.param
    pm.gdb_init(str(db_copy))


def _indexed_ok(db, rel, indexed):
    return (db / "tracks" / rel / "track.idx").exists() == indexed


def test_writer_closed_in_another_directory(writer_db):
    db, indexed = writer_db
    pm.gdir_cd("wdir")
    cm = pm.gtrack_writer("w3", 100, attrs={"a": "x"})
    w = cm.__enter__()
    _wr(w)
    pm.gdir_cd("..")
    cm.__exit__(None, None, None)
    assert pm.gtrack_exists("wdir.w3") and not pm.gtrack_exists("w3")
    assert pm.gtrack_attr_get("wdir.w3", "a") == "x"
    assert _val("wdir.w3") == 1.5
    assert _indexed_ok(db, "wdir/w3.track", indexed)


def test_writer_block_with_a_directory_change_leaves_a_namesake_alone(writer_db):
    db, indexed = writer_db
    pm.gtrack_create_dense("w4", "", pm.gintervals("chr1", 0, 100), [9.0], 100, np.nan)
    pm.gtrack_attr_set("w4", "a", "orig")
    pm.gdir_cd("wdir")
    with pm.gtrack_writer("w4", 100, attrs={"a": "y"}) as w:
        _wr(w)
        pm.gdir_cd("..")
    assert pm.gtrack_exists("wdir.w4")
    assert pm.gtrack_attr_get("wdir.w4", "a") == "y" and _val("wdir.w4") == 1.5
    assert pm.gtrack_attr_get("w4", "a") == "orig" and _val("w4") == 9.0
    assert _indexed_ok(db, "wdir/w4.track", indexed)
    # overwrite from another directory replaces wdir.w4, not w4
    pm.gdir_cd("wdir")
    with pm.gtrack_writer("w4", 100, overwrite=True, attrs={"a": "z"}) as w:
        _wr(w, 2.5)
        pm.gdir_cd("..")
    assert pm.gtrack_attr_get("wdir.w4", "a") == "z" and _val("wdir.w4") == 2.5
    assert pm.gtrack_attr_get("w4", "a") == "orig" and _val("w4") == 9.0
    assert _indexed_ok(db, "wdir/w4.track", indexed)


def test_writer_refuses_another_working_database(db_copy, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(TESTDB_ROOT, other, symlinks=True)
    for f in other.rglob(".db.cache*"):
        f.unlink()
    pm.gdb_init(str(db_copy))
    with pm.gtrack_writer("w5", 100) as w:
        pm.gsetroot(str(other))
        with pytest.raises(ValueError, match=f'created in the database {db_copy}.*gsetroot\\("{db_copy}"\\)'):
            _wr(w)
        pm.gsetroot(str(db_copy))
        _wr(w)          # usable again
    assert pm.gtrack_exists("w5") and _val("w5") == 1.5
    with pytest.raises(ValueError, match=f"block ended .*writer's database {db_copy}"), \
            pm.gtrack_writer("w6", 100) as w:
        _wr(w)
        pm.gsetroot(str(other))
    assert not (other / "tracks" / "w6.track").exists()
    assert not (db_copy / "tracks" / "w6.track").exists()
    pm.gsetroot(str(db_copy))
    assert not pm.gtrack_exists("w6")
