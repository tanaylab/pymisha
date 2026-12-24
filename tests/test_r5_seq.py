"""Regressions from the fifth review: FASTA genomes, the genome on a device and genome installs."""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _potts_oracle import potts_ref_model

import pymisha as pm
from pymisha import _shared

SEED = 60427
torch = pytest.importorskip("torch")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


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


def _rnd(rng, n):
    return "".join(rng.choice(list("ACGT"), n))


def _dec(x):
    return ["".join("ACGTN"[i] for i in r) for r in torch.as_tensor(x).cpu().tolist()]


def _iv(chrom, start, end):
    return pd.DataFrame({"chrom": [chrom], "start": [start], "end": [end]})


def _outcome(f):
    try:
        return ("ok", f())
    except Exception as ex:  # noqa: BLE001 - the outcome is compared
        return ("err", str(ex))


@pytest.fixture
def db_copy(tmp_path):
    """A copy of the test database, the current one while the test runs."""
    dst = tmp_path / "db"
    shutil.copytree(TESTDB_ROOT, dst, symlinks=True)
    for f in dst.rglob(".db.cache*"):
        f.unlink()
    pm.gdb_init(str(dst))
    yield dst
    pm.gpu_clear()
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture
def restore_db():
    yield
    pm.gpu_clear()
    pm.gdb_init(str(TESTDB_ROOT))


# ------------------------------------------------------------------ 1. sets=None and partial set names

@pytest.fixture
def no_build(monkeypatch):
    """_build_seq and the asset fetchers record their calls and raise if reached; the blacklist, which
    is read before them, is not downloaded."""
    from pymisha.genome import _build_seq, _http, _ucsc

    calls = []

    def build(recipe, groot, **k):
        calls.append(("build", groot))
        raise RuntimeError("reached _build_seq")

    def fetch(recipe, sets, **k):
        calls.append(("fetch", tuple(sets)))
        raise RuntimeError("reached the asset fetch")

    monkeypatch.setattr(_build_seq, "_build_seq", build)
    monkeypatch.setattr(_ucsc, "_ucsc_fetch_assets", fetch)
    monkeypatch.setattr(_http, "_open_url", lambda url, **k: b"chr1\t10\t20\n")
    return calls


@pytest.mark.parametrize("sets", [None, (), []])
def test_no_sets_builds_and_installs_nothing(tmp_path, no_build, sets, restore_db):
    with pytest.raises(RuntimeError, match="reached _build_seq"):
        pm.gdb_build_genome("hg38", path=str(tmp_path / "g"), sets=sets)
    assert no_build == [("build", str(tmp_path / "g"))]
    if sets is None:
        assert pm.gdb_install_intervals(str(TESTDB_ROOT), "hg38", sets=sets) == \
            {"installed": {}, "skipped": [], "failed": []}
    else:   # as R's match.arg, which refuses character(0)
        with pytest.raises(ValueError, match="at least one"):
            pm.gdb_install_intervals(str(TESTDB_ROOT), "hg38", sets=sets)
        assert no_build == [("build", str(tmp_path / "g"))]


@pytest.mark.parametrize("sets,want", [("cyto", ("cytoband",)), (("gen", "rm"), ("genes", "rmsk")),
                                       ("g", ("genes",)), (("cyto", "cytoband"), ("cytoband",)),
                                       (("cg", "black"), ("cgi", "blacklist"))])
def test_sets_take_the_start_of_a_name(tmp_path, no_build, sets, want, restore_db):
    with pytest.raises(RuntimeError, match="reached the asset fetch"):
        pm.gdb_install_intervals(str(TESTDB_ROOT), "hg38", sets=sets)
    assert no_build == [("fetch", want)]


@pytest.mark.parametrize("sets", ["c", ("rmsk", "c"), "", "GENES", "genesx", ("genes", "bogus")])
def test_sets_refuse_an_ambiguous_or_unknown_name(tmp_path, no_build, sets):
    with pytest.raises(ValueError, match="unknown"):
        pm.gdb_build_genome("hg38", path=str(tmp_path / "g"), sets=sets)
    with pytest.raises(ValueError, match="unknown"):
        pm.gdb_install_intervals(str(tmp_path / "g"), "hg38", sets=sets)
    assert no_build == []


# ------------------------------------------------------------------ 7. RepeatMasker class names checked before writing

def _rmsk(rows) -> bytes:
    hdr = ("   SW   perc perc perc  query     position in query           matching       repeat"
           "              position in repeat\n"
           "score   div. del. ins.  sequence  begin    end          (left)   repeat         class/family"
           "    begin  end    (left)  ID\n\n")
    return (hdr + "".join(f"  100  10.0  0.0  0.0  {c} {s} {e} (0) + {n} {cf} 1 100 (0) {i + 1}\n"
                          for i, (c, s, e, n, cf) in enumerate(rows))).encode()


_RMSK_BASE = [("chr1", 101, 400, "L1", "LINE/L1"), ("chr1", 501, 600, "Alu", "SINE/Alu")]


@pytest.mark.parametrize("extra,match", [
    ([("chr1", 1001, 1100, "y", "Line/L2"), ("chr2", 201, 300, "z", "line")],
     r"differ only by case.*LINE, Line, line -> rmsk_line"),
    ([("chr1", 2001, 2100, "w", "Weird-Class/x")], r"RepeatMasker class 'Weird-Class'.*Invalid"),
])
def test_rmsk_refuses_bad_class_names_before_writing(monkeypatch, extra, match):
    from pymisha.genome._install_sets import _install_rmsk

    saved, removed = [], []
    monkeypatch.setattr(pm, "gintervals_save", lambda df, name: saved.append(name))
    with pytest.raises(ValueError, match=match):
        _install_rmsk(_rmsk(_RMSK_BASE + extra), lambda c: c, remove=removed.extend)
    assert saved == [] and removed == []


# ------------------------------------------------------------------ 8. gtrack_writer block ended in another database

def test_writer_block_ended_in_another_database_says_the_track_was_not_created(db_copy, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(TESTDB_ROOT, other, symlinks=True)
    for f in other.rglob(".db.cache*"):
        f.unlink()
    pm.gdb_init(str(db_copy))
    with pytest.raises(ValueError) as ei, pm.gtrack_writer(["w7", "w8"], 100) as w:
        w.write("chr1", [0], [100], np.array([[1.5, 2.5]]))
        pm.gsetroot(str(other))
    msg = str(ei.value)
    assert "tracks w7, w8 were not created" in msg
    assert f"End the block while {db_copy} is the working database" in msg
    assert "before writing to or closing it" not in msg
    pm.gsetroot(str(db_copy))
    assert not pm.gtrack_exists("w7") and not pm.gtrack_exists("w8")


# ------------------------------------------------------------------ 9. gdb_mark_cache_dirty on a FASTA root

def test_mark_cache_dirty_does_nothing_on_a_fasta_root(tmp_path, restore_db):
    import warnings

    fa = _write_fasta(tmp_path / "g.fa", [("chr1", "ACGT" * 30)])
    pm.gsetroot(str(fa))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pm.gdb_mark_cache_dirty() is None
    assert not list(Path(str(_shared._GROOT)).rglob(".db.cache.dirty"))


# ------------------------------------------------------------------ 2. a sequence shorter than its chromosome

def _codes_str(x):
    return _dec(x)[0]


def test_fasta_rewritten_shorter_is_refused_on_the_device(tmp_path, restore_db, device):
    rng = np.random.default_rng(SEED)
    a1, a2 = _rnd(rng, 300), _rnd(rng, 200)
    fa = _write_fasta(tmp_path / "g.fa", [("chr1", a1), ("chr2", a2)])
    pm.gsetroot(str(fa))
    iv = _iv("chr1", 240, 280)
    assert _codes_str(pm.gseq_extract_edited(iv, device=device)) == a1[240:280]
    _write_fasta(fa, [("chr1", _rnd(rng, 250)), ("chr2", a2)])
    msg = rf"The FASTA {fa} is not the one gsetroot opened.*chr1 250 bases, the genome has 300.*call gsetroot again"
    with pytest.raises(pm.error, match=msg):
        pm.gseq_extract(iv)
    with pytest.raises(pm.error, match=msg):
        pm.gseq_extract_edited(iv, device=device)
    pm.gvtrack_create("k5", None, "kmer.count", kmer="A")
    with pytest.raises(pm.error, match=msg):
        pm.gextract_torch("k5", iv, iterator=iv, device=device)


@pytest.fixture(params=["short", "long"])
def resized_seq_db(request, db_copy):
    """chr1.seq of the database copy replaced by 200,000 random bases (lower and upper case, N),
    shorter than chrom_sizes.txt says, or with bases appended past the chromosome's size."""
    p = db_copy / "seq" / "chr1.seq"
    old = p.read_bytes()
    rng = np.random.default_rng(SEED)
    if request.param == "short":
        p.write_bytes(rng.choice(np.frombuffer(b"ACGTacgtN", np.uint8), 200000).astype(np.uint8).tobytes())
        end = 200000
    else:
        p.write_bytes(old + b"ACGT" * 100)
        end = len(old)
    pm.gdb_init(str(db_copy))
    return request.param, end


_POTTS = potts_ref_model(4)
_PSSM = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1]])
_SEQ_VTRACKS = {
    "kc": {"func": "kmer.count", "kmer": "AC"}, "kf": {"func": "kmer.frac", "kmer": "AC"},
    "kc1": {"func": "kmer.count", "kmer": "AC", "strand": 1, "extend": False},
    "mc": {"func": "masked.count"}, "mf": {"func": "masked.frac"},
    "pmax": {"func": "pwm.max", "pssm": _PSSM}, "psum": {"func": "pwm", "pssm": _PSSM},
    "pcnt": {"func": "pwm.count", "pssm": _PSSM, "score_thresh": -3}, "ppos": {"func": "pwm.max.pos", "pssm": _PSSM},
    "pot": {"func": "potts", "params": _POTTS}, "potmax": {"func": "potts.max", "params": _POTTS},
    "potcnt": {"func": "potts.count", "params": dict(_POTTS, score_thresh=-2)},
}


def test_short_or_long_seq_file_reads_the_same_on_cpu_and_device(resized_seq_db, device):
    mode, end = resized_seq_db
    chr2 = pm.gseq_extract(_iv("chr2", 0, 40))[0].upper()
    if mode == "short":
        rows = [(end - 100, end - 40), (end - 30, end + 30), (end, end + 20), (end - 1, end + 5),
                (end + 50, end + 90), (end - 5, end)]
    else:
        rows = [(end - 100, end - 40), (end - 30, end), (end - 1, end)]
    for k, v in _SEQ_VTRACKS.items():
        v = dict(v)
        pm.gvtrack_create(k, None, v.pop("func"), **v)
    for s, e in rows:
        iv = _iv("chr1", s, e)
        dev = _codes_str(pm.gseq_extract_edited(iv, device=device))
        try:
            cpu = pm.gseq_extract(iv)[0].upper()
        except pm.error:        # a read that starts at the end of the file
            cpu = ""
        # the device holds the bases the file has, then N to the chromosome's end
        assert dev == cpu + "N" * (e - s - len(cpu)), (s, e)
        assert chr2[:10] not in dev
        for k in _SEQ_VTRACKS:
            c = float(pm.gextract(k, iv, iterator=iv)[k].iloc[0])
            d = float(pm.gextract_torch(k, iv, iterator=iv, device=device)[k][0])
            assert (np.isnan(c) and np.isnan(d)) or np.isclose(c, d, rtol=1e-5, atol=1e-6), (k, s, e, c, d)


# ------------------------------------------------------------------ 3. errors name the user's FASTA

def _fasta_failure(mode, fa: Path):
    fai = Path(f"{fa}.fai")
    if mode == "moved":
        fa.rename(fa.with_name("moved.fa"))
    elif mode == "deleted":
        fa.unlink()
    elif mode == "truncated":
        fa.write_bytes(fa.read_bytes()[:200])
    elif mode == "unreadable_fasta":
        fa.chmod(0)
    elif mode == "unreadable_fai":
        fai.chmod(0)
    elif mode == "fai_removed":
        fai.unlink()
    elif mode == "stale_index":     # the FASTA rewritten with another line width, the index kept
        out = []
        for rec in fa.read_text().split(">")[1:]:
            name, body = rec.split("\n", 1)
            body = body.replace("\n", "")
            out.append(f">{name}\n" + "".join(body[i:i + 50] + "\n" for i in range(0, len(body), 50)))
        fa.write_text("".join(out))


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads unreadable files")
@pytest.mark.parametrize("mode", ["moved", "deleted", "truncated", "unreadable_fasta", "unreadable_fai",
                                  "fai_removed", "stale_index"])
@pytest.mark.parametrize("warm", [True, False])
def test_fasta_failures_name_the_users_files(tmp_path, restore_db, mode, warm, device):
    rng = np.random.default_rng(SEED)
    fa = _write_fasta(tmp_path / "g.fa", [("chr1", _rnd(rng, 3000)), ("chr2", _rnd(rng, 2000))])
    pm.gsetroot(str(fa))
    iv = _iv("chr1", 100, 140)
    pm.gvtrack_create("k3", None, "kmer.count", kmer="AC")
    if warm:
        pm.gseq_extract_edited(iv, device=device)
    try:
        _fasta_failure(mode, fa)
        if not warm:
            pm.gpu_clear()
        outcomes = {
            "cpu": _outcome(lambda: pm.gseq_extract(iv)),
            "cpu_vt": _outcome(lambda: pm.gextract("k3", iv, iterator=iv)),
            "dev": _outcome(lambda: pm.gseq_extract_edited(iv, device=device)),
            "dev_vt": _outcome(lambda: pm.gextract_torch("k3", iv, iterator=iv, device=device)),
        }
    finally:
        for p in (fa, Path(f"{fa}.fai")):
            if p.exists():
                p.chmod(0o644)
    errors = {k: v[1] for k, v in outcomes.items() if v[0] == "err"}
    if mode not in ("unreadable_fasta", "unreadable_fai") or not warm:
        assert errors, outcomes
    for k, msg in errors.items():
        assert "pymisha-fasta" not in msg, (k, msg)
        assert str(tmp_path) in msg, (k, msg)


# ------------------------------------------------------------------ 4. one reading of the .fai in Python and C++

_S1 = "".join(np.random.default_rng(SEED).choice(list("ACGT"), 300))
_S2 = "".join(np.random.default_rng(SEED + 1).choice(list("ACGT"), 200))
_GOOD = [["chr1", "300", "6", "60", "61"], ["chr2", "200", str(6 + 305 + 6), "60", "61"]]
_GOOD_FAI = "".join("\t".join(r) + "\n" for r in _GOOD).encode()

# (index bytes, whether gsetroot opens it)
_FAI_CASES = {
    "good": (_GOOD_FAI, True),
    "crlf": (_GOOD_FAI.replace(b"\n", b"\r\n"), True),
    "plus": (_GOOD_FAI.replace(b"\t300\t", b"\t+300\t"), False),
    "minus0_off": (_GOOD_FAI.replace(b"\t6\t60", b"\t-0\t60", 1), False),
    "neg_len": (_GOOD_FAI.replace(b"\t300\t", b"\t-300\t"), False),
    "huge_len": (_GOOD_FAI.replace(b"\t300\t", b"\t99999999999999999999\t"), False),
    "huge_lb": (_GOOD_FAI.replace(b"\t60\t61\n", b"\t99999999999999999999\t100000000000000000000\n", 1), False),
    "int64max_lb": (_GOOD_FAI.replace(b"\t60\t61\n", b"\t9223372036854775807\t9223372036854775807\n", 1), True),
    "zero_huge_off": (_GOOD_FAI + b"z\t0\t99999999999999999999\t0\t0\n", False),
    "zero_len": (_GOOD_FAI + b"z\t0\t0\t0\t0\n", True),
    "zero_neg_lb": (_GOOD_FAI + b"z\t0\t0\t-5\t-9\n", False),
    "latin1_name": (_GOOD_FAI.replace(b"chr2", b"chr\xe92"), False),
    "utf8_name": (_GOOD_FAI.replace(b"chr2", "chré2".encode()), True),
    "nbsp_name": (_GOOD_FAI.replace(b"chr2", "chr 2".encode()), True),
    "name_space": (_GOOD_FAI.replace(b"chr2", b"chr 2"), False),
    "name_formfeed": (_GOOD_FAI.replace(b"chr2", b"chr\x0c2"), False),
    "name_vtab": (_GOOD_FAI.replace(b"chr2", b"chr\x0b2"), False),
    "name_nul": (_GOOD_FAI.replace(b"chr2", b"ch\x00r2"), False),
    "name_del": (_GOOD_FAI.replace(b"chr2", b"chr\x7f2"), False),
    "name_na": (_GOOD_FAI.replace(b"chr2", b"NA"), False),
    "name_quote": (_GOOD_FAI.replace(b"chr2", b'chr"2'), False),
    "name_nan": (_GOOD_FAI.replace(b"chr2", b"NaN"), True),
    "empty_name": (_GOOD_FAI + b"\t0\t0\t0\t0\n", False),
    "lead_space_num": (_GOOD_FAI.replace(b"\t300\t", b"\t 300\t"), False),
    "unicode_digits": (_GOOD_FAI.replace(b"\t300\t", "\t٣٠٠\t".encode()), False),
    "leading_zeros": (_GOOD_FAI.replace(b"\t300\t", b"\t000300\t"), True),
    "off_past_end": (_GOOD_FAI.replace(b"\t317\t", b"\t100000\t"), False),
    "lw_wrong": (_GOOD_FAI.replace(b"\t60\t61\n", b"\t50\t51\n", 1), True),
    "chr2_off_by_one": (_GOOD_FAI.replace(b"\t317\t", b"\t316\t"), True),
}


@pytest.fixture
def fai_fasta(tmp_path):
    fa = tmp_path / "g.fa"
    fa.write_text(">chr1\n" + "".join(_S1[i:i + 60] + "\n" for i in range(0, 300, 60))
                  + ">chr2\n" + "".join(_S2[i:i + 60] + "\n" for i in range(0, 200, 60)))
    yield fa
    pm.gpu_clear()
    pm.gdb_init(str(TESTDB_ROOT))


def _reads(device, chrom="chr1"):
    iv = _iv(chrom, 0, 130)
    pm.gvtrack_create("vk", None, "kmer.count", kmer="AC")
    return {
        "cpu": _outcome(lambda: pm.gseq_extract(iv)[0].upper()),
        "dev": _outcome(lambda: _codes_str(pm.gseq_extract_edited(iv, device=device))),
        "cpu_kmer": _outcome(lambda: float(pm.gextract("vk", iv, iterator=iv)["vk"].iloc[0])),
        "dev_kmer": _outcome(
            lambda: float(pm.gextract_torch("vk", iv, iterator=iv, device=device)["vk"][0])),
    }


def _agree(r):
    kinds = {v[0] for v in r.values()}
    assert len(kinds) == 1, r
    if kinds == {"ok"}:
        assert r["cpu"][1] == r["dev"][1] and r["cpu_kmer"][1] == r["dev_kmer"][1], r


@pytest.mark.parametrize("case", list(_FAI_CASES))
def test_fai_read_the_same_by_gsetroot_cpu_and_device(fai_fasta, case, device):
    data, opens = _FAI_CASES[case]
    Path(f"{fai_fasta}.fai").write_bytes(data)
    pm.gpu_clear()
    if not opens:
        with pytest.raises(pm.error, match=r"Invalid FASTA index .*g\.fa\.fai, contig"):
            pm.gsetroot(str(fai_fasta))
    else:
        pm.gsetroot(str(fai_fasta))
        _agree(_reads(device))
    # the same bytes written over the index of an open genome: the CPU and the device read them
    Path(f"{fai_fasta}.fai").write_bytes(_GOOD_FAI)
    pm.gsetroot(str(fai_fasta))
    pm.gpu_clear()
    Path(f"{fai_fasta}.fai").write_bytes(data)
    r = _reads(device)
    if case in ("utf8_name", "nbsp_name", "name_nan"):
        # chr2 renamed in the index of the open genome: the CPU reads chr1, the device, which
        # holds the whole genome, refuses an index that is not the one gsetroot read
        assert r["cpu"][0] == r["cpu_kmer"][0] == "ok", r
        assert r["dev"][0] == r["dev_kmer"][0] == "err" and "call gsetroot again" in r["dev"][1], r
        with pytest.raises(pm.error, match="Chromosome chr2 is not in the FASTA index"):
            pm.gseq_extract(_iv("chr2", 0, 10))
    else:
        _agree(r)


# ------------------------------------------------------------------ 5. a .seq replaced keeping size and mtime

def _replace_keeping_stat(p: Path, data: bytes):
    st = p.stat()
    tmp = p.with_name(".tmp_replace")
    tmp.write_bytes(data)
    os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(tmp, p)


@pytest.mark.parametrize("linked", [False, True])
def test_seq_replaced_keeping_size_and_mtime_is_read_again(db_copy, tmp_path, linked, device):
    rng = np.random.default_rng(SEED)
    p = db_copy / "seq" / "chr2.seq"
    if linked:      # chr2.seq a link to a file elsewhere, whose target is replaced
        target = tmp_path / "elsewhere" / "chr2.seq"
        target.parent.mkdir()
        shutil.move(str(p), target)
        p.symlink_to(target)
        p = target
        pm.gdb_init(str(db_copy))
    iv = _iv("chr2", 0, 40)
    pm.gseq_extract_edited(_iv("chr1", 0, 40), device=device)
    assert _codes_str(pm.gseq_extract_edited(iv, device=device)) == pm.gseq_extract(iv)[0].upper()
    _replace_keeping_stat(p, _rnd(rng, p.stat().st_size).encode())
    want = pm.gseq_extract(iv)[0].upper()
    assert _codes_str(pm.gseq_extract_edited(iv, device=device)) == want


# ------------------------------------------------------------------ 6. a missing .seq fails only its chromosome

@pytest.mark.parametrize("warm", [True, False])
def test_missing_seq_fails_only_its_chromosome(db_copy, warm, device):
    iv1, iv2 = _iv("chr1", 0, 40), _iv("chr2", 0, 40)
    if warm:
        pm.gseq_extract_edited(iv1, device=device)
    (db_copy / "seq" / "chr2.seq").unlink()
    pm.gvtrack_create("k6", None, "kmer.count", kmer="AC")
    assert _codes_str(pm.gseq_extract_edited(iv1, device=device)) == pm.gseq_extract(iv1)[0].upper()
    assert pm.gextract_torch("k6", iv1, iterator=iv1, device=device)["k6"].tolist() == \
        pm.gextract("k6", iv1, iterator=iv1)["k6"].tolist()
    with pytest.raises(pm.error) as cpu:
        pm.gseq_extract(iv2)
    with pytest.raises(pm.error) as dev:
        pm.gseq_extract_edited(iv2, device=device)
    assert str(dev.value) == str(cpu.value)
    assert f"Reading sequence file {db_copy}/seq/chr2.seq failed" in str(dev.value)
    with pytest.raises(pm.error, match="chr2.seq failed"):
        pm.gextract_torch("k6", iv2, iterator=iv2, device=device)
    # back in place: read again
    pm.gseq_extract(iv1)
    shutil.copy(TESTDB_ROOT / "seq" / "chr2.seq", db_copy / "seq" / "chr2.seq")
    assert _codes_str(pm.gseq_extract_edited(iv2, device=device)) == pm.gseq_extract(iv2)[0].upper()


# ------------------------------------------------------------------ 10. CPU sequence vtracks raise a failed FASTA read

@pytest.mark.parametrize("vt", list(_SEQ_VTRACKS))
def test_cpu_seq_vtracks_raise_a_failed_fasta_read(tmp_path, restore_db, vt):
    rng = np.random.default_rng(SEED)
    a2 = _rnd(rng, 200)
    fa = _write_fasta(tmp_path / "g.fa", [("chr1", _rnd(rng, 300)), ("chr2", a2)])
    pm.gsetroot(str(fa))
    iv = _iv("chr1", 240, 280)
    v = dict(_SEQ_VTRACKS[vt])
    pm.gvtrack_create("v10", None, v.pop("func"), **v)
    pm.gextract("v10", iv, iterator=iv)
    _write_fasta(fa, [("chr1", _rnd(rng, 250)), ("chr2", a2)])
    with pytest.raises(pm.error) as want:
        pm.gseq_extract(iv)
    with pytest.raises(pm.error) as got:
        pm.gextract("v10", iv, iterator=iv)
    msg = (f"The FASTA {fa} is not the one gsetroot opened: its index {fa}.fai gives chromosome chr1 250 "
           "bases, the genome has 300; call gsetroot again to read the FASTA as it is now")
    assert msg in str(want.value)
    # the same error for the bases the vtrack reads
    assert msg in str(got.value)


def test_cpu_seq_vtracks_keep_their_values_for_a_short_seq_file(db_copy):
    # a per-chromosome sequence file shorter than its chromosome: what the reads past its end give
    p = db_copy / "seq" / "chr1.seq"
    p.write_bytes(p.read_bytes()[:200000])
    pm.gdb_init(str(db_copy))
    for k, v in _SEQ_VTRACKS.items():
        v = dict(v)
        pm.gvtrack_create(k, None, v.pop("func"), **v)
    at_end, past = _iv("chr1", 200000, 200020), _iv("chr1", 200050, 200090)
    got = {k: (float(pm.gextract(k, at_end, iterator=at_end)[k].iloc[0]),
               float(pm.gextract(k, past, iterator=past)[k].iloc[0])) for k in _SEQ_VTRACKS}
    assert got["kc"] == (0.0, 0.0) and got["kf"] == (0.0, 0.0)
    assert got["mc"] == (0.0, 0.0) and got["mf"] == (0.0, 0.0)    # as in R misha
    assert all(np.isnan(x) for k in ("pmax", "psum", "ppos", "pot", "potmax") for x in got[k])


# ------------------------------------------------------------------ 11. per-call cost and the contig count

def test_device_call_reads_the_chromosomes_once_per_database_open(tmp_path, restore_db, monkeypatch, device):
    from pymisha import _gpu

    rng = np.random.default_rng(SEED)
    fa = _write_fasta(tmp_path / "many.fa", [(f"ctg{i}", _rnd(rng, 50)) for i in range(300)])
    pm.gsetroot(str(fa))
    iv = _iv("ctg5", 10, 42)
    pm.gvtrack_create("k11", None, "kmer.count", kmer="CG")
    pm.gseq_extract_edited(iv, device=device)
    pm.gextract_torch("k11", iv, iterator=iv, device=device)
    builds = []
    real = _gpu._genome
    monkeypatch.setattr(_gpu, "_genome", lambda: builds.append(1) or real())
    for _ in range(3):
        pm.gseq_extract_edited(iv, device=device)
        pm.gextract_torch("k11", iv, iterator=iv, device=device)
    assert builds == []
    pm.gsetroot(str(fa))        # opened again: read once, then not again
    pm.gseq_extract_edited(iv, device=device)
    pm.gseq_extract_edited(iv, device=device)
    assert builds == [1]


def test_fasta_record_with_a_bad_layout_fails_only_its_chromosome(fai_fasta, device):
    Path(f"{fai_fasta}.fai").write_bytes(_FAI_CASES["chr2_off_by_one"][0])
    pm.gsetroot(str(fai_fasta))
    _agree(_reads(device, "chr1"))
    r = _reads(device, "chr2")
    assert {v[0] for v in r.values()} == {"err"} and len({v[1] for v in r.values()}) == 1, r
    assert "a read of chr2 has a line end among the bases" in r["dev"][1]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads unreadable files")
def test_gsetroot_on_an_unreadable_fasta_says_so(tmp_path, restore_db):
    fa = _write_fasta(tmp_path / "u.fa", [("chr1", "ACGT" * 10)])
    fa.chmod(0)
    try:
        with pytest.raises(pm.error, match=f"Failed to open {fa}: Permission denied"):
            pm.gsetroot(str(fa))
    finally:
        fa.chmod(0o644)
