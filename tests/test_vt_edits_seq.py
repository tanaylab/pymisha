"""Sequence virtual tracks on edited sequence: the C++ edited read (pm_seq_edited) against
gseq_extract_edited, edits that keep the length against a genome written with them, and edits
that change the length against the anchor rule applied to the piece each interval reads."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _potts_oracle import potts_ref_model

import pymisha as pm
from pymisha import _pymisha, _shared, _vt_edits
from pymisha.genome_edit import _read_fasta_chroms
from pymisha.vtracks import _compute_vtrack_values

SEED = 60427
ANCHORS = ("left", "right", "center")
PSSM = np.array([
    [0.7, 0.1, 0.1, 0.1],
    [0.1, 0.7, 0.1, 0.1],
    [0.1, 0.1, 0.1, 0.7],
    [0.4, 0.1, 0.4, 0.1],
    [0.1, 0.1, 0.7, 0.1],
])
POTTS = potts_ref_model(6, npair_mode="full", seed=3)
_COMP = str.maketrans("ACGTacgt", "TGCAtgca")


@pytest.fixture(autouse=True)
def _clean():
    root = _shared._GROOT
    multitasking = pm.CONFIG["multitasking"]
    pm.gvtrack_clear()
    yield
    pm.CONFIG["multitasking"] = multitasking
    if root != _shared._GROOT:
        pm.gsetroot(root)
    pm.gvtrack_clear()


def _iv(chrom: str, start: int, end: int) -> pd.DataFrame:
    return pd.DataFrame({"chrom": [chrom], "start": [start], "end": [end]})


def _ref(chrom: str, start: int, end: int) -> str:
    return pm.gseq_extract(pm.gintervals([chrom], [start], [end]))[0]


def _as_extract_edited(frame: pd.DataFrame, row: int = 0) -> pd.DataFrame:
    """The literal edits as gseq_extract_edited takes them, for one window."""
    return pd.DataFrame({"row": row, "start": frame["start"], "end": frame["end"], "op": "seq", "seq": frame["seq"]})


def _edited_piece(chrom: str, start: int, end: int, frame: pd.DataFrame, anchor: str) -> str:
    """gseq_extract_edited of one piece with the chromosome's literal edits (as gvtrack_info
    gives them), as a string."""
    ed = _as_extract_edited(frame[frame["chrom"] == chrom])
    x = pm.gseq_extract_edited(pm.gintervals([chrom], [start], [end]), ed, anchor=anchor, pad=True, device="cpu")
    return "".join("ACGTN"[c] for c in x[0].tolist())


def _faidx(path) -> None:
    """Write the .fai of a FASTA whose lines of one record have one width."""
    out, off, name, size, width, start = [], 0, None, 0, 0, 0
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                if name is not None:
                    out.append(f"{name}\t{size}\t{start}\t{width}\t{width + 1}\n")
                name, size, width, start = line[1:].split()[0].decode(), 0, 0, off + len(line)
            else:
                size += len(line) - 1
                width = max(width, len(line) - 1)
            off += len(line)
    out.append(f"{name}\t{size}\t{start}\t{width}\t{width + 1}\n")
    with open(f"{path}.fai", "w") as f:
        f.writelines(out)


def _define_vtracks(names=None, edits=None, anchor="center") -> list[str]:
    """One virtual track per sequence function, some with shifts, all with the edits."""
    kw = {} if edits is None else {"edits": edits, "anchor": anchor}
    pwm = {"pssm": PSSM, "extend": True, "prior": 0.01}
    made = {
        "e_pwm": ("pwm", dict(pwm, bidirect=True)),
        "e_pwm_max": ("pwm.max", dict(pwm, bidirect=True)),
        "e_pwm_pos": ("pwm.max.pos", dict(pwm, bidirect=True)),
        "e_pwm_count": ("pwm.count", dict(pwm, bidirect=False, strand=1, score_thresh=-6)),
        "e_ed": ("pwm.edit_distance", {"pssm": PSSM, "score_thresh": -3, "max_indels": 1}),
        "e_kmer": ("kmer.count", {"kmer": "AC", "extend": True, "strand": 0}),
        "e_kfrac": ("kmer.frac", {"kmer": "CA", "extend": True, "strand": 1}),
        "e_masked": ("masked.count", {}),
        "e_mfrac": ("masked.frac", {}),
        "e_potts": ("potts", {"params": dict(POTTS, bidirect=True)}),
        "e_potts_max": ("potts.max", {"params": dict(POTTS, bidirect=False, strand=-1)}),
    }
    names = list(made) if names is None else names
    for n in names:
        pm.gvtrack_create(n, None, made[n][0], **made[n][1], **kw)
    if "e_pwm_max" in names:
        pm.gvtrack_iterator("e_pwm_max", sshift=-7, eshift=4)
    if "e_kmer" in names:
        pm.gvtrack_iterator("e_kmer", sshift=3, eshift=9)
    return names


# --------------------------------------------------------------------------- the edited read

def _random_edits(rng, chrom: str, lo: int, hi: int, size: int) -> list[tuple]:
    """Edits of every kind between lo and hi of one chromosome, not overlapping: bases written
    over the reference, insertions (also several at one position, and one right before another
    edit), deletions, replacements by another length, reverse complements and shuffles."""
    out = []
    pos = max(lo + int(rng.integers(0, 6)), 0)
    hi = min(hi, size)
    while pos < hi:
        kind = rng.choice(["implant", "insert", "delete", "replace", "revcomp", "shuffle"])
        n = int(rng.integers(1, 7))
        end = min(pos + n, size)
        new = "".join(rng.choice(list("ACGT"), int(rng.integers(1, 9))))
        if kind == "insert":
            out.append((chrom, pos, pos, new))
            end = pos
        elif kind == "delete":
            out.append((chrom, pos, end, ""))
        elif kind == "replace":
            out.append((chrom, pos, end, new))
        else:
            ref = _ref(chrom, pos, end)
            bases = {"implant": new[0] * len(ref), "revcomp": ref.translate(_COMP)[::-1],
                     "shuffle": "".join(rng.permutation(list(ref)))}[kind]
            out.append((chrom, pos, end, bases))
        pos = end + int(rng.integers(0, 9))
    return out


def test_pm_seq_edited_matches_perturb():
    pytest.importorskip("torch")
    rng = np.random.default_rng(SEED)
    genome = pm.gintervals_all()
    names = genome["chrom"].astype(str).tolist()
    sizes = dict(zip(names, genome["end"].astype(int), strict=True))
    width = 60
    # windows at and past both ends of chromosomes, over the ends of the N stretch of chr1 at
    # [167280, 217280), and anywhere
    fixed = [("chr1", -7), ("chr1", 0), ("chr2", 0), ("chr2", sizes["chr2"] - width),
             ("chr2", sizes["chr2"] - width + 11), ("chr2", sizes["chr2"] - width - 3), ("chrX", -20),
             ("chr1", 167280 - 40), ("chr1", 167280 - 8), ("chr1", 217280 - 30), ("chr1", 217280 - 55)]
    wins = fixed + [(c, int(rng.integers(0, sizes[c] - width))) for c in rng.choice(names, 60)]
    assert "N" in _ref("chr1", 167280, 167290) and "N" not in _ref("chr1", 167270, 167280)
    windows = pd.DataFrame({"chrom": [c for c, _ in wins], "start": [s for _, s in wins]})
    windows["end"] = windows["start"] + width

    rows, owner = [], []
    for i, (c, s) in enumerate(wins):
        if i % 7 == 5:
            continue                                   # a window without edits
        ed = _random_edits(rng, c, s - 12, s + width + 12, sizes[c])
        rows += ed
        owner += [i] * len(ed)
    frame = pd.DataFrame(rows, columns=["chrom", "start", "end", "seq"])
    assert (frame["start"] == frame["end"]).any() and (frame["seq"] == "").any()
    ed = _as_extract_edited(frame)
    ed["row"] = owner

    cidx = np.array([names.index(c) for c in windows["chrom"]], dtype=np.int32)
    e_cidx = np.array([names.index(c) for c in frame["chrom"]], dtype=np.int32)
    for code, anchor in enumerate(ANCHORS):
        want = pm.gseq_extract_edited(windows, ed, anchor=anchor, pad=True, device="cpu").numpy()
        got = _pymisha.pm_seq_edited(names, cidx, windows["start"].to_numpy(np.int64), width, e_cidx,
                                     frame["start"].to_numpy(np.int64), frame["end"].to_numpy(np.int64),
                                     frame["seq"].tolist(), np.array(owner, dtype=np.int64), code)
        assert got.dtype == np.int8 and got.shape == (len(windows), width)
        assert np.array_equal(got, want), anchor
    assert (got[:7] == 4).any() and (got[7:11] == 4).any()     # outside the chromosome, and N

    # no edits: the reference
    plain = _pymisha.pm_seq_edited(names, cidx, windows["start"].to_numpy(np.int64), width, np.zeros(0, np.int32),
                                   np.zeros(0, np.int64), np.zeros(0, np.int64), [], np.zeros(0, np.int64), 2)
    ref = pm.gseq_extract_edited(windows, pad=True, device="cpu").numpy()
    assert np.array_equal(plain, ref)


# --------------------------------------------------------------------------- edits that keep the length

def _length_keeping_edits() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    parts = []
    for chrom, start, n, kind in [("chr1", 1003, 1, "sub"), ("chr1", 1049, 6, "implant"), ("chr1", 1120, 31, "revcomp"),
                                  ("chr1", 1151, 12, "shuffle"), ("chr1", 1163, 9, "implant"),
                                  ("chr1", 2390, 25, "implant"), ("chr1", 8000, 400, "shuffle"),
                                  ("chr1", 61010, 20, "implant"), ("chr1", 99990, 30, "shuffle"),
                                  ("chr2", 0, 8, "implant"), ("chr2", 5210, 3, "sub"), ("chr2", 5600, 90, "revcomp")]:
        iv = _iv(chrom, start, start + n)
        if kind == "revcomp":
            parts.append(pm.gseq_edit_revcomp(iv))
        elif kind == "shuffle":
            parts.append(pm.gseq_edit_shuffle(iv, k=2, seed=SEED))
        else:
            parts.append(pm.gseq_edit_implant(iv, ["".join(rng.choice(list("ACGT"), n))]))
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def implanted(tmp_path):
    """An edits table and the FASTA of the test genome with its bases written in."""
    pytest.importorskip("torch")                       # the shuffles are drawn with torch
    ed = _length_keeping_edits()
    frame = _vt_edits.literal(ed, "center", "implanted")
    upper = tmp_path / "upper.fa"
    pm.ggenome_implant(frame[["chrom", "start", "end"]], frame["seq"].tolist(), str(upper))
    # ggenome_implant writes upper case; an edit that keeps the length leaves the case of every
    # position as the reference has it
    genome = pm.gintervals_all()
    fa = tmp_path / "implanted.fa"
    with open(fa, "w") as f:
        for chrom, seq in _read_fasta_chroms(str(upper)).items():
            ref = _ref(chrom, 0, int(genome.set_index("chrom").loc[chrom, "end"]))
            b = np.frombuffer(seq.encode("latin-1"), dtype=np.uint8).copy()
            low = np.frombuffer(ref.encode("latin-1"), dtype=np.uint8)
            low = (low >= ord("a")) & (low <= ord("z"))
            b[low] += 32
            seq = b.tobytes().decode("latin-1")
            f.write(f">{chrom}\n" + "".join(seq[i:i + 60] + "\n" for i in range(0, len(seq), 60)))
    _faidx(fa)
    return ed, fa


def _queries():
    scope = pm.gintervals(["chr1", "chr2"], [900, 0], [120000, 40000])
    rng = np.random.default_rng(SEED)
    starts = np.sort(rng.integers(900, 8900, 150))
    iv = pd.concat([
        pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + rng.integers(1, 120, 150)}),
        pd.DataFrame({"chrom": "chr1", "start": [60990, 99000], "end": [61040, 101000]}),
        pd.DataFrame({"chrom": "chr2", "start": [0, 3, 5200, 5590, 5650], "end": [8, 40, 5230, 5650, 5700]}),
    ], ignore_index=True)
    return scope, iv


def _extract_all(names):
    """Every query of the length-keeping comparison, in one dict."""
    scope, iv = _queries()
    out = {}
    for mt in (True, False):
        pm.CONFIG["multitasking"] = mt
        out["bins", mt] = pm.gextract(names, scope, iterator=50)
        out["intervals", mt] = pm.gextract(names, iv, iterator=iv)
    pm.CONFIG["multitasking"] = False
    # the path that evaluates a virtual track in Python
    for n in names:
        out["python", n] = np.asarray(_compute_vtrack_values(n, iv), dtype=float)
    return out


def _set_filters(names):
    mask = pm.gintervals(["chr1", "chr1", "chr1", "chr2"], [1000, 1130, 8100, 5620], [1051, 1140, 8350, 5640])
    for n in names:
        pm.gvtrack_filter(n, mask)


@pytest.mark.parametrize("filtered", [False, True])
def test_length_keeping_equals_implanted_genome(implanted, filtered):
    ed, fa = implanted
    names = _define_vtracks()
    if filtered:
        _set_filters(names)
    plain = pm.gextract(names, _queries()[1], iterator=_queries()[1])
    pm.gvtrack_clear()
    names = _define_vtracks(edits=ed)
    if filtered:
        _set_filters(names)
    got = _extract_all(names)

    pm.gsetroot(str(fa))
    names = _define_vtracks()
    if filtered:
        _set_filters(names)
    want = _extract_all(names)

    assert got.keys() == want.keys()
    for key in want:
        if key[0] == "python":
            np.testing.assert_array_equal(got[key], want[key], err_msg=str(key))
        else:
            pd.testing.assert_frame_equal(got[key], want[key], check_exact=True, obj=str(key))
    # the edits change every function somewhere, but not the mask: a written base keeps the case
    for n in names:
        assert plain[n].equals(got["intervals", False][n]) == n.startswith("e_m"), n


# --------------------------------------------------------------------------- edits that change the length

def _length_changing_edits() -> pd.DataFrame:
    return pd.concat([pm.gseq_edit_insert(_iv("chr1", 3000, 3000), ["ACGTACCAGT"]),
                      pm.gseq_edit_implant(_iv("chr1", 3080, 3084), ["TTAC"]),
                      pm.gseq_edit_delete(_iv("chr1", 3200, 3217))], ignore_index=True)


def _piece_intervals() -> pd.DataFrame:
    """Intervals around the insertion at 3000 and the deletion of [3200, 3217), and away from both."""
    rows = [(2900, 2950), (2950, 3000), (2960, 3040), (2996, 2998), (3000, 3030), (3001, 3030), (3050, 3120),
            (3120, 3200), (3150, 3260), (3190, 3200), (3200, 3217), (3205, 3210), (3217, 3250), (3230, 3300),
            (2700, 3400), (6000, 6100)]
    rows.sort()                                        # gextract returns the intervals sorted
    return pd.DataFrame({"chrom": "chr1", "start": [r[0] for r in rows], "end": [r[1] for r in rows]})


def _expected(name: str, piece: str) -> float:
    if name == "e_pwm_max":
        return float(pm.gseq_pwm(piece, PSSM, mode="max", bidirect=True, prior=0.01)[0])
    if name == "e_kmer":
        return float(pm.gseq_kmer(piece, "AC", mode="count", strand=0)[0])
    return float(pm.gseq_potts(piece, POTTS, mode="max", bidirect=False, strand=-1)[0])


@pytest.mark.parametrize("anchor", ANCHORS)
@pytest.mark.parametrize("filtered", [False, True])
def test_length_changing_piece_rule(anchor, filtered):
    pytest.importorskip("torch")
    iv = _piece_intervals()
    reach = {"e_pwm_max": len(PSSM) - 1, "e_kmer": 1, "e_potts_max": 5}
    got = {}
    for edits in (None, _length_changing_edits()):
        pm.gvtrack_clear()
        names = _define_vtracks(list(reach), edits, anchor)
        if filtered:
            # a mask outside every piece leaves the values as they are, on the path that scores parts
            for n in names:
                pm.gvtrack_filter(n, pm.gintervals(["chr1"], [20000], [20010]))
        got[edits is None] = pm.gextract(names, iv, iterator=iv)
    plain, got = got[True], got[False]
    frame = pm.gvtrack_info(names[0])["edits"]
    touched_any = False
    for n in names:
        cfg = _shared._VTRACKS[n]
        python = np.asarray(_compute_vtrack_values(n, iv), dtype=float)
        np.testing.assert_array_equal(python, got[n].to_numpy(), err_msg=n)
        for i, r in iv.iterrows():
            a, b = r.start + cfg.get("sshift", 0), r.end + cfg.get("eshift", 0) + reach[n]
            # the insertion touches a piece that holds its position or ends at it
            touched = (a <= 3000 <= b) or (a < 3217 and b > 3200)
            if not touched and not (a < 3084 and b > 3080):
                assert got[n][i] == plain[n][i], (n, i)        # no edit: the reference
                continue
            touched_any = touched_any or touched
            piece = _edited_piece("chr1", a, b, frame, anchor)
            assert touched or piece == _edited_piece("chr1", a, b, frame[frame["start"] == 3080], anchor)
            assert got[n][i] == pytest.approx(_expected(n, piece), rel=1e-6, nan_ok=True), (n, i, anchor)
        assert not got[n].equals(plain[n]), n
    assert touched_any


def test_length_changing_bins_and_multitasking():
    """A bin-size iterator: every bin is its own piece, whichever process scores it."""
    pytest.importorskip("torch")
    scope = pm.gintervals(["chr1"], [2000], [42000])
    reach = {"e_pwm": len(PSSM) - 1, "e_kmer": 1, "e_potts": 5, "e_masked": 0}
    plain = pm.gextract(_define_vtracks(list(reach)), scope, iterator=20)
    pm.gvtrack_clear()
    names = _define_vtracks(list(reach), _length_changing_edits(), "right")
    frame = pm.gvtrack_info(names[0])["edits"]
    pm.CONFIG["multitasking"] = False
    got = pm.gextract(names, scope, iterator=20)
    pm.CONFIG["multitasking"] = True
    pd.testing.assert_frame_equal(pm.gextract(names, scope, iterator=20), got, check_exact=True)
    for n in names:
        cfg = _shared._VTRACKS[n]
        a = got["start"] + cfg.get("sshift", 0)
        b = got["end"] + cfg.get("eshift", 0) + reach[n]
        near = (a <= 3217) & (b >= 3000)
        assert got[n][~near].equals(plain[n][~near]), n
    # the bin whose piece holds the insertion
    i = int(np.flatnonzero((got["start"] == 2980).to_numpy())[0])
    cfg = _shared._VTRACKS["e_kmer"]
    a, b = 2980 + cfg["sshift"], 3000 + cfg["eshift"] + 1
    piece = _edited_piece("chr1", a, b, frame, "right")
    assert piece != _ref("chr1", a, b).upper()
    assert got["e_kmer"][i] == pm.gseq_kmer(piece, "AC", mode="count", strand=0)[0]


def test_length_changing_overlapping_bins():
    """One-base bins with wide shifts, where the pwm and potts scorers slide over scores kept
    from the bin before: next to a length-changing edit every bin is scored on its own piece."""
    pytest.importorskip("torch")
    scope = pm.gintervals(["chr1"], [2700], [3300])
    names = _define_vtracks(["e_pwm", "e_potts", "e_potts_max"], _length_changing_edits())
    frame = pm.gvtrack_info(names[0])["edits"]
    for n in names:
        pm.gvtrack_iterator(n, sshift=-20, eshift=20)
    got = pm.gextract(names, scope, iterator=1)
    want = {n: [] for n in names}
    for start in got["start"]:
        for n, reach in zip(names, (len(PSSM) - 1, 5, 5), strict=True):
            piece = _edited_piece("chr1", start - 20, start + 21 + reach, frame, "center")
            want[n].append(
                pm.gseq_pwm(piece, PSSM, mode="lse", bidirect=True, prior=0.01)[0] if n == "e_pwm"
                else pm.gseq_potts(piece, POTTS, mode="lse", bidirect=True)[0] if n == "e_potts"
                else pm.gseq_potts(piece, POTTS, mode="max", bidirect=False, strand=-1)[0])
    for n in names:
        np.testing.assert_allclose(got[n].to_numpy(), np.array(want[n], dtype=float), rtol=1e-5, err_msg=n)


def test_chrom_end_pull():
    """A deletion near the end of a chromosome with the left end anchored: the bases pulled in
    from past the chromosome are N. (chr2: the test genome's chr1 and chrX end in N.)"""
    pytest.importorskip("torch")
    size = int(pm.gintervals_all().set_index("chrom").loc["chr2", "end"])
    ed = pm.gseq_edit_delete(_iv("chr2", size - 40, size - 25))
    iv = pm.gintervals(["chr2", "chr2"], [size - 60, size - 20], [size, size])
    got = {}
    for kw in ({}, {"edits": ed, "anchor": "left"}):
        pm.gvtrack_clear()
        pm.gvtrack_create("k", None, "kmer.count", kmer="AC", extend=True, strand=0, **kw)
        pm.gvtrack_create("m", None, "masked.count", **kw)
        got[len(kw)] = pm.gextract(["k", "m"], iv, iterator=iv)
    plain, got = got[0], got[2]
    frame = pm.gvtrack_info("k")["edits"]
    piece = _edited_piece("chr2", size - 60, size, frame, "left")
    assert piece.endswith("N" * 15) and "N" not in piece[:45]
    assert got["k"][0] == pm.gseq_kmer(piece, "AC", mode="count", strand=0)[0]
    assert got["k"][1] == plain["k"][1] and got["m"][1] == plain["m"][1]
    whole = _ref("chr2", size - 60, size)
    kept = whole[:20] + whole[35:]
    assert got["m"][0] == sum(c.islower() for c in kept) != plain["m"][0]


def test_device_refused():
    pytest.importorskip("torch")
    iv = pm.gintervals(["chr1"], [1000], [1200])
    pm.gvtrack_create("k", None, "kmer.count", kmer="AC", extend=True, strand=0,
                      edits=pm.gseq_edit_implant(_iv("chr1", 1049, 1053), ["ACGT"]))
    with pytest.raises(NotImplementedError, match="edits"):
        pm.gextract("k", iv, iterator=50, device="cpu")


def test_variants_refuse_vtrack_with_edits():
    pm.gvtrack_create("k", None, "kmer.count", kmer="AC", extend=True, strand=0,
                      edits=pm.gseq_edit_implant(_iv("chr1", 1049, 1053), ["ACGT"]))
    with pytest.raises(ValueError, match="virtual track k has edits"):
        pm.gextract_variants("k", pm.gintervals(["chr1"], [1000], [1200]), iterator=50)


def test_genome_changed_after_create(tmp_path):
    """Edits made on one genome and queried on another: a chromosome the new genome lacks, or an
    edit past the end of its chromosome there."""
    fa = tmp_path / "one.fa"
    fa.write_text(">chr1\n" + "ACGTTGCAAC" * 30 + "\n")
    _faidx(fa)
    edits = {"x": pm.gseq_edit_implant(_iv("chrX", 100, 104), ["ACGT"]),
             "far": pm.gseq_edit_implant(_iv("chr1", 290, 310), ["ACGT" * 5])}
    made = {}
    for name, ed in edits.items():
        pm.gvtrack_create(name, None, "kmer.count", kmer="AC", extend=True, strand=0, edits=ed)
        made[name] = dict(_shared._VTRACKS[name])
    pm.gsetroot(str(fa))
    _shared._VTRACKS.update(made)                      # the virtual tracks of the other genome
    iv = pm.gintervals(["chr1"], [0], [200])
    with pytest.raises(ValueError, match="not in the genome"):
        pm.gextract("x", iv, iterator=50)
    with pytest.raises(ValueError, match="not in the genome"):
        _compute_vtrack_values("x", iv)
    with pytest.raises(ValueError, match="not inside its chromosome"):
        pm.gextract("far", iv, iterator=50)
