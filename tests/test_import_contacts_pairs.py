"""gtrack_2d_import_contacts reading .pairs files (4DN pairs format), plain, gzipped or bgzipped.

A .pairs line is a contact of value 1 at (pos1 - 1, pos2 - 1), so every import here is compared, file
for file, with the import of the same lines written as 1 bp intervals [pos - 1, pos) of value 1 in
"intervals-value" format: the track files must be byte-identical. A plain or bgzipped file is read in
parts (``tracks._PAIRS_PART_SIZE``); small parts put part boundaries inside lines and BGZF blocks.
"""

import gzip
import hashlib
import os
import struct
import warnings
import zlib

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _pymisha, _shared, tracks

CHROMS = {"chr1": 1_000_000, "chr2": 800_000, "chr3": 500_000}

PAIRTOOLS_COLUMNS = "readID chrom1 pos1 chrom2 pos2 strand1 strand2 pair_type mapq1 mapq2"
BGZF_EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


@pytest.fixture
def pairs_db(tmp_path):
    """A database of its own (R's create_test_db()), with the options the tests change restored."""
    keys = ("multitasking", "max_processes", "max_data_size", "max_mem_usage")
    saved = {k: _shared.CONFIG.get(k) for k in keys}
    saved_part = tracks._PAIRS_PART_SIZE
    db = tmp_path / "pairs_db"
    (db / "tracks").mkdir(parents=True)
    (db / "seq").mkdir()
    (db / "chrom_sizes.txt").write_text("".join(f"{c}\t{n}\n" for c, n in CHROMS.items()))
    for c, n in CHROMS.items():
        (db / "seq" / f"{c}.seq").write_text("A" * n + "\n")
    pm.gdb_init(str(db))
    _shared.CONFIG["max_processes"] = 4
    yield tmp_path
    _shared.CONFIG.update(saved)
    tracks._PAIRS_PART_SIZE = saved_part


def write_bgzf(path, data, block=4096):
    """Writes data as bgzip does: deflate blocks of at most *block* bytes, each a gzip member with a BC
    subfield giving its size, then the BGZF end-of-file block."""
    with open(path, "wb") as f:
        for i in range(0, len(data), block):
            chunk = data[i:i + block]
            c = zlib.compressobj(6, zlib.DEFLATED, -15)
            comp = c.compress(chunk) + c.flush()
            f.write(b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00BC\x02\x00" + struct.pack("<H", len(comp) + 25))
            f.write(comp)
            f.write(struct.pack("<II", zlib.crc32(chunk) & 0xFFFFFFFF, len(chunk)))
        f.write(BGZF_EOF)


def random_pairs(n, seed, unmapped_every=97, unknown_frac=0.01):
    """Random read pairs on CHROMS, with repeated position pairs, a few on a chromosome the database does not
    have, and a few with an unmapped side (chromosome "!", position 0, as pairtools writes them)."""
    rng = np.random.default_rng([60427, seed])
    names = np.array([*CHROMS, "chrUn_1"])
    sizes = pd.Series({**CHROMS, "chrUn_1": 1000})
    p = [(1 - unknown_frac) * f for f in (0.4, 0.3, 0.3)] + [unknown_frac]
    chrom1, chrom2 = rng.choice(names, n, p=p), rng.choice(names, n, p=p)
    pos1 = (rng.random(n) * sizes[chrom1].to_numpy()).astype(np.int64) + 1
    pos2 = (rng.random(n) * sizes[chrom2].to_numpy()).astype(np.int64) + 1
    dup = rng.integers(0, n, n // 5)
    h = len(dup) // 2
    for a in (chrom1, pos1, chrom2, pos2):
        a[dup[:h]] = a[dup[h:2 * h]]
    d = pd.DataFrame({
        "readID": [f"r{i}" for i in range(n)], "chrom1": chrom1, "pos1": pos1, "chrom2": chrom2, "pos2": pos2,
        "strand1": rng.choice(["+", "-"], n), "strand2": rng.choice(["+", "-"], n), "pair_type": "UU",
        "mapq1": rng.integers(0, 61, n), "mapq2": rng.integers(0, 61, n),
    })
    if unmapped_every:
        d.loc[d.index[::unmapped_every], ["chrom2", "pos2", "strand2", "pair_type", "mapq2"]] = ["!", 0, "-", "NU", 0]
    return d


def pairs_header(columns=PAIRTOOLS_COLUMNS, chromsizes=CHROMS, extra_header=""):
    """Eight lines with the default arguments"""
    header = "## pairs format v1.0.0\n#sorted: none\n#shape: upper triangle\n#genome_assembly: test\n"
    header += "".join(f"#chromsize: {c} {s}\n" for c, s in chromsizes.items())
    header += extra_header
    if columns is not None:
        header += f"#columns: {columns}\n"
    return header


def pairs_text(d, columns=PAIRTOOLS_COLUMNS, chromsizes=CHROMS, extra_header=""):
    return pairs_header(columns, chromsizes, extra_header) + d.to_csv(sep="\t", header=False, index=False)


def write_pairs(path, text, how="plain", block=1500):
    data = text.encode()
    if how == "plain":
        path.write_bytes(data)
    elif how == "gzip":
        path.write_bytes(gzip.compress(data))
    else:
        write_bgzf(path, data, block)
    return str(path)


def write_intervals(path, d, min_mapq=0):
    """The "intervals-value" file of the same contacts: a 1 bp interval [pos - 1, pos) of value 1 per side."""
    e = d[(d["chrom1"] != "!") & (d["chrom2"] != "!")]
    if min_mapq:
        e = e[(e["mapq1"] >= min_mapq) & (e["mapq2"] >= min_mapq)]
    pd.DataFrame({
        "chrom1": e["chrom1"], "start1": e["pos1"] - 1, "end1": e["pos1"],
        "chrom2": e["chrom2"], "start2": e["pos2"] - 1, "end2": e["pos2"], "count": 1,
    }).to_csv(path, sep="\t", index=False)
    return str(path)


def track_files_md5(track):
    d = _pymisha.pm_track_path(track)
    return {f: hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest()
            for f in sorted(os.listdir(d)) if not f.startswith(".")}


def import_md5(files, **kwargs):
    """Imports files into a track and returns the md5 of its files and the warnings."""
    track = "pairs_tmp"
    if pm.gtrack_exists(track):
        pm.gtrack_rm(track, force=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pm.gtrack_2d_import_contacts(track, "test", files, **kwargs)
    md5 = track_files_md5(track)
    pm.gtrack_rm(track, force=True)
    return md5, [str(w.message) for w in caught]


@pytest.mark.parametrize("how", ["plain", "gzip", "bgzf"])
@pytest.mark.parametrize("min_mapq", [0, 30])
def test_same_track_as_intervals(pairs_db, how, min_mapq):
    d = random_pairs(4000, 1)
    ref, _ = import_md5(write_intervals(pairs_db / "c.tsv", d, min_mapq))
    pairs = write_pairs(pairs_db / f"c.{how}.pairs", pairs_text(d), how)
    for mt in (False, True):
        _shared.CONFIG["multitasking"] = mt
        for part in (1 << 25, 5000, 333):
            tracks._PAIRS_PART_SIZE = part
            assert import_md5(pairs, min_mapq=min_mapq)[0] == ref, (mt, part)


@pytest.mark.parametrize("how", ["plain", "bgzf"])
def test_every_line_read_once_whatever_the_parts(pairs_db, how):
    """Parts of a few bytes: most hold no newline, or no block start, and lines cross them"""
    d = random_pairs(300, 2)
    ref, _ = import_md5(write_intervals(pairs_db / "c.tsv", d))
    pairs = write_pairs(pairs_db / "c.pairs", pairs_text(d), how, block=200)
    _shared.CONFIG["multitasking"] = False
    for part in (1, 2, 7, 64, 199, 1001):
        tracks._PAIRS_PART_SIZE = part
        assert import_md5(pairs)[0] == ref, part


def test_crlf_and_no_final_newline(pairs_db):
    d = random_pairs(500, 3)
    ref, _ = import_md5(write_intervals(pairs_db / "c.tsv", d))
    text = pairs_text(d)
    pairs = pairs_db / "c.pairs"
    pairs.write_bytes(text.rstrip("\n").replace("\n", "\r\n").encode())
    for part in (1 << 25, 100):
        tracks._PAIRS_PART_SIZE = part
        assert import_md5(str(pairs))[0] == ref


def test_several_files_and_a_tsv(pairs_db):
    d = random_pairs(3000, 4)
    ref, _ = import_md5(write_intervals(pairs_db / "c.tsv", d))
    a, b, c = d.iloc[:1000], d.iloc[1000:2000], d.iloc[2000:]
    files = [
        write_pairs(pairs_db / "a.pairs.gz", pairs_text(a), "bgzf"),
        write_intervals(pairs_db / "b.tsv", b),
        write_pairs(pairs_db / "c.pairs.gz", pairs_text(c), "gzip"),
    ]
    tracks._PAIRS_PART_SIZE = 2000
    for mt in (False, True):
        _shared.CONFIG["multitasking"] = mt
        assert import_md5(files)[0] == ref


def test_column_names(pairs_db):
    """The specification's chr1 / chr2, columns in another order, and no #columns line (columns 2 - 5)"""
    d = random_pairs(1000, 5)
    ref, _ = import_md5(write_intervals(pairs_db / "c.tsv", d))
    spec = write_pairs(pairs_db / "spec.pairs", pairs_text(d, columns=PAIRTOOLS_COLUMNS.replace("chrom", "chr")))
    assert import_md5(spec)[0] == ref
    no_columns = write_pairs(pairs_db / "none.pairs", pairs_text(d, columns=None))
    assert import_md5(no_columns)[0] == ref

    order = ["mapq2", "pos2", "readID", "chrom2", "mapq1", "chrom1", "pos1", "strand1", "strand2", "pair_type"]
    shuffled = write_pairs(pairs_db / "shuffled.pairs", pairs_text(d[order], columns=" ".join(order)))
    assert import_md5(shuffled)[0] == ref
    ref30, _ = import_md5(write_intervals(pairs_db / "c30.tsv", d, 30))
    assert import_md5(shuffled, min_mapq=30)[0] == ref30


def test_min_mapq_needs_pairs_with_mapq_columns(pairs_db):
    d = random_pairs(100, 6)
    tsv = write_intervals(pairs_db / "c.tsv", d)
    seven = "readID chrom1 pos1 chrom2 pos2 strand1 strand2"
    no_mapq = write_pairs(pairs_db / "c.pairs", pairs_text(d.iloc[:, :7], columns=seven))
    with pytest.raises(ValueError, match="no mapq1 and mapq2 columns"):
        pm.gtrack_2d_import_contacts("pairs_bad", "test", no_mapq, min_mapq=30)
    with pytest.raises(ValueError, match="not a .pairs file"):
        pm.gtrack_2d_import_contacts("pairs_bad", "test", tsv, min_mapq=1)
    fends = pairs_db / "fends.tsv"
    fends.write_text("fend\tchr\tcoord\n1\tchr1\t100\n")
    with pytest.raises(ValueError, match="not a .pairs file"):
        pm.gtrack_2d_import_contacts("pairs_bad", "test", tsv, fends=str(fends), min_mapq=30)
    for bad in (-1, 1.5, "30", True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="min_mapq"):
            pm.gtrack_2d_import_contacts("pairs_bad", "test", no_mapq, min_mapq=bad)
    # 0 needs no mapq columns
    assert import_md5(no_mapq)[0] == import_md5(tsv)[0]
    assert not pm.gtrack_exists("pairs_bad")


def test_all_filtered_out(pairs_db):
    d = random_pairs(100, 7, unmapped_every=0)
    d["mapq1"] = 10
    pairs = write_pairs(pairs_db / "c.pairs", pairs_text(d))
    with pytest.raises(ValueError, match="MAPQ of at least 30"):
        pm.gtrack_2d_import_contacts("pairs_bad", "test", pairs, min_mapq=30)
    header_only = write_pairs(pairs_db / "h.pairs", pairs_text(d.iloc[:0]))
    with pytest.raises(ValueError, match="No contacts were read"):
        pm.gtrack_2d_import_contacts("pairs_bad", "test", header_only)
    assert not pm.gtrack_exists("pairs_bad")


def test_unmapped_and_unknown_chromosomes(pairs_db):
    """"!" (an unmapped read) is skipped without a report; a chromosome the database lacks is reported"""
    d = random_pairs(200, 9, unknown_frac=0)
    pairs = write_pairs(pairs_db / "c.pairs", pairs_text(d))
    assert (d["chrom2"] == "!").any()
    _, caught = import_md5(pairs)
    assert caught == []
    d.loc[d.index[:3], "chrom1"] = "chr7"
    pairs = write_pairs(pairs_db / "c7.pairs", pairs_text(d))
    ref, _ = import_md5(write_intervals(pairs_db / "c.tsv", d))
    got, caught = import_md5(pairs)
    assert got == ref
    assert len(caught) == 1 and "chr7" in caught[0] and "!" not in caught[0].split("chr7")[0]


def test_chromsize_mismatch_warns(pairs_db):
    d = random_pairs(200, 10)
    sizes = {**CHROMS, "chr2": 900_000, "chrM": 16569}
    pairs = write_pairs(pairs_db / "c.pairs", pairs_text(d, chromsizes=sizes))
    ref, _ = import_md5(write_intervals(pairs_db / "c.tsv", d))
    got, caught = import_md5(pairs)
    assert got == ref
    assert len(caught) == 1
    assert "chr2 (900000 bp in the file, 800000 in the database)" in caught[0] and "chr1" not in caught[0]


@pytest.mark.parametrize("how", ["plain", "bgzf"])
def test_malformed_lines(pairs_db, how):
    good = "r1\tchr1\t100\tchr2\t200\t+\t-\tUU\t60\t60\n"
    tracks._PAIRS_PART_SIZE = 1 << 25
    cases = [
        ("r2\tchr1\t0\tchr2\t200\t+\t-\tUU\t60\t60\n", r"line 10: pos1 0 is outside chr1 \(1 - 1000000"),
        ("r2\tchr1\t100\tchr2\t800001\t+\t-\tUU\t60\t60\n", r"line 10: pos2 800001 is outside chr2"),
        ("r2\tchr1\tx\tchr2\t200\t+\t-\tUU\t60\t60\n", "line 10: invalid pos1"),
        ("r2\tchr1\t.\tchr2\t200\t+\t-\tUU\t60\t60\n", "line 10: invalid pos1"),
        ("r2\tchr1\t100\tchr2\n", "line 10: 4 columns, fewer than the 5"),
        ("#late header\n", "line 10: a header line after the data lines"),
    ]
    for i, (bad, msg) in enumerate(cases):
        text = pairs_header() + good + bad + good
        pairs = write_pairs(pairs_db / f"bad{i}.pairs", text, how)
        with pytest.raises(ValueError, match=msg):
            pm.gtrack_2d_import_contacts("pairs_bad", "test", pairs)

    bad_mapq = pairs_header() + good + "r2\tchr1\t100\tchr2\t200\t+\t-\tUU\t.\t60\n"
    pairs = write_pairs(pairs_db / "badq.pairs", bad_mapq, how)
    with pytest.raises(ValueError, match="line 10: invalid mapq1"):
        pm.gtrack_2d_import_contacts("pairs_bad", "test", pairs, min_mapq=1)

    # in a part that does not start the file the line is quoted (the header of a bgzipped file is read
    # by inflating 1 MB, and the first part ends after what was inflated)
    d = random_pairs(40000, 11, unmapped_every=0)
    text = pairs_text(d) + "r2\tchr1\tx\tchr2\t200\t+\t-\tUU\t60\t60\n"
    pairs = write_pairs(pairs_db / "badlate.pairs", text, how)
    tracks._PAIRS_PART_SIZE = 4000
    with pytest.raises(ValueError, match=r'line "r2\tchr1\tx\tchr2.*": invalid pos1'):
        pm.gtrack_2d_import_contacts("pairs_bad", "test", pairs)
    assert not pm.gtrack_exists("pairs_bad")


def test_bad_header(pairs_db):
    d = random_pairs(10, 12)
    for columns, msg in [
        ("readID chrom1 pos1 chrom2 strand1 strand2", "has no pos2 column"),
        ("readID chrom1 pos1 chrom2 pos2 chr1", "column chr1 appears more than once"),
    ]:
        pairs = write_pairs(pairs_db / "c.pairs", pairs_text(d, columns=columns))
        with pytest.raises(ValueError, match=msg):
            pm.gtrack_2d_import_contacts("pairs_bad", "test", pairs)
    pairs = write_pairs(pairs_db / "c.pairs", pairs_text(d, extra_header=f"#columns: {PAIRTOOLS_COLUMNS}\n"))
    with pytest.raises(ValueError, match="a second #columns line"):
        pm.gtrack_2d_import_contacts("pairs_bad", "test", pairs)


def test_truncated_or_corrupt_bgzf(pairs_db):
    d = random_pairs(3000, 13)
    data = pairs_text(d).encode()
    path = pairs_db / "c.pairs.gz"
    write_bgzf(path, data, 1500)
    whole = path.read_bytes()
    _shared.CONFIG["multitasking"] = False
    for part in (1 << 25, 3000):
        tracks._PAIRS_PART_SIZE = part

        path.write_bytes(whole[:-len(BGZF_EOF)])   # cut at a block boundary: only the end-of-file block tells
        with pytest.raises(ValueError, match="does not end with the BGZF end-of-file block"):
            pm.gtrack_2d_import_contacts("pairs_bad", "test", str(path))

        cut = whole[:len(whole) // 2] + BGZF_EOF   # a block cut short
        path.write_bytes(cut)
        with pytest.raises(ValueError, match="corrupt"):
            pm.gtrack_2d_import_contacts("pairs_bad", "test", str(path))

        flipped = bytearray(whole)
        flipped[len(whole) * 3 // 4] ^= 0x55     # a byte of deflate data
        path.write_bytes(bytes(flipped))
        with pytest.raises(ValueError, match="corrupt"):
            pm.gtrack_2d_import_contacts("pairs_bad", "test", str(path))

    gz = gzip.compress(data)
    path.write_bytes(gz[:len(gz) // 2])
    with pytest.raises(ValueError, match="truncated or corrupt"):
        pm.gtrack_2d_import_contacts("pairs_bad", "test", str(path))
    assert not pm.gtrack_exists("pairs_bad")


def test_created_by(pairs_db):
    d = random_pairs(100, 14)
    pairs = write_pairs(pairs_db / "c.pairs", pairs_text(d))
    pm.gtrack_2d_import_contacts("pairs_attr", "test", pairs, min_mapq=20)
    assert pm.gtrack_attr_get("pairs_attr", "created.by").endswith(", NULL, True, min.mapq=20)")
    pm.gtrack_rm("pairs_attr", force=True)
    pm.gtrack_2d_import_contacts("pairs_attr", "test", pairs)
    assert pm.gtrack_attr_get("pairs_attr", "created.by").endswith(", NULL, True)")
    pm.gtrack_rm("pairs_attr", force=True)


def _logged(caplog, files, **kwargs):
    """import_md5, and the messages of the import about duplicates"""
    caplog.clear()
    with caplog.at_level("INFO", logger="pymisha"):
        md5 = import_md5(files, **kwargs)[0]
    return md5, [r.getMessage() for r in caplog.records if "duplicates" in r.getMessage()]


def test_lines_marked_as_duplicates_are_skipped_and_counted(pairs_db, caplog):
    def message(n, name):
        return [f"{n} line(s) in {name} are marked as duplicates (pair_type DD) and were skipped."]

    d = random_pairs(3000, 21)
    # pairtools marks duplicates of every kind of pair as DD, and codes of other pairs share its letters
    rng = np.random.default_rng(60427)
    d["pair_type"] = rng.choice(["UU", "DD", "UR", "RU", "dd", "D", "DDx", "XX", ""], len(d))
    dup = d["pair_type"] == "DD"
    for min_mapq in (0, 30):
        ref = import_md5(write_intervals(pairs_db / "ref.tsv", d[~dup], min_mapq))[0]
        for how in ("plain", "gzip", "bgzip"):
            pairs = write_pairs(pairs_db / f"{how}.pairs", pairs_text(d), how)
            for tracks._PAIRS_PART_SIZE in (10_000, 10**9):
                assert _logged(caplog, pairs, min_mapq=min_mapq) == (ref, message(dup.sum(), pairs))

    # pair_type as the last column, with CRLF line ends, and two files
    last = d[["readID", "chrom1", "pos1", "chrom2", "pos2", "strand1", "strand2", "pair_type"]]
    columns = " ".join(last.columns)
    pairs = write_pairs(pairs_db / "last.pairs", pairs_text(last, columns).replace("\n", "\r\n"))
    ref = import_md5(write_intervals(pairs_db / "ref.tsv", pd.concat([d[~dup], d[~dup]])))[0]
    assert _logged(caplog, [pairs, pairs]) == (ref, message(2 * dup.sum(), f"{pairs} and 1 other file(s)"))

    # a line that ends before its pair_type is not a duplicate
    text = pairs_header(columns) + "a\tchr1\t10\tchr1\t20\t+\t-\tDD\nb\tchr1\t10\tchr1\t30\t+\t-\n"
    pm.gtrack_2d_import_contacts("short", "", write_pairs(pairs_db / "short.pairs", text))
    assert pm.gextract("short", pm.gintervals_2d("chr1", 0, 15, "chr1", 0, 100))["start2"].tolist() == [29]


def test_without_a_pair_type_column_every_line_is_a_contact(pairs_db, caplog):
    d = random_pairs(500, 22, unknown_frac=0)
    d["pair_type"] = "DD"
    ref = import_md5(write_intervals(pairs_db / "ref.tsv", d))[0]
    for columns in (None, PAIRTOOLS_COLUMNS.replace("pair_type", "other")):
        assert _logged(caplog, write_pairs(pairs_db / "c.pairs", pairs_text(d, columns))) == (ref, [])

    # nothing but duplicates
    pairs = write_pairs(pairs_db / "dd.pairs", pairs_text(d))
    with pytest.raises(ValueError, match=r"No contacts were read.*500 line\(s\) marked as duplicates"):
        pm.gtrack_2d_import_contacts("pairs_bad", "", pairs)
    assert not pm.gtrack_exists("pairs_bad")
