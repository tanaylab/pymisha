"""gtrack_2d_import_contacts(fends=) with .pairs files: read pairs assigned to restriction fragment ends.

The rule is that of the old script sampair2adj.pl (see the docstring). Three references:

- test_data/redb/sampair2adj holds read pairs and the fend1/fend2/count file that the script itself wrote for
  them (make_reference.py there);
- old_fends(), the script's search written out bin by bin, gives the fend pairs of random read pairs. Imported
  through the "fends-value" format they must give the same track files, byte for byte;
- cases worked out by hand.
"""

import gzip
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from test_import_contacts_pairs import PAIRTOOLS_COLUMNS, import_md5, pairs_header, write_pairs

import pymisha as pm
from pymisha import _shared, tracks

DATA = Path(__file__).parent / "test_data" / "redb"
CONFIG_KEYS = ("multitasking", "max_processes")


@pytest.fixture(autouse=True)
def _restore():
    saved = {k: _shared.CONFIG.get(k) for k in CONFIG_KEYS}
    saved_part = tracks._PAIRS_PART_SIZE
    _shared.CONFIG["max_processes"] = 4
    yield
    _shared.CONFIG.update(saved)
    tracks._PAIRS_PART_SIZE = saved_part
    pm.gdb_init(str(TESTDB_ROOT))


def make_genome(rng):
    """Chromosomes cut by GATC into fragments of 4 bp to 13 kb, with long ends, and one without a site"""
    genome = {}
    for chrom in ("chr1", "chr2", "chr3"):
        lens = rng.choice([4, 5, 9, 14, 15, 16, 17, 20, 25, 33, 60, 200, 700, 9000, 10_500, 13_000], 50)
        seq = ["".join(rng.choice(list("ACT"), n - 4)) + "GATC" for n in lens]
        genome[chrom] = "".join(seq) + "A" * 12_000
    genome["chr4"] = "ACT" * 500
    return genome


@pytest.fixture(scope="module")
def redb(tmp_path_factory):
    """A database with the restriction fragments that gdb_install_redb writes for it"""
    tmp = tmp_path_factory.mktemp("fends")
    genome = make_genome(np.random.default_rng(60427))
    (tmp / "genome.fa").write_text("".join(f">{c}\n{s}\n" for c, s in genome.items()))
    pm.gdb_create(str(tmp / "db"), str(tmp / "genome.fa"))
    pm.gdb_init(str(tmp / "db"))
    pm.gdb_install_redb(str(tmp / "db"), "GATC")
    fends = tmp / "db" / "seq" / "redb" / "GATC.fends"
    yield {"root": tmp / "db", "sizes": {c: len(s) for c, s in genome.items()}, "fends": str(fends)}


@pytest.fixture
def db(redb):
    pm.gdb_init(str(redb["root"]))
    return redb


def read_fragments(fends):
    d = pd.read_csv(fends, sep="\t", dtype={"chr": str})
    a, b = d[d.fend % 2 == 0].reset_index(), d[d.fend % 2 == 1].reset_index()
    assert (a.fend + 1 == b.fend).all()
    return [(f // 2, "chr" + c, s, e + 1) for f, c, s, e in zip(a.fend, a.chr, a.coord, b.coord, strict=True)]


def marked_bins(fragments):
    bins = {}
    for fid, chrom, start, end in fragments:
        if end - start >= 15:
            bins[chrom, int((start + 10) / 10)] = fid
            bins[chrom, int((end - 10) / 10)] = fid
    return bins


def old_fragment(bins, chrom, pos, strand):
    x = pos + 20 if strand == "+" else pos + 1 - 20
    x = int(x / 10)
    for dev in range(500):
        for b in (x + dev, x - dev):
            if (chrom, b) in bins:
                return bins[chrom, b]
    return None


def old_fends(d, fragments, min_mapq=0):
    """The (fend1, fend2) counts of the read pairs, and the numbers of skipped ones"""
    bins = marked_bins(fragments)
    out, skipped = Counter(), Counter()
    for r in d.itertuples():
        if r.pair_type == "DD":
            skipped["DD"] += 1
        elif "!" in (r.chrom1, r.chrom2) or "chrUn_1" in (r.chrom1, r.chrom2):
            continue
        elif min(r.mapq1, r.mapq2) < min_mapq:
            skipped["MAPQ"] += 1
        else:
            f1 = old_fragment(bins, r.chrom1, r.pos1, r.strand1)
            f2 = old_fragment(bins, r.chrom2, r.pos2, r.strand2)
            if f1 is None or f2 is None:
                skipped["unassigned"] += 1
            elif f1 == f2:
                skipped["same"] += 1
            else:
                out[tuple(sorted((2 * f1 + (r.strand1 == "+"), 2 * f2 + (r.strand2 == "+"))))] += 1
    return out, skipped


def random_reads(db, fragments, n, seed):
    rng = np.random.default_rng([60427, seed])
    sizes = db["sizes"]
    ends = {c: np.array([x for f in fragments if f[1] == c for x in f[2:]]) for c in sizes}

    def side():
        chrom = str(rng.choice(["chr1", "chr2", "chr3", "chr3", "chr4"], p=[.4, .3, .2, .08, .02]))
        kind = rng.random()
        if kind < .7 and len(ends[chrom]):
            pos = rng.choice(ends[chrom]) + rng.integers(-45, 46)
        elif kind < .75:
            pos = rng.integers(1, 60)
        else:
            pos = rng.integers(1, sizes[chrom] + 1)
        return chrom, int(min(max(pos, 1), sizes[chrom])), "+-"[rng.integers(2)]

    rows = []
    for i in range(n):
        (c1, p1, s1), (c2, p2, s2) = side(), side()
        rows.append((f"r{i}", c1, p1, c2, p2, s1, s2, "DD" if rng.random() < .05 else "UU",
                     int(rng.integers(0, 61)), int(rng.integers(0, 61))))
    d = pd.DataFrame(rows, columns=PAIRTOOLS_COLUMNS.split())
    d.loc[d.index[::97], ["chrom2", "pos2", "strand2", "pair_type", "mapq2"]] = ["!", 0, "-", "NU", 0]
    d.loc[d.index[5::101], "chrom1"] = "chrUn_1"
    return pd.concat([d, d.iloc[:n // 10]], ignore_index=True)


def text(d, db, columns=PAIRTOOLS_COLUMNS):
    return pairs_header(columns, db["sizes"]) + d.to_csv(sep="\t", header=False, index=False)


def write_adj(path, counts):
    path.write_text("fend1\tfend2\tcount\n" + "".join(f"{a}\t{b}\t{n}\n" for (a, b), n in counts.items()))
    return str(path)


def contacts_of(d, db, tmp_path):
    """The contacts of a small import as {(chrom1, start1, chrom2, start2): value}, each in one orientation"""
    pairs = write_pairs(tmp_path / "c.pairs", text(d, db))
    pm.gtrack_2d_import_contacts("fp", "", pairs, fends=db["fends"])
    e = pm.gextract("fp", pm.gintervals_2d_all())
    pm.gtrack_rm("fp", force=True)
    sides = {((str(r.chrom1), r.start1), (str(r.chrom2), r.start2)): r.fp for r in e.itertuples()}
    return {(*a, *b): v for (a, b), v in sides.items() if a <= b}


def reads(*pairs):
    """(chrom1, pos1, strand1, chrom2, pos2, strand2) tuples as the lines of a .pairs file"""
    rows = [(f"r{i}", c1, p1, c2, p2, s1, s2, "UU", 60, 60) for i, (c1, p1, s1, c2, p2, s2) in enumerate(pairs)]
    return pd.DataFrame(rows, columns=PAIRTOOLS_COLUMNS.split())


def test_the_track_of_the_old_script(tmp_path):
    """The script's own fend1/fend2/count file, imported, against the direct import"""
    fasta = tmp_path / "genome.fa"
    fasta.write_bytes(gzip.decompress((DATA / "genome.fa.gz").read_bytes()))
    pm.gdb_create(str(tmp_path / "db"), str(fasta), db_format="per-chromosome")
    pm.gdb_init(str(tmp_path / "db"))
    pm.gdb_install_redb(str(tmp_path / "db"), "GATC")
    fends = str(tmp_path / "db" / "seq" / "redb" / "GATC.fends")
    assert Path(fends).read_bytes() == (DATA / "old_scripts" / "GATC.fends").read_bytes()
    adj = tmp_path / "GATC.adj"
    adj.write_bytes(gzip.decompress((DATA / "sampair2adj" / "GATC.adj.gz").read_bytes()))
    want, _ = import_md5(str(adj), fends=fends)
    got, _ = import_md5(str(DATA / "sampair2adj" / "GATC.pairs.gz"), fends=fends)
    assert got == want

    # the model of the other tests is the script too
    d = pd.read_csv(DATA / "sampair2adj" / "GATC.pairs.gz", sep="\t", comment="#", header=None,
                    names=PAIRTOOLS_COLUMNS.split()[:7])
    counts, _ = old_fends(d.assign(pair_type="UU", mapq1=60, mapq2=60), read_fragments(fends))
    script = pd.read_csv(adj, sep="\t")
    assert counts == {(a, b): n for a, b, n in script.itertuples(index=False)}


@pytest.mark.parametrize("min_mapq", [0, 20])
def test_equals_the_import_of_the_fend_pairs(db, tmp_path, caplog, min_mapq):
    fragments = read_fragments(db["fends"])
    d = random_reads(db, fragments, 6000, 1)
    counts, skipped = old_fends(d, fragments, min_mapq)
    assert all(skipped[k] > 20 for k in ("DD", "unassigned", "same")) and sum(counts.values()) > 1000
    ref, _ = import_md5(write_adj(tmp_path / "c.adj", counts), fends=db["fends"])
    for how in ("plain", "gzip", "bgzf"):
        pairs = write_pairs(tmp_path / f"c.{how}.pairs", text(d, db), how)
        for mt in (False, True):
            _shared.CONFIG["multitasking"] = mt
            for part in (1 << 25, 5000, 333):
                tracks._PAIRS_PART_SIZE = part
                caplog.clear()
                with caplog.at_level(logging.INFO):
                    got, _ = import_md5(pairs, fends=db["fends"], min_mapq=min_mapq)
                assert got == ref, (how, mt, part)
                mapq = f"{skipped['MAPQ']} with a MAPQ below 20, " if min_mapq else ""
                assert (f"{sum(counts.values())} read pair(s) of {pairs} were assigned to the fragment ends of "
                        f"{db['fends']}. Skipped: {skipped['DD']} marked as duplicates (pair_type DD), {mapq}"
                        f"{skipped['unassigned']} with a read that has no fragment end within 5,000 bp, "
                        f"{skipped['same']} with both reads in one fragment.") in caplog.text


def test_fragment_and_end_of_a_read(tmp_path):
    """Fragments [2, 102), [102, 114) (too short), [114, 20114), [20114, 20214); chr2 [2, 1002)"""
    (tmp_path / "db" / "tracks").mkdir(parents=True)
    (tmp_path / "db" / "seq").mkdir()
    (tmp_path / "db" / "chrom_sizes.txt").write_text("chr1\t40000\nchr2\t3000\n")
    pm.gdb_init(str(tmp_path / "db"))
    fends = tmp_path / "f.fends"
    # chromosome names as the old files write them, resolved by the database
    fends.write_text("fend\tchr\tcoord\n0\t1\t2\n1\t1\t101\n2\t1\t102\n3\t1\t113\n4\t1\t114\n5\t1\t20113\n6\t1\t20114\n7\t1\t20213\n"
                     "8\t2\t2\n9\t2\t1001\n")
    db = {"sizes": {"chr1": 40000, "chr2": 3000}, "fends": str(fends)}
    mate = ("chr2", 500, "+")   # at 1001
    for pos, strand, want in [
        (30, "+", 101), (60, "+", 101), (60, "-", 2), (1, "-", 2),
        # x = 89 is in bin 8, 1 from the end's bin 9 and 4 from bin 12, the next fragment's
        (69, "+", 101),
        # x = 109 (bin 10): the bins 9 and 12
        (89, "+", 101),
        # x = 110 (bin 11), in the short fragment: the bins 9 and 12
        (90, "+", 20113), (129, "-", 114),
        # the search ends 499 bins from the marked ones (12 and 2010)
        (12 * 10 + 4999 - 20, "+", 20113), (12 * 10 + 5000 - 20, "+", None),
        (2010 * 10 - 4990 + 19, "-", 114), (2010 * 10 - 4991 + 19, "-", None),
        # after the last fragment, whose marked end is bin 2020
        (20300, "+", 20213), (20300, "-", 20114), (20200 + 4999 - 20, "+", 20213), (20200 + 5000 - 20, "+", None),
    ]:
        pair = ("chr1", pos, strand, *mate)
        if want is None:
            with pytest.raises(ValueError, match="No read pair of .* 1 with a read that has no fragment end"):
                contacts_of(reads(pair), db, tmp_path)
        else:
            assert contacts_of(reads(pair), db, tmp_path) == {("chr1", want, "chr2", 1001): 1}, (pos, strand)

    # of two ends at the same distance the higher: [2, 29) has its marks in bin 1 and [29, 1000) its first in bin 3
    fends.write_text("fend\tchr\tcoord\n0\t1\t2\n1\t1\t28\n2\t1\t29\n3\t1\t999\n8\t2\t2\n9\t2\t1001\n")
    for pos, want in [(38, 2), (39, 29)]:   # x = 19 and 20
        assert contacts_of(reads(("chr1", pos, "-", *mate)), db, tmp_path) == {("chr1", want, "chr2", 1001): 1}

    # both reads in one fragment, whatever the strands; neighbouring fragments are kept, equal contacts summed
    same = [("chr1", 200, a, "chr1", 700, b) for a in "+-" for b in "+-"]
    kept = [("chr1", 10, "-", "chr1", 700, "-")] * 2
    assert contacts_of(reads(*same, *kept), db, tmp_path) == {("chr1", 2, "chr1", 29): 2}
    with pytest.raises(ValueError, match="4 with both reads in one fragment"):
        contacts_of(reads(*same), db, tmp_path)
    pairs = write_pairs(tmp_path / "c.pairs", text(reads(*kept), db))
    with pytest.raises(ValueError, match="uplicate"):
        pm.gtrack_2d_import_contacts("fp", "", pairs, fends=str(fends), allow_duplicates=False)
    assert not pm.gtrack_exists("fp")


def test_strand_columns(db, tmp_path):
    fragments = read_fragments(db["fends"])
    d = random_reads(db, fragments, 500, 2)
    d = d[d.pair_type != "DD"]
    ref, _ = import_md5(write_adj(tmp_path / "c.adj", old_fends(d, fragments)[0]), fends=db["fends"])

    # by name, wherever they are; columns 6 and 7 without a #columns line
    order = ["strand2", "mapq2", "pos2", "readID", "chrom2", "mapq1", "chrom1", "pos1", "pair_type", "strand1"]
    other = write_pairs(tmp_path / "other.pairs", text(d[order], db, " ".join(order)))
    assert import_md5(other, fends=db["fends"])[0] == ref
    none = write_pairs(tmp_path / "none.pairs", text(d, db, None))
    assert import_md5(none, fends=db["fends"])[0] == ref

    for missing in ("strand1", "strand2"):
        columns = PAIRTOOLS_COLUMNS.replace(missing, "other")
        pairs = write_pairs(tmp_path / "missing.pairs", text(d, db, columns))
        with pytest.raises(ValueError, match=f"#columns line has no {missing} column: the strands of the reads are"):
            pm.gtrack_2d_import_contacts("bad", "", pairs, fends=db["fends"])
        import_md5(pairs)   # not needed without fends
    five = write_pairs(tmp_path / "five.pairs", text(d.iloc[:, :5], db, None))
    with pytest.raises(ValueError, match="5 columns, fewer than the 7 the import reads"):
        pm.gtrack_2d_import_contacts("bad", "", five, fends=db["fends"])
    for bad in (".", "", "+-", "1"):
        e = d.head(20).copy()
        e.loc[e.index[7], "strand2"] = bad
        pairs = write_pairs(tmp_path / "strand.pairs", text(e, db))
        with pytest.raises(ValueError, match="line 17: invalid strand2"):
            pm.gtrack_2d_import_contacts("bad", "", pairs, fends=db["fends"])
    assert not pm.gtrack_exists("bad")


def test_files_of_one_kind(db, tmp_path):
    fragments = read_fragments(db["fends"])
    d = random_reads(db, fragments, 900, 3)
    counts, _ = old_fends(d, fragments)
    adj = write_adj(tmp_path / "c.adj", counts)
    ref, _ = import_md5(adj, fends=db["fends"])
    files = [write_pairs(tmp_path / "a.pairs", text(d.iloc[:300], db)),
             write_pairs(tmp_path / "b.pairs.gz", text(d.iloc[300:], db), "bgzf")]
    assert import_md5(files, fends=db["fends"])[0] == ref
    for mixed in ([files[0], adj], [adj, files[1]]):
        with pytest.raises(ValueError, match="must be all .pairs files or all of fend1, fend2 and count"):
            pm.gtrack_2d_import_contacts("bad", "", mixed, fends=db["fends"])


def test_fends_files(db, tmp_path, caplog):
    fragments = read_fragments(db["fends"])
    d = random_reads(db, fragments, 500, 4)
    pairs = write_pairs(tmp_path / "c.pairs", text(d, db))
    ref, _ = import_md5(pairs, fends=db["fends"])
    header, *lines = Path(db["fends"]).read_text().splitlines()
    fends = tmp_path / "x.fends"

    # the order of the lines and the numbers of the fragments do not matter
    np.random.default_rng(60427).shuffle(lines)
    fends.write_text("\n".join([header, *lines]) + "\n")
    assert import_md5(pairs, fends=str(fends))[0] == ref
    moved = [line.split("\t") for line in lines]
    fends.write_text("\n".join([header, *(f"{int(f) + 2 * 10**8}\t{c}\t{x}" for f, c, x in moved)]) + "\n")
    assert import_md5(pairs, fends=str(fends))[0] == ref

    for bad, msg in [
        ("0\tchr1\t2\n1\tchr1\t99\n2\tchr1\t100\n", "fend 2 is listed without fend 3"),
        ("1\tchr1\t2\n2\tchr1\t99\n", "is listed without fend"),
        ("0\tchr1\t2\n1\tchr2\t99\n", "fends 0 and 1 are the two ends of a fragment but lie on different chromosomes"),
        ("0\tchr1\t200\n1\tchr1\t99\n", "fend 1, the end of a fragment, lies before fend 0"),
        ("0\tchr1\t2\n1\tchr1\t99\n2\tchr1\t99\n3\tchr1\t300\n", r"\[2, 100\) and \[99, 301\) of chr1 overlap"),
        ("0\tchrQ\t2\n1\tchrQ\t99\n", "None of the chromosome names in .*x.fends exist"),
    ]:
        fends.write_text("fend\tchr\tcoord\n" + bad)
        with pytest.raises(ValueError, match=msg):
            pm.gtrack_2d_import_contacts("bad", "", pairs, fends=str(fends))
    assert not pm.gtrack_exists("bad")

    # a chromosome of the fends file that the database does not have
    last = max(int(line.split("\t")[0]) for line in lines)
    fends.write_text("\n".join([header, *lines, f"{last + 1}\tchr9\t5", f"{last + 2}\tchr9\t500"]) + "\n")
    got, caught = import_md5(pairs, fends=str(fends))
    assert got == ref
    assert [m for m in caught if "chr9" in m and "x.fends" in m]
    # a scaffold is a log message, as in the import of fend1/fend2/count files
    fends.write_text("\n".join([header, *lines, f"{last + 1}\tchrUn_1\t5", f"{last + 2}\tchrUn_1\t500"]) + "\n")
    with caplog.at_level(logging.INFO):
        got, caught = import_md5(pairs, fends=str(fends))
    assert got == ref and not [m for m in caught if "x.fends" in m]
    assert "x.fends do not exist in the genome database and were skipped: chrUn_1" in caplog.text


def test_created_by(db, tmp_path):
    d = random_reads(db, read_fragments(db["fends"]), 200, 5)
    pairs = write_pairs(tmp_path / "c.pairs", text(d, db))
    pm.gtrack_2d_import_contacts("fp", "", pairs, fends=db["fends"], min_mapq=5)
    assert pm.gtrack_attr_get("fp", "created.by").endswith(f'c("{pairs}"), "{db["fends"]}", True, min.mapq=5)')
    pm.gtrack_rm("fp", force=True)
