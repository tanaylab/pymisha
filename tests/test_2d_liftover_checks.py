"""2D tracks in both formats, damaged track files, unreadable input files, and the checks and
row order of the liftover functions."""

import os
import shutil
import struct
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

SIZES = {"chr1": 1_000_000, "chr2": 3000, "chr10": 3000}


def _db(root, fmt="per-chromosome", sizes=SIZES):
    fastas = []
    seqs = root.parent / f"{root.name}_fasta"
    seqs.mkdir()
    for chrom, n in sizes.items():
        fa = seqs / f"{chrom}.fasta"
        fa.write_text(f">{chrom}\n{'A' * n}\n")
        fastas.append(str(fa))
    pm.gdb_create(str(root), fastas, db_format=fmt)
    pm.gdb_init(str(root))
    return root


@pytest.fixture()
def db(tmp_path):
    return _db(tmp_path / "db")


def _contacts(n, seed=60427):
    xy = np.unique(np.random.default_rng(seed).integers(0, SIZES["chr1"], (n, 2)), axis=0)
    return pd.DataFrame({
        "chrom1": "chr1", "start1": xy[:, 0], "end1": xy[:, 0] + 1,
        "chrom2": "chr1", "start2": xy[:, 1], "end2": xy[:, 1] + 1, "v": 1.0})


def _import(track, df, tmp_path):
    f = tmp_path / f"{track}.tsv"
    df.to_csv(f, sep="\t", index=False)
    pm.gtrack_2d_import(track, "", str(f))


def _identity(path, size=SIZES["chr1"], src="chr1"):
    path.write_text(f"chain 1 {src} {size} + 0 {size} chr1 {size} + 0 {size} 1\n{size}\n\n")
    return str(path)


# --------------------------------------------------------------------------- gcis_decay

@pytest.mark.parametrize("band", [None, (-300_000, 20_000)])
def test_gcis_decay_of_a_1d_scope_counts_an_indexed_track(db, tmp_path, band):
    _import("t", _contacts(3000), tmp_path)
    breaks = [0, 1000, 100_000, 1_000_000]
    src = pm.gintervals("chr1", [0, 500_000], [400_000, 900_000])
    dom = pm.gintervals("chr1", 0, 700_000)

    def decay():
        return [np.asarray(pm.gcis_decay("t", breaks, src, dom, intervals=scope, band=band))
                for scope in (pm.gintervals_all(), pm.gintervals("chr1", 0, 600_000), None)]

    want = decay()
    assert want[0].sum() > 0
    np.testing.assert_array_equal(want[0], want[2])
    pm.gtrack_2d_convert_to_indexed("t", remove_old=True)
    assert not os.path.exists(db / "tracks/t.track/chr1-chr1")
    for got, expected in zip(decay(), want, strict=True):
        np.testing.assert_array_equal(got, expected)


# --------------------------------------------------------------------------- damaged files

def _point_kids(path, target_of_top):
    """Points the four kids of the top node of a pair file at target_of_top(top node's offset)."""
    b = bytearray(path.read_bytes())
    chunk = struct.unpack_from("<q", b, 12)[0]          # signature, number of objects, root chunk
    top = struct.unpack_from("<q", b, chunk + 8)[0]     # chunk: size, offset of its top node
    node = chunk + top
    assert b[node] == 0, "the top node is a leaf"
    old = struct.unpack_from("<4q", b, node + 72)
    struct.pack_into("<4q", b, node + 72, *target_of_top(top, old))
    path.write_bytes(b)


_CYCLE = """
import sys, pymisha as pm
pm.gdb_init(sys.argv[1]); pm.CONFIG["progress"] = False; pm.CONFIG["multitasking"] = False
scope = pm.gintervals_2d("chr1", 0, 1000000, "chr1", 0, 1000000)
pm.gvtrack_create("first", "t", "first"); pm.gvtrack_create("area", "t", "area")
calls = dict(
    track=lambda: pm.gextract("t", scope),
    grid=lambda: pm.gextract("t", scope, iterator=(50000, 50000)),
    band=lambda: pm.gextract("area", scope, iterator=(50000, 50000), band=(-300000, 300000)),
    first=lambda: pm.gextract("first", scope, iterator=(50000, 50000)),
    insulation=lambda: pm.gtrack_2d_gen_insu_track("t", 20000, 1000, new_track="ins"),
    lift=lambda: pm.gtrack_liftover("lifted", "", sys.argv[1] + "/tracks/t.track", sys.argv[1] + "/id.chain"),
)
try:
    calls[sys.argv[2]]()
    print("no error")
except Exception as e:
    print("raised", type(e).__name__, e)
print("lifted" in pm.gtrack_ls())
"""


@pytest.mark.parametrize("kids", ["cycle", "same leaf"])
def test_a_tree_that_points_at_itself_is_an_error(db, tmp_path, kids):
    """The walkers recurse: a node above among the kids of a node overflowed the stack."""
    _import("t", _contacts(3000), tmp_path)
    _identity(db / "id.chain")
    _point_kids(db / "tracks/t.track/chr1-chr1",
                (lambda top, old: [top] * 4) if kids == "cycle" else (lambda top, old: [old[0]] * 4))
    whats = ["track", "grid", "band", "first", "insulation", "lift"] if kids == "cycle" else ["lift"]
    for what in whats:
        r = subprocess.run([sys.executable, "-c", _CYCLE, str(db), what], capture_output=True, text=True, timeout=300)
        if what == "insulation" and "has no attribute" in r.stdout:
            pytest.fail(r.stdout)
        assert r.returncode == 0, (what, r.returncode, r.stderr[-500:])
        assert "raised" in r.stdout and "2D track file" in r.stdout, (what, r.stdout)
        assert r.stdout.split()[-1] == "False"


@pytest.mark.parametrize("fmt", ["per-pair", "indexed"])
@pytest.mark.parametrize("rects", [False, True])
def test_liftover_of_a_cut_2d_track_raises(db, tmp_path, fmt, rects):
    """A failed seek past the end of the file left the reader at the first chunk, and the new
    track held a part of the contacts."""
    df = _contacts(30_000)
    if rects:   # disjoint 2-wide cells
        df = pd.DataFrame({"chrom1": "chr1", "start1": np.repeat(np.arange(0, 1_000_000, 5000), 150)})
        df["end1"] = df["start1"] + 2000
        df["chrom2"] = "chr1"
        df["start2"] = np.tile(np.arange(0, 750_000, 5000), 200)
        df["end2"] = df["start2"] + 2000
        df["v"] = 1.0
    _import("t", df, tmp_path)
    if fmt == "indexed":
        pm.gtrack_2d_convert_to_indexed("t", remove_old=True)
    src = db / "tracks/t.track"
    data = src / ("track.dat" if fmt == "indexed" else "chr1-chr1")
    chain = _identity(tmp_path / "id.chain")
    pm.gtrack_liftover("whole", "", str(src), chain)
    assert len(pm.gextract("whole", pm.gintervals_2d_all())) == len(df)
    whole = data.read_bytes()
    for part in (0.99, 0.5, 0.2, 0.01):
        data.write_bytes(whole[:int(len(whole) * part)])
        with pytest.raises((ValueError, RuntimeError, pm.error)):
            pm.gtrack_liftover("lifted", "", str(src), chain)
        assert not pm.gtrack_exists("lifted")
        assert not (db / "tracks/lifted.track").exists()


@pytest.mark.parametrize("damage", ["cut data", "unknown chromosome"])
def test_liftover_of_a_damaged_indexed_1d_track_raises(tmp_path, damage):
    """The error closed the data file twice, which aborted the process."""
    src = _db(tmp_path / "src", "indexed")
    iv = pm.gintervals(["chr2", "chr10"], 0, 3000)
    pm.gtrack_create_dense("d", "", iv, [1.0, 2.0], 10)
    track = src / "tracks/d.track"
    if damage == "cut data":
        os.truncate(track / "track.dat", os.path.getsize(track / "track.dat") - 100)
    else:   # the track is moved to a database of one chromosome
        _db(tmp_path / "small", "indexed", {"chr1": SIZES["chr1"]})
        shutil.copytree(track, tmp_path / "small/tracks/d.track")
        track = tmp_path / "small/tracks/d.track"
    _db(tmp_path / "tgt")
    code = ("import sys, pymisha as pm\npm.gdb_init(sys.argv[1])\n"
            "try:\n    pm.gtrack_liftover('l', '', sys.argv[2], sys.argv[3])\n"
            "except ValueError as e:\n    print('raised', e)\n")
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "tgt"), str(track), _identity(tmp_path / "c.chain")],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.startswith("raised"), r.stdout


# --------------------------------------------------------------------------- unreadable input files

_IMPORT = """
import sys, pymisha as pm
pm.gdb_init(sys.argv[1]); pm.CONFIG["progress"] = False; pm.CONFIG["multitasking"] = False
try:
    if sys.argv[2] == "import":
        pm.gtrack_2d_import("t", "", sys.argv[3])
    else:
        pm.gtrack_2d_import_contacts("t", "", sys.argv[3], fends=sys.argv[4] if len(sys.argv) > 4 else None)
    print("no error")
except Exception as e:
    print("raised", e)
print(pm.gtrack_exists("t"))
"""


# The read of the input file that fails first: one after the header and the look at the format
READS = {"import": 3, "contacts": 5, "contacts by fends": 7, "fends": 3}


@pytest.mark.skipif(shutil.which("strace") is None, reason="strace makes the reads fail")
@pytest.mark.parametrize("kind", ["import", "contacts", "contacts by fends", "fends"])
def test_a_read_error_in_an_import_file_is_not_its_end(db, tmp_path, kind):
    n = 60_000
    x = np.arange(n)
    if kind in ("import", "contacts"):
        df = pd.DataFrame({"chrom1": "chr1", "start1": x, "end1": x + 1,
                           "chrom2": "chr1", "start2": x, "end2": x + 1, "v": 1})
        fends = None
    else:
        fends = tmp_path / "fends"
        pd.DataFrame({"fend": x, "chr": "chr1", "coord": x}).to_csv(fends, sep="\t", index=False)
        df = pd.DataFrame({"fend1": x[:-1], "fend2": x[1:], "count": 1})
    f = tmp_path / "in.tsv"
    df.to_csv(f, sep="\t", index=False)
    failing = fends if kind == "fends" else f
    what = "import" if kind == "import" else "contacts"
    args = [sys.executable, "-c", _IMPORT, str(db), what, str(f)] + ([str(fends)] if fends else [])

    # every read of the file from that one on fails
    strace = ["strace", "-f", "-o", str(tmp_path / "log"), "-P", str(failing), "-e", "trace=read",
              "-e", f"inject=read:error=EIO:when={READS[kind]}+"]
    if subprocess.run([*strace, "true"], capture_output=True).returncode:
        pytest.skip("strace is not allowed to trace")
    r = subprocess.run([*strace, *args], capture_output=True, text=True, timeout=600)
    assert "EIO" in (tmp_path / "log").read_text()
    assert r.stdout.startswith("raised"), r.stdout + r.stderr[-500:]
    assert str(failing) in r.stdout
    assert r.stdout.split()[-1] == "False"


# --------------------------------------------------------------------------- liftover

@pytest.mark.parametrize("fmt", ["per-chromosome", "indexed"])
@pytest.mark.parametrize("kind", ["dense", "sparse", "points"])
def test_a_chain_without_the_source_chromosomes_warns(tmp_path, monkeypatch, fmt, kind):
    src = _db(tmp_path / "src", fmt)
    if kind == "dense":
        pm.gtrack_create_dense("t", "", pm.gintervals("chr1", 0, 100), [1.0], 20)
    elif kind == "sparse":
        pm.gtrack_create_sparse("t", "", pm.gintervals("chr1", 0, 100), [1.0])
    else:
        pm.gtrack_2d_create("t", "", pm.gintervals_2d("chr1", 0, 1, "chr1", 0, 1), [1.0])
    track = str(src / "tracks/t.track")
    tgt = _db(tmp_path / "tgt")
    other = _identity(tmp_path / "other.chain", src="NC_1")
    runs = [("cpp", "0")] + ([("py", "1")] if kind != "points" else [])
    for name, py in runs:
        monkeypatch.setenv("PYMISHA_FORCE_PY_LIFTOVER_TRACK", py)
        with pytest.warns(UserWarning, match="None of the source track's chromosomes .*for example NC_1") as rec:
            pm.gtrack_liftover(name, "", track, other)
        assert len(rec) == 1
        if kind == "points":
            continue
        info = pm.gtrack_info(name)
        assert info["type"] == kind
        if kind == "dense":
            assert info["bin_size"] == 20
        assert pm.gextract(name, pm.gintervals_all(), iterator=20 if kind == "dense" else name) is None \
            or pm.gsummary(name)["Total intervals"] == pm.gsummary(name)["NaN intervals"]
    monkeypatch.setenv("PYMISHA_FORCE_PY_LIFTOVER_TRACK", "0")
    # a name with the "chr" prefix toggled is the chromosome: no warning
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pm.gtrack_liftover("toggled", "", track, _identity(tmp_path / "toggled.chain", src="1"))
    if kind != "points":
        assert pm.gsummary("toggled")["Total intervals"] - pm.gsummary("toggled")["NaN intervals"] > 0
    assert tgt.exists()


# Three chains from two source chromosomes, "sB" named before "sA", to chr1, chr10 and chr2
ORDER_CHAIN = ("chain 100 sB 500 + 0 100 chr1 1000000 + 0 100 1\n100\n\n"
               "chain 100 sA 500 + 0 100 chr10 3000 + 0 100 2\n100\n\n"
               "chain 100 sA 500 + 100 200 chr2 3000 + 0 100 2\n100\n\n")


def test_liftover_rows_are_in_the_order_of_r(db, tmp_path):
    """R numbers the source chromosomes in the order the chain names them; with canonic it orders
    the target chromosomes as the database does. The expected rows are R misha's (875c4a81)."""
    f = tmp_path / "x.chain"
    f.write_text(ORDER_CHAIN)
    assert pm.gintervals_all()["chrom"].astype(str).tolist() == ["chr1", "chr2", "chr10"]
    iv = pd.DataFrame({"chrom": ["sA", "sB"], "start": [0, 0], "end": [200, 100]})
    rows = {canonic: pm.gintervals_liftover(iv, str(f), canonic=canonic)[["chrom", "intervalID", "chain_id"]]
            .astype({"chrom": str}).values.tolist() for canonic in (False, True)}
    assert rows[False] == [["chr1", 2, 1], ["chr10", 1, 2], ["chr2", 1, 2]]
    assert rows[True] == [["chr2", 1, 2], ["chr10", 1, 2], ["chr1", 2, 1]]


@pytest.mark.skipif(sys.platform == "darwin", reason="libc++ sorts equal elements in another order")
def test_liftover_orders_equal_starts_as_r(db, tmp_path):
    """Intervals that start together: R's std::sort of more than 16 leaves them in this order (misha 875c4a81)."""
    f = tmp_path / "x.chain"
    f.write_text("chain 100 sA 500 + 0 500 chr1 1000000 + 0 500 1\n500\n\n")
    start = np.array([7, 3, 7, 3, 5] * 5)
    iv = pd.DataFrame({"chrom": "sA", "start": start, "end": start + np.arange(1, 26)})
    got = pm.gintervals_liftover(iv, str(f))
    assert got["intervalID"].tolist() == [
        2, 24, 4, 22, 7, 19, 9, 17, 12, 14, 25, 20, 15, 10, 5, 13, 11, 16, 18, 8, 6, 21, 23, 3, 1]


def test_canonic_puts_missing_ids_first(db, tmp_path):
    """Two source intervals land on chr1:50-60: its intervalID is missing, and R's canonic order puts it first."""
    f = tmp_path / "x.chain"
    f.write_text("chain 100 sA 500 + 0 100 chr1 1000000 + 0 100 1\n100\n\n"
                 "chain 100 sB 500 + 0 100 chr1 1000000 + 50 150 2\n100\n\n")
    iv = pd.DataFrame({"chrom": ["sA", "sB"], "start": [0, 0], "end": [60, 40], "v": [1.0, 3.0]})
    got = pm.gintervals_liftover(iv, str(f), tgt_overlap_policy="keep", canonic=True, value_col="v")
    assert got[["start", "end", "v"]].values.tolist() == [[50, 60, 2], [0, 50, 1], [60, 90, 3]]
    assert got["intervalID"].isna().tolist() == [True, False, False]
    assert got["intervalID"].tolist()[1:] == [1, 2]


def test_2d_track_liftover_reads_the_source_in_the_order_of_the_chain(tmp_path):
    """Two source chromosomes land on one target point: "first" is of the one the chain names first,
    wherever its blocks lie. The expected values are R misha's (875c4a81)."""
    src = _db(tmp_path / "src", sizes={"sA": 1000, "sB": 1000, "sC": 1000})
    names = ["sA", "sB", "sC"]
    pairs = pd.DataFrame([(a, 5, 6, b, 5, 6) for a in names for b in names],
                         columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2"])
    pm.gtrack_2d_create("p", "", pairs, [10.0 * i + j for i in range(3) for j in range(3)])
    _db(tmp_path / "tgt", sizes={"chr1": 1000, "chr2": 1000})
    chain = pd.DataFrame({"chrom": ["chr2", "chr1", "chr1"], "start": [0, 12, 11], "end": 100, "strand": 1,
                          "chromsrc": ["sC", "sB", "sA"], "startsrc": [0, 2, 1], "endsrc": [100, 90, 90],
                          "strandsrc": 1, "chain_id": [1, 2, 3], "score": 100.0})
    for agg, want in (("first", [11, 12, 21, 22]), ("last", [0, 2, 20, 22])):
        pm.gtrack_liftover(agg, "", str(src / "tracks/p.track"), chain, tgt_overlap_policy="keep", multi_target_agg=agg)
        assert pm.gextract(agg, pm.gintervals_2d_all())[agg].tolist() == want
