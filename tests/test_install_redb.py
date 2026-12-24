"""gdb_install_redb: byte for byte the files of the old lab scripts, and their tracks.

test_data/redb/old_scripts holds what the scripts themselves wrote (umi4cPackage's
gtrack.create_redb_tracks with its Perl scripts, run by run_old_scripts.R there) for the genome
and mappability that make_genome.py there made: mouse chrM, 30 kb of human chr21, and small contigs
with a site at base 0, at base 1 and at the last base, two sites in a row, runs of N, lower case,
no site, and fragments of 10,000,000 (left out) and 9,999,999 bases.
"""
import gzip
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared
from pymisha._db_trash import _gdb_staging_name

DATA = Path(__file__).parent / "test_data" / "redb"
SITES = ("GATC", "AAGCTT")
KINDS = ("flen", "gc", "map")


def _names(site, kinds=KINDS):
    return [f"{site}.frags", f"{site}.fends", f"{site}.frags_cont"] + [
        f"{fe}{site}_{k}" for fe in ("", "fe") for k in kinds]


def _tracks(site, kinds=KINDS):
    return [f"redb.{fe}{site}_{k}" for fe in ("", "fe") for k in kinds]


@pytest.fixture(autouse=True)
def _restore_db():
    yield
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture(scope="module")
def frozen_fasta(tmp_path_factory):
    path = tmp_path_factory.mktemp("redb") / "genome.fa"
    path.write_bytes(gzip.decompress((DATA / "genome.fa.gz").read_bytes()))
    return path


def _mapab(tmp_path):
    bedgraph = tmp_path / "mapab.bedgraph"
    bedgraph.write_bytes(gzip.decompress((DATA / "mapab.bedgraph.gz").read_bytes()))
    pm.gtrack_import("mapab", "mappability", str(bedgraph), 10)


def _records(fasta):
    out = {}
    for line in Path(fasta).read_text().splitlines():
        if line.startswith(">"):
            name = line[1:]
            out[name] = []
        else:
            out[name].append(line)
    return {k: "".join(v) for k, v in out.items()}


def _assert_tree_unchanged(root, before):
    after = _tree(root)
    after.pop("tracks/redb", None)   # an empty directory of tracks stays, as after any failed creation
    assert after == {k: v for k, v in before.items() if k != "tracks/redb"}


def _tree(root):
    """The files under a directory with their contents, without the caches and trash of tracks/."""
    return {str(p.relative_to(root)): p.read_bytes() if p.is_file() else None for p in Path(root).rglob("*")
            if not any(part.startswith((".db.cache", ".trash.", ".misha", ".pymisha"))
                       for part in p.relative_to(root).parts)}


@pytest.mark.parametrize("fmt", ["indexed", "per-chromosome"])
def test_files_and_tracks_equal_the_old_scripts(tmp_path, frozen_fasta, fmt):
    root = tmp_path / "db"
    pm.gdb_create(str(root), str(frozen_fasta), db_format=fmt)
    pm.gdb_init(str(root))
    _mapab(tmp_path)
    # the reference is in the file order of the contigs; an indexed database sorts them by name
    same_order = pm.gintervals_all()["chrom"].tolist() == list(_records(frozen_fasta))
    assert same_order == (fmt == "per-chromosome")
    for site in SITES:
        n = pm.gdb_install_redb(str(root), site, "mapab")
        want_frags = (DATA / "old_scripts" / f"{site}.frags").read_text().splitlines()
        assert n == len(want_frags)
        for name in _names(site):
            got = (root / "seq" / "redb" / name).read_bytes()
            want = (DATA / "old_scripts" / name).read_bytes()
            if same_order:
                assert got == want, name
            elif name.endswith(("_flen", "_gc", "_map")):   # no ids: the lines are the same
                assert sorted(got.splitlines()) == sorted(want.splitlines()), name
        for track in _tracks(site):
            want = pd.read_csv(DATA / "old_scripts" / f"{track}.track.tsv", sep="\t")
            got = pm.gextract(track, pm.gintervals_all(), colnames=["value"])
            key = ["chrom", "start"]
            got, want = (x.astype({"chrom": str}).sort_values(key).reset_index(drop=True) for x in (got, want))
            pd.testing.assert_frame_equal(got[["chrom", "start", "end", "value"]], want, check_dtype=False,
                                          check_exact=False, rtol=1e-14, atol=0)
            assert pm.gtrack_info(track)["type"] == "sparse"
    assert pm.gtrack_attr_get("redb.GATC_flen", "description") == "GATC fragment length"
    assert sorted(os.listdir(root / "seq" / "redb")) == sorted(n for s in SITES for n in _names(s))


def test_a_contig_without_fragments_takes_no_bytes_of_an_indexed_track(tmp_path, frozen_fasta):
    """As R misha's gdb.install_redb and both gtrack_create_sparse write it."""
    from pymisha._array_track import _read_track_index

    root = tmp_path / "db"
    pm.gdb_create(str(root), str(frozen_fasta), db_format="indexed")
    pm.gdb_install_redb(str(root), "GATC", 1.5)
    chroms = pm.gintervals_all()["chrom"].tolist()
    for track in _tracks("GATC"):
        got = pm.gextract(track, pm.gintervals_all(), colnames=["value"])
        with_data = set(got["chrom"])
        assert 0 < len(with_data) < len(chroms)
        index = _read_track_index(Path(pm.gtrack_path(track)))
        assert {chroms[i] for i, (_, length) in index.items() if length} == with_data
        pm.gtrack_create_sparse("same", "", got[["chrom", "start", "end"]], got["value"])
        for name in ("track.dat", "track.idx"):
            files = [Path(pm.gtrack_path(t)) / name for t in (track, "same")]
            assert files[0].read_bytes() == files[1].read_bytes()
        pm.gtrack_rm("same", force=True)


def _transcribed(genome, site, own_name=str, max_len=10_000_000):
    """The five files of ReDB.pm's build_from_genome, base by base, and the two of
    re_frags_to_fends_tab.pl made from them."""
    out = {n: [] for n in _names(site, ("flen", "gc"))}
    out[f"{site}.fends"].append("fend\tchr\tcoord")
    for k in ("flen", "gc"):
        out[f"{site}_{k}"].append(f"chrom\tstart\tend\t{k}")
    fid = 0
    for name, seq in genome.items():
        seq = seq.upper()
        bare = name[3:] if name.startswith("chr") else name
        prev, pos = 0, seq.find(site)
        while pos != -1:
            if pos != 0 and pos - prev < max_len:
                part = seq[prev:pos]
                n = [part.count(b) for b in "ACGT"]
                gc = int(1000 * (n[1] + n[2]) / (sum(n) or 1)) / 1000
                out[f"{site}.frags"].append(f"{fid}\t{bare}\t{prev + 2}\t{pos + 2}")
                out[f"{site}.fends"] += [f"{2 * fid}\t{bare}\t{prev + 2}", f"{2 * fid + 1}\t{bare}\t{pos + 1}"]
                out[f"{site}.frags_cont"].append("\t".join(map(str, (fid, bare, prev + 2, pos + 2, *n))))
                out[f"{site}_gc"].append(f"{name}\t{prev + 2}\t{pos + 2}\t{gc:.15g}")
                out[f"{site}_flen"].append(f"{name}\t{prev + 2}\t{pos + 2}\t{pos - prev}")
            prev, pos = pos, seq.find(site, pos + 1)
            fid += 1
    for k in ("flen", "gc"):
        lines = out[f"{site}_{k}"]
        out[f"fe{site}_{k}"] = [] if k == "flen" else lines[:1]
        for line in lines[1:]:
            c, s, e, v = line.split("\t")
            out[f"fe{site}_{k}"] += [f"{c}\t{s}\t{int(s) + 1}\t{v}", f"{c}\t{int(e) - 1}\t{e}\t{v}"]
    return {n: "".join(line + "\n" for line in lines).encode() for n, lines in out.items()}


def test_transcription_reproduces_the_old_scripts(frozen_fasta):
    genome = _records(frozen_fasta)
    for site in SITES:
        for name, want in _transcribed(genome, site).items():
            assert want == (DATA / "old_scripts" / name).read_bytes(), name


@pytest.mark.parametrize("site", ["GATC", "ATAT", "GCGC", "acgt"])
def test_random_genomes(tmp_path, monkeypatch, site):
    """Many short contigs, with and without chr, against the transcription; ATAT and GCGC overlap
    themselves. The limit on the length is lowered to 40."""
    from pymisha.genome import _redb

    monkeypatch.setattr(_redb, "_MAX_FRAGMENT", 40)
    monkeypatch.setattr(_redb, "_SEQ_STEP", 64)
    monkeypatch.setattr(_redb, "_LINE_STEP", 3)
    rng = np.random.default_rng(60427)
    up = site.upper()
    genome = {}
    for i in range(60):
        parts = []
        for _ in range(rng.integers(1, 12)):
            parts.append("".join(rng.choice(list("ACGTacgtNR"), rng.integers(0, 60))))
            parts.append(up if rng.random() < .7 else up.lower())
        genome[("chr" if i % 2 else "scaf") + str(i)] = "".join(parts) + "".join(rng.choice(list("ACGT"), i % 5))
    fasta = tmp_path / "g.fa"
    fasta.write_text("".join(f">{k}\n{v}\n" for k, v in genome.items()))
    root = tmp_path / "db"
    pm.gdb_create(str(root), str(fasta))
    out = tmp_path / "out"
    assert pm.gdb_install_redb(str(root), site, redb_dir=str(out)) > 100
    order = pm.gintervals_all()["chrom"].tolist()
    assert set(order) == set(genome)
    want = _transcribed({k: genome[k] for k in order}, up, max_len=40)
    assert {n: (out / n).read_bytes() for n in os.listdir(out)} == want
    # the tracks hold the values of the files; a fragment of 1 bp is once in the fragment end tracks
    for k in ("flen", "gc"):
        for fe in ("", "fe"):
            rows = pd.read_csv(out / f"{fe}{up}_{k}", sep="\t", header=None if fe and k == "flen" else 0,
                               names=["chrom", "start", "end", "v"]).drop_duplicates()
            got = pm.gextract(f"redb.{fe}{up}_{k}", pm.gintervals_all(), colnames=["v"])
            for col in ("chrom", "start", "end"):
                assert got[col].tolist() == rows[col].tolist()
            np.testing.assert_array_equal(got["v"].to_numpy(np.float32), rows["v"].to_numpy(np.float32))


@pytest.fixture
def small_db(tmp_path):
    fasta = tmp_path / "s.fa"
    fasta.write_text(">chr1\nACGATCGGGTTTGATCCA\n>chr2\nTTTTGATCAAGCTTGATC\n")
    root = tmp_path / "small"
    pm.gdb_create(str(root), str(fasta))
    pm.gdb_init(str(root))
    return root


def test_without_mapab_there_are_no_map_files_or_tracks(small_db):
    assert pm.gdb_install_redb(str(small_db), "gatc") == 4
    assert sorted(os.listdir(small_db / "seq" / "redb")) == sorted(_names("GATC", ("flen", "gc")))
    assert sorted(pm.gtrack_ls("^redb")) == sorted(_tracks("GATC", ("flen", "gc")))
    assert str(small_db) == _shared._GROOT


def test_mapab_number_expression_and_virtual_track(small_db):
    redb = small_db / "seq" / "redb"
    pm.gdb_install_redb(str(small_db), "GATC", 5)
    assert (redb / "GATC_map").read_text().splitlines()[:2] == ["chrom\tstart\tend\tredb.GATC_map", "chr1\t2\t4\t5"]
    pm.gtrack_create_sparse("m", "m", pm.gintervals(["chr1", "chr2"], [0, 0], [10, 3]), [1.0, 0.1])
    pm.gvtrack_create("v", "m", "max")
    pm.gdb_install_redb(str(small_db), "GATC", "v * 2", overwrite=True)
    lines = (redb / "GATC_map").read_text().splitlines()
    assert [line.split("\t")[3] for line in lines[1:]] == ["2", "2", "0.200000002980232", "nan"]
    # as the track R misha imports from the file, with the ends that have no value
    got = pm.gextract("redb.feGATC_map", pm.gintervals_all(), colnames=["v"])["v"].to_numpy(np.float32)
    np.testing.assert_array_equal(got, np.float32([2, 2, 2, 2, 0.2, 0.2, np.nan, np.nan]))
    assert pm.gvtrack_ls() == ["v"]


def test_map_equals_gtrack_create_over_the_fragments(tmp_path, frozen_fasta):
    root = tmp_path / "db"
    pm.gdb_create(str(root), str(frozen_fasta))
    pm.gdb_init(str(root))
    _mapab(tmp_path)
    pm.gdb_install_redb(str(root), "GATC", "mapab * 0.3")
    pm.gtrack_create("other", "", "mapab * 0.3", iterator="redb.GATC_flen")
    a, b = (pm.gextract(t, pm.gintervals_all(), colnames=["v"]) for t in ("redb.GATC_map", "other"))
    assert a["v"].isna().any()
    pd.testing.assert_frame_equal(a, b, check_exact=True)


@pytest.mark.parametrize(("site", "message"), [
    ("GANTC", "ambiguity codes"), ("GATC,AAGCTT", "one recognition sequence"), (["GATC"], "one recognition"),
    ("", "one recognition"), ("AT", "at least 4"), ("GATT", "palindromic"), ("CCTC", "palindromic"), (None, "one"),
])
def test_refused_sites(small_db, site, message):
    before = _tree(small_db)
    with pytest.raises(ValueError, match=message):
        pm.gdb_install_redb(str(small_db), site)
    _assert_tree_unchanged(small_db, before)


def test_bad_mapab_and_no_site_leave_nothing(small_db):
    before = _tree(small_db)
    with pytest.raises(ValueError, match="mapab_track"):
        pm.gdb_install_redb(str(small_db), "GATC", ["m"])
    with pytest.raises(Exception, match="no_such_track"):
        pm.gdb_install_redb(str(small_db), "GATC", "no_such_track")
    with pytest.raises(ValueError, match="no GGCGCGCC fragment"):
        pm.gdb_install_redb(str(small_db), "GGCGCGCC")
    _assert_tree_unchanged(small_db, before)
    assert pm.gtrack_ls("redb") in (None, [])


def test_overwrite(small_db):
    pm.gdb_install_redb(str(small_db), "AAGCTT")
    pm.gdb_install_redb(str(small_db), "GATC", 3)
    before = _tree(small_db)
    with pytest.raises(ValueError, match="GATC.frags.*overwrite"):
        pm.gdb_install_redb(str(small_db), "GATC", 4)
    # one file, or one track, is enough
    redb = small_db / "seq" / "redb"
    for name in _names("GATC"):
        if name != "feGATC_gc":
            (redb / name).rename(small_db / name)
    with pytest.raises(ValueError, match="already has feGATC_gc"):
        pm.gdb_install_redb(str(small_db), "GATC", 4)
    (redb / "feGATC_gc").rename(small_db / "feGATC_gc")
    with pytest.raises(ValueError, match="exists"):
        pm.gdb_install_redb(str(small_db), "GATC", 4)
    for name in _names("GATC"):
        (small_db / name).rename(redb / name)
    _assert_tree_unchanged(small_db, before)

    pm.gdb_install_redb(str(small_db), "GATC", 4, overwrite=True)
    after = _tree(small_db)
    changed = {k for k in after if after[k] != before.get(k)}
    assert set(after) == set(before)
    assert {f"seq/redb/{n}" for n in ("GATC_map", "feGATC_map")} <= changed
    assert not any("AAGCTT" in k for k in changed)
    assert set(pm.gextract("redb.feGATC_map", pm.gintervals_all(), colnames=["v"])["v"]) == {4.0}


def _fail_at(real, number):
    """``real``, whose call ``number`` (from 1) is interrupted."""
    calls = []

    def wrapped(*args, **kwargs):
        calls.append(args)
        if len(calls) == number:
            raise KeyboardInterrupt
        return real(*args, **kwargs)
    return wrapped


@pytest.mark.parametrize("fail", ["second chromosome", "first file moved", "a file moved aside", "tracks published"])
@pytest.mark.parametrize("existing", [False, True])
def test_a_failed_call_leaves_what_was_there(small_db, monkeypatch, fail, existing):
    from pymisha import tracks
    from pymisha.genome import _redb

    if existing:
        pm.gdb_install_redb(str(small_db), "GATC", 3)
    before = _tree(small_db)
    with monkeypatch.context() as patch:
        if fail == "second chromosome":
            patch.setattr(_redb, "_write_text", _fail_at(_redb._write_text, 2))
        elif fail == "tracks published":     # some of the tracks are in place, and all the files
            patch.setattr(tracks, "_fsync_dir", _fail_at(tracks._fsync_dir, 3))
        else:
            patch.setattr(os, "rename", _fail_at(os.rename, 6 if fail == "first file moved" else 7))
        with pytest.raises(KeyboardInterrupt):
            pm.gdb_install_redb(str(small_db), "GATC", 4, overwrite=True)
    _assert_tree_unchanged(small_db, before)
    assert pm.gtrack_exists("redb.GATC_flen") == existing
    pm.gdb_install_redb(str(small_db), "GATC", 4, overwrite=True)
    assert set(pm.gextract("redb.GATC_map", pm.gintervals_all(), colnames=["v"])["v"]) == {4.0}


def test_leftovers_of_a_killed_call_are_removed(small_db):
    pm.gdb_install_redb(str(small_db), "AAGCTT")
    redb = small_db / "seq" / "redb"
    # the hidden directory of a process of this host that is gone
    pid = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                         capture_output=True, text=True, check=True).stdout.strip()
    left = redb / re.sub(r"-[0-9]+\.", f"-{pid}.", _gdb_staging_name("redb"))
    left.mkdir()
    (left / "GATC.frags").write_text("0")
    pm.gdb_install_redb(str(small_db), "GATC")
    assert not left.exists()


def test_sequence_shorter_than_chrom_sizes(tmp_path):
    fasta = tmp_path / "chr1.fa"
    fasta.write_text(">chr1\nACGATCGGGTTTGATCCA\n")
    root = tmp_path / "db"
    pm.gdb_create(str(root), str(fasta), db_format="per-chromosome")
    (root / "chrom_sizes.txt").write_text("chr1\t25\n")   # as chrM of the lab's mm9
    with pytest.warns(pm.PymishaWarning, match="chr1 has 18 bases, while chrom_sizes.txt says 25"):
        assert pm.gdb_install_redb(str(root), "GATC") == 2


def test_linked_database_needs_redb_dir(small_db, tmp_path):
    linked = tmp_path / "linked"
    pm.gdb_create_linked(str(linked), str(small_db))
    before = _tree(small_db)
    with pytest.raises(ValueError, match="is in the database .*small.*redb_dir"):
        pm.gdb_install_redb(str(linked), "GATC")
    assert pm.gdb_install_redb(str(linked), "GATC", redb_dir=str(tmp_path / "a" / "redb")) == 4
    assert (tmp_path / "a" / "redb" / "GATC.fends").exists()
    assert pm.gtrack_exists("redb.GATC_flen")
    _assert_tree_unchanged(small_db, before)


def test_fasta_genome_gives_the_files_only(tmp_path, small_db):
    fasta = tmp_path / "s.fa"
    (tmp_path / "s.fa.fai").write_text("chr1\t18\t6\t18\t19\nchr2\t18\t31\t18\t19\n")
    pm.gdb_install_redb(str(small_db), "GATC", 5)
    pm.gsetroot(str(fasta))
    with pytest.raises(ValueError, match="the genome is the FASTA.*redb_dir"):
        pm.gdb_install_redb(str(fasta), "GATC")
    for out, groot in ((tmp_path / "o1", str(fasta)), (tmp_path / "o2", _shared._GROOT)):
        root_before = _tree(_shared._GROOT)
        with pytest.warns(pm.PymishaWarning, match="no redb tracks"):
            assert pm.gdb_install_redb(groot, "GATC", 5, redb_dir=str(out)) == 4
        _assert_tree_unchanged(_shared._GROOT, root_before)
        for name in _names("GATC"):
            assert (out / name).read_bytes() == (small_db / "seq" / "redb" / name).read_bytes()


def test_fends_go_into_the_contacts_import(small_db, tmp_path):
    pm.gdb_install_redb(str(small_db), "GATC")
    adj = tmp_path / "s.adj"
    adj.write_text("fend1\tfend2\tcount\n0\t3\t2\n1\t4\t1\n")
    pm.gtrack_2d_import_contacts("c", "", str(adj), fends=str(small_db / "seq" / "redb" / "GATC.fends"))
    got = pm.gextract("c", pm.gintervals_2d_all())
    fends = pd.read_csv(small_db / "seq" / "redb" / "GATC.fends", sep="\t").set_index("fend")
    pairs = {(r.chrom1[3:], r.start1, r.chrom2[3:], r.start2) for r in got.itertuples()}
    for a, b in ((0, 3), (1, 4)):
        (c1, x1), (c2, x2) = (tuple(map(str, fends.loc[f])) for f in (a, b))
        assert (c1, int(x1), c2, int(x2)) in pairs


def test_database_functions_with_a_redb_directory(tmp_path):
    fasta = tmp_path / "s.fa"
    fasta.write_text(">chr1\nACGATCGGGTTTGATCCA\n>chr2\nTTTTGATCAAGCTTGATC\n")
    root = tmp_path / "db"
    pm.gdb_create(str(root), str(fasta), db_format="per-chromosome")
    pm.gdb_install_redb(str(root), "GATC")
    want = pm.gextract("redb.feGATC_flen", pm.gintervals_all())
    files = {p.name: p.read_bytes() for p in (root / "seq" / "redb").iterdir()}
    pm.gdb_reload()
    pm.gdb_subset(str(tmp_path / "sub"), tracks="redb.*", chroms=["chr2"], verbose=False)
    pm.gdb_convert_to_indexed(str(root), convert_tracks=True, remove_old_files=True, verbose=False)
    pm.gdb_init(str(root))
    pd.testing.assert_frame_equal(pm.gextract("redb.feGATC_flen", pm.gintervals_all()), want)
    assert {p.name: p.read_bytes() for p in (root / "seq" / "redb").iterdir()} == files
    pm.gdb_init(str(tmp_path / "sub"))
    assert pm.gextract("redb.GATC_flen", pm.gintervals_all())["redb.GATC_flen"].tolist() == [4, 10]
