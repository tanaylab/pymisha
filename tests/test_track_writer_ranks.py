"""gtrack_writer in ranks (rank=, world_size=, staging=) and gtrack_writer_finish."""
import dataclasses
import errno
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from _fake_models import GcModel
from test_track_writer import _in_fork

import pymisha as pm
from pymisha import _pymisha, _ranks

SIZES = {"chr1": 1000, "chr2": 330, "chr3": 75}
TRACKS = ["r.a", "r.b"]
_TESTS = Path(__file__).resolve().parent


class _Boom(Exception):
    pass


@pytest.fixture(params=["per-chromosome", "indexed"])
def db(request, tmp_path):
    fastas = []
    for chrom, size in SIZES.items():
        fasta = tmp_path / f"{chrom}.fasta"
        fasta.write_text(f">{chrom}\n{'ACGT' * (size // 4)}{'A' * (size % 4)}\n")
        fastas.append(str(fasta))
    root = tmp_path / "db"
    pm.gdb_create(str(root), fastas, db_format=request.param)
    pm.gdb_init(str(root))
    return root


def _intervals(chrom):
    """Intervals off the 10 bp grid, so a bin takes the mean of two, and values with a NaN and an Inf."""
    rng = np.random.default_rng(60427 + len(chrom) + SIZES[chrom])
    starts = np.arange(3, SIZES[chrom], 7)
    values = rng.normal(size=(len(starts), len(TRACKS))).astype(np.float32)
    values[2, 0], values[4, 1] = np.nan, np.inf
    return starts, np.minimum(starts + 7, SIZES[chrom]), values


def _write(w, chroms, ntracks=None):
    for chrom in chroms:
        starts, ends, values = _intervals(chrom)
        w.write(chrom, starts, ends, values[:, :ntracks])


def _rank(staging, rank, world, chroms, tracks=TRACKS, **kw):
    """One rank, run in this process."""
    with pm.gtrack_writer(tracks, 10, rank=rank, world_size=world, staging=staging, **kw) as w:
        _write(w, chroms, len(tracks))


def _files(track):
    """The files of a track, its attributes but the creation date."""
    path = Path(_pymisha.pm_track_path(track))
    out = {f: (path / f).read_bytes() for f in sorted(os.listdir(path)) if f != ".attributes" and not f.endswith(".lock")}
    attrs = (path / ".attributes").read_bytes().split(b"\0")
    out[".attributes"] = [x for i, x in enumerate(attrs) if not (i and attrs[i - 1] == b"created.date")]
    return out


def _one_block(chroms, tracks=TRACKS, **kw):
    """The files one block of gtrack_writer writes for these chromosomes; the tracks are removed."""
    with pm.gtrack_writer(tracks, 10, **kw) as w:
        _write(w, chroms)
    files = {t: _files(t) for t in tracks}
    _rm(tracks)
    return files


def _rm(tracks):
    for t in tracks:
        if pm.gtrack_exists(t):
            pm.gtrack_rm(t, force=True)
    _pymisha.pm_dbreload()


def _record(staging, rank):
    return json.loads((staging / f"rank-{rank}.json").read_text())


def test_ranks_write_what_one_block_writes(db, tmp_path):
    """Three ranks, one of which writes nothing, publish the bytes of one block, on both database formats."""
    attrs = {"model": "m1", "head": {"r.a": "first", "r.b": "second"}}
    want = _one_block(["chr1", "chr2"], description="ranked", attrs=attrs)
    staging = tmp_path / "staging"
    for rank, chroms in ((0, ["chr2"]), (1, ["chr1"]), (2, [])):
        _rank(staging, rank, 3, chroms, description="ranked", attrs=attrs)
    _pymisha.pm_dbreload()
    assert not pm.gtrack_ls("r.")       # the ranks create no track
    records = [_record(staging, r) for r in range(3)]
    assert [rec["state"] for rec in records] == ["done"] * 3
    assert [rec["written"] for rec in records] == [["chr2"], ["chr1"], []]
    assert {rec["function"] for rec in records} == {"gtrack_writer"}
    assert "chroms" not in records[0]       # the ranks were given no share
    assert pm.gtrack_writer_finish(staging) == TRACKS
    try:
        assert {t: _files(t) for t in TRACKS} == want
        assert np.isnan(pm.gextract("r.a", pm.gintervals("chr3"), iterator=10)["r.a"]).all()
        assert sorted(os.listdir(staging)) == ["finished.json", "rank-0.json", "rank-1.json", "rank-2.json"]
    finally:
        _rm(TRACKS)


# One rank in a process of its own, as a launcher starts it; with kill, the process ends in the
# block after its first chromosome, as a kill does.
_RANK = textwrap.dedent("""
    import json, os, sys
    sys.path.insert(0, {tests!r})
    import pymisha as pm
    from test_track_writer_ranks import TRACKS, _write

    args = json.loads(sys.argv[1])
    pm.gdb_init(args["root"])
    with pm.gtrack_writer(TRACKS, 10, rank=args["rank"], world_size=args["world"],
                          staging=args["staging"]) as w:
        for i, chrom in enumerate(args["chroms"]):
            if args.get("kill") and i == 1:
                os._exit(9)
            _write(w, [chrom])
""").format(tests=str(_TESTS))


def _processes(root, staging, shares, world, kill=()):
    """Run ranks at once, each in a process of its own; shares is {rank: chromosomes}. Returns
    {rank: (exit code, stderr)}."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(_TESTS.parent), env.get("PYTHONPATH")) if p)
    procs = {}
    try:
        for r, chroms in shares.items():
            args = {"root": str(root), "staging": str(staging), "rank": r, "world": world, "chroms": chroms,
                    "kill": r in kill}
            procs[r] = subprocess.Popen([sys.executable, "-c", _RANK, json.dumps(args)], env=env,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        errs = {r: p.communicate(timeout=300)[1] for r, p in procs.items()}
        return {r: (p.returncode, errs[r]) for r, p in procs.items()}
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()
                p.wait()


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_ranks_in_processes_and_a_killed_rank(db, tmp_path):
    want = _one_block(list(SIZES))
    staging = tmp_path / "staging"
    results = _processes(db, staging, {0: ["chr1", "chr3"], 1: ["chr2"]}, 2, kill=[0])
    assert results[0][0] == 9 and results[1][0] == 0, results
    record = _record(staging, 0)
    assert record["state"] == "running" and (staging / record["data"]).is_dir()
    with pytest.raises(ValueError, match=rf"rank 0 has not finished \(it started on .* as process {record['pid']}, "
                                         r"and is still running or was killed\)\. Run that rank again"):
        pm.gtrack_writer_finish(staging)
    results = _processes(db, staging, {0: ["chr1", "chr3"]}, 2)
    assert results[0][0] == 0, results
    assert not (staging / record["data"]).exists()      # the rank started over
    assert pm.gtrack_writer_finish(staging) == TRACKS
    try:
        assert {t: _files(t) for t in TRACKS} == want
    finally:
        _rm(TRACKS)


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_a_chromosome_written_by_two_ranks_is_refused(db, tmp_path):
    staging = tmp_path / "staging"
    _rank(staging, 0, 2, ["chr1", "chr3"])
    _rank(staging, 1, 2, ["chr2", "chr1"])
    before = sorted(os.listdir(staging))
    with pytest.raises(ValueError, match=r"gtrack_writer_finish: chromosome chr1 was written by rank 0 and by "
                                         r"rank 1, but a chromosome is written by one rank at most; run one of "
                                         r"them again without it"):
        pm.gtrack_writer_finish(staging)
    _pymisha.pm_dbreload()
    assert not pm.gtrack_ls("r.")
    assert sorted(os.listdir(staging)) == before
    _rank(staging, 1, 2, ["chr2"])
    assert pm.gtrack_writer_finish(staging) == TRACKS
    _rm(TRACKS)


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_a_failing_block_and_a_missing_rank_are_refused_until_they_run(db, tmp_path):
    want = _one_block(list(SIZES))
    staging = tmp_path / "staging"
    _rank(staging, 0, 3, ["chr1"])
    with pytest.raises(_Boom), pm.gtrack_writer(TRACKS, 10, rank=1, world_size=3, staging=staging) as w:
        _write(w, ["chr2"])
        raise _Boom("the device broke")
    record = _record(staging, 1)
    assert record["state"] == "failed" and record["error"] == "_Boom: the device broke"
    assert not (staging / record["data"]).exists()      # its files are removed
    with pytest.raises(ValueError, match=r"cannot be created: rank 1 failed \(_Boom: the device broke\); rank 2 "
                                         r"has not run\. Run those ranks again, then gtrack_writer_finish again"):
        pm.gtrack_writer_finish(staging)
    _pymisha.pm_dbreload()
    assert not pm.gtrack_ls("r.")
    _rank(staging, 1, 3, ["chr2"])
    _rank(staging, 2, 3, ["chr3"])
    pm.gtrack_writer_finish(staging)
    try:
        assert {t: _files(t) for t in TRACKS} == want
    finally:
        _rm(TRACKS)


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
@pytest.mark.parametrize("then", ["writes", "ends"])
def test_a_rank_started_again_replaces_the_run_before(db, tmp_path, then):
    """Rank 0 is started again while its first block is open: the new run removes the first one's
    files, and the first block fails, at its next write or at its end, without recording."""
    staging = tmp_path / "staging"
    again = (rf"gtrack_writer: rank 0 was started again in {staging} \(on .* as process {os.getpid()}\) while "
             r"this process ran; that run replaces this one, whose files are removed and not recorded")
    with (pytest.raises(ValueError, match=again),
          pm.gtrack_writer(TRACKS, 10, rank=0, world_size=1, staging=staging) as first):
        _write(first, ["chr1"])
        _rank(staging, 0, 1, ["chr2"])
        newer = _record(staging, 0)
        if then == "writes":
            _write(first, ["chr3"])
    assert _record(staging, 0) == newer and newer["written"] == ["chr2"]
    assert sorted(os.listdir(staging)) == sorted(["rank-0.json", newer["data"]])
    pm.gtrack_writer_finish(staging)
    try:
        values = pm.gextract("r.a", pm.gintervals(["chr1", "chr2"]), iterator=10)
        assert np.isnan(values.query("chrom == 'chr1'")["r.a"]).all()
        assert not np.isnan(values.query("chrom == 'chr2'")["r.a"]).all()
    finally:
        _rm(TRACKS)


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_a_rank_of_another_run_is_refused(db, tmp_path):
    staging = tmp_path / "staging"
    _rank(staging, 0, 2, ["chr1"])
    before = sorted(os.listdir(staging))
    with pytest.raises(ValueError, match=r"holds the files of a run with other arguments: its rank 0 has binsize "
                                         r"10, this call 20\. Give another staging directory, or remove this one"):
        pm.gtrack_writer(TRACKS, 20, rank=1, world_size=2, staging=staging).__enter__()
    with pytest.raises(ValueError, match="its rank 0 has world_size 2, this call 3"):
        _rank(staging, 1, 3, ["chr2"])
    with pytest.raises(ValueError, match="its rank 0 has description '', this call 'other'"):
        _rank(staging, 1, 2, ["chr2"], description="other")
    with pytest.raises(ValueError, match=r"its rank 0 has tracks \['r.a', 'r.b'\], this call \['r.b', 'r.a'\]"):
        _rank(staging, 1, 2, ["chr2"], tracks=TRACKS[::-1])
    assert sorted(os.listdir(staging)) == before    # the refused ranks wrote nothing


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_finish_refuses_ranks_given_different_arguments(db, tmp_path):
    """Two ranks that start at the same moment do not see each other's record; finish compares them.
    Rank 1 runs in a directory of its own here, then its files join rank 0's, as such a race leaves."""
    staging, other = tmp_path / "staging", tmp_path / "other"
    _rank(staging, 0, 2, ["chr1"])
    _rank(other, 1, 2, ["chr2"], overwrite=True)
    for name in ("rank-1.json", _record(other, 1)["data"]):
        os.rename(other / name, staging / name)
    with pytest.raises(ValueError, match=r"the ranks in .* were given different arguments: rank 1 has overwrite "
                                         r"True, rank 0 False"):
        pm.gtrack_writer_finish(staging)
    _pymisha.pm_dbreload()
    assert not pm.gtrack_ls("r.")


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_the_staging_of_another_function_is_refused(db, tmp_path):
    model, writer = tmp_path / "model", tmp_path / "writer"
    pm.gtrack_create_from_model(GcModel(64, 2, 16), prefix="m_", rank=0, world_size=2, staging=model)
    _rank(writer, 0, 2, ["chr1"])
    listings = {p: sorted(os.listdir(p)) for p in (model, writer)}
    msg = r"holds the files of a run of {}, not of {} \({}_finish publishes them\); give another staging directory"
    by_model = msg.format("gtrack_create_from_model", "gtrack_writer", "gtrack_create_from_model")
    by_writer = msg.format("gtrack_writer", "gtrack_create_from_model", "gtrack_writer")
    with pytest.raises(ValueError, match=f"gtrack_writer: {model} {by_model}"):
        _rank(model, 1, 2, ["chr2"])
    with pytest.raises(ValueError, match=f"gtrack_writer_finish: {model} {by_model}"):
        pm.gtrack_writer_finish(model)
    with pytest.raises(ValueError, match=f"gtrack_create_from_model: {writer} {by_writer}"):
        pm.gtrack_create_from_model(GcModel(64, 2, 16), prefix="m_", rank=1, world_size=2, staging=writer)
    with pytest.raises(ValueError, match=f"gtrack_create_from_model_finish: {writer} {by_writer}"):
        pm.gtrack_create_from_model_finish(writer)
    assert {p: sorted(os.listdir(p)) for p in (model, writer)} == listings

    other = tmp_path / "mine"
    other.mkdir()
    (other / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match=r"holds 'notes.txt', which gtrack_writer did not write; give a new or "
                                         r"empty staging directory"):
        _rank(other, 0, 1, ["chr1"])
    with pytest.raises(ValueError, match="holds 'notes.txt', which gtrack_writer did not write"):
        pm.gtrack_writer_finish(other)
    assert os.listdir(other) == ["notes.txt"]
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no rank of gtrack_writer has written to"):
        pm.gtrack_writer_finish(tmp_path / "empty")
    with pytest.raises(ValueError, match="there is no directory"):
        pm.gtrack_writer_finish(tmp_path / "absent")


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_finish_twice_and_a_rank_after_it(db, tmp_path):
    staging = tmp_path / "staging"
    _rank(staging, 0, 1, ["chr1"])
    pm.gtrack_writer_finish(staging)
    try:
        files = {t: _files(t) for t in TRACKS}
        with pytest.raises(ValueError, match=r"was already published on .*, as the tracks r\.a, r\.b$"):
            pm.gtrack_writer_finish(staging)
        with pytest.raises(ValueError, match="was already published .*; give another staging directory"):
            _rank(staging, 0, 1, ["chr2"], overwrite=True)
        assert {t: _files(t) for t in TRACKS} == files
    finally:
        _rm(TRACKS)


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_attrs_are_read_when_a_rank_starts(db, tmp_path):
    staging = tmp_path / "staging"
    attrs = {"model": "m1"}
    changed = "gtrack_writer: attrs changed in the block, but with staging they are read when the call starts"
    with (pytest.raises(ValueError, match=changed),
          pm.gtrack_writer(TRACKS, 10, attrs=attrs, rank=0, world_size=1, staging=staging) as w):
        _write(w, ["chr1"])
        attrs["loss"] = 0.25
    assert _record(staging, 0)["state"] == "failed"
    with pytest.raises(ValueError, match="gtrack_writer: attrs keys must be non-empty strings"):
        _rank(tmp_path / "s", 0, 1, [], attrs={1: "x"})
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_rank_argument_errors(db, tmp_path):
    fn = "gtrack_writer"
    for kw in ({"rank": 0}, {"rank": 0, "world_size": 1}, {"staging": str(tmp_path)}):
        with pytest.raises(ValueError, match=f"{fn}: rank, world_size and staging go together"):
            pm.gtrack_writer(TRACKS, 10, **kw).__enter__()
    with pytest.raises(ValueError, match="world_size must be a positive integer"):
        _rank(tmp_path / "s", 0, 0, [])
    for rank in (2, -1, True, 0.0):
        with pytest.raises(ValueError, match=r"rank must be an integer from 0 to world_size - 1 \(1\)"):
            _rank(tmp_path / "s", rank, 2, [])
    with pytest.raises(ValueError, match="staging must be the path of a directory"):
        _rank(3, 0, 1, [])
    (tmp_path / "file").write_text("")
    with pytest.raises(ValueError, match="staging must be a directory, but .* is not one"):
        _rank(tmp_path / "file", 0, 1, [])
    with pytest.raises(ValueError, match="is inside the tracks directory of the database"):
        _rank(db / "tracks" / "staging", 0, 1, [])
    assert not (db / "tracks" / "staging").exists()
    with pytest.raises(ValueError, match="track named more than once: r.a"):
        _rank(tmp_path / "s", 0, 1, [], tracks=["r.a", "r.a"])
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_existing_tracks_and_interval_sets(db, tmp_path):
    """A rank refuses what the publication would refuse, before its block runs; with overwrite the
    finish replaces the track."""
    starts = np.arange(0, 1000, 10)
    with pm.gtrack_writer("r.a", 10) as w:
        w.write("chr1", starts, starts + 10, np.ones(100))
    pm.gintervals_save(pm.gintervals("chr1", 0, 100), "r.b")
    ran = []
    try:
        with (pytest.raises(ValueError, match="Track 'r.a' already exists"),
              pm.gtrack_writer(TRACKS, 10, rank=0, world_size=1, staging=tmp_path / "s")):
            ran.append(1)
        with (pytest.raises(ValueError, match="Interval r.b already exists"),
              pm.gtrack_writer(TRACKS, 10, overwrite=True, rank=0, world_size=1, staging=tmp_path / "s")):
            ran.append(1)
        assert not ran and not (tmp_path / "s").exists()
        _rank(tmp_path / "s", 0, 1, ["chr2"], tracks=["r.a"], overwrite=True)
        pm.gtrack_writer_finish(tmp_path / "s")
        values = pm.gextract("r.a", pm.gintervals(["chr1", "chr2"]), iterator=10)
        assert np.isnan(values.query("chrom == 'chr1'")["r.a"]).all()      # replaced: chr1 is not written
    finally:
        pm.gintervals_rm("r.b", force=True)
        _rm(["r.a"])


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_finish_copies_where_links_fail(db, tmp_path, monkeypatch):
    """Staging on another filesystem than the database's: the files are copied."""
    want = _one_block(list(SIZES))
    staging = tmp_path / "staging"
    _rank(staging, 0, 2, ["chr1", "chr3"])
    _rank(staging, 1, 2, ["chr2"])
    tries = []

    def no_link(src, dst, *args, **kwargs):
        tries.append(src)
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", no_link)
    pm.gtrack_writer_finish(staging)
    monkeypatch.undo()
    try:
        assert len(tries) == 1      # then it copies without trying again
        assert {t: _files(t) for t in TRACKS} == want
    finally:
        _rm(TRACKS)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_a_block_that_ends_in_a_forked_process(db, tmp_path):
    """It raises and leaves the files and the record to the process that started the rank."""
    staging = tmp_path / "staging"
    block = pm.gtrack_writer(TRACKS, 10, rank=0, world_size=1, staging=staging)
    w = block.__enter__()
    _write(w, ["chr1"])
    assert _in_fork(lambda: block.__exit__(None, None, None)).startswith(
        "RuntimeError: the writer was created in another process")

    def end_with_an_error():
        try:
            raise _Boom("in the child")
        except _Boom as exc:
            if not block.__exit__(type(exc), exc, exc.__traceback__):
                raise
    assert _in_fork(end_with_an_error) == "_Boom: in the child"
    assert _record(staging, 0)["state"] == "running"
    block.__exit__(None, None, None)
    assert _record(staging, 0)["written"] == ["chr1"]


def test_records_of_earlier_versions_take_the_defaults_of_a_form(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    rec = {"format": 1, "rank": 0, "plan": {"binsize": 10}, "data": "rank-0.0123456789ab", "state": "done",
           "function": "gtrack_writer"}
    (staging / "rank-0.json").write_text(json.dumps(rec))
    form = dataclasses.replace(_ranks.WRITER, defaults=lambda plan: {"binsize": 20, "seq": None})
    assert _ranks.records(staging, form, "f")[0]["plan"] == {"binsize": 10, "seq": None}
    # and a record leaves out what has its default
    assert _ranks._recorded({"binsize": 10, "seq": None}, form) == {"binsize": 10}
    assert _ranks._recorded({"binsize": 20, "seq": "x"}, form) == {"seq": "x"}


@pytest.mark.parametrize("db", ["per-chromosome"], indirect=True)
def test_the_records_of_gtrack_create_from_model_are_those_of_0_37(db, tmp_path):
    """The records a rank of gtrack_create_from_model writes hold what pymisha 0.37.0 wrote, so that
    the ranks of both can make one run."""
    staging = tmp_path / "staging"
    pm.gtrack_create_from_model(GcModel(64, 2, 16), prefix="v_", rank=0, world_size=1, staging=staging)
    record = _record(staging, 0)
    assert sorted(record) == ["chroms", "data", "format", "host", "pid", "plan", "rank", "state", "written"]
    assert sorted(record["plan"]) == sorted(
        ["tracks", "heads", "track_names", "seq_len", "bin_size", "bins", "span", "batch_size", "stride", "offset",
         "world_size", "split", "chroms", "sizes", "track_dirs", "description", "overwrite", "attrs"])
    pm.gtrack_create_from_model_finish(staging)
    _rm(["v_gc", "v_idx"])
