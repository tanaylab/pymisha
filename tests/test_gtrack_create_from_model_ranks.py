"""gtrack_create_from_model in ranks (rank=, world_size=, staging=) and gtrack_create_from_model_finish."""
import errno
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel

import pymisha as pm
from pymisha import _model_score, _pymisha

_SEQ_LEN, _BIN = 2048, 32
_TESTS = Path(__file__).resolve().parent

# One rank in a process of its own, as a launcher starts it. The model fails once it has
# made fail_after score calls (the first is the geometry probe): by raising, or by ending
# the process at once, as a kill does.
_RANK = textwrap.dedent("""
    import json, os, sys
    sys.path.insert(0, {tests!r})
    import pymisha as pm
    from _fake_models import GcModel

    args = json.loads(sys.argv[1])
    pm.gdb_init(args["root"])

    class Model(GcModel):
        def score(self, codes):
            out = super().score(codes)
            if args.get("fail") and self.calls > args["fail_after"]:
                if args["fail"] == "kill":
                    os._exit(9)
                raise RuntimeError("this device broke")
            return out

    models = [Model(*args["model"]) for _ in range(args.get("models", 1))]
    pm.gtrack_create_from_model(models if len(models) > 1 else models[0], rank=args["rank"],
                                world_size=args["world"], staging=args["staging"], **args["kw"])
""").format(tests=str(_TESTS))


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("ranks") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield root
    pm.gdb_init(str(TESTDB_ROOT))


def _ranks(root, staging, ranks, world, per_rank=None, **kw):
    """Run the ranks at once, each in a process of its own; returns {rank: (exit code, stderr)}."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(_TESTS.parent), env.get("PYTHONPATH")) if p)
    procs = {}
    try:
        for r in ranks:
            args = {"root": str(root), "staging": str(staging), "rank": r, "world": world,
                    "model": [_SEQ_LEN, 32, _BIN], "kw": kw, **(per_rank or {}).get(r, {})}
            procs[r] = subprocess.Popen([sys.executable, "-c", _RANK, json.dumps(args)], env=env,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        out = {}
        for r, p in procs.items():
            _, err = p.communicate(timeout=300)
            out[r] = (p.returncode, err)
        return out
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()
                p.wait()


def _ok(results):
    assert all(code == 0 for code, _ in results.values()), results


def _values(track):
    return pm.gextract(track, pm.gintervals_all(), iterator=_BIN)


def _files(track):
    path = _pymisha.pm_track_path(track)
    return {f: Path(path, f).read_bytes() for f in sorted(os.listdir(path)) if f != ".attributes"}


def _rm(tracks):
    for t in tracks:
        if pm.gtrack_exists(t):
            pm.gtrack_rm(t, force=True)
    _pymisha.pm_dbreload()


def _same_as_one_call(tracks, model=None, **kw):
    """The tracks equal, byte for byte, those of one call of the single-process form."""
    want = pm.gtrack_create_from_model(model or GcModel(_SEQ_LEN, 32, _BIN, **kw), prefix="one_", overwrite=True)
    _pymisha.pm_dbreload()
    try:
        assert [t.split("_", 1)[1] for t in tracks] == [t.split("_", 1)[1] for t in want]
        for a, b in zip(want, tracks, strict=True):
            assert _files(a) == _files(b)
            left, right = _values(a), _values(b)
            assert left[["chrom", "start", "end"]].equals(right[["chrom", "start", "end"]])
            np.testing.assert_array_equal(left[a].to_numpy(), right[b].to_numpy())
    finally:
        _rm(want)


def _rank_in_process(staging, rank, world, model=None, **kw):
    return pm.gtrack_create_from_model(model or GcModel(_SEQ_LEN, 32, _BIN), rank=rank, world_size=world,
                                       staging=staging, **kw)


def test_ranks_in_processes_write_what_one_call_writes(_db, tmp_path):
    staging = tmp_path / "staging"
    # rank 1 holds two models, as the single-process form takes them
    _ok(_ranks(_db, staging, range(3), 3, per_rank={1: {"models": 2}}, prefix="r3_"))
    _pymisha.pm_dbreload()
    assert not pm.gtrack_ls("r3_")     # the ranks create no track
    records = {r: json.loads((staging / f"rank-{r}.json").read_text()) for r in range(3)}
    assert {r: rec["state"] for r, rec in records.items()} == dict.fromkeys(range(3), "done")
    # the three chromosomes, one per rank
    assert sorted(c for rec in records.values() for c in rec["chroms"]) == ["chr1", "chr2", "chrX"]
    tracks = pm.gtrack_create_from_model_finish(staging)
    try:
        assert tracks == ["r3_gc", "r3_idx"]
        _same_as_one_call(tracks)
        # the chromosome files have gone into the tracks; the records stay, with the publication's
        assert sorted(os.listdir(staging)) == ["finished.json", "rank-0.json", "rank-1.json", "rank-2.json"]
    finally:
        _rm(tracks)


def test_a_failing_rank_is_refused_by_finish_until_it_runs_again(_db, tmp_path):
    staging = tmp_path / "staging"
    # rank 1 holds chr2 and chrX: it fails in chrX, after chr2 is scored
    results = _ranks(_db, staging, [0, 1], 2, per_rank={1: {"fail": "raise", "fail_after": 7}}, prefix="f_")
    assert results[0][0] == 0
    assert results[1][0] != 0 and "RuntimeError: this device broke" in results[1][1]
    record = json.loads((staging / "rank-1.json").read_text())
    assert record["state"] == "failed" and record["error"] == "RuntimeError: this device broke"
    assert not (staging / record["data"]).exists()     # its files are removed
    with pytest.raises(ValueError, match=r"rank 1 failed \(RuntimeError: this device broke\)\. Run that rank "
                                         r"again, then gtrack_create_from_model_finish again"):
        pm.gtrack_create_from_model_finish(staging)
    _pymisha.pm_dbreload()
    assert not pm.gtrack_ls("f_")
    _ok(_ranks(_db, staging, [1], 2, prefix="f_"))
    tracks = pm.gtrack_create_from_model_finish(staging)
    try:
        _same_as_one_call(tracks)
    finally:
        _rm(tracks)


def test_a_killed_rank_is_unfinished_and_starts_over(_db, tmp_path):
    staging = tmp_path / "staging"
    results = _ranks(_db, staging, [0, 1], 2, per_rank={0: {"fail": "kill", "fail_after": 3}}, prefix="k_")
    assert results[0][0] == 9 and results[1][0] == 0
    record = json.loads((staging / "rank-0.json").read_text())
    assert record["state"] == "running"
    left = staging / record["data"]
    assert left.is_dir()        # nothing ran to remove it
    with pytest.raises(ValueError, match=r"rank 0 has not finished \(it started on .* as process "
                                         rf"{record['pid']}, and is still running or was killed\)"):
        pm.gtrack_create_from_model_finish(staging)
    orphan = staging / "rank-0.0123456789ab"       # as a kill while an earlier run was removed leaves
    orphan.mkdir()
    _ok(_ranks(_db, staging, [0], 2, prefix="k_"))
    assert not left.exists() and not orphan.exists()        # the rank started over
    tracks = pm.gtrack_create_from_model_finish(staging)
    try:
        _same_as_one_call(tracks)
    finally:
        _rm(tracks)


def test_finish_refuses_a_missing_rank(_db, tmp_path):
    staging = tmp_path / "staging"
    _ok(_ranks(_db, staging, [0, 2], 3, prefix="m_"))
    with pytest.raises(ValueError, match=r"cannot be created: rank 1 has not run\. Run that rank again"):
        pm.gtrack_create_from_model_finish(staging)
    _pymisha.pm_dbreload()
    assert not pm.gtrack_ls("m_")
    _ok(_ranks(_db, staging, [1], 3, prefix="m_"))
    tracks = pm.gtrack_create_from_model_finish(staging)
    try:
        _same_as_one_call(tracks)
    finally:
        _rm(tracks)


def test_a_rank_of_another_run_is_refused(_db, tmp_path):
    staging = tmp_path / "staging"
    _ok(_ranks(_db, staging, [0], 2, prefix="p_"))
    before = sorted(os.listdir(staging))
    results = _ranks(_db, staging, [1], 2, prefix="p_", stride=512)
    assert results[1][0] != 0
    assert ("holds the files of a run with other arguments: its rank 0 has stride 1024, this call 512. "
            "Give another staging directory, or remove this one if that run is abandoned") in results[1][1]
    results = _ranks(_db, staging, [1], 3, prefix="p_")
    assert results[1][0] != 0 and "its rank 0 has world_size 2, this call 3" in results[1][1]
    assert sorted(os.listdir(staging)) == before    # the refused ranks wrote nothing
    with pytest.raises(ValueError, match="rank 1 has not run"):
        pm.gtrack_create_from_model_finish(staging)


def test_finish_refuses_ranks_given_different_arguments(_db, tmp_path):
    """Two ranks that start at the same moment do not see each other's record; finish compares them.
    Rank 1 runs in a directory of its own here, then its files join rank 0's, as such a race leaves."""
    staging, other = tmp_path / "staging", tmp_path / "other"
    _ok(_ranks(_db, staging, [0], 2, prefix="d_"))
    _ok(_ranks(_db, other, [1], 2, prefix="d_", stride=512))
    data = json.loads((other / "rank-1.json").read_text())["data"]
    for name in ("rank-1.json", data):
        os.rename(other / name, staging / name)
    with pytest.raises(ValueError, match=r"the ranks in .* were given different arguments: rank 1 has stride "
                                         r"512, rank 0 1024"):
        pm.gtrack_create_from_model_finish(staging)
    _pymisha.pm_dbreload()
    assert not pm.gtrack_ls("d_")


def _db_copy(_db, dst, chrx=None):
    """A copy of the database at another path; *chrx* changes the size of chrX in it."""
    shutil.copytree(_db, dst)
    if chrx is not None:
        sizes = dst / "chrom_sizes.txt"
        sizes.write_text(sizes.read_text().replace("X\t200000", f"X\t{chrx}"))
    return dst


def test_a_rank_on_another_path_of_the_database_is_accepted(_db, tmp_path):
    """Nodes that mount the database at different paths: the ranks compare its chromosomes."""
    staging = tmp_path / "staging"
    moved = _db_copy(_db, tmp_path / "elsewhere" / "test")
    _ok(_ranks(_db, staging, [0, 1], 2, per_rank={1: {"root": str(moved)}}, prefix="n_"))
    plans = [json.loads((staging / f"rank-{r}.json").read_text())["plan"] for r in range(2)]
    assert plans[0] == plans[1]
    assert plans[0]["track_dirs"] == ["tracks/n_gc.track", "tracks/n_idx.track"]
    tracks = pm.gtrack_create_from_model_finish(staging)
    try:
        _same_as_one_call(tracks)
    finally:
        _rm(tracks)


def test_other_chromosome_sizes_are_refused(_db, tmp_path):
    staging = tmp_path / "staging"
    other = _db_copy(_db, tmp_path / "other" / "test", chrx=199_000)
    _ok(_ranks(_db, staging, [0], 2, prefix="z_"))
    results = _ranks(other, staging, [1], 2, prefix="z_")
    assert results[1][0] != 0
    assert "its rank 0 has sizes [500000, 300000, 200000], this call [500000, 300000, 199000]" in results[1][1]
    _ok(_ranks(_db, staging, [1], 2, prefix="z_"))
    pm.gdb_init(str(other))
    try:
        with pytest.raises(ValueError, match=r"the chromosomes of the working database .* or their sizes are not "
                                             r"those the ranks scored"):
            pm.gtrack_create_from_model_finish(staging)
        assert not pm.gtrack_ls("z_")
    finally:
        pm.gdb_init(str(_db))
    tracks = pm.gtrack_create_from_model_finish(staging)
    _rm(tracks)


def test_finish_twice(_db, tmp_path):
    staging = tmp_path / "staging"
    _ok(_ranks(_db, staging, [0, 1], 2, prefix="t_"))
    tracks = pm.gtrack_create_from_model_finish(staging)
    try:
        files = {t: _files(t) for t in tracks}
        with pytest.raises(ValueError, match=r"was already published on .*, as the tracks t_gc, t_idx$"):
            pm.gtrack_create_from_model_finish(staging)
        with pytest.raises(ValueError, match="was already published .*; give another staging directory"):
            _rank_in_process(staging, 0, 2, prefix="t_")
        assert {t: _files(t) for t in tracks} == files
    finally:
        _rm(tracks)


def test_one_rank_defers_the_publication(tmp_path):
    staging = tmp_path / "staging"
    attrs = {"model": "gc", "head": {"w_gc": "G+C", "w_idx": "index"}}
    tracks = _rank_in_process(staging, 0, 1, prefix="w_", description="deferred", attrs=attrs)
    assert tracks == ["w_gc", "w_idx"]
    _pymisha.pm_dbreload()
    assert not pm.gtrack_ls("w_")
    assert pm.gtrack_create_from_model_finish(staging) == tracks
    try:
        _same_as_one_call(tracks)
        assert pm.gtrack_attr_get("w_gc", "description") == "deferred"
        assert pm.gtrack_attr_get("w_gc", "model") == "gc"
        assert [pm.gtrack_attr_get(t, "head") for t in tracks] == ["G+C", "index"]
        assert pm.gtrack_attr_get("w_gc", "created.by") == 'gtrack_writer("w_gc", binsize=32)'
    finally:
        _rm(tracks)


def test_more_ranks_than_chromosomes(tmp_path):
    staging = tmp_path / "staging"
    model = GcModel(_SEQ_LEN, 32, _BIN, stride=512)
    for rank in range(5):
        _rank_in_process(staging, rank, 5, model, prefix="many_")
    shares = [json.loads((staging / f"rank-{r}.json").read_text())["chroms"] for r in range(5)]
    assert shares == [["chr1"], ["chr2"], ["chrX"], [], []]
    tracks = pm.gtrack_create_from_model_finish(staging)
    try:
        _same_as_one_call(tracks, stride=512)
    finally:
        _rm(tracks)


def test_ranks_honour_the_offset(tmp_path):
    """Every rank scores the grid that starts at the offset, given as offset= or as the model's
    offset attribute; the offset is recorded with the run, a rank with another offset is refused,
    and the tracks are those of one call with that offset."""
    staging = tmp_path / "staging"
    _rank_in_process(staging, 0, 2, prefix="off_", offset=96)
    assert json.loads((staging / "rank-0.json").read_text())["plan"]["offset"] == 96
    with pytest.raises(ValueError, match="its rank 0 has offset 96, this call 64"):
        _rank_in_process(staging, 1, 2, prefix="off_", offset=64)
    with pytest.raises(ValueError, match="its rank 0 has offset 96, this call 0"):
        _rank_in_process(staging, 1, 2, prefix="off_")
    model = GcModel(_SEQ_LEN, 32, _BIN)
    model.offset = 96       # the model's own offset is the default, as in the single-process form
    _rank_in_process(staging, 1, 2, model, prefix="off_")
    tracks = pm.gtrack_create_from_model_finish(staging)
    try:
        values = _values("off_idx")
        assert np.isnan(values.loc[values["start"] < 96, "off_idx"]).all()
        assert not np.isnan(values.loc[values["start"] == 96, "off_idx"]).any()
        _same_as_one_call(tracks, model)
    finally:
        _rm(tracks)


def test_a_chromosome_shorter_than_a_bin_is_nan(tmp_path):
    """chrX (200 kb) holds no whole bin of 250 kb: no rank writes it, and finish fills it with NaN."""
    staging = tmp_path / "staging"
    for rank in range(2):
        _rank_in_process(staging, rank, 2, GcModel(250_000, 1, 250_000), prefix="b_")
    written = [json.loads((staging / f"rank-{r}.json").read_text())["written"] for r in range(2)]
    assert written == [["chr1"], ["chr2"]]
    tracks = pm.gtrack_create_from_model_finish(staging)
    try:
        assert np.isnan(_values("b_gc").query("chrom == 'chrX'")["b_gc"]).all()
        _same_as_one_call(tracks, GcModel(250_000, 1, 250_000))
    finally:
        _rm(tracks)


def test_the_split_balances_base_pairs():
    assert _model_score._split([500, 300, 200], 2) == [0, 1, 1]
    assert _model_score._split([100, 400, 400, 300, 200], 3) == [0, 0, 1, 2, 2]
    assert _model_score._split([5, 5, 5], 1) == [0, 0, 0]


def test_a_failed_publication_keeps_the_old_tracks_and_the_staging(tmp_path):
    staging = tmp_path / "staging"
    pm.gtrack_create_dense("o_gc", "old", pm.gintervals_all(), np.ones(3), _BIN)
    _pymisha.pm_dbreload()
    old = _files("o_gc")
    try:
        for rank in range(2):
            _rank_in_process(staging, rank, 2, prefix="o_", overwrite=True)
        record = json.loads((staging / "rank-1.json").read_text())
        staged = staging / record["data"] / "o_idx" / "chrX"
        whole = staged.read_bytes()
        staged.write_bytes(whole[:-4])
        with pytest.raises(ValueError, match=r"chrX holds \d+ bytes, not \d+; run its rank again"):
            pm.gtrack_create_from_model_finish(staging)
        _pymisha.pm_dbreload()
        assert _files("o_gc") == old
        assert not pm.gtrack_exists("o_idx")
        staged.write_bytes(whole)       # as running rank 1 again would
        tracks = pm.gtrack_create_from_model_finish(staging)
        _same_as_one_call(tracks)
    finally:
        _rm(["o_gc", "o_idx"])


def test_finish_copies_where_links_fail(tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    for rank in range(2):
        _rank_in_process(staging, rank, 2, prefix="c_")
    tries = []

    def no_link(src, dst, *args, **kwargs):
        tries.append(src)
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", no_link)
    tracks = pm.gtrack_create_from_model_finish(staging)
    monkeypatch.undo()
    try:
        assert len(tries) == 1      # then it copies without trying again
        _same_as_one_call(tracks)
    finally:
        _rm(tracks)


def test_finish_links_on_one_filesystem(tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    for rank in range(2):
        _rank_in_process(staging, rank, 2, prefix="l_")

    def no_copy(*args, **kwargs):
        raise AssertionError("copied")

    monkeypatch.setattr(_model_score.shutil, "copyfile", no_copy)
    tracks = pm.gtrack_create_from_model_finish(staging)
    monkeypatch.undo()
    try:
        _same_as_one_call(tracks)
    finally:
        _rm(tracks)


def test_finish_in_another_directory_is_refused(tmp_path):
    staging = tmp_path / "staging"
    _rank_in_process(staging, 0, 1, prefix="g_")
    pm.gdir_cd("subdir")
    try:
        with pytest.raises(ValueError, match=r"the track g_gc would be created at tracks/subdir/g_gc\.track in the "
                                             r"database, but the ranks ran for tracks/g_gc\.track; call gdir_cd to "
                                             r"the directory the ranks ran in"):
            pm.gtrack_create_from_model_finish(staging)
    finally:
        pm.gdir_cd("..")
    tracks = pm.gtrack_create_from_model_finish(staging)
    _rm(tracks)


def test_rank_argument_errors(_db, tmp_path):
    model = GcModel(_SEQ_LEN, 32, _BIN)
    fn = "gtrack_create_from_model"
    for kw in ({"rank": 0}, {"rank": 0, "world_size": 1}, {"staging": str(tmp_path)}):
        with pytest.raises(ValueError, match=f"{fn}: rank, world_size and staging go together"):
            pm.gtrack_create_from_model(model, **kw)
    with pytest.raises(ValueError, match="world_size must be a positive integer"):
        _rank_in_process(tmp_path / "s", 0, 0)
    for rank in (2, -1, True, 0.0):
        with pytest.raises(ValueError, match=r"rank must be an integer from 0 to world_size - 1 \(1\)"):
            _rank_in_process(tmp_path / "s", rank, 2)
    with pytest.raises(ValueError, match="staging must be the path of a directory"):
        _rank_in_process(3, 0, 1)
    (tmp_path / "file").write_text("")
    with pytest.raises(ValueError, match="staging must be a directory, but .* is not one"):
        _rank_in_process(tmp_path / "file", 0, 1)
    with pytest.raises(ValueError, match="is inside the tracks directory of the database"):
        _rank_in_process(_db / "tracks" / "staging", 0, 1)
    assert not (_db / "tracks" / "staging").exists()
    with pytest.raises(ValueError, match="attrs keys must be non-empty strings"):
        _rank_in_process(tmp_path / "s", 0, 1, attrs={1: "x"})
    assert not (tmp_path / "s").exists()


def test_a_rank_refuses_an_existing_track_before_it_scores(tmp_path):
    pm.gtrack_create_dense("e_gc", "old", pm.gintervals_all(), np.ones(3), _BIN)
    _pymisha.pm_dbreload()
    model = GcModel(_SEQ_LEN, 32, _BIN)
    try:
        with pytest.raises(ValueError, match="Track 'e_gc' already exists"):
            _rank_in_process(tmp_path / "s", 0, 1, model, prefix="e_")
        assert model.windows <= 1      # the geometry probe only
        assert not (tmp_path / "s").exists()
    finally:
        _rm(["e_gc"])


def test_a_directory_of_other_files_is_refused(tmp_path):
    staging = tmp_path / "mine"
    staging.mkdir()
    (staging / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match=r"holds 'notes.txt', which gtrack_create_from_model did not write; give "
                                         r"a new or empty staging directory"):
        _rank_in_process(staging, 0, 1, prefix="x_")
    with pytest.raises(ValueError, match="holds 'notes.txt'"):
        pm.gtrack_create_from_model_finish(staging)
    assert os.listdir(staging) == ["notes.txt"]
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no rank of gtrack_create_from_model has written to"):
        pm.gtrack_create_from_model_finish(tmp_path / "empty")
    with pytest.raises(ValueError, match="there is no directory"):
        pm.gtrack_create_from_model_finish(tmp_path / "absent")


def test_a_failing_model_in_process_removes_the_rank_files(tmp_path):
    class Failing(GcModel):
        def score(self, codes):
            if self.calls >= 3:
                raise RuntimeError("broke")
            return super().score(codes)

    staging = tmp_path / "staging"
    with pytest.raises(RuntimeError, match="broke"):
        _rank_in_process(staging, 0, 1, Failing(_SEQ_LEN, 32, _BIN), prefix="x_")
    assert sorted(os.listdir(staging)) == ["rank-0.json"]
    assert json.loads((staging / "rank-0.json").read_text())["state"] == "failed"
