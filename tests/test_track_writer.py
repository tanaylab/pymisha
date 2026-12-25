"""gtrack_writer: Dense tracks written one chromosome at a time, all of them or none."""
import os
import threading

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

SIZES = {"chr1": 1000, "chr2": 330}


class _Boom(Exception):
    pass


@pytest.fixture(params=["per-chromosome", "indexed"])
def db(request, tmp_path):
    fastas = []
    for chrom, size in SIZES.items():
        fasta = tmp_path / f"{chrom}.fasta"
        fasta.write_text(f">{chrom}\n{'A' * size}\n")
        fastas.append(str(fasta))
    root = tmp_path / "db"
    pm.gdb_create(str(root), fastas, db_format=request.param)
    pm.gdb_init(str(root))
    return root


def _values(track, chrom, binsize):
    return pm.gextract(track, pm.gintervals(chrom), iterator=binsize)[track].to_numpy()


def _hidden(root):
    return [f for _, dirs, files in os.walk(root / "tracks") for f in dirs + files
            if f.startswith(".") and f not in (".attributes", ".pymisha-publish.lock")]


def test_sync_failure_prevents_publication_of_all_tracks(db, monkeypatch):
    from pymisha import tracks

    names = ["a", "b", "c", "d"]
    original = tracks._fsync_tree

    def fail_one(path):
        if path.name.startswith(".b.track."):
            raise OSError("sync failed")
        original(path)

    monkeypatch.setattr(tracks, "_fsync_tree", fail_one)
    with pytest.raises(OSError, match="sync failed"), pm.gtrack_writer(names, binsize=10):
        pass
    pm._pymisha.pm_dbreload()
    assert not any((db / "tracks" / (name + ".track")).exists() for name in names)
    assert _hidden(db) == []


def test_writes_tracks_bin_for_bin(db):
    rng = np.random.default_rng(60427)
    starts = {c: np.arange(0, s, 10) for c, s in SIZES.items()}
    vals = {c: rng.normal(size=(len(st), 2)).astype(np.float32) for c, st in starts.items()}
    with pm.gtrack_writer(["a.t1", "a.t2"], binsize=10, description="two heads") as w:
        for c in SIZES:
            w.write(c, starts[c], starts[c] + 10, vals[c])
    for i, track in enumerate(["a.t1", "a.t2"]):
        info = pm.gtrack_info(track)
        assert info["type"] == "dense"
        assert info["bin_size"] == 10
        assert pm.gtrack_attr_get(track, "description") == "two heads"
        for c in SIZES:
            np.testing.assert_array_equal(_values(track, c, 10), vals[c][:, i])
    assert _hidden(db) == []


def test_one_track_takes_1d_values_and_a_plain_name(db):
    starts = np.arange(0, 1000, 10)
    with pm.gtrack_writer("solo", binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.arange(100))
    np.testing.assert_array_equal(_values("solo", "chr1", 10), np.arange(100, dtype=np.float32))
    assert np.isnan(_values("solo", "chr2", 10)).all()   # never written


def test_rebins_like_gtrack_create_dense(db):
    rng = np.random.default_rng(60427)
    starts = np.arange(5, 965, 32)           # 32 bp model bins, off the 10 bp grid
    vals = rng.normal(size=len(starts)).astype(np.float32)
    vals[3] = np.nan
    with pm.gtrack_writer("rebinned", binsize=10) as w:
        w.write("chr1", starts, starts + 32, vals)
    iv = pm.gintervals(["chr1"] * len(starts), starts, starts + 32)
    pm.gtrack_create_dense("ref", "", iv, vals, 10, np.nan)
    np.testing.assert_allclose(_values("rebinned", "chr1", 10), _values("ref", "chr1", 10),
                               rtol=1e-6, equal_nan=True)


def test_interval_on_a_bin_running_to_the_chromosome_end(db):
    with pm.gtrack_writer("to_end", binsize=10) as w:
        w.write("chr1", [0, 10], [10, 1000], [1.0, 2.0])
        w.write("chr2", [0, 320], [320, 330], [3.0, 4.0])   # the last bin is whole: 330 = 33 * 10
    np.testing.assert_array_equal(_values("to_end", "chr1", 10), [1.0] + [2.0] * 99)
    np.testing.assert_array_equal(_values("to_end", "chr2", 10), [3.0] * 32 + [4.0])


def _random_intervals(rng, kind, size, binsize):
    nb = -(-size // binsize)
    if kind == "aligned":
        s = np.sort(rng.choice(nb, rng.integers(1, nb + 1), replace=False)) * binsize
        e = np.minimum(s + binsize, size)
    elif kind == "aligned_run_to_end":
        s = np.arange(rng.integers(0, nb) + 1) * binsize
        e = np.minimum(s + binsize, size)
        e[-1] = size
    elif kind == "aligned_unsorted":
        s = rng.permutation(nb) * binsize
        e = np.minimum(s + binsize, size)
    elif kind == "aligned_twice":
        s = np.repeat(np.arange(nb) * binsize, 2)
        e = np.minimum(s + binsize, size)
    elif kind == "unaligned":
        s = np.sort(rng.integers(0, size, rng.integers(1, 40)))
        e = np.minimum(s + rng.integers(1, 3 * binsize, len(s)), size)
    elif kind == "overlapping":
        s = rng.integers(0, size, rng.integers(1, 40))
        e = np.minimum(s + rng.integers(1, 4 * binsize, len(s)), size)
    else:   # all touching the chromosome end
        s = rng.integers(max(0, size - 3 * binsize), size, rng.integers(1, 6))
        e = np.full(len(s), size)
    v = rng.normal(size=len(s)).astype(np.float32)
    v[rng.random(len(s)) < 0.1] = np.nan
    return s, e, v


@pytest.mark.parametrize("binsize", [1, 25, 32, 330])   # 25 divides 1000 and not 330; 32 neither
def test_matches_gtrack_create_dense_on_random_intervals(db, binsize):
    rng = np.random.default_rng(60427)
    kinds = ["aligned", "aligned_run_to_end", "aligned_unsorted", "aligned_twice", "unaligned",
             "overlapping", "chrom_end"]
    for kind in kinds:
        for c, size in SIZES.items():
            s, e, v = _random_intervals(rng, kind, size, binsize)
            with pm.gtrack_writer("w", binsize=binsize, overwrite=True) as w:
                w.write(c, s, e, v)
            pm.gtrack_create_dense("r", "", pd.DataFrame({"chrom": c, "start": s, "end": e}), v, binsize)
            np.testing.assert_allclose(_values("w", c, binsize), _values("r", c, binsize),
                                       rtol=1e-6, equal_nan=True, err_msg=f"{kind} {c}")
            pm.gtrack_rm("r", force=True)


def test_clips_past_the_chromosome_end_and_inf_is_nan(db):
    starts = np.arange(0, 352, 32)           # chr2 is 330 long: one bin over, one outside
    vals = np.arange(len(starts), dtype=np.float32)
    vals[2] = np.inf
    with pm.gtrack_writer("clip", binsize=32) as w:
        w.write("chr2", starts, starts + 32, vals)
    got = _values("clip", "chr2", 32)
    assert len(got) == 11
    assert np.isnan(got[2])
    np.testing.assert_array_equal(np.delete(got, 2), np.delete(vals, 2))


def test_chrom_alias_and_unknown_chrom(db):
    starts = np.arange(0, 1000, 10)
    with pm.gtrack_writer("alias", binsize=10) as w:
        w.write("1", starts, starts + 10, np.ones(100))
        with pytest.warns(UserWarning, match="chrZ"):
            w.write("chrZ", starts, starts + 10, np.ones(100))
    assert (_values("alias", "chr1", 10) == 1).all()


def test_error_in_the_block_leaves_nothing(db):
    starts = np.arange(0, 1000, 10)
    with pytest.raises(_Boom), pm.gtrack_writer(["x1", "x2"], binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.ones((100, 2)))
        raise _Boom
    assert not pm.gtrack_exists("x1")
    assert not pm.gtrack_exists("x2")
    assert _hidden(db) == []


def _in_fork(fn):
    """What fn() does in a forked process: "returned", or the type and message of what it raised."""
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        try:
            fn()
            out = "returned"
        except BaseException as exc:
            out = f"{type(exc).__name__}: {exc}"
        os.write(write, out.encode())
        os._exit(0)
    os.close(write)
    with os.fdopen(read) as f:
        out = f.read()
    os.waitpid(pid, 0)
    return out


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_another_process_can_neither_write_nor_end_the_block(db):
    # What a forked process writes is not recorded in the writer, which would publish its
    # chromosomes as NaN, and a block that ends there would publish or roll back the tracks of
    # the process that created the writer. Its threads write as usual.
    starts = np.arange(0, 1000, 10)
    block = pm.gtrack_writer(["f.a", "f.b"], binsize=10)
    w = block.__enter__()
    w.write("chr2", [0], [330], [[2.0, 3.0]])
    refused = "RuntimeError: the writer was created in another process"
    assert _in_fork(lambda: w.write("chr1", starts, starts + 10, np.ones((100, 2)))).startswith(refused)
    assert _in_fork(lambda: block.__exit__(None, None, None)).startswith(refused)

    def end_with_an_error():
        try:
            raise _Boom("in the child")
        except _Boom as exc:
            if not block.__exit__(type(exc), exc, exc.__traceback__):
                raise
    assert _in_fork(end_with_an_error) == "_Boom: in the child"
    assert not pm.gtrack_exists("f.a")
    assert len(_hidden(db)) == 2    # the staging of both tracks

    thread = threading.Thread(target=w.write, args=("chr1", starts, starts + 10, np.ones((100, 2))))
    thread.start()
    thread.join()
    block.__exit__(None, None, None)
    for track, value in (("f.a", 2.0), ("f.b", 3.0)):
        assert (_values(track, "chr1", 10) == 1).all()
        assert (_values(track, "chr2", 10) == value).all()
    assert _hidden(db) == []


def test_existing_track_needs_overwrite(db):
    starts = np.arange(0, 1000, 10)
    with pm.gtrack_writer("t", binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.ones(100))
    with pytest.raises(ValueError, match="already exists"), pm.gtrack_writer(["new", "t"], binsize=10):
        pass
    assert not pm.gtrack_exists("new")

    # a failed overwrite keeps the old track
    with pytest.raises(_Boom), pm.gtrack_writer("t", binsize=10, overwrite=True) as w:
        w.write("chr1", starts, starts + 10, np.full(100, 2.0))
        raise _Boom
    assert (_values("t", "chr1", 10) == 1).all()

    with pm.gtrack_writer("t", binsize=20, overwrite=True, description="second") as w:
        w.write("chr1", starts, starts + 10, np.full(100, 3.0))
    assert pm.gtrack_info("t")["bin_size"] == 20
    assert (_values("t", "chr1", 20) == 3).all()
    assert pm.gtrack_attr_get("t", "description") == "second"
    assert _hidden(db) == []


def test_overlapping_writers_respect_overwrite_false(db):
    with pytest.raises(ValueError, match="Track 'same' already exists"):
        with pm.gtrack_writer(["other", "same"], binsize=10) as first:
            first.write("chr1", [0], [10], [[1, 1]])
            with pm.gtrack_writer("same", binsize=10) as second:
                second.write("chr1", [0], [10], [2])
    assert _values("same", "chr1", 10)[0] == 2
    assert not pm.gtrack_exists("other")


def test_publication_collision_rolls_back_only_its_own_tracks(db, monkeypatch):
    rename = os.rename

    def publish_competitor(source, dest, *args, **kwargs):
        if os.path.basename(dest) == "same.track":
            monkeypatch.setattr(os, "rename", rename)
            with pytest.raises(BlockingIOError, match="publication is already in progress"):
                with pm.gtrack_writer("same", binsize=10):
                    pytest.fail("competing writer acquired publication lock")
            raise OSError("publication interrupted")
        return rename(source, dest, *args, **kwargs)

    with pytest.raises(OSError, match="publication interrupted"):
        with pm.gtrack_writer(["first", "same"], binsize=10) as writer:
            writer.write("chr1", [0], [10], [[1, 1]])
            monkeypatch.setattr(os, "rename", publish_competitor)
    assert not pm.gtrack_exists("same")
    assert not pm.gtrack_exists("first")


def test_failed_writer_locks_rollback_against_a_competitor(db, monkeypatch):
    import pymisha.tracks as tracks

    final = db / "tracks" / "same.track"
    fsync_dir = tracks._fsync_dir
    trash = tracks._gdb_trash

    def fail_after_publish(path):
        if path != final.parent:
            return fsync_dir(path)
        monkeypatch.setattr(tracks, "_fsync_dir", fsync_dir)
        raise OSError("commit interrupted")

    def try_competing_write(path, **kwargs):
        if path == final:
            monkeypatch.setattr(tracks, "_gdb_trash", trash)
            with pytest.raises(BlockingIOError, match="publication is already in progress"):
                with pm.gtrack_writer("same", binsize=10, overwrite=True):
                    pytest.fail("competing writer acquired rollback lock")
        return trash(path, **kwargs)

    with pm.gtrack_writer("same", binsize=10) as writer:
        writer.write("chr1", [0], [10], [2])
    with pytest.raises(OSError, match="commit interrupted"):
        with pm.gtrack_writer("same", binsize=10, overwrite=True) as writer:
            writer.write("chr1", [0], [10], [1])
            monkeypatch.setattr(tracks, "_fsync_dir", fail_after_publish)
            monkeypatch.setattr(tracks, "_gdb_trash", try_competing_write)
    pm.gdb_init(str(db))
    assert _values("same", "chr1", 10)[0] == 2


def test_interval_set_created_during_write_blocks_publication(db):
    with pytest.raises(ValueError, match="Interval same already exists"):
        with pm.gtrack_writer("same", binsize=10) as writer:
            writer.write("chr1", [0], [10], [1])
            pm.gintervals_save(pm.gintervals("chr1", 10, 20), "same")
    assert pm.gintervals_exists("same")
    assert not pm.gtrack_exists("same")


def test_intervals_cannot_publish_between_track_check_and_rename(db, monkeypatch):
    rename = os.rename
    intervals = pm.gintervals("chr1", 10, 20)

    def save_intervals(source, dest, *args, **kwargs):
        if os.path.basename(dest) == "same.track":
            with pytest.raises(BlockingIOError, match="publication is already in progress"):
                pm.gintervals_save(intervals, "same")
        return rename(source, dest, *args, **kwargs)

    with pm.gtrack_writer("same", binsize=10) as writer:
        writer.write("chr1", [0], [10], [1])
        monkeypatch.setattr(os, "rename", save_intervals)
    with pytest.raises(ValueError, match="Track 'same' already exists"):
        pm.gintervals_save(intervals, "same")
    assert not pm.gintervals_exists("same")


def test_overlay_writer_reserves_name_in_base_namespace(db, tmp_path, monkeypatch):
    overlay = tmp_path / "overlay"
    (overlay / "tracks").mkdir(parents=True)
    pm.gdb_init(str(db), userpath=str(overlay))
    rename = os.rename
    intervals = pm.gintervals("chr1", 10, 20)

    def save_intervals(source, dest, *args, **kwargs):
        if dest == overlay / "tracks" / "same.track":
            with pytest.raises(BlockingIOError, match="publication is already in progress"):
                pm.gintervals_save(intervals, "same")
        return rename(source, dest, *args, **kwargs)

    with pm.gtrack_writer("same", binsize=10) as writer:
        writer.write("chr1", [0], [10], [1])
        monkeypatch.setattr(os, "rename", save_intervals)
    assert pm.gtrack_exists("same")
    assert not pm.gintervals_exists("same")


def test_publication_does_not_require_a_writable_tracks_root(db):
    tracks = db / "tracks"
    (tracks / "delegated").mkdir()
    pm.gdir_cd("delegated")
    original_mode = tracks.stat().st_mode
    tracks.chmod(0o555)
    try:
        with pm.gtrack_writer("signal", binsize=10) as writer:
            writer.write("chr1", [0], [10], [1])
        pm.gintervals_save(pm.gintervals("chr1", 0, 10), "windows")
        assert pm.gtrack_exists("signal") and pm.gintervals_exists("windows")
    finally:
        tracks.chmod(original_mode)
        pm.gdir_cd("..")


def test_old_copy_of_a_killed_overwrite_is_put_back(db):
    starts = np.arange(0, 1000, 10)
    with pm.gtrack_writer(["k1", "k2"], binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.ones((100, 2)))
    path = pm.gtrack_path("k1")
    # as a writer killed between moving the old track aside and renaming the new one in
    os.rename(path, os.path.join(os.path.dirname(path), ".k1.track.replaced.12345"))
    pm.gdb_reload()
    assert not pm.gtrack_exists("k1")
    with pytest.raises(_Boom), pm.gtrack_writer(["k1"], binsize=10, overwrite=True):
        raise _Boom
    assert (_values("k1", "chr1", 10) == 1).all()


def test_attrs_for_all_tracks_or_per_track(db):
    starts = np.arange(0, 1000, 10)
    attrs = {"value.scale": "log2(x+1)", "head": {"h1": "atac", "h2": None}}
    with pm.gtrack_writer(["h1", "h2"], binsize=10, attrs=attrs) as w:
        w.write("chr1", starts, starts + 10, np.ones((100, 2)))
    assert pm.gtrack_attr_get("h1", "value.scale") == "log2(x+1)"
    assert pm.gtrack_attr_get("h2", "value.scale") == "log2(x+1)"
    assert pm.gtrack_attr_get("h1", "head") == "atac"
    assert pm.gtrack_attr_get("h2", "head") == ""


def test_bad_input(db):
    starts = np.arange(0, 1000, 10)
    with pytest.raises(ValueError, match="more than once"), pm.gtrack_writer(["d", "d"], binsize=10):
        pass
    with pytest.raises(ValueError, match="binsize"), pm.gtrack_writer("d", binsize=0):
        pass
    with pytest.raises(ValueError, match="2 tracks"), pm.gtrack_writer(["d1", "d2"], binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.ones((100, 3)))
    with pytest.raises(ValueError, match="already written"), pm.gtrack_writer("d", binsize=10) as w:
        w.write("chr1", starts, starts + 10, np.ones(100))
        w.write("chr1", starts, starts + 10, np.ones(100))
    assert not pm.gtrack_ls()
    assert _hidden(db) == []


@pytest.mark.parametrize("dtype", ["float32", "float64", "bfloat16"])
def test_torch_tensors_written_as_arrays(db, dtype):
    torch = pytest.importorskip("torch")
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    rng = np.random.default_rng(60427)
    for dev in devices:
        st = np.arange(0, 1000, 10)
        v = torch.as_tensor(rng.normal(size=(len(st), 2)), dtype=getattr(torch, dtype), device=dev)
        v[3, 1] = float("inf")
        host = v.float().cpu().numpy()
        # chr1 on the bins; chr2 off the grid, with a dropped empty interval and tensor coordinates
        s2 = np.array([0, 15, 40, 40, 100])
        e2 = np.array([15, 40, 40, 90, 330])
        with pm.gtrack_writer(["tt.a", "tt.b"], binsize=10, overwrite=True) as w:
            w.write("chr1", st, st + 10, v)
            w.write("chr2", torch.as_tensor(s2, device=dev), torch.as_tensor(e2, device=dev), v[:5])
        with pm.gtrack_writer(["tn.a", "tn.b"], binsize=10, overwrite=True) as w:
            w.write("chr1", st, st + 10, host)
            w.write("chr2", s2, e2, host[:5])
        for t, n in (("tt.a", "tn.a"), ("tt.b", "tn.b")):
            for c in SIZES:
                np.testing.assert_array_equal(_values(t, c, 10), _values(n, c, 10))
        np.testing.assert_array_equal(_values("tt.a", "chr1", 10), host[:, 0])
        # a 1D tensor for gtrack_create_dense and gtrack_create_sparse
        iv = pm.gintervals("chr1", st, st + 10)
        pm.gtrack_create_dense("td", "", iv, v[:, 0], 10)
        pm.gtrack_create_sparse("ts", "", iv, v[:, 0])
        np.testing.assert_array_equal(_values("td", "chr1", 10), host[:, 0])
        np.testing.assert_array_equal(_values("ts", "chr1", 10), host[:, 0])
        for t in ("tt.a", "tt.b", "tn.a", "tn.b", "td", "ts"):
            pm.gtrack_rm(t, force=True)


def test_writer_rejects_fractional_bins_and_positions(db):
    with pytest.raises(ValueError, match="binsize"), pm.gtrack_writer("invalid", 10.9):
        pass
    for start, end in [(-0.5, 1), (0, 1.5), (0, 2**63)]:
        with pytest.raises(ValueError, match="whole numbers"), pm.gtrack_writer("invalid", 10) as w:
            w.write("chr1", [start], [end], [1])
    assert not pm.gtrack_exists("invalid")


@pytest.fixture
def per_chromosome_db(tmp_path):
    fastas = []
    for chrom, size in SIZES.items():
        fasta = tmp_path / f"{chrom}.fasta"
        fasta.write_text(f">{chrom}\n{'A' * size}\n")
        fastas.append(str(fasta))
    pm.gdb_create(str(tmp_path / "db"), fastas, db_format="per-chromosome")
    pm.gdb_init(str(tmp_path / "db"))


def _chrom_file_modes(tracks):
    return {(t, c): os.stat(os.path.join(pm._pymisha.pm_track_path(t), c)).st_mode & 0o7777
            for t in tracks for c in SIZES}


@pytest.mark.parametrize("configured", [0o007, 0o022, 0o077])
@pytest.mark.parametrize("foreign", [0o000, 0o002, 0o027, 0o077, 0o777])
def test_chromosome_files_take_the_configured_mode_whatever_the_umask(per_chromosome_db, monkeypatch, configured,
                                                                      foreign):
    """Another thread sets the process umask to foreign just before each chromosome file is
    created, the file of a chromosome written and that of one left NaN alike."""
    from pymisha import tracks as tracks_mod

    create = tracks_mod._TrackWriter._open

    def racing(self, path, flags):
        os.umask(foreign)
        return create(self, path, flags)

    monkeypatch.setattr(tracks_mod._TrackWriter, "_open", racing)
    old = os.umask(0o022)
    try:
        with pm.gwith_config(permissions_umask=configured), pm.gtrack_writer(["m.a", "m.b"], binsize=10) as w:
            w.write("chr1", [0], [10], [[1, 2]])
    finally:
        os.umask(old)
    assert set(_chrom_file_modes(["m.a", "m.b"]).values()) == {0o666 & ~configured}


def test_mode_is_set_only_on_a_file_created_without_it(per_chromosome_db, monkeypatch):
    """Under the configured umask no file's mode is set again (a round trip to a file server
    each); a file created under a narrower umask gets its mode."""
    calls = []
    fchmod = os.fchmod

    def counted(fd, mode):
        calls.append(mode)
        fchmod(fd, mode)

    monkeypatch.setattr(os, "fchmod", counted)
    old = os.umask(0o007)
    try:
        with pm.gwith_config(permissions_umask=0o007), pm.gtrack_writer(["s.a", "s.b"], binsize=10) as w:
            w.write("chr1", [0], [10], [[1, 2]])
        assert calls == []
        os.umask(0o002)     # removes no bit of 0o660: the file is created with it
        with pm.gwith_config(permissions_umask=0o007), pm.gtrack_writer(["t.a", "t.b"], binsize=10) as w:
            w.write("chr1", [0], [10], [[1, 2]])
        assert calls == []
        os.umask(0o077)     # the files of chr1 are written under it, those of chr2 (NaN) under 0o007
        with pm.gwith_config(permissions_umask=0o007), pm.gtrack_writer(["u.a", "u.b"], binsize=10) as w:
            w.write("chr1", [0], [10], [[1, 2]])
        assert calls == [0o660, 0o660]
    finally:
        os.umask(old)
    assert set(_chrom_file_modes(["s.a", "s.b", "t.a", "t.b", "u.a", "u.b"]).values()) == {0o660}


def test_indexed_writer_places_chromosomes_by_id(db, monkeypatch):
    if not (db / "seq" / "genome.idx").exists():
        pytest.skip("indexed database only")

    def unexpected(*args, **kwargs):
        pytest.fail("a complete indexed track was converted again")

    monkeypatch.setattr(pm._pymisha, "pm_track_convert_to_indexed", unexpected)
    try:
        with pm.gtrack_writer("reverse", binsize=13) as writer:
            writer.write("chr2", [0], [330], [2])
            writer.write("chr1", [0], [1000], [1])
        for chrom, value in [("chr1", 1), ("chr2", 2)]:
            np.testing.assert_array_equal(_values("reverse", chrom, 13), value)
    finally:
        pm.gtrack_rm("reverse", force=True)
        pm._pymisha.pm_dbreload()
