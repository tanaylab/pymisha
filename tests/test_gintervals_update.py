"""Tests for gintervals_update."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pymisha


@pytest.fixture(autouse=True)
def _ensure_db(_init_db):
    pass


@pytest.fixture()
def _test_iset():
    """Create a test intervals set with known content."""
    name = "test_update_iset"
    intervals = pymisha.gintervals(["1", "1", "2"], [0, 1000, 0], [500, 1500, 800])
    # Remove if it exists from a prior run
    if pymisha.gintervals_exists(name):
        pymisha.gintervals_rm(name)
    pymisha.gintervals_save(intervals, name)
    yield name
    if pymisha.gintervals_exists(name):
        pymisha.gintervals_rm(name)


class TestGintervalsUpdate:
    """Tests for gintervals_update."""

    def test_update_replaces_chrom_intervals(self, _test_iset):
        """Replacing intervals for a specific chrom."""
        new_intervals = pymisha.gintervals("1", 100, 200)
        pymisha.gintervals_update(_test_iset, new_intervals, chrom="1")
        result = pymisha.gintervals_load(_test_iset)
        # chrom 1 should now have only one interval [100, 200)
        chrom1 = result[result["chrom"] == "chr1"]
        assert len(chrom1) == 1
        assert chrom1.iloc[0]["start"] == 100.0
        assert chrom1.iloc[0]["end"] == 200.0
        # chrom 2 should be unchanged
        chrom2 = result[result["chrom"] == "chr2"]
        assert len(chrom2) == 1

    def test_delete_chrom_intervals(self, _test_iset):
        """Passing None removes all intervals for that chrom."""
        pymisha.gintervals_update(_test_iset, None, chrom="1")
        result = pymisha.gintervals_load(_test_iset)
        # Only chrom 2 should remain
        assert all(result["chrom"] == "chr2")

    def test_no_chrom_raises(self, _test_iset):
        """Must specify chrom parameter."""
        new_intervals = pymisha.gintervals("1", 100, 200)
        with pytest.raises(ValueError, match="[Cc]hrom"):
            pymisha.gintervals_update(_test_iset, new_intervals)

    def test_nonexistent_set_raises(self):
        """Non-existent intervals set raises error."""
        new_intervals = pymisha.gintervals("1", 100, 200)
        with pytest.raises(ValueError, match="does not exist"):
            pymisha.gintervals_update("no_such_set", new_intervals, chrom="1")

    def test_add_new_chrom(self, _test_iset):
        """Can add intervals for a chrom not previously in the set."""
        new_intervals = pymisha.gintervals("X", 0, 1000)
        pymisha.gintervals_update(_test_iset, new_intervals, chrom="X")
        result = pymisha.gintervals_load(_test_iset)
        chromx = result[result["chrom"] == "chrX"]
        assert len(chromx) == 1

    def test_preserves_extra_columns(self, _test_iset):
        """Columns beyond chrom/start/end are kept in their order."""
        df = pymisha.gintervals(["1", "2"], [0, 0], [500, 800]).assign(score=[1.5, 2.5], name=["a", "b"])
        pymisha.gintervals_rm(_test_iset)
        pymisha.gintervals_save(df, _test_iset)
        pymisha.gintervals_update(
            _test_iset, pymisha.gintervals("1", 100, 200).assign(score=42, name="c"), chrom="1")
        result = pymisha.gintervals_load(_test_iset)
        assert result.values.tolist() == [["chr1", 100, 200, 42.0, "c"], ["chr2", 0, 800, 2.5, "b"]]

    @pytest.mark.parametrize("change", [
        lambda df: df.assign(score=1.0),                  # a column the set has not
        lambda df: df[["chrom", "end", "start", "name"]],  # another order
        lambda df: df.drop(columns="name"),
        lambda df: df.assign(name=1.0),                   # another type
    ])
    def test_other_columns_than_the_sets_are_refused(self, _test_iset, change):
        """R: 'Cannot update intervals set ...: columns differ'."""
        pymisha.gintervals_rm(_test_iset)
        pymisha.gintervals_save(pymisha.gintervals(["1", "2"], 0, 500).assign(name="a"), _test_iset)
        before = pymisha.gintervals_load(_test_iset)
        new = change(pymisha.gintervals("1", 100, 200).assign(name="b"))
        with pytest.raises(ValueError, match=f"Cannot update intervals set {_test_iset}: columns differ"):
            pymisha.gintervals_update(_test_iset, new, chrom="1")
        pd.testing.assert_frame_equal(pymisha.gintervals_load(_test_iset), before)

    def test_rows_on_other_chromosomes_are_ignored(self, _test_iset):
        """As in R, only the rows on chrom are taken; none of them removes the chromosome."""
        new = pymisha.gintervals(["2", "1", "X"], [10, 20, 30], [15, 25, 35])
        pymisha.gintervals_update(_test_iset, new, chrom="1")
        assert pymisha.gintervals_load(_test_iset).values.tolist() == [["chr1", 20, 25], ["chr2", 0, 800]]
        pymisha.gintervals_update(_test_iset, pymisha.gintervals("X", 0, 10), chrom="1")
        assert pymisha.gintervals_load(_test_iset).values.tolist() == [["chr2", 0, 800]]

    def test_chrom_normalization(self, _test_iset):
        """chr prefix is normalized."""
        new_intervals = pymisha.gintervals("chr1", 100, 200)
        pymisha.gintervals_update(_test_iset, new_intervals, chrom="chr1")
        result = pymisha.gintervals_load(_test_iset)
        chrom1 = result[result["chrom"] == "chr1"]
        assert len(chrom1) == 1


# ──────────────────────────────────────────────────────────────────
# 2D updates: a validation failure must not destroy the existing set
# ──────────────────────────────────────────────────────────────────


def _iv2d(rows):
    """A 2D interval frame from (chrom1, start1, end1, chrom2, start2, end2) tuples."""
    return pd.DataFrame(
        [
            {
                "chrom1": r[0], "start1": float(r[1]), "end1": float(r[2]),
                "chrom2": r[3], "start2": float(r[4]), "end2": float(r[5]),
            }
            for r in rows
        ]
    )


def _save_2d_unvalidated(df, name):
    """Write a 2D interval set the way R misha's ``gintervals.save`` fast path
    does: serialize the frame straight to ``<groot>/tracks/<name>.interv`` with
    no coordinate check at all (misha/R/intervals-management.R, the
    ``!.gintervals.needs_bigset`` branch).

    Used so the "existing rows are out of bounds" test starts from a set that a
    real R session could have written, rather than from a frame pymisha's own
    validated writer would have refused.
    """
    import _pymisha

    from pymisha import _shared
    from pymisha._r_serialize import write_dataframe

    path = Path(_shared._GROOT) / "tracks" / (name.replace(".", "/") + ".interv")
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["chrom1"] = pd.Categorical(out["chrom1"].astype(str))
    out["chrom2"] = pd.Categorical(out["chrom2"].astype(str))
    for col in ("start1", "end1", "start2", "end2"):
        out[col] = out[col].astype(float)
    write_dataframe(str(path), out)
    _pymisha.pm_interv_register(name)


@pytest.fixture()
def _iset_name():
    """A scratch interval-set name, removed before and after the test."""
    name = "test_update_2d_scratch"
    if pymisha.gintervals_exists(name):
        pymisha.gintervals_rm(name, force=True)
    yield name
    if pymisha.gintervals_exists(name):
        pymisha.gintervals_rm(name, force=True)


class TestGintervalsUpdate2d:
    """chrom1/chrom2 updates, and the data-loss regression they exposed.

    ``gintervals_update`` used to ``gintervals_rm`` the set and only then
    ``gintervals_save`` the merged frame. Since the save validates 2D
    coordinates, any rejected frame left the user with *no* set at all - the
    update deleted data it then refused to write back.
    """

    def test_valid_2d_update_replaces_the_pair(self, _iset_name):
        """Baseline: a valid 2D update replaces only the named chrom pair."""
        pymisha.gintervals_save(
            _iv2d([("1", 0, 1000, "1", 0, 1000), ("1", 0, 1000, "2", 0, 1000)]),
            _iset_name,
        )
        pymisha.gintervals_update(
            _iset_name, _iv2d([("1", 5000, 6000, "2", 5000, 6000)]),
            chrom1="1", chrom2="2",
        )
        loaded = pymisha.gintervals_load(_iset_name)
        assert len(loaded) == 2
        pair = loaded[(loaded["chrom1"] == "chr1") & (loaded["chrom2"] == "chr2")]
        assert len(pair) == 1
        assert int(pair.iloc[0]["start1"]) == 5000
        untouched = loaded[(loaded["chrom1"] == "chr1") & (loaded["chrom2"] == "chr1")]
        assert len(untouched) == 1
        assert int(untouched.iloc[0]["end1"]) == 1000

    def test_bad_payload_leaves_the_set_intact(self, _iset_name):
        """Reachable path 1: the caller's own rectangle is out of bounds."""
        pymisha.gintervals_save(
            _iv2d([("1", 0, 1000, "1", 0, 1000)]), _iset_name
        )
        bad = _iv2d([("1", 0, 1_000_000_000, "2", 0, 1000)])
        with pytest.raises(ValueError, match="exceeds chromosome boundaries"):
            pymisha.gintervals_update(_iset_name, bad, chrom1="1", chrom2="2")

        assert pymisha.gintervals_exists(_iset_name), "the failed update deleted the set"
        loaded = pymisha.gintervals_load(_iset_name)
        assert len(loaded) == 1
        assert int(loaded.iloc[0]["end1"]) == 1000

    def test_preexisting_out_of_range_row_leaves_the_set_intact(self, _iset_name):
        """Reachable path 2, the dangerous one: the *existing* rows are out of
        bounds. R's gintervals.save never verifies, so any R-written set can be
        in this state, and the update below touches none of the offending rows.
        """
        _save_2d_unvalidated(
            _iv2d([
                ("1", 0, 1000, "1", 0, 1000),
                ("2", 0, 1_000_000_000, "2", 0, 1000),   # R-written, unverifiable
            ]),
            _iset_name,
        )
        assert len(pymisha.gintervals_load(_iset_name)) == 2

        good = _iv2d([("1", 2000, 3000, "1", 2000, 3000)])
        with pytest.raises(ValueError, match="exceeds chromosome boundaries"):
            pymisha.gintervals_update(_iset_name, good, chrom1="1", chrom2="1")

        assert pymisha.gintervals_exists(_iset_name), "the failed update deleted the set"
        loaded = pymisha.gintervals_load(_iset_name)
        assert len(loaded) == 2
        assert int(loaded[loaded["chrom1"] == "chr2"].iloc[0]["end1"]) == 1_000_000_000

    def test_successful_update_leaves_no_stray_temporary_set(self, _iset_name):
        """The temporary set the swap writes must not outlive the update."""
        pymisha.gintervals_save(_iv2d([("1", 0, 1000, "1", 0, 1000)]), _iset_name)
        before = set(pymisha.gintervals_ls())
        pymisha.gintervals_update(
            _iset_name, _iv2d([("1", 5000, 6000, "2", 5000, 6000)]),
            chrom1="1", chrom2="2",
        )
        assert set(pymisha.gintervals_ls()) == before

    def test_update_keeps_the_sets_attributes(self, _iset_name):
        """Attributes describe the set, not its rows. R's gintervals.update
        rewrites the file in place and keeps the .iattr companion; the old
        rm + save dropped it.
        """
        pymisha.gintervals_save(_iv2d([("1", 0, 1000, "1", 0, 1000)]), _iset_name)
        pymisha.gintervals_attr_set(_iset_name, "description", "kept across updates")
        pymisha.gintervals_update(
            _iset_name, _iv2d([("1", 5000, 6000, "2", 5000, 6000)]),
            chrom1="1", chrom2="2",
        )
        assert pymisha.gintervals_attr_get(_iset_name, "description") == "kept across updates"

    def test_failed_update_leaves_no_stray_temporary_set(self, _iset_name):
        """The rejected write must not leave a half-named leftover behind."""
        pymisha.gintervals_save(_iv2d([("1", 0, 1000, "1", 0, 1000)]), _iset_name)
        before = set(pymisha.gintervals_ls())
        with pytest.raises(ValueError):
            pymisha.gintervals_update(
                _iset_name, _iv2d([("1", 0, 1_000_000_000, "2", 0, 1000)]),
                chrom1="1", chrom2="2",
            )
        assert set(pymisha.gintervals_ls()) == before


# ──────────────────────────────────────────────────────────────────
# Big sets: only the chromosome's file and .meta are written
# ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def big_db(tmp_path, monkeypatch):
    """A database R wrote with the big sets big1d, big2d and the same ones indexed
    (big1d_idx, big2d_idx); a set of any size stays big. Gives its tracks directory."""
    from _chromdb_helpers import _CHROMDB

    monkeypatch.setattr(pymisha.intervals, "_BIG_INTERVALS_SIZE", 0)
    root = pymisha.gdb_info()["path"]
    shutil.copytree(_CHROMDB, tmp_path / "db")
    pymisha.gdb_init(str(tmp_path / "db"))
    yield tmp_path / "db" / "tracks"
    pymisha.gdb_init(root)


def _meta(path):
    from pymisha.intervals import _decode_intervals_meta
    return _decode_intervals_meta(path / ".meta")


def _files(path):
    return {p.name: p.read_bytes() for p in path.iterdir()}


@pytest.mark.parametrize("name", ["big1d", "big1d_idx"])
def test_big_set_update_writes_only_the_chromosome(big_db, name):
    path = big_db / f"{name}.interv"
    before, files = pymisha.gintervals_load(name), _files(path)
    row = before[before["chrom"] == "chr2"].iloc[:1]
    new = pd.concat([row.assign(start=700, end=800), row.assign(start=100, end=250),
                     row.assign(start=200, end=300), row.assign(start=300, end=310)], ignore_index=True)
    pymisha.gintervals_update(name, new, chrom="chr2")

    assert pymisha.gintervals_is_bigset(name)
    after = pymisha.gintervals_load(name)
    pd.testing.assert_frame_equal(after[after["chrom"] != "chr2"].reset_index(drop=True),
                                  before[before["chrom"] != "chr2"].reset_index(drop=True))
    assert after.loc[after["chrom"] == "chr2", ["start", "end"]].values.tolist() == [
        [700, 800], [100, 250], [200, 300], [300, 310]]
    pd.testing.assert_frame_equal(pymisha.gintervals_load(name, chrom="chr2"),
                                  after[after["chrom"] == "chr2"].reset_index(drop=True))
    changed = {k for k, v in _files(path).items() if files.get(k) != v}
    assert changed == {"chr2", ".meta"}

    stats, _ = _meta(path)
    stat = stats[stats["chrom"] == "chr2"].iloc[0]
    # 100-300 is one interval of two overlapping ones, 300-310 touches it
    assert stat.drop("chrom").tolist() == [True, 4.0, 3.0, 2.0, 360.0, 310.0]


@pytest.mark.parametrize("name", ["big1d", "big1d_idx"])
def test_big_set_delete_and_add_of_a_chromosome(big_db, name):
    path = big_db / f"{name}.interv"
    before = pymisha.gintervals_load(name)
    old_stats, _ = _meta(path)
    pymisha.gintervals_update(name, None, chrom="chr1")
    assert pymisha.gintervals_is_bigset(name) and not (path / "chr1").exists()
    assert "chr1" not in set(pymisha.gintervals_load(name)["chrom"])
    assert len(pymisha.gintervals_load(name, chrom="chr1")) == 0
    pymisha.gintervals_update(name, before, chrom="chr1")
    pd.testing.assert_frame_equal(pymisha.gintervals_load(name), before)
    pd.testing.assert_frame_equal(_meta(path)[0], old_stats, check_categorical=False)


@pytest.mark.parametrize("name", ["big1d", "big2d"])
def test_big_set_files_are_as_r_writes_them(big_db, name):
    """Each chromosome updated with its own rows: the files and .meta read back as R's,
    the chromosome columns as factors of all the genome's chromosomes."""
    from pymisha._r_serialize import read

    path = big_db / f"{name}.interv"
    old = {p.name: read(p) for p in path.iterdir()}
    whole = pymisha.gintervals_load(name)
    cols = [c for c in ("chrom", "chrom1", "chrom2") if c in whole]
    for key in whole[cols].drop_duplicates().itertuples(index=False):
        pymisha.gintervals_update(name, whole, **dict(zip(cols, key, strict=True)))
    new = {p.name: read(p) for p in path.iterdir()}
    assert new.keys() == old.keys()
    for f in old:
        pairs = [(old[f][k], new[f][k]) for k in ("stats", "zeroline")] if f == ".meta" else [(old[f], new[f])]
        for a, b in pairs:
            pd.testing.assert_frame_equal(a, b, check_dtype=True)


@pytest.mark.parametrize("name", ["big2d", "big2d_idx"])
def test_big_2d_set_update(big_db, name):
    path = big_db / f"{name}.interv"
    before, files = pymisha.gintervals_load(name), _files(path)
    pair = (before["chrom1"] == "chr2") & (before["chrom2"] == "chr2")
    assert pair.any()
    row = before[pair].iloc[:1]
    new = pd.concat([row.assign(start1=0, end1=10, start2=0, end2=20),
                     row.assign(start1=5, end1=15, start2=10, end2=30),
                     row.assign(chrom1="chr1")], ignore_index=True)
    pymisha.gintervals_update(name, new, chrom1="chr2", chrom2="chr2")
    assert {k for k, v in _files(path).items() if files.get(k) != v} == {"chr2-chr2", ".meta"}
    after = pymisha.gintervals_load(name)
    assert len(after) == (~pair).sum() + 2
    stats, _ = _meta(path)
    stat = stats[(stats["chrom1"] == "chr2") & (stats["chrom2"] == "chr2")].iloc[0]
    assert stat[["contains_overlaps", "size", "surface"]].tolist() == [True, 2.0, 400.0]

    pymisha.gintervals_update(name, None, chrom1="chr2", chrom2="chr2")
    pd.testing.assert_frame_equal(pymisha.gintervals_load(name), before[~pair].reset_index(drop=True))


def test_big_set_update_removes_files_named_by_an_alias(big_db):
    path = big_db / "big1d.interv"
    (path / "chr2").rename(path / "2")
    pymisha.gdb_reload()
    before = pymisha.gintervals_load("big1d")
    pymisha.gintervals_update("big1d", before[before["chrom"] == "chr2"].iloc[:1], chrom="2")
    assert (path / "chr2").exists() and not (path / "2").exists()
    (path / "chr2").rename(path / "2")
    pymisha.gintervals_update("big1d", None, chrom="chr2")
    assert not (path / "chr2").exists() and not (path / "2").exists()


def test_big_set_update_refuses_other_columns_and_bad_coordinates(big_db):
    path = big_db / "big1d.interv"
    before = _files(path)
    good = pymisha.gintervals_load("big1d", chrom="chr2")
    with pytest.raises(ValueError, match="columns differ"):
        pymisha.gintervals_update("big1d", good.assign(extra=1), chrom="chr2")
    for start, end in ((10, 5), (-1, 5), (0, 10**9)):
        with pytest.raises((ValueError, pymisha.error)):
            pymisha.gintervals_update("big1d", good.assign(start=start, end=end), chrom="chr2")
    assert _files(path) == before


def test_big_set_becomes_small_at_the_limit(big_db, monkeypatch):
    """As R's gbig.intervals.size: a set of at most that many intervals is one file."""
    n = len(pymisha.gintervals_load("big1d_idx"))
    n1 = len(pymisha.gintervals_load("big1d_idx", chrom="chr1"))
    monkeypatch.setattr(pymisha.intervals, "_BIG_INTERVALS_SIZE", n - n1)
    pymisha.gintervals_update("big1d_idx", None, chrom="chr1")
    assert not pymisha.gintervals_is_bigset("big1d_idx")
    assert len(pymisha.gintervals_load("big1d_idx")) == n - n1


def _write_big_set(path, df):
    """The big set *df* as R misha writes one: a file per chromosome, and .meta with a zeroline."""
    from pymisha._r_serialize import write_dataframe, write_dataframe_list
    from pymisha.intervals import _big_set_stat

    genome = pymisha.gintervals_all()["chrom"].tolist()
    df = df.assign(chrom=pd.Categorical(df["chrom"], categories=genome))
    path.mkdir()
    stats = []
    for chrom in df["chrom"].unique():
        rows = df[df["chrom"] == chrom].reset_index(drop=True)
        write_dataframe(str(path / chrom), rows, factors=True)
        stats.append({"chrom": chrom, **_big_set_stat(rows, False)})
    stats = pd.DataFrame(stats)
    stats["chrom"] = pd.Categorical(stats["chrom"], categories=genome)
    write_dataframe_list(str(path / ".meta"), {"stats": stats, "zeroline": df.iloc[:0]})
    pymisha.gdb_reload()


@pytest.fixture()
def typed_set(big_db):
    """A big set of integer coordinates with a column of each type."""
    df = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [1, 5, 9], "end": [3, 8, 20]})
    df = df.astype({"start": "int32", "end": "int32"})
    df["n"] = np.array([1, 2, 3], dtype="int32")
    df["d"] = [1.0, 2.0, 3.0]
    df["flag"] = [True, False, True]
    df["name"] = ["a", None, "b"]
    df["kind"] = pd.Categorical(["x", "y", "x"])
    _write_big_set(big_db / "typed.interv", df)
    return big_db / "typed.interv"


def _file_types(path, chrom):
    """The R types of the columns of a chromosome's file, as R compares them with the zeroline's."""
    from pymisha._r_serialize import read
    return {c: "factor" if isinstance(t, pd.CategoricalDtype) else {"i": "integer", "f": "numeric", "b": "logical"}.get(
        t.kind, "character") for c, t in read(path / chrom).dtypes.items()}


_TYPES = {"chrom": "factor", "start": "integer", "end": "integer", "n": "integer", "d": "numeric",
          "flag": "logical", "name": "character", "kind": "factor"}


def test_big_set_update_with_its_own_rows_keeps_the_types(typed_set):
    before = pymisha.gintervals_load("typed")
    assert before["name"].dtype == pymisha.gintervals_load("typed", chrom="chrX")["name"].dtype
    pymisha.gintervals_update("typed", before, chrom="chr1")
    pd.testing.assert_frame_equal(pymisha.gintervals_load("typed"), before)
    assert _file_types(typed_set, "chr1") == _file_types(typed_set, "chr2") == _TYPES
    pymisha.gintervals_update("typed", None, chrom="chr1")
    assert _meta(typed_set)[1]["name"].dtype.kind not in "iuf"   # still a character column


def test_big_set_update_converts_what_fits(typed_set):
    rows = pymisha.gintervals_load("typed", chrom="chr1")
    rows = rows.assign(n=pd.array([7, None], dtype="Int64"), d=[4, 5], name=pd.Categorical(["q", "r"]), kind=["z", "x"])
    pymisha.gintervals_update("typed", rows, chrom="chr1")
    assert _file_types(typed_set, "chr1") == _TYPES
    got = pymisha.gintervals_load("typed", chrom="chr1")
    assert got["n"].iloc[0] == 7 and pd.isna(got["n"].iloc[1])
    assert got["d"].tolist() == [4.0, 5.0]
    assert got["name"].tolist() == ["q", "r"] and got["kind"].tolist() == ["z", "x"]


@pytest.mark.parametrize(("col", "value"), [
    ("start", [1.0, 5.0]), ("end", [3.0, 8.0]), ("n", [1.0, 2.0]), ("n", [1.0, np.nan]), ("n", [1, 2**40]),
    ("n", [True, False]), ("d", ["a", "b"]), ("name", [1, 2]), ("kind", [1.0, 2.0]), ("flag", [1, 0])])
def test_big_set_update_refuses_other_types(typed_set, col, value):
    """R misha loads a chromosome's file only when its columns have the types in .meta."""
    before = _files(typed_set)
    rows = pymisha.gintervals_load("typed", chrom="chr1").assign(**{col: value})
    with pytest.raises(ValueError, match=f"columns differ .*'{col}'"):
        pymisha.gintervals_update("typed", rows, chrom="chr1")
    assert _files(typed_set) == before


def test_one_file_set_takes_floats_for_integers(_iset_name):
    df = pymisha.gintervals(["1", "2"], 0, 100).assign(n=[1, 2])
    pymisha.gintervals_save(df, _iset_name)
    pymisha.gintervals_update(_iset_name, df.assign(n=[1.5, 2.5]), chrom="2")
    assert pymisha.gintervals_load(_iset_name)["n"].tolist() == [1.0, 2.5]
