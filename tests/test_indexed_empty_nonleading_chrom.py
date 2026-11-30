"""Regression for the stale mmap window on an indexed dense track's empty contig.

Ported from R misha tests/testthat/test-indexed-empty-nonleading-chrom.R (5.10.3).

An indexed dense track keeps one GenomeTrackFixedBin across all chromosomes.
init_read set up the mmap window (m_mmap_data / m_mmap_num_bins) for a populated
chromosome, but on an empty (length-0) contig it returned early without resetting
it. read_next_bin / goto_bin bound the read on the stale window, not on the
contig's samples, so a single-bin read of an empty contig read right after a
populated one returned the previous chromosome's values instead of NaN.

The empty contig must be read in the same process right after the populated one,
so the scans run in one process.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _pymisha


@pytest.fixture
def restore_db():
    old_root = pm._shared._GROOT
    old_user = pm._shared._UROOT
    old_multitasking = pm.CONFIG["multitasking"]
    yield
    pm.CONFIG["multitasking"] = old_multitasking
    for vt in pm.gvtrack_ls():
        pm.gvtrack_rm(vt)
    if old_root is None:
        pm.gdb_unload()
    else:
        pm.gdb_init(old_root, old_user)


def test_indexed_dense_empty_contig_after_populated_one(tmp_path, restore_db):
    # chrom 1 populated, chrom 2 an empty contig of the indexed track
    root = tmp_path / "db"
    for d in ("seq", "tracks", "pssms"):
        (root / d).mkdir(parents=True)
    with (root / "chrom_sizes.txt").open("w") as fh:
        for chrom in ("1", "2"):
            fh.write(f"{chrom}\t200\n")
            (root / "seq" / f"{chrom}.seq").write_bytes(b"A" * 200)
    pm.gdb_init(str(root))
    pm.CONFIG["multitasking"] = False

    pm.gtrack_create_dense("t", "x", pm.gintervals(["1", "2"], [0, 0], [200, 200]), [7.0, 7.0],
                           binsize=20, defval=0.0, func="coverage")
    # Remove chrom 2's per-chrom file so that the pack writes a length-0 entry for it
    track_dir = Path(root) / "tracks" / "t.track"
    (track_dir / "2").unlink()
    _pymisha.pm_track_pack_per_chrom_to_indexed(str(track_dir), ["1", "2"], "dense")
    assert (track_dir / "track.idx").exists()

    scope = pm.gintervals(["1", "2"], [0, 0], [200, 200])
    one_bin = pd.DataFrame({"chrom": ["1", "1", "2", "2", "2"], "start": [0, 40, 0, 20, 100],
                            "end": [20, 60, 20, 40, 120]})
    pm.gvtrack_create("v_maxpos", "t", func="max.pos.abs")  # read_interval's general path
    pm.gvtrack_create("v_min", "t", func="min")
    pm.gvtrack_create("v_avg", "t", func="avg")  # the sliding reducer
    calls = {
        # one bin per row, read row by row
        "vtracks, bins": lambda: pm.gextract(["v_maxpos", "v_min", "v_avg"], scope, iterator=20),
        "vtracks, intervals": lambda: pm.gextract(["v_maxpos", "v_min", "v_avg"], one_bin, iterator=one_bin),
        # the batch reads of plain tracks: bins of the track's size, of another size, intervals
        "track, bins": lambda: pm.gextract("t", scope, iterator=20),
        "track, smaller bins": lambda: pm.gextract("t", scope, iterator=10),
        "track, intervals": lambda: pm.gextract("t", one_bin, iterator=one_bin),
    }
    for name, call in calls.items():
        res = call()
        values = res.drop(columns=["chrom", "start", "end", "intervalID"]).to_numpy(dtype=float)
        on_empty = res["chrom"].astype(str).isin(["2", "chr2"]).to_numpy()
        assert on_empty.any() and (~on_empty).any(), name
        assert not np.isnan(values[~on_empty]).any(), name
        # not chrom 1's values leaked through the stale window
        assert np.isnan(values[on_empty]).all(), name


def test_modify_refuses_the_empty_contig(tmp_path, restore_db):
    # chroms 1 and 3 populated, 2 an empty contig of the indexed track t; u, per chromosome, gives
    # the new values. gtrack_modify over 2 used to write into chrom 1's bytes of track.dat.
    root = tmp_path / "db"
    for d in ("seq", "tracks", "pssms"):
        (root / d).mkdir(parents=True)
    with (root / "chrom_sizes.txt").open("w") as fh:
        for chrom in ("1", "2", "3"):
            fh.write(f"{chrom}\t200\n")
            (root / "seq" / f"{chrom}.seq").write_bytes(b"A" * 200)
    pm.gdb_init(str(root))
    pm.CONFIG["multitasking"] = False
    for name in ("t", "u"):
        pm.gtrack_create_dense(name, "x", pm.gintervals(["1", "2", "3"], [0, 0, 0], [200, 200, 200]),
                               [7.0, 8.0, 9.0], binsize=20, defval=0.0, func="coverage")
    track_dir = Path(root) / "tracks" / "t.track"
    (track_dir / "2").unlink()
    _pymisha.pm_track_pack_per_chrom_to_indexed(str(track_dir), ["1", "2", "3"], "dense")

    def values():
        res = pm.gextract("t", pm.gintervals(["1", "2", "3"]), iterator=20)
        return {str(c).removeprefix("chr"): g["t"].to_numpy() for c, g in res.groupby("chrom", observed=True)}

    before = values()
    before_dat = (track_dir / "track.dat").read_bytes()
    assert (before["1"] == 7).all() and np.isnan(before["2"]).all() and (before["3"] == 9).all()

    # (1) over the empty contig: an error, and the track is as it was
    with pytest.raises(Exception, match="Cannot modify track t: it holds no data on"):
        pm.gtrack_modify("t", "u + 90", pm.gintervals("2", 0, 200))
    after = values()
    for chrom in ("1", "2", "3"):
        np.testing.assert_array_equal(after[chrom], before[chrom])
    assert (track_dir / "track.dat").read_bytes() == before_dat

    # (2) over the populated contig after the empty one: modified, and only there
    pm.gtrack_modify("t", "u + 90", pm.gintervals("3", 0, 200))
    after = values()
    np.testing.assert_array_equal(after["1"], before["1"])
    assert np.isnan(after["2"]).all()
    assert (after["3"] == 99).all()
