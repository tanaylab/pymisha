"""gpileup against weighted.sum on one rectangle per anchor and cell."""
import numpy as np
import pandas as pd
import pytest

import pymisha as pm

SEED = 60427
BIN, RADIUS = 1000, 4000
TRACKS = ("test.pileup_a", "test.pileup_b")


@pytest.fixture(scope="module")
def tracks(tmp_path_factory):
    rng = np.random.default_rng(SEED)
    for k, name in enumerate(TRACKS):
        n = 4000
        x = rng.integers(0, 500000, n)
        # mostly short-range cis contacts, a few at the chromosome edges and on the diagonal
        y = np.clip(x + rng.integers(-9000, 9000, n), 0, 499999)
        x[:20], y[:20] = rng.integers(0, 3000, 20), rng.integers(0, 3000, 20)
        y[20:40] = x[20:40]
        df = pd.DataFrame({"chrom1": "chr1", "start1": x, "end1": x + 1,
                           "chrom2": "chr1", "start2": y, "end2": y + 1,
                           "value": rng.random(n).round(3) + k})
        f = tmp_path_factory.mktemp("pileup") / f"{k}.tsv"
        df.to_csv(f, sep="\t", index=False)
        if pm.gtrack_exists(name):
            pm.gtrack_rm(name, force=True)
        pm.gtrack_2d_import_contacts(name, "x", str(f))
    yield TRACKS
    for name in TRACKS:
        pm.gtrack_rm(name, force=True)
    pm.gvtrack_clear()


def _reference(track, anchors, upper):
    """(anchors, cells) sums from gextract with a weighted.sum vtrack, one rectangle per cell."""
    side = 2 * (RADIUS // BIN) + 1
    sizes = pm.gintervals_all().set_index("chrom")["end"]
    i, j = np.triu_indices(side) if upper else np.divmod(np.arange(side * side), side)
    pm.gvtrack_create("pv", track, "weighted.sum")
    out = np.zeros((len(anchors), len(i)))
    for a, (c, s, e) in enumerate(anchors[["chrom", "start", "end"]].itertuples(index=False)):
        left = s + (e - s) // 2 - RADIUS - BIN // 2
        size = sizes[c]
        x0, x1 = np.clip(left + i * BIN, 0, size), np.clip(left + (i + 1) * BIN, 0, size)
        y0, y1 = np.clip(left + j * BIN, 0, size), np.clip(left + (j + 1) * BIN, 0, size)
        keep = (x0 < x1) & (y0 < y1)
        rects = pd.DataFrame({"chrom1": c, "start1": x0[keep], "end1": x1[keep],
                              "chrom2": c, "start2": y0[keep], "end2": y1[keep]})
        v = pm.gextract("pv", rects, iterator=rects, progress=False)
        if v is not None:
            # gextract sorts the rectangles: match each back to its cell
            cell = {k: n for n, k in enumerate(zip(x0, y0, strict=True)) if keep[n]}
            idx = [cell[(s1, s2)] for s1, s2 in zip(v["start1"], v["start2"], strict=True)]
            out[a, idx] = np.nan_to_num(v["pv"].to_numpy())
    return out


def test_gpileup_matches_weighted_sum(tracks):
    # chromosome ends, overlapping and duplicate anchors, a chromosome without contacts,
    # an even-length anchor
    anchors = pd.DataFrame({"chrom": ["chr1", "chr1", "chr1", "chr1", "chr2", "chr1", "chr1"],
                            "start": [100, 250000, 251500, 250000, 1000, 499990, 77000],
                            "end": [101, 250001, 251501, 250001, 1001, 499991, 77010]})
    for upper in (True, False):
        triangle = "upper" if upper else "full"
        ref = np.stack([_reference(t, anchors, upper) for t in tracks], axis=-1)
        got = pm.gpileup(list(tracks), anchors, BIN, RADIUS, triangle=triangle)
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-9)
        pooled = pm.gpileup({"both": list(tracks)}, anchors, BIN, RADIUS, triangle=triangle, reduce="sum")
        np.testing.assert_allclose(pooled[:, 0], ref.sum(axis=(0, 2)), rtol=1e-6)
    assert ref[:5].any()


def test_gpileup_dense_anchors_read_the_pair_once(tracks):
    """Anchors covering most of the chromosome take the sequential-read path; same sums."""
    starts = np.arange(2000, 498000, 9000)
    anchors = pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + 1})
    got = pm.gpileup(tracks[0], anchors, BIN, RADIUS)
    np.testing.assert_allclose(got[..., 0], _reference(tracks[0], anchors, True), rtol=1e-6, atol=1e-9)


def test_gpileup_empty_and_invalid_inputs(tracks):
    anchors = pd.DataFrame({"chrom": ["chr1"], "start": [100]})
    empty = anchors.iloc[:0]
    assert pm.gpileup(tracks[0], empty, BIN, RADIUS).shape == (0, 45, 1)
    np.testing.assert_array_equal(pm.gpileup(tracks[0], empty, BIN, RADIUS, reduce="sum"), 0)
    for step, radius in [(0, 1), (3, 5), (1, -1), (True, 0)]:
        with pytest.raises(ValueError, match="binsize|radius"):
            pm.gpileup(tracks[0], anchors, step, radius)
    for invalid in (anchors.assign(start=-1), anchors.assign(end=100)):
        with pytest.raises(ValueError, match="anchor"):
            pm.gpileup(tracks[0], invalid, BIN, RADIUS)


def test_parallel_pileup(tracks):
    anchors = pd.DataFrame({"chrom": ["chr1", "chr2", "chr1"], "start": [2000, 100, 4200]})
    for reduce in ("sum", "none"):
        args = (list(tracks), anchors, BIN, RADIUS)
        np.testing.assert_allclose(pm.gpileup(*args, reduce=reduce, workers=2),
                                   pm.gpileup(*args, reduce=reduce))
    with pytest.raises(ValueError, match="workers"):
        pm.gpileup(*args, workers=0)
