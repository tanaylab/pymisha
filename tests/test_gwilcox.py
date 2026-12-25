"""Tests for gwilcox (sliding-window Wilcoxon test)."""

import contextlib

import numpy as np
import pandas as pd
import pytest

import pymisha as pm


class TestGwilcoxBasic:
    """Basic gwilcox functionality."""

    def test_returns_dataframe_with_pval(self):
        """gwilcox returns a DataFrame with chrom/start/end/pval columns."""
        intervals = pm.gintervals([1, 2], 0, 200000)
        result = pm.gwilcox(
            "dense_track", 100000, 1000, maxpval=0.001, intervals=intervals
        )
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) >= {"chrom", "start", "end", "pval"}

    def test_pval_column_below_threshold(self):
        """All returned pval values should be at or below maxpval."""
        intervals = pm.gintervals([1, 2], 0, 200000)
        result = pm.gwilcox(
            "dense_track", 100000, 1000, maxpval=0.001, intervals=intervals
        )
        if result is not None and len(result) > 0:
            assert (result["pval"] <= 0.001 + 1e-10).all()

    def test_intervals_sorted(self):
        """Returned intervals should be sorted by chrom then start."""
        intervals = pm.gintervals([1, 2], 0, 200000)
        result = pm.gwilcox(
            "dense_track", 100000, 1000, maxpval=0.01, intervals=intervals
        )
        if result is not None and len(result) > 1:
            for chrom in result["chrom"].unique():
                sub = result[result["chrom"] == chrom]
                assert (sub["start"].diff().iloc[1:] >= 0).all()

    def test_no_overlapping_intervals(self):
        """Returned intervals should not overlap."""
        intervals = pm.gintervals([1, 2], 0, 200000)
        result = pm.gwilcox(
            "dense_track", 100000, 1000, maxpval=0.01, intervals=intervals
        )
        if result is not None and len(result) > 1:
            for chrom in result["chrom"].unique():
                sub = result[result["chrom"] == chrom].reset_index(drop=True)
                for i in range(len(sub) - 1):
                    assert sub.loc[i, "end"] <= sub.loc[i + 1, "start"]


class TestGwilcoxParameters:
    """Test gwilcox parameter handling."""

    def test_what2find_highs(self):
        """what2find=1 searches for peaks only."""
        intervals = pm.gintervals(1, 0, 200000)
        result = pm.gwilcox(
            "dense_track", 100000, 1000, maxpval=0.01,
            what2find=1, intervals=intervals,
        )
        # Should return valid result (possibly empty)
        assert result is None or isinstance(result, pd.DataFrame)

    def test_what2find_lows(self):
        """what2find=-1 searches for lows only."""
        intervals = pm.gintervals(1, 0, 200000)
        result = pm.gwilcox(
            "dense_track", 100000, 1000, maxpval=0.01,
            what2find=-1, intervals=intervals,
        )
        assert result is None or isinstance(result, pd.DataFrame)

    def test_what2find_both(self):
        """what2find=0 searches for both peaks and lows."""
        intervals = pm.gintervals(1, 0, 200000)
        result = pm.gwilcox(
            "dense_track", 100000, 1000, maxpval=0.01,
            what2find=0, intervals=intervals,
        )
        assert result is None or isinstance(result, pd.DataFrame)

    def test_stricter_pval_fewer_results(self):
        """A stricter (lower) maxpval should give fewer or equal results."""
        intervals = pm.gintervals([1, 2], 0, 200000)
        loose = pm.gwilcox("dense_track", 100000, 1000, maxpval=0.01, intervals=intervals)
        strict = pm.gwilcox("dense_track", 100000, 1000, maxpval=0.0001, intervals=intervals)
        n_loose = len(loose) if loose is not None else 0
        n_strict = len(strict) if strict is not None else 0
        assert n_strict <= n_loose

    def test_onetailed_parameter(self):
        """onetailed=False should produce a valid result."""
        intervals = pm.gintervals(1, 0, 200000)
        result = pm.gwilcox(
            "dense_track", 100000, 1000, maxpval=0.01,
            onetailed=False, intervals=intervals,
        )
        assert result is None or isinstance(result, pd.DataFrame)

    def test_explicit_iterator(self):
        """gwilcox with an explicit fixed-bin iterator."""
        intervals = pm.gintervals(1, 0, 200000)
        result = pm.gwilcox(
            "dense_track", 50000, 1000, maxpval=0.01,
            intervals=intervals, iterator=100,
        )
        assert result is None or isinstance(result, pd.DataFrame)

    def test_swapped_winsizes(self):
        """gwilcox should work regardless of which winsize is larger."""
        intervals = pm.gintervals(1, 0, 200000)
        r1 = pm.gwilcox("dense_track", 100000, 1000, maxpval=0.01, intervals=intervals)
        r2 = pm.gwilcox("dense_track", 1000, 100000, maxpval=0.01, intervals=intervals)
        # Should produce same results (winsize order is internally sorted)
        n1 = len(r1) if r1 is not None else 0
        n2 = len(r2) if r2 is not None else 0
        assert n1 == n2


class TestGwilcoxEdgeCases:
    """Edge cases for gwilcox."""

    def test_sparse_track_error(self):
        """gwilcox on a sparse track should raise an error (needs fixed-bin iterator)."""
        intervals = pm.gintervals(1, 0, 200000)
        with pytest.raises(Exception):
            pm.gwilcox("sparse_track", 100000, 1000, maxpval=0.01, intervals=intervals)

    def test_intervals_set_out(self):
        """gwilcox with intervals_set_out saves result and returns None."""
        intervals = pm.gintervals([1, 2], 0, 200000)
        set_name = "test.tmp_gwilcox_out"
        try:
            result = pm.gwilcox(
                "dense_track", 100000, 1000, maxpval=0.01,
                intervals=intervals,
                intervals_set_out=set_name,
            )
            assert result is None
            loaded = pm.gintervals_load(set_name)
            assert loaded is not None
            assert len(loaded) > 0
        finally:
            with contextlib.suppress(Exception):
                pm.gintervals_rm(set_name)

    def test_required_args(self):
        """gwilcox raises if required arguments are missing."""
        with pytest.raises((TypeError, ValueError)):
            pm.gwilcox("dense_track", 100000)  # missing winsize2

    def test_empty_intervals_returns_none(self):
        """gwilcox with empty intervals returns None."""
        empty_df = pd.DataFrame({"chrom": [], "start": [], "end": []})
        result = pm.gwilcox("dense_track", 100000, 1000, maxpval=0.01, intervals=empty_df)
        assert result is None


class TestGwilcoxRParity:
    """R misha parity tests ported from test-gwilcox.R."""

    def test_gwilcox_fixedbin_golden(self):
        """Port of: gwilcox on test.fixedbin — golden-master regression."""
        result = pm.gwilcox(
            "dense_track", 100000, 1000, maxpval=0.000001,
            intervals=pm.gintervals([1, 2], 0, -1),
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 16
        assert set(result.columns) >= {"chrom", "start", "end", "pval"}
        # Verify first and last rows
        assert result.iloc[0]["chrom"] == "chr1"
        assert result.iloc[0]["start"] == 32300
        assert result.iloc[0]["end"] == 35300
        assert result.iloc[-1]["chrom"] == "chr2"
        assert result.iloc[-1]["start"] == 288650
        assert result.iloc[-1]["end"] == 290500
        # All pvals below threshold
        assert (result["pval"] <= 0.000001 + 1e-10).all()

    def test_array_track_error(self):
        """Port of: gwilcox on test.array — expect error."""
        with pytest.raises(Exception):
            pm.gwilcox(
                "array_track", 100000, 1000, maxpval=0.000001,
                intervals=pm.gintervals([1, 2], 0, -1),
            )

    def test_rects_track_error(self):
        """Port of: gwilcox on test.rects — expect error."""
        with pytest.raises(Exception):
            pm.gwilcox(
                "rects_track", 100000, 1000, maxpval=0.000001,
                intervals=pm.gintervals([1, 2], 0, -1),
            )

    def test_gwilcox_screening_golden(self):
        """Port of: gwilcox on test.fixedbin with screening. R's 3150-4550 counts from the start of the
        scope interval 374000-378300; here the coordinates are the chromosome's, inside the interval."""
        intervs = pm.gscreen("dense_track < 0.2", pm.gintervals([1, 2], 0, -1))
        result = pm.gwilcox(
            "dense_track", 100000, 1000, maxpval=0.0001, intervals=intervs,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1
        assert result.iloc[0]["chrom"] == "chr1"
        assert result.iloc[0]["start"] == 374000 + 3150
        assert result.iloc[0]["end"] == 378300

    def test_gwilcox_intervals_set_out_golden(self):
        """Port of: gwilcox with interval setting and max data size — golden-master."""
        set_name = "test.tmp_gwilcox_parity"
        try:
            pm.gwilcox(
                "dense_track", 100000, 1000, maxpval=0.000001,
                intervals=pm.gintervals([1, 2], 0, -1),
                intervals_set_out=set_name,
            )
            loaded = pm.gintervals_load(set_name)
            assert len(loaded) == 16
            assert loaded.iloc[0]["start"] == 32300
            assert loaded.iloc[-1]["end"] == 290500
        finally:
            with contextlib.suppress(Exception):
                pm.gintervals_rm(set_name)


class TestGwilcoxScope:
    """The coordinates are those of the chromosome, wherever the scope starts and ends."""

    @pytest.mark.parametrize("start, end", [(0, 300000), (123400, 400000), (200025, 410010), (250000, 500000)])
    @pytest.mark.parametrize("what2find", [-1, 0, 1])
    def test_scope_is_the_whole_chromosome_restricted(self, start, end, what2find):
        """A hit whose windows are inside the scope is the whole chromosome's."""
        large, small = 10000, 1000
        args = {"maxpval": 0.01, "what2find": what2find}
        whole = pm.gwilcox("dense_track", large, small, intervals=pm.gintervals(1), **args)
        scope = pm.gwilcox("dense_track", large, small, intervals=pm.gintervals(1, start, end), **args)
        lo = 0 if start == 0 else start + large
        hi = end if end == 500000 else end - large

        def inside(df):
            return df[(df["start"] >= lo) & (df["end"] <= hi)].reset_index(drop=True)

        assert len(inside(whole)) >= 5
        pd.testing.assert_frame_equal(inside(scope), inside(whole))
        assert (scope["start"] >= start).all()
        assert (scope["end"] <= end).all()

    def test_several_scopes_of_a_chromosome(self):
        """Each scope of a call gives what it gives alone."""
        scopes = pm.gintervals([1, 1, 2], [50000, 250000, 100000], [200000, 420000, 220000])
        both = pm.gwilcox("dense_track", 10000, 1000, maxpval=0.01, intervals=scopes)
        alone = [pm.gwilcox("dense_track", 10000, 1000, maxpval=0.01, intervals=scopes.iloc[[i]]) for i in range(3)]
        pd.testing.assert_frame_equal(both, pd.concat(alone, ignore_index=True))

    def test_hit_at_the_end_of_the_chromosome_stays_inside_it(self):
        """The small window of the last bins goes beyond the chromosome; the hit does not."""
        track = "test_gwilcox_tail"
        starts = np.arange(0, 500000, 50)
        # distinct values, high in the last 10 kb
        values = (starts * 7919 % 500009) / 500009 + 10 * (starts >= 490000)
        pm.gtrack_create_dense(track, "gwilcox test", pm.gintervals(["1"] * len(starts), starts, starts + 50),
                               values, 50, 0)
        try:
            res = pm.gwilcox(track, 100000, 2000, maxpval=1e-6, intervals=pm.gintervals(1))
        finally:
            pm.gtrack_rm(track, force=True)
        assert len(res) == 1
        assert abs(res["start"].iloc[0] - 490000) <= 2000
        assert res["end"].iloc[0] == 500000


def test_what2find_and_onetailed_select_the_hits():
    """A track with a high region (100-110 kb) and a low one (300-310 kb)."""
    track = "test_gwilcox_regions"
    starts = np.arange(0, 500000, 50)
    values = (starts * 7919 % 500009) / 500009
    values = values + 10 * ((starts >= 100000) & (starts < 110000)) - 10 * ((starts >= 300000) & (starts < 310000))
    pm.gtrack_create_dense(track, "gwilcox test", pm.gintervals(["1"] * len(starts), starts, starts + 50),
                           values, 50, 0)

    def hits(what2find, maxpval=1e-6, **kw):
        res = pm.gwilcox(track, 100000, 2000, maxpval=maxpval, what2find=what2find, intervals=pm.gintervals(1), **kw)
        return res[["start", "end"]].to_numpy()

    try:
        high, low, both = hits(1), hits(-1), hits(0)
        assert len(high) == len(low) == 1
        assert (abs(high[0] - [100000, 110000]) <= 2000).all()
        assert (abs(low[0] - [300000, 310000]) <= 2000).all()
        np.testing.assert_array_equal(both, np.concatenate([high, low]))
        # the two-tailed test asks for half the P-value
        for what2find in (-1, 0, 1):
            two = hits(what2find, 0.02, onetailed=False)
            np.testing.assert_array_equal(two, hits(what2find, 0.01))
            assert (two[:, 1] - two[:, 0]).sum() < np.diff(hits(what2find, 0.02), axis=1).sum()
    finally:
        pm.gtrack_rm(track, force=True)


@pytest.mark.parametrize(
    "pval, r_qnorm",
    [
        # R: sprintf("%.17g", qnorm(p))
        (1e-6, -4.7534243088228987),
        (1e-4, -3.71901648545568),
        (0.025, -1.9599639845400538),
        (0.05, -1.6448536269514726),
        (0.3, -0.52440051270804067),
        (0.9, 1.2815515655446008),
    ],
)
def test_pval_threshold_is_r_qnorm(pval, r_qnorm):
    """gwilcox and gsegment turn maxpval into a z threshold exactly as R's qnorm, without scipy."""
    from pymisha.analysis import _pval_to_zscore

    assert _pval_to_zscore(pval) == pytest.approx(r_qnorm, rel=1e-14)
