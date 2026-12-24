"""Tests for PWM sliding window optimization.

Ported from R misha tests/testthat/test-pwm-sliding-window.R (1268 lines, ~44 tests).
Validates that the C++ PWMScorer sliding window cache produces correct results
across all PWM modes (pwm/lse, pwm.max, pwm.count, pwm.max.pos) with various
iterator strides, shifts, and interval configurations.

Note: Test DB chr1 has an N-block starting at position 167280. All test regions
are kept below ~160000 (with shift margin) to avoid -inf from N bases.
"""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Safe region on chr1 (no N bases): 0 - 167279
# With shifts up to 250, keep end below 167000
_SAFE_END = 160000


def _remove_all_vtracks():
    """Remove all virtual tracks."""
    for vt in pm.gvtrack_ls():
        pm.gvtrack_rm(vt)


def _create_test_pssm():
    """Create a simple 2-position PSSM matching 'AC' exactly (matches R helper)."""
    return np.array([
        [1.0, 0.0, 0.0, 0.0],  # Only A
        [0.0, 1.0, 0.0, 0.0],  # Only C
    ])


def _make_random_pssm(nrow, ncol=4, seed=60427):
    """Create a random normalized PSSM (rows sum to 1)."""
    rng = np.random.RandomState(seed)
    mat = rng.random((nrow, ncol))
    return mat / mat.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------


class TestPwmSlidingWindowBasicModes:
    """Basic sliding window tests for each PWM mode."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_total_likelihood_dense_iterator(self):
        """PWM (TOTAL_LIKELIHOOD) with dense iterator=1 triggers sliding window."""
        pssm = np.array([
            [0.25, 0.25, 0.25, 0.25],
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.05, 0.05, 0.1, 0.8],
            [0.25, 0.25, 0.25, 0.25],
        ])

        pm.gvtrack_create("pwm_test", None, func="pwm", pssm=pssm, prior=0.01)
        result = pm.gextract("pwm_test", pm.gintervals("1", 10000, 11000), iterator=1)

        assert len(result) > 0
        assert not result["pwm_test"].isna().any()
        assert np.all(np.isfinite(result["pwm_test"]))

    def test_max_likelihood_mode(self):
        """PWM sliding window works with MAX_LIKELIHOOD (pwm.max) mode."""
        pssm = np.array([
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.05, 0.05, 0.1, 0.8],
        ])

        pm.gvtrack_create("pwm_max_test", None, func="pwm.max", pssm=pssm, prior=0.01)
        result = pm.gextract("pwm_max_test", pm.gintervals("1", 10000, 11000), iterator=1)

        assert len(result) > 0
        assert not result["pwm_max_test"].isna().any()
        assert np.all(np.isfinite(result["pwm_max_test"]))

    def test_motif_count_mode(self):
        """PWM sliding window works with MOTIF_COUNT (pwm.count) mode."""
        pssm = np.array([
            [0.9, 0.03, 0.03, 0.04],
            [0.03, 0.9, 0.03, 0.04],
            [0.03, 0.03, 0.9, 0.04],
            [0.04, 0.03, 0.03, 0.9],
        ])

        pm.gvtrack_create(
            "pwm_count_test", None, func="pwm.count",
            pssm=pssm, prior=0.01, score_thresh=-10,
        )
        result = pm.gextract("pwm_count_test", pm.gintervals("1", 10000, 11000), iterator=1)

        assert len(result) > 0
        assert not result["pwm_count_test"].isna().any()
        assert np.all(result["pwm_count_test"] >= 0)

    def test_max_pos_mode_iterator_1(self):
        """PWM MAX_POS mode works with iterator=1."""
        pssm = _make_random_pssm(8, seed=555)

        pm.gvtrack_create(
            "pwm_pos_test", None, func="pwm.max.pos",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        result = pm.gextract("pwm_pos_test", pm.gintervals("1", 10000, 11000), iterator=1)

        assert len(result) > 0
        assert not result["pwm_pos_test"].isna().any()
        # Positions should be integers
        vals = result["pwm_pos_test"].values
        assert np.all(vals == np.round(vals))


class TestPwmSlidingWindowChromChange:
    """Cache invalidation on chromosome change."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_cache_invalidates_on_chrom_change(self):
        """Sliding window cache invalidates correctly on chromosome change."""
        pssm = np.array([
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.1, 0.1, 0.1, 0.7],
        ])

        pm.gvtrack_create("pwm_chrom_test", None, func="pwm", pssm=pssm, prior=0.01)

        intervals = pd.concat([
            pm.gintervals("1", 1000, 2000),
            pm.gintervals("2", 1000, 2000),
            pm.gintervals("1", 2000, 3000),
        ], ignore_index=True)

        result = pm.gextract("pwm_chrom_test", intervals, iterator=1)
        assert len(result) > 0
        assert not result["pwm_chrom_test"].isna().any()


class TestPwmSlidingWindowIteratorSteps:
    """Different iterator step sizes."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_different_iterator_steps(self):
        """Different iterator steps produce correctly sized results."""
        pssm = np.array([
            [0.6, 0.15, 0.15, 0.1],
            [0.15, 0.6, 0.15, 0.1],
            [0.15, 0.15, 0.6, 0.1],
        ])

        pm.gvtrack_create("pwm_iter_test", None, func="pwm", pssm=pssm, prior=0.01)

        interval = pm.gintervals("1", 10000, 11000)
        result_1 = pm.gextract("pwm_iter_test", interval, iterator=1)
        result_10 = pm.gextract("pwm_iter_test", interval, iterator=10)
        result_100 = pm.gextract("pwm_iter_test", interval, iterator=100)

        assert len(result_1) > len(result_10)
        assert len(result_10) > len(result_100)

        assert not result_1["pwm_iter_test"].isna().any()
        assert not result_10["pwm_iter_test"].isna().any()
        assert not result_100["pwm_iter_test"].isna().any()

    def test_various_iterator_values_with_shifts(self):
        """Multiple iterator values with shifts all produce valid results."""
        pssm = _make_random_pssm(7, seed=321)

        pm.gvtrack_create(
            "pwm_var_iter", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_var_iter", sshift=-150, eshift=150)

        interval = pm.gintervals("1", 10000, 60000)

        result_5 = pm.gextract("pwm_var_iter", interval, iterator=5)
        result_20 = pm.gextract("pwm_var_iter", interval, iterator=20)
        result_50 = pm.gextract("pwm_var_iter", interval, iterator=50)
        result_100 = pm.gextract("pwm_var_iter", interval, iterator=100)

        # Smaller iterator values give more results
        assert len(result_5) > len(result_20)
        assert len(result_20) > len(result_50)
        assert len(result_50) > len(result_100)

        # All should be valid
        for r in [result_5, result_20, result_50, result_100]:
            assert not r["pwm_var_iter"].isna().any()


class TestPwmSlidingWindowBidirectional:
    """Bidirectional PWM with sliding window."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_bidirectional_pssm(self):
        """Bidirectional sliding window produces valid results."""
        pssm = np.array([
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.05, 0.05, 0.1, 0.8],
        ])

        pm.gvtrack_create(
            "pwm_bidir_test", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        result = pm.gextract("pwm_bidir_test", pm.gintervals("1", 10000, 11000), iterator=1)

        assert len(result) > 0
        assert not result["pwm_bidir_test"].isna().any()

    def test_bidirect_ignores_strand_under_sliding(self):
        """When bidirect=True, strand parameter is ignored (union semantics)."""
        pssm = _create_test_pssm()

        n = 30
        starts = [2300 + i for i in range(n)]
        ends = [s + 50 for s in starts]
        ivs = pm.gintervals(["1"] * n, starts, ends)

        pm.gvtrack_create(
            "count_bidi_s1_slide", None, func="pwm.count",
            pssm=pssm, bidirect=True, strand=1,
            extend=True, prior=0.01, score_thresh=-10,
        )
        pm.gvtrack_create(
            "count_bidi_sneg1_slide", None, func="pwm.count",
            pssm=pssm, bidirect=True, strand=-1,
            extend=True, prior=0.01, score_thresh=-10,
        )

        out = pm.gextract(
            ["count_bidi_s1_slide", "count_bidi_sneg1_slide"],
            ivs, iterator=ivs,
        )

        np.testing.assert_allclose(
            out["count_bidi_s1_slide"].values,
            out["count_bidi_sneg1_slide"].values,
            atol=1e-8,
        )


class TestPwmSlidingWindowShifts:
    """Sliding window with iterator shifts (sshift/eshift)."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_iterator_20_with_shifts(self):
        """iterator=20 with sshift=-250, eshift=250 on large region."""
        pssm = _make_random_pssm(20, seed=60427)

        pm.gvtrack_create(
            "pwm_iter20_shift", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_iter20_shift", sshift=-250, eshift=250)

        result = pm.gextract(
            "pwm_iter20_shift",
            pm.gintervals("1", 10000, 110000),
            iterator=20,
        )
        # ~100000/20 = 5000 positions
        assert len(result) > 4000
        assert not result["pwm_iter20_shift"].isna().any()
        assert np.all(np.isfinite(result["pwm_iter20_shift"]))

    def test_iterator_20_without_shifts(self):
        """iterator=20 without shifts on large region."""
        pssm = _make_random_pssm(20, seed=60427)

        pm.gvtrack_create(
            "pwm_iter20_no_shift", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )

        result = pm.gextract(
            "pwm_iter20_no_shift",
            pm.gintervals("1", 10000, _SAFE_END),
            iterator=20,
        )
        n_positions = (_SAFE_END - 10000) // 20
        assert len(result) >= n_positions - 100
        assert len(result) <= n_positions + 100
        assert not result["pwm_iter20_no_shift"].isna().any()
        assert np.all(np.isfinite(result["pwm_iter20_no_shift"]))

    def test_with_and_without_shifts_same_coordinates(self):
        """Shifted and unshifted produce same number of rows and coordinates."""
        pssm = _make_random_pssm(10, seed=123)

        pm.gvtrack_create(
            "pwm_with_shift", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_with_shift", sshift=-100, eshift=100)

        pm.gvtrack_create(
            "pwm_no_shift", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )

        interval = pm.gintervals("1", 10000, 20000)
        result_with = pm.gextract("pwm_with_shift", interval, iterator=50)
        result_without = pm.gextract("pwm_no_shift", interval, iterator=50)

        # Same number of rows and same coordinate ranges
        assert len(result_with) == len(result_without)
        assert result_with["start"].iloc[0] == result_without["start"].iloc[0]
        assert result_with["end"].iloc[-1] == result_without["end"].iloc[-1]

        # Both valid
        assert not result_with["pwm_with_shift"].isna().any()
        assert not result_without["pwm_no_shift"].isna().any()

    def test_shifts_produce_different_values(self):
        """Shifted vs unshifted produce different values (shift provides context)."""
        pssm = _make_random_pssm(10, seed=222)

        pm.gvtrack_create(
            "pwm_dense_shift", None, func="pwm",
            pssm=pssm, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_dense_shift", sshift=-50, eshift=50)

        pm.gvtrack_create(
            "pwm_dense_no_shift", None, func="pwm",
            pssm=pssm, prior=0.01,
        )

        interval = pm.gintervals("1", 50500, 50600)
        result_shift = pm.gextract("pwm_dense_shift", interval, iterator=1)
        result_no = pm.gextract("pwm_dense_no_shift", interval, iterator=1)

        assert len(result_shift) == len(result_no)

        # At least some values should differ
        diffs = np.abs(
            result_shift["pwm_dense_shift"].values
            - result_no["pwm_dense_no_shift"].values
        )
        assert np.any(diffs > 1e-10)

        # Both valid
        assert not result_shift["pwm_dense_shift"].isna().any()
        assert not result_no["pwm_dense_no_shift"].isna().any()

    def test_different_shift_magnitudes(self):
        """Large and small shifts produce same number of rows."""
        pssm = _make_random_pssm(8, seed=456)

        pm.gvtrack_create("pwm_large_shift", None, func="pwm", pssm=pssm, prior=0.01)
        pm.gvtrack_iterator("pwm_large_shift", sshift=-250, eshift=250)

        pm.gvtrack_create("pwm_small_shift", None, func="pwm", pssm=pssm, prior=0.01)
        pm.gvtrack_iterator("pwm_small_shift", sshift=-50, eshift=50)

        interval = pm.gintervals("1", 50000, 51000)
        result_large = pm.gextract("pwm_large_shift", interval, iterator=20)
        result_small = pm.gextract("pwm_small_shift", interval, iterator=20)

        assert len(result_large) >= 40
        assert len(result_small) >= 40
        assert len(result_large) == len(result_small)

        assert not result_large["pwm_large_shift"].isna().any()
        assert not result_small["pwm_small_shift"].isna().any()

    def test_large_shifts_with_various_iterators(self):
        """Shifts with iter=1, 100, 400 all produce valid results."""
        pssm = _make_random_pssm(12, seed=333)

        pm.gvtrack_create(
            "pwm_shift_consistent", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_shift_consistent", sshift=-200, eshift=200)

        interval = pm.gintervals("1", 50000, 60000)

        result_1 = pm.gextract("pwm_shift_consistent", interval, iterator=1)
        result_100 = pm.gextract("pwm_shift_consistent", interval, iterator=100)
        result_400 = pm.gextract("pwm_shift_consistent", interval, iterator=400)

        assert not result_1["pwm_shift_consistent"].isna().any()
        assert not result_100["pwm_shift_consistent"].isna().any()
        assert not result_400["pwm_shift_consistent"].isna().any()

        assert len(result_1) > len(result_100)
        assert len(result_100) > len(result_400)

        assert np.all(np.isfinite(result_1["pwm_shift_consistent"]))
        assert np.all(np.isfinite(result_100["pwm_shift_consistent"]))
        assert np.all(np.isfinite(result_400["pwm_shift_consistent"]))

    def test_boundary_positions_with_shifts(self):
        """Small interval with shifts at boundary returns valid results."""
        pssm = _make_random_pssm(5, seed=444)

        sshift, eshift = -30, 30
        pm.gvtrack_create(
            "pwm_boundary_test", None, func="pwm",
            pssm=pssm, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_boundary_test", sshift=sshift, eshift=eshift)

        interval = pm.gintervals("1", 50000, 50200)
        result = pm.gextract(
            "pwm_boundary_test", interval,
            iterator=abs(sshift) + abs(eshift),
        )

        assert len(result) > 0
        assert not result["pwm_boundary_test"].isna().any()
        assert np.all(np.isfinite(result["pwm_boundary_test"]))
        # 200bp / 60 ~ 3-4 positions
        assert 2 <= len(result) <= 5


class TestPwmSlidingWindowMultiInterval:
    """Sliding window across multiple intervals."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_iterator_20_multi_intervals(self):
        """iterator=20 with shifts across 10 consecutive intervals."""
        pssm = _make_random_pssm(12, seed=789)

        pm.gvtrack_create("pwm_multi_iter20", None, func="pwm", pssm=pssm, prior=0.01)
        pm.gvtrack_iterator("pwm_multi_iter20", sshift=-100, eshift=100)

        # 10 intervals of 10kb each, starting at 10000
        intervals = pd.concat([
            pm.gintervals("1", 10000 + i * 10000, 10000 + (i + 1) * 10000)
            for i in range(10)
        ], ignore_index=True)

        result = pm.gextract("pwm_multi_iter20", intervals, iterator=20)

        assert len(result) > 0
        assert not result["pwm_multi_iter20"].isna().any()
        assert np.all(np.isfinite(result["pwm_multi_iter20"]))
        # 10 intervals * ~500 positions each = ~5000
        assert len(result) >= 4000


class TestPwmSlidingWindowMaxPos:
    """MAX_POS mode with sliding window."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_max_pos_iterator_20_with_shifts(self):
        """MAX_POS with iterator=20 and shifts returns integer positions."""
        pssm = _make_random_pssm(10, seed=666)

        pm.gvtrack_create(
            "pwm_pos_iter20", None, func="pwm.max.pos",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_pos_iter20", sshift=-150, eshift=150)
        result = pm.gextract(
            "pwm_pos_iter20",
            pm.gintervals("1", 10000, _SAFE_END),
            iterator=20,
        )

        assert len(result) > 0
        assert not result["pwm_pos_iter20"].isna().any()
        vals = result["pwm_pos_iter20"].values
        assert np.all(vals == np.round(vals))

    def test_max_pos_no_shift_iterator_50(self):
        """MAX_POS without shifts with iterator=50."""
        pssm = _make_random_pssm(7, seed=777)

        pm.gvtrack_create(
            "pwm_pos_no_shift", None, func="pwm.max.pos",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        result = pm.gextract(
            "pwm_pos_no_shift",
            pm.gintervals("1", 10000, 60000),
            iterator=50,
        )

        assert len(result) > 0
        assert not result["pwm_pos_no_shift"].isna().any()
        vals = result["pwm_pos_no_shift"].values
        assert np.all(vals == np.round(vals))

    def test_max_pos_various_iterators_with_shifts(self):
        """MAX_POS with iter=10 vs iter=100 gives correct row counts."""
        pssm = _make_random_pssm(9, seed=888)

        pm.gvtrack_create(
            "pwm_pos_var", None, func="pwm.max.pos",
            pssm=pssm, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_pos_var", sshift=-100, eshift=100)

        interval = pm.gintervals("1", 10000, 60000)
        result_10 = pm.gextract("pwm_pos_var", interval, iterator=10)
        result_100 = pm.gextract("pwm_pos_var", interval, iterator=100)

        assert len(result_10) > len(result_100)
        assert not result_10["pwm_pos_var"].isna().any()
        assert not result_100["pwm_pos_var"].isna().any()

        # Integer values
        for r in [result_10, result_100]:
            vals = r["pwm_pos_var"].values
            assert np.all(vals == np.round(vals))


class TestPwmSlidingWindowModeShiftsCombined:
    """pwm.max and pwm.count with iterator=20 and shifts."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_max_likelihood_iter20_shifts(self):
        """pwm.max with iterator=20 and bidirect+shifts."""
        pssm = _make_random_pssm(8, seed=654)

        pm.gvtrack_create(
            "pwm_max_iter20", None, func="pwm.max",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_max_iter20", sshift=-200, eshift=200)

        result = pm.gextract(
            "pwm_max_iter20",
            pm.gintervals("1", 10000, _SAFE_END),
            iterator=20,
        )

        assert len(result) > 0
        assert not result["pwm_max_iter20"].isna().any()
        assert np.all(np.isfinite(result["pwm_max_iter20"]))

    def test_motif_count_iter20_shifts(self):
        """pwm.count with iterator=20 and shifts."""
        pssm = _make_random_pssm(6, seed=987)

        pm.gvtrack_create(
            "pwm_count_iter20", None, func="pwm.count",
            pssm=pssm, prior=0.01, score_thresh=-10,
        )
        pm.gvtrack_iterator("pwm_count_iter20", sshift=-100, eshift=100)

        result = pm.gextract(
            "pwm_count_iter20",
            pm.gintervals("1", 10000, _SAFE_END),
            iterator=20,
        )

        assert len(result) > 0
        assert not result["pwm_count_iter20"].isna().any()
        assert np.all(result["pwm_count_iter20"] >= 0)


class TestPwmSlidingWindowSpatialBaseline:
    """Sliding window matches spatial (no-sliding) baseline for uniform weights."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_spatial_sliding_matches_per_interval(self):
        """Sliding window with spatial weights matches per-interval extraction."""
        pssm = np.array([
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.1, 0.1, 0.1, 0.7],
        ])

        pm.gvtrack_create(
            "pwm_slide_spatial", None, func="pwm",
            pssm=pssm, prior=0.01,
            spat_factor=[0.2, 1.0, 3.0, 1.0, 0.5],
            spat_bin=10,
        )

        intervals = pd.concat([
            pm.gintervals("1", 10000 + i, 10100 + i)
            for i in range(4)
        ], ignore_index=True)

        # Per-interval extraction (no sliding possible)
        per_interval = []
        for idx in range(len(intervals)):
            single = intervals.iloc[[idx]].reset_index(drop=True)
            res = pm.gextract("pwm_slide_spatial", single, iterator=1)
            per_interval.extend(res["pwm_slide_spatial"].tolist())

        # Sliding extraction
        sliding_results = pm.gextract("pwm_slide_spatial", intervals, iterator=1)

        np.testing.assert_allclose(
            sliding_results["pwm_slide_spatial"].values,
            np.array(per_interval),
            atol=1e-6,
        )


class TestPwmSlidingVsSpatialBaselineByMode:
    """Plus-strand and minus-strand sliding equals spatial uniform-weight baseline."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def _build_overlapping_intervals(self, start, n, span):
        starts = [start + i for i in range(n)]
        ends = [s + span for s in starts]
        return pm.gintervals(["1"] * n, starts, ends)

    def test_pwm_plus_strand_sliding_vs_spatial_ref(self):
        """pwm: plus-strand sliding equals spatial (uniform weights) baseline."""
        pssm = _create_test_pssm()
        ivs = self._build_overlapping_intervals(2000, 40, 60)

        pm.gvtrack_create(
            "pwm_plus_slide", None, func="pwm",
            pssm=pssm, bidirect=False, strand=1,
            extend=True, prior=0.01, score_thresh=-10,
        )
        pm.gvtrack_create(
            "pwm_plus_spatial_ref", None, func="pwm",
            pssm=pssm, bidirect=False, strand=1,
            extend=True, prior=0.01, score_thresh=-10,
            spat_factor=[1.0] * 5, spat_bin=20,
        )

        res = pm.gextract(
            ["pwm_plus_slide", "pwm_plus_spatial_ref"],
            ivs, iterator=ivs,
        )
        np.testing.assert_allclose(
            res["pwm_plus_slide"].values,
            res["pwm_plus_spatial_ref"].values,
            atol=1e-6,
        )

    def test_pwm_max_plus_strand_sliding_vs_spatial_ref(self):
        """pwm.max: plus-strand sliding equals spatial (uniform weights) baseline."""
        pssm = _create_test_pssm()
        ivs = self._build_overlapping_intervals(2000, 40, 60)

        pm.gvtrack_create(
            "pwmmax_plus_slide", None, func="pwm.max",
            pssm=pssm, bidirect=False, strand=1,
            extend=True, prior=0.01, score_thresh=-10,
        )
        pm.gvtrack_create(
            "pwmmax_plus_spatial_ref", None, func="pwm.max",
            pssm=pssm, bidirect=False, strand=1,
            extend=True, prior=0.01, score_thresh=-10,
            spat_factor=[1.0] * 5, spat_bin=20,
        )

        res = pm.gextract(
            ["pwmmax_plus_slide", "pwmmax_plus_spatial_ref"],
            ivs, iterator=ivs,
        )
        np.testing.assert_allclose(
            res["pwmmax_plus_slide"].values,
            res["pwmmax_plus_spatial_ref"].values,
            atol=1e-6,
        )

    def test_pwm_max_minus_strand_sliding_vs_spatial_ref(self):
        """pwm.max: minus-strand sliding equals spatial (uniform weights) baseline."""
        pssm = _create_test_pssm()
        ivs = self._build_overlapping_intervals(2100, 40, 60)

        pm.gvtrack_create(
            "pwmmax_minus_slide", None, func="pwm.max",
            pssm=pssm, bidirect=False, strand=-1,
            extend=True, prior=0.01, score_thresh=-10,
        )
        pm.gvtrack_create(
            "pwmmax_minus_spatial_ref", None, func="pwm.max",
            pssm=pssm, bidirect=False, strand=-1,
            extend=True, prior=0.01, score_thresh=-10,
            spat_factor=[1.0] * 5, spat_bin=20,
        )

        res = pm.gextract(
            ["pwmmax_minus_slide", "pwmmax_minus_spatial_ref"],
            ivs, iterator=ivs,
        )
        np.testing.assert_allclose(
            res["pwmmax_minus_slide"].values,
            res["pwmmax_minus_spatial_ref"].values,
            atol=1e-8,
        )

    def test_pwm_count_plus_strand_sliding_vs_spatial_ref(self):
        """pwm.count: plus-strand sliding equals spatial (uniform weights) baseline."""
        pssm = _create_test_pssm()
        ivs = self._build_overlapping_intervals(2000, 40, 60)

        pm.gvtrack_create(
            "count_plus_slide", None, func="pwm.count",
            pssm=pssm, bidirect=False, strand=1,
            extend=True, prior=0.01, score_thresh=-10,
        )
        pm.gvtrack_create(
            "count_plus_spatial_ref", None, func="pwm.count",
            pssm=pssm, bidirect=False, strand=1,
            extend=True, prior=0.01, score_thresh=-10,
            spat_factor=[1.0] * 5, spat_bin=20,
        )

        res = pm.gextract(
            ["count_plus_slide", "count_plus_spatial_ref"],
            ivs, iterator=ivs,
        )
        np.testing.assert_allclose(
            res["count_plus_slide"].values,
            res["count_plus_spatial_ref"].values,
            atol=1e-8,
        )

    def test_pwm_count_minus_strand_sliding_vs_spatial_ref(self):
        """pwm.count: minus-strand sliding equals spatial (uniform weights) baseline."""
        pssm = _create_test_pssm()
        ivs = self._build_overlapping_intervals(2200, 40, 60)

        pm.gvtrack_create(
            "count_minus_slide", None, func="pwm.count",
            pssm=pssm, bidirect=False, strand=-1,
            extend=True, prior=0.01, score_thresh=-10,
        )
        pm.gvtrack_create(
            "count_minus_spatial_ref", None, func="pwm.count",
            pssm=pssm, bidirect=False, strand=-1,
            extend=True, prior=0.01, score_thresh=-10,
            spat_factor=[1.0] * 5, spat_bin=20,
        )

        res = pm.gextract(
            ["count_minus_slide", "count_minus_spatial_ref"],
            ivs, iterator=ivs,
        )
        np.testing.assert_allclose(
            res["count_minus_slide"].values,
            res["count_minus_spatial_ref"].values,
            atol=1e-8,
        )


class TestPwmSpatialSlidingStride:
    """Spatial sliding with stride > 1 correctness."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_spatial_stride_gt1_produces_valid_results(self):
        """Spatial sliding with stride>1 produces valid non-NaN results.

        Note: The R test compares sliding vs MISHA_DISABLE_SPATIAL_SLIDING=1
        baseline, which pymisha does not support. Instead we verify that the
        spatial sliding path produces valid, finite results for all positions.
        """
        pssm = _create_test_pssm()

        params = {
            "pssm": pssm,
            "bidirect": False,
            "strand": 1,
            "extend": True,
            "prior": 0.01,
            "spat_factor": [0.2, 1.0, 3.0, 1.0, 0.5],
            "spat_bin": 20,
        }

        pm.gvtrack_create("pwm_spat_stride_slide", None, func="pwm", **params)

        interval = pm.gintervals("1", 12000, 12250)
        result_slide = pm.gextract("pwm_spat_stride_slide", interval, iterator=5)

        assert len(result_slide) > 0
        assert not result_slide["pwm_spat_stride_slide"].isna().any()
        # With spatial weighting, all values should be finite (region has no Ns)
        assert np.all(np.isfinite(result_slide["pwm_spat_stride_slide"]))


class TestPwmSlidingWindowRegression:
    """Regression tests ensuring consistency across modes, iterators, and shifts."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_regression_iter1_with_shifts(self):
        """PWM iterator=1 with sshift=-250, eshift=250 produces valid results."""
        pssm = _make_random_pssm(20, seed=100)

        pm.gvtrack_create(
            "pwm_reg1", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_reg1", sshift=-250, eshift=250)

        result = pm.gextract("pwm_reg1", pm.gintervals("1", 10000, _SAFE_END), iterator=1)
        assert len(result) > 0
        assert not result["pwm_reg1"].isna().any()
        assert np.all(np.isfinite(result["pwm_reg1"]))

    def test_regression_iter20_with_shifts(self):
        """PWM iterator=20 with shifts produces valid results."""
        pssm = _make_random_pssm(20, seed=100)

        pm.gvtrack_create(
            "pwm_reg20", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_reg20", sshift=-250, eshift=250)

        result = pm.gextract("pwm_reg20", pm.gintervals("1", 10000, _SAFE_END), iterator=20)
        assert len(result) > 0
        assert not result["pwm_reg20"].isna().any()

    def test_regression_iter20_no_shifts(self):
        """PWM iterator=20 without shifts produces valid results."""
        pssm = _make_random_pssm(20, seed=100)

        pm.gvtrack_create(
            "pwm_reg_no_shift", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )

        result = pm.gextract("pwm_reg_no_shift", pm.gintervals("1", 10000, _SAFE_END), iterator=20)
        assert len(result) > 0
        assert not result["pwm_reg_no_shift"].isna().any()

    def test_regression_iter100_with_shifts(self):
        """PWM iterator=100 with shifts produces valid results."""
        pssm = _make_random_pssm(20, seed=100)

        pm.gvtrack_create(
            "pwm_reg100", None, func="pwm",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_reg100", sshift=-200, eshift=200)

        result = pm.gextract("pwm_reg100", pm.gintervals("1", 10000, _SAFE_END), iterator=100)
        assert len(result) > 0
        assert not result["pwm_reg100"].isna().any()

    def test_regression_max_mode_with_shifts(self):
        """pwm.max iterator=20 with shifts regression."""
        pssm = _make_random_pssm(8, seed=200)

        pm.gvtrack_create(
            "pwm_max_reg", None, func="pwm.max",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_max_reg", sshift=-100, eshift=100)

        result = pm.gextract("pwm_max_reg", pm.gintervals("1", 10000, 60000), iterator=20)
        assert len(result) > 0
        assert not result["pwm_max_reg"].isna().any()

    def test_regression_count_mode_with_shifts(self):
        """pwm.count iterator=20 with shifts regression."""
        pssm = _make_random_pssm(6, seed=300)

        pm.gvtrack_create(
            "pwm_count_reg", None, func="pwm.count",
            pssm=pssm, prior=0.01, score_thresh=-10,
        )
        pm.gvtrack_iterator("pwm_count_reg", sshift=-100, eshift=100)

        result = pm.gextract("pwm_count_reg", pm.gintervals("1", 10000, 60000), iterator=20)
        assert len(result) > 0
        assert not result["pwm_count_reg"].isna().any()
        assert np.all(result["pwm_count_reg"] >= 0)

    def test_regression_multi_intervals_with_shifts(self):
        """Multiple intervals with iterator=20 and shifts regression."""
        pssm = _make_random_pssm(12, seed=400)

        pm.gvtrack_create("pwm_multi_reg", None, func="pwm", pssm=pssm, prior=0.01)
        pm.gvtrack_iterator("pwm_multi_reg", sshift=-100, eshift=100)

        intervals = pd.concat([
            pm.gintervals("1", 10000 + i * 10000, 10000 + (i + 1) * 10000)
            for i in range(10)
        ], ignore_index=True)

        result = pm.gextract("pwm_multi_reg", intervals, iterator=20)
        assert len(result) > 0
        assert not result["pwm_multi_reg"].isna().any()

    def test_regression_max_pos_iter1_shifts(self):
        """pwm.max.pos iterator=1 with shifts regression."""
        pssm = _make_random_pssm(10, seed=500)

        pm.gvtrack_create(
            "pwm_pos_reg1", None, func="pwm.max.pos",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_pos_reg1", sshift=-150, eshift=150)

        result = pm.gextract("pwm_pos_reg1", pm.gintervals("1", 10000, 60000), iterator=1)
        assert len(result) > 0
        assert not result["pwm_pos_reg1"].isna().any()

    def test_regression_max_pos_iter20_shifts(self):
        """pwm.max.pos iterator=20 with shifts regression."""
        pssm = _make_random_pssm(10, seed=500)

        pm.gvtrack_create(
            "pwm_pos_reg20", None, func="pwm.max.pos",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_pos_reg20", sshift=-150, eshift=150)

        result = pm.gextract("pwm_pos_reg20", pm.gintervals("1", 10000, _SAFE_END), iterator=20)
        assert len(result) > 0
        assert not result["pwm_pos_reg20"].isna().any()

    def test_regression_max_pos_iter20_no_shifts(self):
        """pwm.max.pos iterator=20 without shifts regression."""
        pssm = _make_random_pssm(10, seed=500)

        pm.gvtrack_create(
            "pwm_pos_reg_no_shift", None, func="pwm.max.pos",
            pssm=pssm, bidirect=True, prior=0.01,
        )

        result = pm.gextract(
            "pwm_pos_reg_no_shift",
            pm.gintervals("1", 10000, _SAFE_END),
            iterator=20,
        )
        assert len(result) > 0
        assert not result["pwm_pos_reg_no_shift"].isna().any()

    def test_regression_max_pos_iter100_shifts(self):
        """pwm.max.pos iterator=100 with shifts regression."""
        pssm = _make_random_pssm(10, seed=500)

        pm.gvtrack_create(
            "pwm_pos_reg100", None, func="pwm.max.pos",
            pssm=pssm, bidirect=True, prior=0.01,
        )
        pm.gvtrack_iterator("pwm_pos_reg100", sshift=-200, eshift=200)

        result = pm.gextract(
            "pwm_pos_reg100",
            pm.gintervals("1", 10000, _SAFE_END),
            iterator=100,
        )
        assert len(result) > 0
        assert not result["pwm_pos_reg100"].isna().any()


# ---------------------------------------------------------------------------
# First-principles baselines.
#
# The tests above compare one vtrack against another - a sliding path against a
# spatial one built with unit weights. That cannot see a defect the two paths
# share, which is how a wrong minus-strand MAX_LIKELIHOOD slide survived: the
# RunningMaxDeque is keyed on genomic position and evicts from the low end, but
# on the minus strand the target is reverse-complemented, so ascending target
# index is DESCENDING genomic position. The MAX_LIKELIHOOD branch keyed its
# entries as if the target ran forward and took its incoming anchors from the
# plus-strand end, evicting the anchors it had just brought in.
#
# The tests below take their reference from Python, computed off the extracted
# sequence. Ported from R misha's test-pwm-sliding-window.R.
# ---------------------------------------------------------------------------

_BASE_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def _create_graded_test_pssm():
    """A PSSM whose consensus weight differs from row to row.

    Two windows with the same number of mismatches therefore score
    differently, so the maximum over a window has a unique argmax - which a
    max/argmax test needs in order to assert an exact value instead of an
    arbitrary pick between exact ties.
    """
    return np.array([
        [0.90, 0.04, 0.03, 0.03],
        [0.03, 0.85, 0.06, 0.06],
        [0.05, 0.05, 0.80, 0.10],
        [0.08, 0.08, 0.09, 0.75],
        [0.70, 0.10, 0.10, 0.10],
        [0.12, 0.65, 0.12, 0.11],
    ])


def _manual_pwm_scores_single_strand(seq, pssm, prior=0.01):
    """Per-anchor log-likelihoods of ``seq`` under ``pssm``, one strand only.

    Adds the prior and normalises exactly as the C++ scorer does, and reports
    -inf for a window with a non-ACGT base or a zero probability.
    """
    mat = np.asarray(pssm, dtype=float)
    if prior > 0:
        mat = mat + prior
        mat = mat / mat.sum(axis=1, keepdims=True)
    w = mat.shape[0]

    scores = []
    for i in range(len(seq) - w + 1):
        score = 0.0
        for j in range(w):
            idx = _BASE_IDX.get(seq[i + j])
            if idx is None:
                score = -np.inf
                break
            p = mat[j, idx]
            if p == 0:
                score = -np.inf
                break
            score += float(np.log(p))
        scores.append(score)
    return np.array(scores, dtype=float)


def _graded_intervals(n=40, span=10, start=12000):
    """``n`` intervals of ``span`` bp stepping 1 bp, so consecutive windows overlap."""
    return pm.gintervals(["1"] * n, [start + i for i in range(n)],
                         [start + i + span for i in range(n)])


def _extended_strand_seq(chrom, start, end, motif_len, strand):
    iv = pm.gintervals(str(chrom), int(start), int(end) + motif_len - 1)
    iv["strand"] = strand
    return pm.gseq_extract(iv)[0].upper()


class TestPwmSlidingWindowManualBaseline:
    """Sliding-window answers against a reference computed in Python.

    Geometry: a 10 bp span with a 6 bp motif leaves 10 anchors per interval,
    few enough that the maximum genuinely varies from interval to interval;
    the graded PSSM makes the argmax unique so an exact position can be
    asserted.
    """

    def setup_method(self):
        _remove_all_vtracks()

    def teardown_method(self):
        _remove_all_vtracks()

    @pytest.mark.parametrize("strand", [-1, 1])
    def test_pwm_max_sliding_matches_manual_baseline(self, strand):
        pssm = _create_graded_test_pssm()
        motif_len = pssm.shape[0]
        span = 10
        ivs = _graded_intervals(span=span)

        pm.gvtrack_create("pwmmax_manual", None, func="pwm.max",
                          pssm=pssm, bidirect=False, strand=strand,
                          extend=True, prior=0.01)
        got = pm.gextract("pwmmax_manual", ivs, iterator=ivs)

        manual = np.array([
            _manual_pwm_scores_single_strand(
                _extended_strand_seq(
                    ivs["chrom"].iloc[i], ivs["start"].iloc[i],
                    ivs["end"].iloc[i], motif_len, strand,
                ),
                pssm, prior=0.01,
            )[:span].max()
            for i in range(len(ivs))
        ])

        # The reference must actually discriminate: a saturated maximum (the
        # same value at every interval) would agree with a broken slide too.
        assert len(np.unique(np.round(manual, 6))) > 3
        np.testing.assert_allclose(got["pwmmax_manual"].values, manual, atol=1e-5)

    def test_pwm_count_minus_strand_sliding_matches_manual_baseline(self):
        pssm = _create_graded_test_pssm()
        motif_len = pssm.shape[0]
        span = 10
        thresh = -12.0
        ivs = _graded_intervals(span=span)

        pm.gvtrack_create("pwmcount_manual", None, func="pwm.count",
                          pssm=pssm, bidirect=False, strand=-1,
                          extend=True, prior=0.01, score_thresh=thresh)
        got = pm.gextract("pwmcount_manual", ivs, iterator=ivs)

        manual = np.array([
            int((_manual_pwm_scores_single_strand(
                _extended_strand_seq(
                    ivs["chrom"].iloc[i], ivs["start"].iloc[i],
                    ivs["end"].iloc[i], motif_len, -1,
                ),
                pssm, prior=0.01,
            )[:span] >= thresh).sum())
            for i in range(len(ivs))
        ])

        assert len(np.unique(manual)) > 3
        np.testing.assert_allclose(got["pwmcount_manual"].values, manual, atol=1e-6)

    def test_pwm_max_pos_minus_strand_matches_manual_baseline(self):
        pssm = _create_graded_test_pssm()
        motif_len = pssm.shape[0]
        span = 10
        ivs = _graded_intervals(span=span)

        pm.gvtrack_create("pwmmaxpos_manual", None, func="pwm.max.pos",
                          pssm=pssm, bidirect=False, strand=-1,
                          extend=True, prior=0.01)
        got = pm.gextract("pwmmaxpos_manual", ivs, iterator=ivs)

        # The reported position is a 1-based index into the FORWARD sequence,
        # so a target index i on the reverse-complemented fetch maps to
        # tlen - i - motif_len + 1. Only asserted where the top two scores are
        # far enough apart that the argmax cannot be a tie.
        checked = 0
        for i in range(len(ivs)):
            seq_rev = _extended_strand_seq(
                ivs["chrom"].iloc[i], ivs["start"].iloc[i],
                ivs["end"].iloc[i], motif_len, -1,
            )
            scores = _manual_pwm_scores_single_strand(seq_rev, pssm, prior=0.01)[:span]
            top2 = np.sort(scores)[::-1][:2]
            if top2[0] - top2[1] < 1e-6:
                continue
            best_i0 = int(np.argmax(scores))
            want = len(seq_rev) - best_i0 - motif_len + 1
            assert got["pwmmaxpos_manual"].iloc[i] == want, i
            checked += 1
        assert checked > 3, "no interval had a unique argmax - fixture says nothing"

    def test_pwm_with_zero_prior_slides_across_an_unscorable_stretch(self):
        # RunningLogSumExp::push(-inf) into a window whose running maximum is
        # already -inf used to evaluate exp(-inf + inf) into its scaled sum,
        # and the resulting NaN then surfaced on the first finite push. A zero
        # prior gives a PSSM with hard zeros a per-anchor score of -inf, so a
        # sliding window that steps over a stretch with no scorable anchor and
        # then reaches one hits exactly that. The pwm slide reads NaN as
        # "sliding failed" and re-seeds, so the numbers below were already
        # right at the cost of silently losing the optimization - which is why
        # this locks the values rather than the mechanism.
        pssm = _create_test_pssm()  # hard zeros: every non-"AC" window is -inf
        motif_len = pssm.shape[0]

        pm.gvtrack_create("pwm_zero_prior_slide", None, func="pwm",
                          pssm=pssm, bidirect=False, strand=1,
                          extend=True, prior=0)

        scope = pm.gintervals("1", 1000, 1300)
        res = pm.gextract("pwm_zero_prior_slide", scope, iterator=3)

        manual = []
        for i in range(len(res)):
            start = int(res["start"].iloc[i])
            end = int(res["end"].iloc[i])
            seq = pm.gseq_extract(
                pm.gintervals("1", start, end + motif_len - 1)
            )[0].upper()
            scores = _manual_pwm_scores_single_strand(seq, pssm, prior=0)[: end - start]
            finite = scores[np.isfinite(scores)]
            manual.append(
                float(finite.max() + np.log(np.exp(finite - finite.max()).sum()))
                if finite.size else -np.inf
            )
        manual = np.array(manual)

        # the geometry must actually contain both kinds of bin, or nothing is tested
        assert np.isinf(manual).any()
        assert np.isfinite(manual).any()

        got = res["pwm_zero_prior_slide"].to_numpy(dtype=float)
        assert not np.isnan(got).any()
        np.testing.assert_allclose(got, manual, atol=1e-6)


# ---------------------------------------------------------------------------
# The answer must not depend on which path computed it (misha 5.14.0, PR #179)
# ---------------------------------------------------------------------------

_PATH_FUNCS = ("pwm", "pwm.max", "pwm.max.pos", "pwm.count")
_PATH_STRANDS = {
    "bidirect": {"bidirect": True},
    "plus": {"bidirect": False, "strand": 1},
    "minus": {"bidirect": False, "strand": -1},
}


def _path_thresh(pssm):
    """A pwm.count threshold in a wide gap between per-anchor scores, near the
    top 5%, so no anchor sits on it."""
    pm.gvtrack_create("path_anchor", None, "pwm.max", pssm=pssm, prior=0.01)
    scope = pm.gintervals("1", 0, 20000)
    v = pm.gextract("path_anchor", scope, iterator=1)["path_anchor"].to_numpy()
    pm.gvtrack_rm("path_anchor")
    v = np.unique(v[np.isfinite(v)])
    q = int(np.searchsorted(v, np.quantile(v, 0.95)))
    k = q - 50 + int(np.argmax(np.diff(v[q - 50:q + 50])))
    assert v[k + 1] - v[k] > 1e-3, "no usable gap near the 95th percentile"
    return float((v[k] + v[k + 1]) / 2)


class TestPwmSlidingWindowPathIndependence:
    """A scan whose next interval cannot reuse the window answers it without
    building the cache (PWMScorer::reduce_window), and one that can slides it.
    Each interval must still get exactly the number it gets when scored on its
    own: `pwm` used to come back from the uncached path un-rounded to float,
    so it depended on its neighbours by up to ~2e-07 (misha 5.14.0)."""

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    @pytest.mark.parametrize("strand", list(_PATH_STRANDS))
    @pytest.mark.parametrize("geom", ["sparse", "tiled", "overlapping"])
    def test_a_batch_equals_each_interval_scored_alone(self, strand, geom):
        pssm = _make_random_pssm(8)
        thresh = _path_thresh(pssm)
        names = [f"path_{f.replace('.', '_')}" for f in _PATH_FUNCS]
        for name, func in zip(names, _PATH_FUNCS, strict=True):
            kw = dict(pssm=pssm, prior=0.01, **_PATH_STRANDS[strand])
            if func == "pwm.count":
                kw["score_thresh"] = thresh
            pm.gvtrack_create(name, None, func, **kw)
            if geom == "overlapping":
                pm.gvtrack_iterator(name, sshift=-250, eshift=250)

        if geom == "sparse":
            # same width, gaps between them: no interval can slide onto the
            # previous one, so every one after the first takes the uncached path
            starts = np.arange(1000, 41000, 2000)
            ivs = pd.DataFrame({"chrom": "1", "start": starts, "end": starts + 500})
        elif geom == "tiled":
            starts = np.arange(1000, 21000, 1000)
            ivs = pd.DataFrame({"chrom": "1", "start": starts, "end": starts + 1000})
        else:
            starts = np.arange(5000, 7000, 100)
            ivs = pd.DataFrame({"chrom": "1", "start": starts, "end": starts + 100})

        batch = pm.gextract(names, ivs, iterator=ivs).sort_values("start")
        alone = pd.concat(
            [pm.gextract(names, ivs.iloc[[i]], iterator=ivs.iloc[[i]]) for i in range(len(ivs))]
        ).sort_values("start")

        assert len(batch) == len(alone) == len(ivs)
        for name in names:
            got = batch[name].to_numpy(dtype=float)
            want = alone[name].to_numpy(dtype=float)
            assert np.isfinite(want).all(), name
            np.testing.assert_array_equal(got, want, err_msg=name)
        # pwm.count must actually count something, or its comparison says nothing
        assert batch["path_pwm_count"].sum() > 0
