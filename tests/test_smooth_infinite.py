"""gtrack_smooth of an expression with infinite values, against the windowed mean it is defined as."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

N, BINSIZE, ASIDE = 1000, 10, 12


@pytest.fixture
def write(tmp_path):
    fasta = tmp_path / "a.fa"
    fasta.write_text(">chr1\n" + "A" * N * BINSIZE + "\n>chr2\nAAAA\n")
    pm.gdb_create(str(tmp_path / "db"), str(fasta), db_format="per-chromosome")
    pm.gdb_init(str(tmp_path / "db"))
    starts = np.arange(N) * BINSIZE
    bins = pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + BINSIZE})

    def smooth(name, values, **args):
        """The bins that gtrack_smooth writes for *values* (float32), as they are in the file."""
        # infinite in the expression only: a track is read with NaN in their place
        pm.gtrack_create_dense(name, "", bins, np.where(np.isinf(values), 0, values), BINSIZE)
        pm.gtrack_create_dense(name + "_sign", "", bins, np.where(np.isinf(values), np.sign(values), 0), BINSIZE)
        pm.gtrack_smooth(name + "_s", "", f"np.where({name}_sign == 0, {name}, {name}_sign / 0.0 + {name})",
                         2 * ASIDE * BINSIZE, iterator=BINSIZE, **args)
        return np.fromfile(tmp_path / "db" / "tracks" / f"{name}_s.track" / "chr1", np.float32, offset=4)

    return smooth


def windowed(values, alg, weight_thr, smooth_nans):
    d = np.arange(-ASIDE, ASIDE + 1)
    weights = ASIDE + 1 - np.abs(d) if alg == "LINEAR_RAMP" else np.ones(len(d))
    thr = weight_thr * (ASIDE + 1) if alg == "LINEAR_RAMP" else weight_thr
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        at = i + d
        ok = (at >= 0) & (at < len(values))
        v, w = values[at[ok]], weights[ok]
        w, v = w[~np.isnan(v)], v[~np.isnan(v)]
        if (np.isnan(values[i]) and not smooth_nans) or not len(v) or w.sum() < thr:
            continue
        with np.errstate(invalid="ignore"):
            out[i] = (v * w).sum() / w.sum()
    return out


@pytest.mark.parametrize("alg", ["LINEAR_RAMP", "MEAN"])
@pytest.mark.parametrize("weight_thr", [0, 9.0])
@pytest.mark.parametrize("smooth_nans", [False, True])
def test_infinite_values(write, alg, weight_thr, smooth_nans):
    rng = np.random.default_rng(60427)
    values = rng.normal(size=N).astype(np.float32).astype(float)
    values[rng.random(N) < 0.3] = np.nan
    infinite = {3: -np.inf, 200: np.inf, 210: np.inf, 400: np.inf, 415: -np.inf, 600: -np.inf, N - 1: np.inf}
    for i, v in infinite.items():
        values[i] = v
    args = {"alg": alg, "weight_thr": weight_thr / (ASIDE + 1) if alg == "LINEAR_RAMP" else weight_thr,
            "smooth_nans": smooth_nans}
    got = write("t", values, **args)
    np.testing.assert_allclose(got, windowed(values, alg, args["weight_thr"], smooth_nans), rtol=1e-5, atol=1e-6)

    # a bin whose window holds none of them: as if they were missing, to the last bit
    absent = write("u", np.where(np.isinf(values), np.nan, values), **args)
    far = np.abs(np.arange(N)[:, None] - list(infinite)).min(axis=1) > ASIDE
    assert far.sum() > 700
    assert got[far].tobytes() == absent[far].tobytes()
