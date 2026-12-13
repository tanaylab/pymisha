"""Regressions from the second review of the torch code."""
import pandas as pd
import pytest

import pymisha as pm

torch = pytest.importorskip("torch")


def test_sequence_vtrack_shifted_off_the_chromosome():
    iv = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 1000], "end": [5, 1010]})
    for ss, es in ((600000, 600000), (499998, 499999)):
        pm.gvtrack_create("r2_masked", None, func="masked.count", sshift=ss, eshift=es)
        try:
            ref = pm.gextract("r2_masked", iv, iterator=iv, progress=False)["r2_masked"]
            got = pm.gextract("r2_masked", iv, iterator=iv, device="cpu", progress=False)["r2_masked"]
            pd.testing.assert_series_equal(ref, got)
        finally:
            pm.gvtrack_rm("r2_masked")
