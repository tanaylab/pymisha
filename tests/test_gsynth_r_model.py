"""gsynth_load reads a gsynth.model R misha saved with saveRDS (UnpicklingError: invalid load key
'\\x1f' before), as it reads the .gsm R's gsynth.save writes from it, and gsynth_score scores it as
R's gsynth.score does. The models, their .gsm and R's scores come from
tests/fixtures/gsynth_r_model/make.R."""
import bz2
import dataclasses
import gzip
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _r_serialize

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "gsynth_r_model"
FIELDS = ["k", "n_dims", "dim_sizes", "dim_specs", "total_bins", "total_kmers", "total_masked", "total_n",
          "pseudocount", "min_obs", "iterator", "prior_mode"]


@pytest.fixture(autouse=True)
def example_db():
    pm.gdb_init_examples()   # a copy: gsynth_score writes a track
    yield


def _assert_same_model(got, expected):
    for f in FIELDS:
        assert getattr(got, f) == getattr(expected, f), f
    np.testing.assert_array_equal(got.per_bin_kmers, expected.per_bin_kmers)
    for what in ("counts", "cdf"):
        assert len(got.model_data[what]) == len(expected.model_data[what])
        for a, b in zip(got.model_data[what], expected.model_data[what], strict=True):
            assert a.dtype == b.dtype and a.shape == b.shape
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(got.sparse_bins, expected.sparse_bins)


@pytest.mark.parametrize("name", ["m1", "m2"])
def test_r_model_loads_as_the_gsm_r_writes(name):
    got = pm.gsynth_load(str(FIXTURES / f"{name}.rds"))   # m1: gzip, m2: xz
    gsm = pm.gsynth_load(str(FIXTURES / f"{name}.gsm"))
    _assert_same_model(got, gsm)
    # the .gsm keeps 15 digits of the prior
    np.testing.assert_allclose(got.prior_matrix, gsm.prior_matrix, rtol=1e-14, atol=0)
    assert got.prior_matrix.shape == (got.total_bins, 4)


def test_r_model_fields():
    m = pm.gsynth_load(str(FIXTURES / "m1.rds"))
    assert (m.k, m.n_dims, m.dim_sizes, m.total_bins, m.iterator, m.min_obs) == (3, 2, [5, 2], 10, 200, 2000)
    assert m.dim_specs[0]["expr"] == "dense_track" and m.dim_specs[0]["bin_map"] == [0, 1, 2, 3, 3]
    assert m.dim_specs[1]["bin_map"] is None
    assert list(m.sparse_bins) == [5, 10]
    assert np.isnan(m.model_data["cdf"][4]).all() and not np.isnan(m.model_data["cdf"][0]).any()
    # the .gsm does not keep it
    assert m.marginal_fallbacks == 2
    assert m.model_data["counts"][0].shape == (64, 4)


@pytest.mark.parametrize("name", ["m1", "m2"])
def test_r_model_scores_as_r(name):
    model = pm.gsynth_load(str(FIXTURES / f"{name}.rds"))
    pm.gsynth_score(model, f"r_{name}_score", resolution=1000)
    got = pm.gextract(f"r_{name}_score", pm.gintervals_all(), iterator=1000, colnames=["score"], progress=False)
    r = pd.read_csv(FIXTURES / f"score_{name}.tsv", sep="\t")
    assert list(got["chrom"].astype(str)) == list(r["chrom"]) and list(got["start"]) == list(r["start"])
    assert np.isfinite(r["score"]).sum() > 20
    # a float track: R's file holds its values to 15 digits
    np.testing.assert_array_equal(got["score"].to_numpy(np.float32), r["score"].to_numpy(np.float32))


@pytest.mark.parametrize("name", ["m1", "m2"])
def test_r_model_samples_as_the_gsm_r_writes(name):
    # R draws from R's generator, pymisha from its own: the same seed gives R's model the samples
    # of its .gsm, not R's
    intervals = pm.gintervals(["chr1", "chr2"], [10_000, 50_000], [30_000, 60_000])
    got, gsm = (pm.gsynth_sample(pm.gsynth_load(str(FIXTURES / f"{name}{ext}")), output_format="vector",
                                 intervals=intervals, seed=60427, n_samples=2) for ext in (".rds", ".gsm"))
    assert len(got) == 4 and all(len(s) > 0 for s in got)
    assert list(got) == list(gsm)


@pytest.mark.parametrize("compression", ["none", "bzip2", "gzip"])
def test_r_model_any_compression_of_saverds(tmp_path, compression):
    raw = gzip.decompress((FIXTURES / "m1.rds").read_bytes())
    data = {"none": raw, "bzip2": bz2.compress(raw), "gzip": gzip.compress(raw)}[compression]
    (tmp_path / "m.rds").write_bytes(data)
    _assert_same_model(pm.gsynth_load(str(tmp_path / "m.rds")), pm.gsynth_load(str(FIXTURES / "m1.rds")))


def test_r_model_with_an_iterator_that_is_not_a_bin_size():
    # as R's gsynth.save, which saves only a bin size
    with pytest.warns(UserWarning, match="iterator is not a bin size"):
        m = pm.gsynth_load(str(FIXTURES / "m2_track_iterator.rds"))
    assert m.iterator is None
    _assert_same_model(m, dataclasses.replace(pm.gsynth_load(str(FIXTURES / "m2.rds")), iterator=None))


def test_gsynth_convert_reads_an_r_model(tmp_path):
    pm.gsynth_convert(str(FIXTURES / "m1.rds"), str(tmp_path / "m1.gsm"))
    _assert_same_model(pm.gsynth_load(str(tmp_path / "m1.gsm")), pm.gsynth_load(str(FIXTURES / "m1.rds")))


def test_a_file_that_is_not_a_model_names_the_formats(tmp_path):
    # random bytes, a ZIP archive without metadata.yaml, an R object that is not a model, and an
    # R serialization the reader does not read (ASCII)
    junk = tmp_path / "junk.bin"
    junk.write_bytes(bytes(range(7, 200)))
    archive = tmp_path / "other.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("readme.txt", "x")
    frame = tmp_path / "frame.rds"
    _r_serialize.write(frame, pd.DataFrame({"a": [1.0]}))
    ascii_rds = tmp_path / "ascii.rds"
    ascii_rds.write_bytes(b"A\n3\n263169\n197888\n")
    for path, match in [(junk, "not a .gsm"), (archive, "not a .gsm"), (frame, "not a gsynth.model"),
                        (ascii_rds, "as an R object saved with saveRDS")]:
        with pytest.raises(ValueError, match=match):
            pm.gsynth_load(str(path))
