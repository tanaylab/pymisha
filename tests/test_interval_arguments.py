"""Interval functions: arguments given as arrays, neighbors with missing values, intervals_set_out,
coordinate checks and GFF3."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm


@pytest.fixture()
def new_set(_init_db):
    name = "test_arguments_out"
    pm.gintervals_rm(name, force=True)
    yield name
    pm.gintervals_rm(name, force=True)


@pytest.fixture(autouse=True)
def _ensure_db(_init_db):
    pass


@pytest.mark.parametrize("kind", [list, tuple, np.array, pd.Series])
def test_window_recycles_arrays(kind):
    got = pm.gintervals_window(kind(["1", "2"]), kind([1000]), 50)
    assert got.values.tolist() == [["chr1", 950, 1050], ["chr2", 950, 1050]]
    got = pm.gintervals_window(kind(["1"]), kind([1000, 2000]), 50)
    assert got.values.tolist() == [["chr1", 950, 1050], ["chr1", 1950, 2050]]


# (from 1024 intervals the columns are taken by row; below, by the extension)
@pytest.mark.parametrize("extra", [0, 2000])
def test_neighbors_found_with_a_missing_first_column(extra):
    query = pm.gintervals("1", [1000, 5000, 90000], [1100, 5100, 90100])
    far = np.arange(extra) * 10 + 200000
    targets = pd.DataFrame({
        "gene": ["a", None] + ["f"] * extra, "chrom": "1", "start": [1200, 5200, *far],
        "end": [1300, 5300, *(far + 5)], "score": [1, 2] + [3] * extra})
    got = pm.gintervals_neighbors(query, targets, maxdist=1000, na_if_notfound=True)
    assert got["start1"].iloc[:2].tolist() == [1200, 5200] and got["score"].iloc[:2].tolist() == [1, 2]
    assert got["gene"].iloc[0] == "a" and pd.isna(got["gene"].iloc[1])
    assert got.iloc[2, 3:].isna().all()
    ann = pm.gintervals_annotate(query, targets, max_dist=1000)
    assert ann["score"].iloc[:2].tolist() == [1, 2] and pd.isna(ann["score"].iloc[2])


@pytest.mark.parametrize("missing", [None, np.nan])
def test_neighbors_take_missing_strings_of_an_object_column(missing):
    """Python strings, as pandas 2 keeps every string column."""
    targets = pm.gintervals("1", [1200, 5200], [1300, 5300]).assign(gene=pd.Series(["a", missing], dtype=object))
    got = pm.gintervals_neighbors(pm.gintervals("1", [1000, 5000], [1100, 5100]), targets)
    assert got["gene"].iloc[0] == "a" and pd.isna(got["gene"].iloc[1])


@pytest.mark.parametrize("extra", [0, 2000])
def test_neighbors_not_found_with_an_integer_first_column(extra):
    n = extra + 1
    targets = pd.DataFrame({"score": range(n), "chrom": "1", "start": np.arange(n) * 10, "end": np.arange(n) * 10 + 5})
    got = pm.gintervals_neighbors(pm.gintervals("2", 0, 10), targets, na_if_notfound=True)
    assert len(got) == 1 and got.iloc[0, 3:].isna().all()


@pytest.mark.parametrize("factor", [False, True])
def test_strand_labels_are_loaded_as_saved(new_set, factor):
    strand = pd.Categorical(["+", "-"]) if factor else ["+", "-"]
    pm.gintervals_save(pm.gintervals("1", [1, 10], [5, 20]).assign(strand=strand), new_set)
    got = pm.gintervals_load(new_set)
    assert got["strand"].tolist() == ["+", "-"]
    near = pm.gintervals_neighbors(pm.gintervals("1", 30, 40), got, 2)
    assert near["dist"].tolist() == [-10.0, 25.0]
    pm.gintervals_update(new_set, got, chrom="1")
    pd.testing.assert_frame_equal(pm.gintervals_load(new_set), got)


def test_intervals_set_out_with_an_empty_side(new_set):
    a = pm.gintervals("1", [1, 3], [5, 9])
    empty = a.iloc[:0]
    for func, x, y in ((pm.gintervals_union, a, empty), (pm.gintervals_union, empty, a),
                       (pm.gintervals_diff, a, empty)):
        assert func(x, y, intervals_set_out=new_set) is None
        assert pm.gintervals_load(new_set).values.tolist() == [["chr1", 1, 9]]
        pm.gintervals_rm(new_set, force=True)


def test_2d_intersect_intervals_set_out(new_set):
    a, b = pm.gintervals_2d("1", 0, 10, "2", 0, 10), pm.gintervals_2d("1", 20, 30, "2", 0, 10)
    assert pm.gintervals_intersect(a, b, intervals_set_out=new_set) is None
    assert not pm.gintervals_exists(new_set)
    assert pm.gintervals_intersect(a, a, intervals_set_out=new_set) is None
    assert pm.gintervals_load(new_set).values.tolist() == a.values.tolist()


def test_normalize_set_out_keeps_the_columns(new_set):
    a = pm.gintervals("1", 1, 5).assign(strand=1, gene="g")
    assert pm.gintervals_normalize(a, 10, intervals_set_out=new_set) is None
    assert pm.gintervals_load(new_set).values.tolist() == [["chr1", 0, 8, 1, "g"]]


@pytest.mark.parametrize(("start", "end", "message"), [
    (1e9, 1e9 + 10, "exceeds chromosome"), (200, 100, "start must be < end"), (100, 100, "start must be < end"),
    (-5, 100, "start must be >= 0"), (np.nan, 100, "Invalid format"), (1, np.inf, "Invalid format"),
    (0, 600000, "exceeds chromosome")])
def test_normalize_refuses_bad_coordinates(start, end, message):
    with pytest.raises(ValueError, match=message):
        pm.gintervals_normalize(pd.DataFrame({"chrom": "1", "start": [5, start], "end": [10, end]}), 100)


def test_force_range_infinite_and_missing_coordinates():
    size = int(pm.gintervals_all().set_index("chrom").loc["chr1", "end"])
    got = pm.gintervals_force_range(pd.DataFrame({
        "chrom": "1", "start": [np.nan, 50, -np.inf, 60, np.inf, 60, 7.9],
        "end": [500, np.inf, 100, np.nan, np.inf, -np.inf, 9.9]}))
    assert got.values.tolist() == [["chr1", 50, size], ["chr1", 0, 100], ["chr1", 7, 9]]


def test_gff3_unknown_strand_and_fasta_section(tmp_path):
    row = "chr1\ts\tgene\t{}\t20\t.\t{}\t.\tID=g1\n"
    path = tmp_path / "a.gff3"
    path.write_bytes(("##gff-version 3\n" + row.format(11, "?") + row.format(12, "-")
                      + "##FASTA\n>chr1\nACGT\n" + row.format(13, "+")).encode())
    assert pm.gintervals_import_gff(path)[["start", "strand"]].values.tolist() == [[10, 0], [11, -1]]
