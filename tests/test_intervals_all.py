"""What pm_intervals_all gives, from the names and sizes it keeps between calls."""

import _pymisha
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha._shared import _pymisha2df


@pytest.fixture
def two_contigs(tmp_path):
    fa = tmp_path / "g.fa"
    fa.write_text(">a\nACGT\n>b\nACGTACGT\n")
    pm.gdb_create(str(tmp_path / "g"), str(fa), db_format="indexed", verbose=False)
    pm.gdb_init(str(tmp_path / "g"))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


def _all():
    return _pymisha2df(_pymisha.pm_intervals_all())


def test_the_chromosomes_and_their_sizes(two_contigs):
    df = _all()
    assert list(df.columns) == ["chrom", "start", "end"]
    assert dict(zip(df["chrom"], df["end"], strict=True)) == {"a": 4, "b": 8}
    assert (df["start"] == 0).all()


def test_each_call_gives_arrays_of_its_own(two_contigs):
    # a caller that changes its frame does not change what the next call gives
    df = _all()
    df.loc[:, "end"] = -1
    df.loc[:, "chrom"] = "x"
    assert dict(zip(_all()["chrom"], _all()["end"], strict=True)) == {"a": 4, "b": 8}
