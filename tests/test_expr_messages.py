"""The errors of a name that is not a track, and of R's spellings, say what to write."""
import pytest

import pymisha as pm


@pytest.fixture(autouse=True)
def _db(_init_db):
    pm.gvtrack_clear()


def _iv():
    return pm.gintervals("chr1", 0, 1000)


@pytest.mark.parametrize("func", [pm.gextract, pm.gscreen, pm.gsummary, pm.gquantiles])
@pytest.mark.parametrize("expr,name", [
    ("no_such + 1 > 0", "no_such"), ("dense_track + no.such.track > 0", "no.such.track"),
    ("dense_track.v2 > 0", "dense_track.v2"), ("np.log2(no.such) > dense_track", "no.such")])
def test_missing_track(func, expr, name):
    kw = {"percentiles": 0.5} if func is pm.gquantiles else {}
    with pytest.raises(ValueError) as e:
        func(expr, intervals=_iv(), iterator=100, **kw)
    assert str(e.value) == (f"Track {name} does not exist, nor a virtual track or a variable of that name, in "
                            f"expression '{expr}'")


def test_missing_track_without_an_iterator():
    with pytest.raises(ValueError, match=r"any tracks\. Track no\.such does not exist, nor a virtual track"):
        pm.gextract("np.log2(no.such) + 1", _iv())
    with pytest.raises(ValueError, match=r"any tracks\. Tracks aa, bb do not exist"):
        pm.gextract(["aa", "bb * 2 + aa"], _iv())
    with pytest.raises(ValueError, match=r"any tracks\.$"):
        pm.gextract("np.where(CHROM == 'chr1', START, 2)", _iv())


@pytest.mark.parametrize("expr,write", [
    ("log2(dense_track)", "np.log2(x) for R's log2()"),
    ("sqrt(dense_track)", "np.sqrt(x) for R's sqrt()"),
    ("ceiling(dense_track)", "np.ceil(x) for R's ceiling()"),
    ("ifelse(dense_track > 0, 1, 0)", "np.where(test, yes, no), which takes no where test is NaN, for R's ifelse()"),
    ("is.na(dense_track)", "np.isnan(x) for R's is.na()"),
    ("!(dense_track > 0)", "~(x > 1) for R's !(x > 1)"),
    ("!is.na(dense_track)", "~(x > 1) for R's !(x > 1), np.isnan(x) for R's is.na()"),
    ("dense_track > 0 && dense_track < 1", "& for R's &&"),
    ("dense_track > 0 || dense_track < 1", "| for R's ||"),
    ("dense_track %% 2", "% for R's %%"),
    ("dense_track %/% 2", "// for R's %/%"),
    ("dense_track == NA", "np.nan for R's NA"),
    ("(dense_track > 0) == TRUE", "True for R's TRUE"),
])
def test_r_spellings_name_the_python_one(expr, write):
    with pytest.raises((ValueError, SyntaxError)) as e:
        pm.gsummary(expr, _iv())
    assert str(e.value).endswith(f"in a track expression write {write}")
    if "&&" not in expr and "||" not in expr:
        # gcor's expressions are compiled by the C++ scan (which takes && as & and || as |)
        with pytest.raises((ValueError, SyntaxError)) as e:
            pm.gcor(expr, "dense_track", intervals=_iv(), iterator=100)
        assert write in str(e.value)


def test_no_hint_where_nothing_is_of_r():
    with pytest.raises(SyntaxError) as e:
        pm.gsummary("dense_track[1 != 2", _iv())
    assert "for R's" not in str(e.value)
    with pytest.raises(ValueError, match="Function 'dense_track' is not allowed$"):
        pm.gsummary("dense_track(3)", _iv())
