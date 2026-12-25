"""Interval functions handle a long input through other code than a short one (distinct
chromosome names resolved once, columns taken by rows, strings read and written in one pass):
the results are those of the short-input code."""

import io

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
import pymisha._r_serialize as rs
import pymisha.intervals as iv

SEED = 60427
N = 6000   # above every length threshold


@pytest.fixture(autouse=True)
def _ensure_db(_init_db):
    yield


# Whether pandas makes a string column of str objects (pandas 3), not a column of objects
STRING_COLUMNS = isinstance(pd.Series(["a"]).dtype, pd.StringDtype)


def _random(n, seed, width=400):
    rng = np.random.default_rng(seed)
    sizes = pm.gintervals_all().set_index("chrom")["end"]
    chrom = np.array(sizes.index, dtype=object)[rng.integers(0, len(sizes), n)]
    size = sizes.loc[chrom].to_numpy()
    start = (rng.random(n) * (size - width - 1)).astype(np.int64)
    return pd.DataFrame({"chrom": chrom, "start": start, "end": start + rng.integers(1, width, n)})


def _by_parts(fn, n, step=50):
    """fn over consecutive slices of the rows, each below the thresholds."""
    return [fn(slice(i, min(i + step, n))) for i in range(0, n, step)]


# ---------------------------------------------------------------- constructors

def test_gintervals_of_many_rows_is_that_of_few():
    df = _random(N, SEED)
    c, s, e = df["chrom"].tolist(), df["start"].to_numpy(), df["end"].to_numpy()
    got = pm.gintervals(c, s, e)
    parts = pd.concat(_by_parts(lambda i: pm.gintervals(c[i], s[i].tolist(), e[i].tolist()), N), ignore_index=True)
    want = iv._sort_by_chrom(parts, ["chrom", "start"])
    pd.testing.assert_frame_equal(got, want)
    assert [str(t) for t in got.dtypes] == [str(t) for t in pm.gintervals(c[:5], s[:5].tolist(), e[:5].tolist()).dtypes]
    # the arguments as Series, and aliases of the names
    pd.testing.assert_frame_equal(pm.gintervals(df["chrom"], df["start"], df["end"]), got)
    pd.testing.assert_frame_equal(pm.gintervals([x[3:] for x in c], s, e), got)
    # end = -1 is the end of the chromosome
    full = pm.gintervals(c, s)
    sizes = pm.gintervals_all().set_index("chrom")["end"]
    assert (full["end"].to_numpy() == sizes.loc[full["chrom"]].to_numpy()).all()


@pytest.mark.parametrize("change, message", [
    (lambda c, s, e: s.__setitem__(4000, -7), r"start must be >= 0"),
    (lambda c, s, e: e.__setitem__(123, s[123]), r"start must be < end"),
    (lambda c, s, e: e.__setitem__(5999, 10**12), r"end exceeds chromosome size"),
    (lambda c, s, e: c.__setitem__(77, "chrNone"), r"chrNone"),
])
def test_gintervals_of_many_rows_reports_the_first_bad_one(change, message):
    df = _random(N, SEED)
    c, s, e = df["chrom"].tolist(), df["start"].to_numpy().copy(), df["end"].to_numpy().copy()
    change(c, s, e)
    with pytest.raises(Exception, match=message) as many:
        pm.gintervals(c, s, e)
    with pytest.raises(Exception) as few:
        for i in range(0, N, 50):
            pm.gintervals(c[i:i + 50], s[i:i + 50].tolist(), e[i:i + 50].tolist())
    assert str(many.value) == str(few.value) and type(many.value) is type(few.value)


def test_strand_labels_of_many_rows():
    df = _random(N, SEED)
    labels = np.array(["+", "-", ".", "*", "", "1", "-1"], dtype=object)[np.arange(N) % 7].tolist()
    got = pm.gintervals(df["chrom"], df["start"], df["end"], strand=labels)
    assert sorted(got["strand"].unique().tolist()) == [-1, 0, 1]
    assert iv._normalize_strand_column(labels) == [iv._normalize_strand_value(v) for v in labels]
    labels[5000], labels[5500] = "q", "z"
    with pytest.raises(ValueError, match="'q'"):
        iv._normalize_strand_column(labels)


def test_gintervals_2d_of_many_rows():
    a, b = _random(N, SEED), _random(N, SEED + 1)
    args = [a["chrom"].tolist(), a["start"].to_numpy(), a["end"].to_numpy(),
            b["chrom"].tolist(), b["start"].to_numpy(), b["end"].to_numpy()]
    got = pm.gintervals_2d(*args)
    want = pd.DataFrame({"chrom1": args[0], "start1": args[1], "end1": args[2],
                         "chrom2": args[3], "start2": args[4], "end2": args[5]})
    ids = [np.asarray(iv._pymisha.pm_chrom_ids(list(want[c])), dtype=np.int64) for c in ("chrom1", "chrom2")]
    order = np.asarray(iv._pymisha.pm_r_2d_sort_order(ids[0], ids[1]), dtype=np.int64)
    pd.testing.assert_frame_equal(got, want.iloc[order].reset_index(drop=True))


# ---------------------------------------------------------------- set operations

def _kinds(df):
    return {
        "str": df,
        "object": df.astype({"chrom": object}),
        "categorical": df.assign(chrom=pd.Categorical(df["chrom"], categories=["zz", *sorted(set(df["chrom"]))])),
        "alias": df.assign(chrom=[c[3:] for c in df["chrom"]]),
    }


def test_set_operations_do_not_depend_on_the_kind_of_chrom_column():
    a, b = _random(N, SEED), _random(N, SEED + 1)
    want = None
    for kind, frame in _kinds(a).items():
        got = {
            "union": pm.gintervals_union(frame, b),
            "intersect": pm.gintervals_intersect(frame, b),
            "diff": pm.gintervals_diff(frame, b),
            "diff_rev": pm.gintervals_diff(b, frame),
            "canonic": pm.gintervals_canonic(frame),
            "marked": pm.gintervals_mark_overlaps(frame)["overlap_group"],
        }
        assert pm.gintervals_covered_bp(frame) == int((got["canonic"]["end"] - got["canonic"]["start"]).sum()), kind
        if want is None:
            want = got
            continue
        for name in got:
            if isinstance(got[name], pd.Series):
                pd.testing.assert_series_equal(got[name], want[name])
            else:
                pd.testing.assert_frame_equal(got[name], want[name])
        assert got["canonic"].attrs["mapping"].tolist() == want["canonic"].attrs["mapping"].tolist()


def test_diff_and_mark_overlaps_against_their_definitions():
    a, b = _random(N, SEED, 3000), _random(N, SEED + 1, 3000)
    ca, cb = pm.gintervals_canonic(a), pm.gintervals_canonic(b)
    diff = pm.gintervals_diff(a, b)
    assert pm.gintervals_intersect(diff, cb) is None
    common = pm.gintervals_covered_bp(pm.gintervals_intersect(ca, cb))
    assert pm.gintervals_covered_bp(diff) == pm.gintervals_covered_bp(ca) - common
    assert "mapping" not in diff.attrs
    marked = pm.gintervals_mark_overlaps(a)
    assert marked["overlap_group"].tolist() == ca.attrs["mapping"].tolist()
    assert marked["overlap_group"].dtype == np.int64


@pytest.mark.parametrize("bad, message", [
    (lambda df: df.assign(chrom=["chrNone" if i == 4321 else c for i, c in enumerate(df["chrom"])]), "chrNone"),
    (lambda df: df.assign(chrom=[None if i == 4321 else c for i, c in enumerate(df["chrom"])]), "index 4322"),
    (lambda df: df.assign(chrom=pd.Categorical(df["chrom"]).set_categories(["chr1", "chr2"])),
     "Invalid format of interval"),
])
def test_bad_chromosomes_of_many_rows(bad, message):
    df = bad(_random(N, SEED))
    for fn in (pm.gintervals_canonic, pm.gintervals_covered_bp, lambda x: pm.gintervals_union(x, x)):
        with pytest.raises(Exception, match=message):
            fn(df)


def test_force_range_and_normalize_of_many_rows():
    df = _random(N, SEED)
    df["start"] -= 300
    df["end"] += 10**6 * (np.arange(N) % 3 == 0)
    df["name"] = [f"n{i}" for i in range(N)]
    df.loc[10, "chrom"] = "chrNone"
    df["chrom"] = [c[3:] if i % 2 else c for i, c in enumerate(df["chrom"])]
    got = pm.gintervals_force_range(df)
    want = pd.concat(_by_parts(lambda i: pm.gintervals_force_range(df.iloc[i]), N), ignore_index=True)
    pd.testing.assert_frame_equal(got, want)
    assert len(got) == N - 1 and (got["start"] >= 0).all()

    ok = pm.gintervals_force_range(df)
    got = pm.gintervals_normalize(ok.assign(chrom=[c[3:] for c in ok["chrom"]]), 2000)
    want = pd.concat(_by_parts(lambda i: pm.gintervals_normalize(ok.iloc[i].reset_index(drop=True), 2000), len(ok)),
                     ignore_index=True)
    pd.testing.assert_frame_equal(got, want)


# ---------------------------------------------------------------- neighbors

def _annotated(n, seed, with_na=False):
    rng = np.random.default_rng(seed)
    df = _random(n, seed)
    df["strand"] = rng.choice([-1, 1], n)
    df["score"] = rng.random(n)
    df["count"] = rng.integers(0, 50, n)
    df["flag"] = rng.random(n) > 0.5
    name = np.array([f"g{i % 11}" for i in range(n)], dtype=object)
    if with_na:
        name[rng.random(n) < 0.2] = np.nan
    df["name"] = name
    df["dist"] = rng.random(n)   # a name the result has too
    return df


@pytest.mark.parametrize("kwargs", [
    {}, {"maxneighbors": 3}, {"na_if_notfound": True, "maxdist": 500},
    {"use_intervals1_strand": True, "maxneighbors": 2},
    {"na_if_notfound": True, "mindist": 10**8, "maxdist": 10**9}, {"mindist": -10**5, "maxdist": -1},
])
@pytest.mark.parametrize("with_na", [False, True])
def test_neighbors_from_rows_are_those_of_the_extension(monkeypatch, kwargs, with_na):
    a, b = _annotated(900, SEED, with_na), _annotated(700, SEED + 1, with_na)
    if not STRING_COLUMNS:
        a, b = a.drop(columns="name"), b.drop(columns="name")
    assert iv._rows_takeable(a) and iv._rows_takeable(b)
    assert len(a) + len(b) >= iv._NEIGHBORS_BY_ROWS_MIN
    got = pm.gintervals_neighbors(a, b, warn_ignored_strand=False, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(iv, "_rows_takeable", lambda _: False)
        want = pm.gintervals_neighbors(a, b, warn_ignored_strand=False, **kwargs)
    assert got is not None and list(got.columns) == list(want.columns)
    assert [str(t) for t in got.dtypes] == [str(t) for t in want.dtypes]
    pd.testing.assert_frame_equal(got, want)


def test_neighbors_of_an_empty_set_and_of_other_column_kinds(monkeypatch):
    a = _annotated(1200, SEED, True)
    empty = a.iloc[:0]
    assert iv._rows_takeable(empty) == STRING_COLUMNS
    for b in (empty, a.assign(name=pd.Categorical(a["name"])), a.assign(count=a["count"].astype(np.int32))):
        assert iv._rows_takeable(b) == (len(b) == 0 and STRING_COLUMNS)
        got = pm.gintervals_neighbors(a, b, na_if_notfound=True, warn_ignored_strand=False)
        with monkeypatch.context() as m:
            m.setattr(iv, "_rows_takeable", lambda _: False)
            want = pm.gintervals_neighbors(a, b, na_if_notfound=True, warn_ignored_strand=False)
        pd.testing.assert_frame_equal(got, want)
        assert [str(t) for t in got.dtypes] == [str(t) for t in want.dtypes]


def test_annotate_uses_only_the_asked_columns(monkeypatch):
    a, b = _random(1500, SEED), _annotated(1100, SEED + 1)
    b["unused"] = pd.Categorical(b["name"])
    got = pm.gintervals_annotate(a, b, annotation_columns=["name", "score"], max_dist=5000, na_value={"name": "none"})
    with monkeypatch.context() as m:
        m.setattr(iv, "_rows_takeable", lambda _: False)
        want = pm.gintervals_annotate(a, b.drop(columns=["unused", "count", "flag", "dist"]),
                                      annotation_columns=["name", "score"], max_dist=5000, na_value={"name": "none"})
    pd.testing.assert_frame_equal(got, want)
    assert list(got.columns) == ["chrom", "start", "end", "name", "score", "dist"]


# ---------------------------------------------------------------- R serialization

def _strings():
    return ["chr1", "", None, "naïve", "שלום", "x" * 300] * 40


def test_r_strings_are_read_in_one_pass_as_one_by_one(monkeypatch):
    buf = io.BytesIO()
    rs._write_strsxp(buf, _strings())
    data = buf.getvalue()
    # a Latin-1 string that is not UTF-8, as R writes one
    plain, latin = b"\x00\x00\x00\x09\x00\x00\x00\x03caf", b"\x00\x00\x00\x09\x00\x00\x00\x04caf\xe9"
    data += b"\x00\x00\x00\x10\x00\x00\x00\x10" + b"".join(plain if i % 2 else latin for i in range(16))
    stream = io.BytesIO(data)
    first, second = rs._read_item(stream, []), rs._read_item(stream, [])
    assert first == _strings()
    assert second == ["café", "caf"] * 8
    monkeypatch.setattr(rs, "_MIN_BULK_STRINGS", 10**9)
    stream = io.BytesIO(data)
    assert rs._read_item(stream, []) == first and rs._read_item(stream, []) == second


def test_r_strings_not_made_of_plain_records_are_read_the_general_way():
    assert rs._pymisha.pm_r_strings(b"\x00\x00\x00\x09\x00\x00\x00\x02ab", 0, 2) is None      # truncated
    assert rs._pymisha.pm_r_strings(b"\x00\x00\x00\xff\x00\x00\x00\x02ab", 0, 1) is None      # not a CHARSXP
    assert rs._pymisha.pm_r_strings(b"\x00\x00\x00\x09\x00\x00\x00\x02ab", 0, 1) == (["ab"], 10)
    assert rs._pymisha.pm_r_strings(b"zz\x00\x00\x00\x09\xff\xff\xff\xff", 2, 1) == ([None], 10)


def test_r_strings_are_written_in_one_pass_as_one_by_one(monkeypatch):
    values = _strings()
    names = sorted({v for v in values if v is not None})
    codes = np.array([-1 if v is None else names.index(v) for v in values], dtype=np.int64)
    out = []
    for items in (values, rs._CodedStrings(names, codes)):
        buf = io.BytesIO()
        rs._write_strsxp(buf, items)
        out.append(buf.getvalue())
    monkeypatch.setattr(rs, "_MIN_BULK_STRINGS", 10**9)
    buf = io.BytesIO()
    rs._write_strsxp(buf, values)
    assert out[0] == out[1] == buf.getvalue()
    assert rs._pymisha.pm_r_strings_bytes(["a", 1]) is None
    assert rs._pymisha.pm_r_strings_bytes(["a", "\udc80"]) is None
    assert rs._pymisha.pm_r_strings_bytes(["a"], np.array([0, 1], dtype=np.int64)) is None


def test_saved_set_bytes_do_not_depend_on_the_kind_of_string_column(tmp_path, monkeypatch):
    n = 2 * rs._MIN_CODED_STRINGS
    df = _random(n, SEED)
    df["cls"] = np.array(["LINE", "SINE", "LTR", None], dtype=object)[np.arange(n) % 4]
    df["id"] = [f"id{i}" for i in range(n)]
    frame = iv._frame_to_save(df)
    assert isinstance(frame["chrom"].dtype, pd.CategoricalDtype)
    kinds = [kind for _, (kind, payload) in ((c, rs._series_to_r_column(frame[c])) for c in frame.columns)
             if isinstance(payload, rs._CodedStrings)]
    # chrom and cls (a column of objects is not looked at); id is written string by string
    assert kinds == ["character"] * (1 + STRING_COLUMNS)
    rs.write_dataframe(tmp_path / "coded.rds", frame)
    monkeypatch.setattr(rs, "_MIN_CODED_STRINGS", 10**9)
    rs.write_dataframe(tmp_path / "plain.rds", frame)
    assert (tmp_path / "coded.rds").read_bytes() == (tmp_path / "plain.rds").read_bytes()
    back = rs.read(tmp_path / "coded.rds")
    assert back["cls"].tolist() == frame["cls"].tolist()
    assert back["chrom"].tolist() == frame["chrom"].astype(str).tolist()


# ---------------------------------------------------------------- imports

def test_import_bed_of_many_rows(tmp_path):
    df = _random(N, SEED)
    df["name"] = [f"n{i}" for i in range(N)]
    df["score"] = np.arange(N) % 1000
    df["strand"] = np.array(["+", "-", "."], dtype=object)[np.arange(N) % 3]
    df["chrom"] = [c[3:] if i % 2 else c for i, c in enumerate(df["chrom"])]
    df.to_csv(tmp_path / "many.bed", sep="\t", header=False, index=False)
    got = pm.gintervals_import_bed(tmp_path / "many.bed")
    parts = []
    for k, i in enumerate(range(0, N, 100)):
        df.iloc[i:i + 100].to_csv(tmp_path / f"p{k}.bed", sep="\t", header=False, index=False)
        parts.append(pm.gintervals_import_bed(tmp_path / f"p{k}.bed", keep_order=True))
    want = pd.concat(parts, ignore_index=True)
    pd.testing.assert_frame_equal(pm.gintervals_import_bed(tmp_path / "many.bed", keep_order=True), want)
    ids = np.asarray(iv._pymisha.pm_chrom_ids(want["chrom"].tolist()))
    order = np.lexsort((want["end"].to_numpy(), want["start"].to_numpy(), ids))
    pd.testing.assert_frame_equal(got, want.iloc[order].reset_index(drop=True))
