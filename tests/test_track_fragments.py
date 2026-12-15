"""gtrack_import_fragments: per-group cut-site tracks from a fragments file."""
import gzip
import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

SIZES = {"chr1": 1000, "chr2": 330}
BINSIZE = 20
GROUPS = {"bc0-1": "T cell", "bc1-1": "T cell", "bc2-1": "B", "bc3-1": "Mono.CD14", "bc4-1": "B"}
LABELS = {"T cell": "t_cell", "B": "b", "Mono.CD14": "mono_cd14"}


@pytest.fixture(params=["per-chromosome", "indexed"])
def db(request, tmp_path):
    fastas = []
    for chrom, size in SIZES.items():
        fasta = tmp_path / f"{chrom}.fasta"
        fasta.write_text(f">{chrom}\n{'A' * size}\n")
        fastas.append(str(fasta))
    root = tmp_path / "db"
    pm.gdb_create(str(root), fastas, db_format=request.param)
    pm.gdb_init(str(root))
    return root


def _fragments(n=3000):
    """Rows (chrom, start, end, barcode, count), sorted by chromosome only."""
    rng = np.random.default_rng(60427)
    rows = []
    for chrom, size in [("chr1", 1000), ("chrUn_x", 500), ("chr2", 330)]:
        starts = rng.integers(0, size - 1, n)
        ends = np.minimum(starts + rng.integers(1, 200, n), size)
        cells = rng.integers(0, 7, n)          # bc5-1 and bc6-1 are not in the table
        rows += [(chrom, int(s), int(e), f"bc{c}-1", int(d))
                 for s, e, c, d in zip(starts, ends, cells, rng.integers(1, 4, n), strict=True)]
    # bin boundaries: cut sites at 19|20 and 39|40, and both chromosome edges
    rows += [("chr1", 20, 40, "bc0-1", 1), ("chr1", 21, 41, "bc0-1", 1),
             ("chr1", 0, 1000, "bc2-1", 1), ("chr2", 1, 330, "bc3-1", 1)]
    rows.sort(key=lambda r: ["chr1", "chrUn_x", "chr2"].index(r[0]))
    return rows


def _write(path, rows, header=True):
    text = ("# id=synthetic\n# primary_contig=chr1\n" if header else "") + "".join(
        "\t".join(map(str, r)) + "\n" for r in rows)
    if str(path).endswith("gz"):
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)
    return str(path)


def _brute_force(rows, groups=GROUPS):
    """{group: {chrom: counts per bin}} and the totals, one cut site at a time."""
    counts = {g: {c: np.zeros(math.ceil(s / BINSIZE)) for c, s in SIZES.items()} for g in set(groups.values())}
    tally: Counter = Counter()
    fragments: Counter = Counter()
    for chrom, start, end, barcode, _ in rows:
        tally["fragments"] += 1
        if chrom not in SIZES:
            tally["skipped_chrom"] += 1
        elif barcode not in groups:
            tally["skipped_barcode"] += 1
        else:
            tally["used"] += 1
            fragments[groups[barcode]] += 1
            for pos in (start - 1, end - 1):
                if 0 <= pos < SIZES[chrom]:
                    counts[groups[barcode]][chrom][pos // BINSIZE] += 1
                else:
                    tally["cut_sites_dropped"] += 1
    return counts, tally, fragments


def _values(track, chrom):
    return pm.gextract(track, pm.gintervals(chrom), iterator=BINSIZE)[track].to_numpy()


@pytest.mark.parametrize("name", ["fragments.tsv", "fragments.tsv.gz", "fragments.bgz"])
def test_matches_brute_force(db, tmp_path, name):
    rows = _fragments()
    path = _write(tmp_path / name, rows)
    with pytest.warns(UserWarning, match="chrUn_x") as caught:
        res = pm.gtrack_import_fragments("atac", path, GROUPS, binsize=BINSIZE)
    assert len([w for w in caught if "chrUn_x" in str(w.message)]) == 1

    counts, tally, fragments = _brute_force(rows)
    for key in ("fragments", "used", "skipped_barcode", "skipped_chrom", "cut_sites_dropped"):
        assert res[key] == tally[key], key
    assert tally["skipped_barcode"] > 0 and tally["cut_sites_dropped"] > 0
    assert res["skipped_chroms"] == ["chrUn_x"]

    table = res["groups"].set_index("group")
    assert list(table.index) == ["B", "Mono.CD14", "T cell", "pooled"]
    pooled = dict.fromkeys(SIZES, 0)
    for group, label in LABELS.items():
        track = f"atac.{label}_cutsite"
        assert table.loc[group, "track"] == track
        for chrom in SIZES:
            np.testing.assert_array_equal(_values(track, chrom), counts[group][chrom])
            pooled[chrom] = pooled[chrom] + counts[group][chrom]
        total = int(sum(c.sum() for c in counts[group].values()))
        assert table.loc[group, "n_cut_sites"] == total
        assert table.loc[group, "n_fragments"] == fragments[group]
        assert pm.gtrack_attr_get(track, "n_cut_sites") == str(total)
        assert pm.gtrack_attr_get(track, "n_fragments") == str(fragments[group])
        assert pm.gtrack_attr_get(track, "group") == group
        assert pm.gtrack_info(track)["bin_size"] == BINSIZE
    for chrom in SIZES:
        np.testing.assert_array_equal(_values("atac.pooled_cutsite", chrom), pooled[chrom])
    assert table.loc["pooled", "n_cut_sites"] == table["n_cut_sites"][:-1].sum()
    assert table.loc["T cell", "n_cells"] == 2 and table.loc["T cell", "cells_found"] == 2


def test_bin_boundary_follows_mcatac(db, tmp_path):
    # start 20 cuts at 19 (bin 0), end 40 at 39 (bin 1); start 21 at 20 (bin 1), end 41 at 40 (bin 2)
    path = _write(tmp_path / "f.tsv", [("chr1", 20, 40, "a", 1), ("chr1", 21, 41, "a", 1)], header=False)
    pm.gtrack_import_fragments("b", path, {"a": "g"}, binsize=BINSIZE, pooled=False)
    assert not pm.gtrack_exists("b.pooled_cutsite")
    np.testing.assert_array_equal(_values("b.g_cutsite", "chr1")[:4], [1, 2, 1, 0])
    assert (_values("b.g_cutsite", "chr2") == 0).all()      # no fragment is 0, not NaN


def test_cells_as_dataframe_and_series(db, tmp_path):
    rows = _fragments(300)
    path = _write(tmp_path / "f.tsv", rows)
    frame = pd.DataFrame({"cell": list(GROUPS) + ["bc9-1"], "type": list(GROUPS.values()) + [None]})
    with pytest.warns(UserWarning):
        a = pm.gtrack_import_fragments("a", path, frame, binsize=BINSIZE)
        b = pm.gtrack_import_fragments("b", path, pd.Series(GROUPS), binsize=BINSIZE, suffix="")
    pd.testing.assert_frame_equal(a["groups"].drop(columns="track"), b["groups"].drop(columns="track"))
    np.testing.assert_array_equal(_values("a.b_cutsite", "chr1"), _values("b.b", "chr1"))


def test_file_not_sorted_by_chromosome_creates_nothing(db, tmp_path):
    rows = [("chr1", 10, 50, "a", 1), ("chr2", 10, 50, "a", 1), ("chr1", 60, 90, "a", 1)]
    path = _write(tmp_path / "f.tsv", rows)
    with pytest.raises(ValueError, match="not sorted by chromosome"):
        pm.gtrack_import_fragments("u", path, {"a": "g"}, binsize=BINSIZE)
    assert not pm.gtrack_exists("u.g_cutsite")


def test_no_barcode_matches(db, tmp_path):
    path = _write(tmp_path / "f.tsv", [("chr1", 10, 50, "AAAC-1", 1)])
    with pytest.raises(ValueError, match="'AAAC-1'.*'AAAC'"):
        pm.gtrack_import_fragments("n", path, {"AAAC": "g"}, binsize=BINSIZE)
    assert not pm.gtrack_exists("n.g_cutsite")


def test_bad_cells(db, tmp_path):
    path = _write(tmp_path / "f.tsv", [("chr1", 10, 50, "a", 1)])
    with pytest.raises(ValueError, match="share the track label"):
        pm.gtrack_import_fragments("x", path, {"a": "T cell", "b": "t-cell"})
    with pytest.raises(ValueError, match="more than once"):
        pm.gtrack_import_fragments("x", path, pd.DataFrame({"c": ["a", "a"], "g": ["x", "y"]}))
    with pytest.raises(ValueError, match="pooled"):
        pm.gtrack_import_fragments("x", path, {"a": "Pooled"})
    with pytest.raises(ValueError, match="not a fragments file"):
        pm.gtrack_import_fragments("x", _write(tmp_path / "bad.tsv", [("chr1", "x", 5, "a")]), {"a": "g"})


def test_small_blocks_and_headers_between_lines(db, tmp_path, monkeypatch):
    rows = _fragments(500)
    path = tmp_path / "f.tsv"
    lines = ["\t".join(map(str, r)) for r in rows]
    lines.insert(700, "# a second header, as in concatenated files")
    path.write_text("# top\n" + "\n".join(lines))            # no newline at the end
    monkeypatch.setattr("pymisha.track_fragments._BLOCK_BYTES", 1000)
    with pytest.warns(UserWarning):
        res = pm.gtrack_import_fragments("s", str(path), GROUPS, binsize=BINSIZE)
    counts, tally, _ = _brute_force(rows)
    assert res["fragments"] == tally["fragments"] and res["used"] == tally["used"]
    for chrom in SIZES:
        np.testing.assert_array_equal(_values("s.t_cell_cutsite", chrom), counts["T cell"][chrom])


# signal, fragment_value and length_breaks

def _label(cls, breaks):
    if not breaks:
        return None
    if cls == 0:
        return f"lt{breaks[0]}"
    if cls == len(breaks):
        return f"ge{breaks[-1]}"
    return f"{breaks[cls - 1]}_{breaks[cls]}"


def _brute_signal(rows, signal, value, breaks, binsize, groups=GROUPS):
    """{(group, class label): {chrom: values per bin}} and {(group, class): (n_fragments, n_cut_sites)},
    one base at a time; groups include "pooled"."""
    names = sorted(set(groups.values())) + ["pooled"]
    classes = [_label(c, breaks) for c in range(len(breaks) + 1)] if breaks else [None]
    out = {(g, c): {ch: np.zeros(math.ceil(s / binsize)) for ch, s in SIZES.items()} for g in names for c in classes}
    tally = {(g, c): [0, 0] for g in names for c in classes}
    for chrom, start, end, barcode, _ in rows:
        if chrom not in SIZES or barcode not in groups:
            continue
        size = SIZES[chrom]
        cls = _label(int(np.searchsorted(breaks, end - start, side="right")), breaks) if breaks else None
        for g in (groups[barcode], "pooled"):
            vals, t = out[(g, cls)][chrom], tally[(g, cls)]
            t[0] += 1
            t[1] += sum(0 <= p < size for p in (start - 1, end - 1))
            if signal == "cutsite":
                sites = [start - 1, end - 1]
            elif signal == "midpoint":
                sites = [(start - 1 + end - 1) // 2]
            else:
                sites = []
                covered = range(max(start - 1, 0), min(end, size))
                if value == "coverage":
                    for p in covered:
                        vals[p // binsize] += 1 / binsize
                else:
                    for b in {p // binsize for p in covered}:
                        vals[b] += 1
            for p in sites:
                if 0 <= p < size:
                    vals[p // binsize] += 1
    return out, tally


def _values_at(track, chrom, binsize):
    return pm.gextract(track, pm.gintervals(chrom), iterator=binsize)[track].to_numpy()


SIGNAL_CASES = [
    ("cutsite", None, None, 20),
    ("midpoint", None, None, 20),
    ("fragment", None, None, 20),          # coverage by default
    ("fragment", "count", None, 20),
    ("fragment", "coverage", None, 16),
    ("cutsite", None, [50, 120, 150], 16),
    ("midpoint", None, [50, 120, 150], 20),
    ("fragment", "coverage", [50, 120, 150], 20),
    ("fragment", "count", [50, 120, 150], 16),
]


@pytest.mark.parametrize(("signal", "value", "breaks", "binsize"), SIGNAL_CASES)
def test_signals_match_brute_force(db, tmp_path, signal, value, breaks, binsize):
    rows = _fragments(400)
    path = _write(tmp_path / "f.tsv.gz", rows)
    with pytest.warns(UserWarning, match="chrUn_x"):
        res = pm.gtrack_import_fragments("s", path, GROUPS, binsize=binsize, signal=signal,
                                         fragment_value=value, length_breaks=breaks)
    expected, tally = _brute_signal(rows, signal, value or "coverage", breaks or [], binsize)
    table = res["groups"]
    assert len(table) == len(expected)
    suffix = f"_{signal}"
    for (group, cls), per_chrom in expected.items():
        label = "pooled" if group == "pooled" else LABELS[group]
        track = f"s.{label}{suffix}" + (f"_{cls}" if cls else "")
        row = table[(table["group"] == group) & ((table["length_class"] == cls) if cls else True)]
        assert list(row["track"]) == [track]
        assert row["n_fragments"].iloc[0] == tally[(group, cls)][0]
        assert row["n_cut_sites"].iloc[0] == tally[(group, cls)][1]
        assert pm.gtrack_attr_get(track, "n_fragments") == str(tally[(group, cls)][0])
        assert pm.gtrack_attr_get(track, "signal_type") == f"atac_{signal}"
        for chrom, want in per_chrom.items():
            got = _values_at(track, chrom, binsize)
            if signal == "fragment" and (value or "coverage") == "coverage":
                np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
            else:
                np.testing.assert_array_equal(got, want)
    if not breaks:
        assert "length_class" not in table.columns


@pytest.mark.parametrize("value", ["coverage", "count"])
def test_pooled_is_sum_of_groups(db, tmp_path, value):
    breaks = [60, 140]
    rows = _fragments(300)
    path = _write(tmp_path / "f.tsv", rows)
    for signal in ("cutsite", "midpoint", "fragment"):
        with pytest.warns(UserWarning):
            res = pm.gtrack_import_fragments(f"p{signal}", path, GROUPS, binsize=BINSIZE, signal=signal,
                                             fragment_value=value if signal == "fragment" else None,
                                             length_breaks=breaks)
        table = res["groups"]
        for cls in table["length_class"].unique():
            part = table[table["length_class"] == cls]
            pooled = part[part["group"] == "pooled"].iloc[0]
            groups = part[part["group"] != "pooled"]
            assert pooled["n_fragments"] == groups["n_fragments"].sum()
            assert pooled["n_cut_sites"] == groups["n_cut_sites"].sum()
            for chrom in SIZES:
                total = sum(_values(t, chrom) for t in groups["track"])
                np.testing.assert_allclose(_values(pooled["track"], chrom), total, rtol=1e-6, atol=1e-5)


def test_hand_computed_edges(db, tmp_path):
    rows = [
        ("chr1", 0, 10, "a", 1),      # span [-1, 10) clipped to [0, 10); cut site -1 dropped
        ("chr1", 16, 45, "a", 1),     # span [15, 45): 5 bp in bin 0, 20 in bin 1, 5 in bin 2
        ("chr2", 311, 330, "a", 1),   # span [310, 330): 10 bp in bin 15, 10 bp in the last bin (320-330)
        ("chr2", 321, 340, "a", 1),   # span [320, 340) clipped to [320, 330); cut site 339 dropped
    ]
    path = _write(tmp_path / "f.tsv", rows, header=False)
    res = {}
    for signal, value in [("cutsite", None), ("midpoint", None), ("fragment", "coverage"), ("fragment", "count")]:
        res[(signal, value)] = pm.gtrack_import_fragments(
            f"h{signal}{value or ''}", path, {"a": "g"}, binsize=BINSIZE, pooled=False,
            signal=signal, fragment_value=value)
    assert res[("cutsite", None)]["cut_sites_dropped"] == 2
    assert res[("fragment", "coverage")]["cut_sites_dropped"] == 2
    assert res[("fragment", "coverage")]["groups"]["n_cut_sites"].iloc[0] == 6

    def first(track):
        return _values(track, "chr1")[:4]

    def last(track):
        return _values(track, "chr2")[-3:]      # bins 14, 15, 16 (the last, 10 bp)

    # cut sites 9 (bin 0), 15 (0), 44 (2); chr2: 310 (15), 329 (16), 320 (16)
    np.testing.assert_array_equal(first("hcutsite.g_cutsite"), [2, 0, 1, 0])
    np.testing.assert_array_equal(last("hcutsite.g_cutsite"), [0, 1, 2])
    # midpoints (-1 + 9) // 2 = 4, (15 + 44) // 2 = 29; (310 + 329) // 2 = 319, (320 + 339) // 2 = 329
    np.testing.assert_array_equal(first("hmidpoint.g_midpoint"), [1, 1, 0, 0])
    np.testing.assert_array_equal(last("hmidpoint.g_midpoint"), [0, 1, 1])
    # coverage: bin 0 has 10 + 5 bp, the last bin 10 + 10 bp, divided by the bin size
    np.testing.assert_allclose(first("hfragmentcoverage.g_fragment"), [0.75, 1, 0.25, 0])
    np.testing.assert_allclose(last("hfragmentcoverage.g_fragment"), [0, 0.5, 1.0])
    np.testing.assert_array_equal(first("hfragmentcount.g_fragment"), [2, 1, 1, 0])
    np.testing.assert_array_equal(last("hfragmentcount.g_fragment"), [0, 1, 2])
    assert pm.gtrack_attr_get("hfragmentcount.g_fragment", "signal_type") == "atac_fragment"


def test_length_classes_at_breaks(db, tmp_path):
    lengths = [119, 120, 149, 150, 249, 250, 1000]
    rows = [("chr1", 1, 1 + n, "a", 1) for n in lengths] + [("chr1", 1, 50, "b", 1)]
    path = _write(tmp_path / "f.tsv", rows)
    res = pm.gtrack_import_fragments("atac.pbmc", path, {"a": "T cell", "b": "B"}, binsize=16,
                                     signal="fragment", length_breaks=[120, 150, 250])
    table = res["groups"]
    assert list(table["track"]) == [
        f"atac.pbmc.{g}_fragment_{c}" for g in ("b", "t_cell", "pooled")
        for c in ("lt120", "120_150", "150_250", "ge250")]
    assert list(table["length_class"]) == ["lt120", "120_150", "150_250", "ge250"] * 3
    assert list(table["n_fragments"]) == [1, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2]
    track = "atac.pbmc.t_cell_fragment_150_250"
    assert pm.gtrack_attr_get(track, "min_length") == "150"
    assert pm.gtrack_attr_get(track, "max_length") == "249"
    assert pm.gtrack_attr_get("atac.pbmc.b_fragment_lt120", "min_length") == "0"
    assert pm.gtrack_attr_get("atac.pbmc.b_fragment_ge250", "min_length") == "250"
    assert pm.gtrack_attr_get("atac.pbmc.b_fragment_ge250", "max_length") == ""
    # an empty class is a track of zeros
    assert (_values_at("atac.pbmc.b_fragment_ge250", "chr1", 16) == 0).all()


def test_fragment_coverage_matches_mappedseq_paired(db, tmp_path):
    rows = [r for r in _fragments(500) if r[0] in SIZES and r[3] in GROUPS and r[1] >= 1]
    path = _write(tmp_path / "f.tsv", rows)
    for binsize in (BINSIZE, 16):
        pm.gtrack_import_fragments(f"m{binsize}", path, GROUPS, binsize=binsize, signal="fragment")
        bed = tmp_path / "frags.bed"     # the same spans, 0-based half-open
        bed.write_text("".join(f"{c}\t{s - 1}\t{e}\n" for c, s, e, _, _ in rows))
        pm.gtrack_import_mappedseq(f"ms{binsize}", "x", str(bed), binsize=binsize, paired=True,
                                   max_fraglen=math.inf)
        for chrom in SIZES:
            np.testing.assert_allclose(_values_at(f"m{binsize}.pooled_fragment", chrom, binsize),
                                       _values_at(f"ms{binsize}", chrom, binsize), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("end", [100, 200])
def test_malformed_fragment_length_is_rejected(db, tmp_path, end):
    path = _write(tmp_path / "bad.tsv", [("chr1", 0, 100, "bc0-1", 1), ("chr2", 200, end, "bc0-1", 1)])
    with pytest.raises(ValueError, match="fragment record 2.*start must be less than end"):
        pm.gtrack_import_fragments("bad", path, GROUPS)
    assert not pm.gtrack_ls()


def test_signal_argument_errors(db, tmp_path):
    path = _write(tmp_path / "f.tsv", [("chr1", 10, 50, "a", 1)])
    cells = {"a": "g"}
    with pytest.raises(ValueError, match="signal"):
        pm.gtrack_import_fragments("e", path, cells, signal="coverage")
    with pytest.raises(ValueError, match="signal"):
        pm.gtrack_import_fragments("e", path, cells, signal=["cutsite"])
    with pytest.raises(ValueError, match="fragment_value"):
        pm.gtrack_import_fragments("e", path, cells, fragment_value="count")
    with pytest.raises(ValueError, match="fragment_value"):
        pm.gtrack_import_fragments("e", path, cells, signal="midpoint", fragment_value="coverage")
    with pytest.raises(ValueError, match="fragment_value"):
        pm.gtrack_import_fragments("e", path, cells, signal="fragment", fragment_value="mean")
    for bad in ([150, 120], [120, 120], [0, 120], [-5], [], [12.5], "120"):
        with pytest.raises(ValueError, match="length_breaks"):
            pm.gtrack_import_fragments("e", path, cells, length_breaks=bad)
    assert not pm.gtrack_exists("e.g_cutsite")


def test_default_suffix_per_signal(db, tmp_path):
    path = _write(tmp_path / "f.tsv", [("chr1", 10, 50, "a", 1)])
    for signal in ("cutsite", "midpoint", "fragment"):
        pm.gtrack_import_fragments("d", path, {"a": "g"}, signal=signal, pooled=False)
        assert pm.gtrack_exists(f"d.g_{signal}")
    pm.gtrack_import_fragments("d", path, {"a": "g"}, signal="midpoint", pooled=False, suffix="_mid",
                               length_breaks=[100])
    assert pm.gtrack_exists("d.g_mid_lt100") and pm.gtrack_exists("d.g_mid_ge100")


def test_literal_na_barcodes(db, tmp_path):
    path = tmp_path / "fragments.tsv"
    path.write_text("chr1\t10\t15\tNA\nchr1\t20\t25\tNULL\n")
    stats = pm.gtrack_import_fragments("literal", str(path), {"NA": "one", "NULL": "two"})
    assert stats["groups"]["n_fragments"].tolist() == [1, 1, 2]
