"""Tests for `gdb_install_intervals` (pymisha.genome).

Network-free: `_ucsc_fetch_assets` is monkeypatched to return canned
bytes from the fixtures under tests/genome_fixtures/. The `pm.gintervals_*`
helpers are monkeypatched so no real misha state is touched - in
particular, the session-scoped test DB initialized by conftest.py is left
intact.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import genome as pgen
from pymisha.genome import gdb_install_intervals

FIXTURES = Path(__file__).resolve().parent / "genome_fixtures"
GTF_BYTES = (FIXTURES / "sample.gtf").read_bytes()
RMSK_BYTES = (FIXTURES / "sample_rmsk.out").read_bytes()
CGI_BYTES = (FIXTURES / "sample_cgi.txt").read_bytes()
CYTO_BYTES = (FIXTURES / "sample_cytoband.txt").read_bytes()

TEST_DB = TESTDB_ROOT


@pytest.fixture
def install_env(tmp_path, monkeypatch):
    """Stub `pm.gdb_init` + `pm.gintervals_*` and yield a (groot, record) pair.

    `record` collects calls so individual tests can assert what would have
    been written without touching the real misha DB. The autouse teardown
    re-binds the test DB so the rest of the session sees a clean state.
    """
    # Set up a minimal groot at tmp_path: chrom_sizes.txt + seq/ dir.
    groot = tmp_path / "groot"
    groot.mkdir()
    (groot / "seq").mkdir()
    (groot / "chrom_sizes.txt").write_text(
        "1\t5000\n2\t3000\n", encoding="utf-8"
    )

    saved: list[tuple[pd.DataFrame, str]] = []
    removed: list[str] = []
    existing: set[str] = set()

    def fake_init(p, *a, **kw):
        return None

    def fake_save(df, name):
        saved.append((df.copy(), name))

    def fake_rm(name):
        removed.append(name)
        existing.discard(name)

    def fake_exists(name):
        return name in existing

    monkeypatch.setattr(pm, "gdb_init", fake_init)
    monkeypatch.setattr(pm, "gintervals_save", fake_save)
    monkeypatch.setattr(pm, "gintervals_rm", fake_rm)
    monkeypatch.setattr(pm, "gintervals_exists", fake_exists)

    record = {"saved": saved, "removed": removed, "existing": existing}

    yield groot, record

    # Re-bind the conftest-initialized test DB so downstream tests are
    # unaffected. (gdb_init was stubbed, so no real bind happened.)
    pm.gdb_init(str(TEST_DB))


def _make_assets(
    *,
    chrom_alias: pd.DataFrame | None = None,
    genes: bytes | None = GTF_BYTES,
    rmsk: bytes | None = RMSK_BYTES,
    cgi: bytes | None = CGI_BYTES,
    cytoband: bytes | None = CYTO_BYTES,
    genes_source: str | None = "ncbiRefSeq",
) -> dict:
    """Build an asset dict identical in shape to `_ucsc_fetch_assets`'s return."""
    if chrom_alias is None:
        chrom_alias = pd.DataFrame({
            "ucsc": ["chr1", "chr2"],
            "ensembl": ["1", "2"],
        })
    return {
        "chrom_alias": chrom_alias,
        "genes": genes,
        "genes_source": genes_source,
        "rmsk": rmsk,
        "cgi": cgi,
        "cytoband": cytoband,
    }


# ---------------------------------------------------------------------------
# 1. End-to-end ucsc install.
# ---------------------------------------------------------------------------

def test_gdb_install_intervals_ucsc_end_to_end(install_env, monkeypatch):
    groot, record = install_env
    monkeypatch.setattr(
        "pymisha.genome._ucsc._ucsc_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(),
    )

    out = gdb_install_intervals(
        str(groot),
        source={"source": "ucsc", "assembly": "hg38"},
        sets=("genes", "rmsk", "cgi", "cytoband"),
        verbose=False,
    )

    names = {n for _, n in record["saved"]}
    # All four headline sets present.
    assert {"tss", "exons", "utr3", "utr5"}.issubset(names)
    assert "rmsk" in names
    # Per-class subsets that the fixture supplies.
    assert {
        "rmsk_sine", "rmsk_line", "rmsk_ltr",
        "rmsk_dna", "rmsk_simple_repeat", "rmsk_low_complexity",
    }.issubset(names)
    assert "cgi" in names
    assert "cytoband" in names

    # Chrom names ended up in the groot convention ("1","2"), not ucsc.
    for df, _name in record["saved"]:
        assert set(df["chrom"]).issubset({"1", "2"})
        assert not any(c.startswith("chr") for c in df["chrom"].astype(str))

    # Return value structure.
    assert set(out) == {"installed", "skipped", "failed"}
    assert out["failed"] == []
    assert out["skipped"] == []
    assert out["installed"]["cgi"] == 6
    assert out["installed"]["cytoband"] == 6

    # Provenance file landed.
    prov = json.loads((groot / "tracks" / ".misha_install.json").read_text())
    assert prov["source"] == "ucsc"
    assert prov["recipe"] == {"source": "ucsc", "assembly": "hg38"}
    assert set(prov["sets_installed"]) == names
    assert prov["gtf_source"] == "ncbiRefSeq"


# ---------------------------------------------------------------------------
# 2. force= behaviour when a set is unavailable.
# ---------------------------------------------------------------------------

def test_gdb_install_intervals_force_warns_on_missing(install_env, monkeypatch):
    groot, _record = install_env
    monkeypatch.setattr(
        "pymisha.genome._ucsc._ucsc_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(cgi=None),
    )

    # force=False -> ValueError.
    with pytest.raises(ValueError, match="does not provide sets"):
        gdb_install_intervals(
            str(groot),
            source={"source": "ucsc", "assembly": "hg38"},
            sets=("genes", "rmsk", "cgi", "cytoband"),
            verbose=False,
        )

    # force=True -> warns and installs the available subset.
    with pytest.warns(UserWarning, match="Skipping sets"):
        out = gdb_install_intervals(
            str(groot),
            source={"source": "ucsc", "assembly": "hg38"},
            sets=("genes", "rmsk", "cgi", "cytoband"),
            force=True,
            verbose=False,
        )
    assert "cgi" in out["skipped"]
    assert "cgi" not in out["installed"]


# ---------------------------------------------------------------------------
# 3. overwrite= deletes pre-existing sets.
# ---------------------------------------------------------------------------

def test_gdb_install_intervals_overwrite_deletes_existing(install_env, monkeypatch):
    groot, record = install_env
    # Mark "tss" and "rmsk" as pre-existing so overwrite triggers gintervals_rm.
    record["existing"].update({"tss", "rmsk"})

    monkeypatch.setattr(
        "pymisha.genome._ucsc._ucsc_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(),
    )
    gdb_install_intervals(
        str(groot),
        source={"source": "ucsc", "assembly": "hg38"},
        sets=("genes", "rmsk"),
        overwrite=True,
        verbose=False,
    )
    # Both pre-existing sets should have been removed before re-install.
    assert "tss" in record["removed"]
    assert "rmsk" in record["removed"]
    # Saves still happened afterward.
    saved_names = {n for _, n in record["saved"]}
    assert "tss" in saved_names
    assert "rmsk" in saved_names


# ---------------------------------------------------------------------------
# 4 + 5. local / s3 backends are rejected.
# ---------------------------------------------------------------------------

def test_gdb_install_intervals_rejects_local_source(install_env):
    groot, _ = install_env
    with pytest.raises(ValueError, match="does not provide assets"):
        gdb_install_intervals(
            str(groot),
            source={"source": "local", "path": str(groot)},
            verbose=False,
        )


def test_gdb_install_intervals_rejects_s3_source(install_env):
    groot, _ = install_env
    with pytest.raises(ValueError, match="does not provide assets"):
        gdb_install_intervals(
            str(groot),
            source={"source": "s3", "name": "hg38"},
            verbose=False,
        )


# ---------------------------------------------------------------------------
# 6. ncbi end-to-end (C.4.2): canned _ncbi_fetch_assets dict.
# ---------------------------------------------------------------------------

def test_gdb_install_intervals_ncbi_wired_up(install_env, monkeypatch):
    """ncbi source is wired into the orchestrator (no NotImplementedError)."""
    groot, record = install_env
    monkeypatch.setattr(
        "pymisha.genome._ncbi._ncbi_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(
            # NCBI never ships cgi/cytoband; mimic the real fetcher.
            cgi=None,
            cytoband=None,
            genes_source="RefSeq",
        ),
    )

    out = gdb_install_intervals(
        str(groot),
        source={"source": "ncbi", "accession": "GCF_000001405.40"},
        sets=("genes", "rmsk"),
        verbose=False,
    )

    names = {n for _, n in record["saved"]}
    assert {"tss", "exons", "utr3", "utr5"}.issubset(names)
    assert "rmsk" in names
    assert out["failed"] == []
    assert out["skipped"] == []

    prov = json.loads((groot / "tracks" / ".misha_install.json").read_text())
    assert prov["source"] == "ncbi"
    assert prov["recipe"] == {
        "source": "ncbi",
        "accession": "GCF_000001405.40",
    }
    assert prov["gtf_source"] == "RefSeq"


# ---------------------------------------------------------------------------
# 7. ucsc-hub end-to-end (C.3.2): canned _hub_fetch_assets dict.
# ---------------------------------------------------------------------------

def test_gdb_install_intervals_hub_end_to_end(install_env, monkeypatch):
    groot, record = install_env
    monkeypatch.setattr(
        "pymisha.genome._hub._hub_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(cytoband=None),
    )

    out = gdb_install_intervals(
        str(groot),
        source={"source": "ucsc-hub", "accession": "GCA_009914755.4"},
        sets=("genes", "rmsk", "cgi"),
        verbose=False,
    )

    names = {n for _, n in record["saved"]}
    # Headline gene + rmsk + cgi sets present.
    assert {"tss", "exons", "utr3", "utr5"}.issubset(names)
    assert "rmsk" in names
    assert "cgi" in names
    # cytoband was not requested, so it should not have been installed.
    assert "cytoband" not in names

    # Chrom names ended up in the groot convention ("1","2"), not ucsc.
    for df, _name in record["saved"]:
        assert set(df["chrom"]).issubset({"1", "2"})

    assert out["failed"] == []
    assert out["skipped"] == []

    # Provenance reflects the ucsc-hub source.
    prov = json.loads((groot / "tracks" / ".misha_install.json").read_text())
    assert prov["source"] == "ucsc-hub"
    assert prov["recipe"] == {
        "source": "ucsc-hub",
        "accession": "GCA_009914755.4",
    }


# ---------------------------------------------------------------------------
# 8. gdb_build_genome with sets= invokes gdb_install_intervals.
# ---------------------------------------------------------------------------

def test_gdb_build_genome_with_sets_calls_install(tmp_path, monkeypatch):
    """Stub `_build_seq`, `gdb_init`, and `gdb_install_intervals` so we can
    verify the wiring in `gdb_build_genome` without touching real state.
    """
    monkeypatch.setattr("pymisha.genome._build_seq._build_seq", lambda *a, **kw: None)
    monkeypatch.setattr("pymisha.db.gdb_init", lambda *a, **kw: None)

    captured: list[dict] = []

    def fake_install(groot, source, **kwargs):
        captured.append({"groot": groot, "source": source, **kwargs})
        return {"installed": {}, "skipped": [], "failed": []}

    monkeypatch.setattr(pgen, "gdb_install_intervals", fake_install)

    # Build a minimal registry entry.
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "version: 1\ngenome:\n  myhg: {source: ucsc, assembly: hg38}\n",
        encoding="utf-8",
    )
    groot = tmp_path / "g"

    pgen.gdb_build_genome(
        "myhg",
        path=str(groot),
        registry=str(registry),
        sets=("genes",),
        verbose=False,
    )

    assert len(captured) == 1
    call = captured[0]
    assert call["groot"] == str(groot)
    assert call["source"]["source"] == "ucsc"
    assert call["source"]["assembly"] == "hg38"
    assert call["sets"] == ("genes",)


# ---------------------------------------------------------------------------
# 9. Provenance JSON shape.
# ---------------------------------------------------------------------------

def test_gdb_install_intervals_provenance_json_shape(install_env, monkeypatch):
    groot, _record = install_env
    monkeypatch.setattr(
        "pymisha.genome._ucsc._ucsc_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(),
    )
    gdb_install_intervals(
        str(groot),
        source={"source": "ucsc", "assembly": "hg38"},
        sets=("genes",),
        verbose=False,
    )
    prov = json.loads((groot / "tracks" / ".misha_install.json").read_text())
    for key in ("source", "recipe", "sets_installed", "row_counts",
                "timestamp", "gtf_source"):
        assert key in prov, f"missing provenance key: {key}"
    # row_counts should be a positive-int dict.
    assert isinstance(prov["row_counts"], dict)
    for k, v in prov["row_counts"].items():
        assert isinstance(k, str)
        assert isinstance(v, int) and v > 0


# ---------------------------------------------------------------------------
# C.4.3 - force= parity across backends (R 5.6.29 968bf782).
# ---------------------------------------------------------------------------

def test_gdb_install_intervals_force_ncbi_skips_cgi_and_cytoband(install_env, monkeypatch):
    """NCBI never ships cgi/cytoband. force=True installs the subset; force=False raises."""
    groot, record = install_env
    monkeypatch.setattr(
        "pymisha.genome._ncbi._ncbi_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(
            cgi=None, cytoband=None, genes_source="RefSeq",
        ),
    )
    src = {"source": "ncbi", "accession": "GCF_000001405.40"}

    with pytest.raises(ValueError, match=r"does not provide sets.*\['cgi', 'cytoband'\]"):
        gdb_install_intervals(
            str(groot), source=src,
            sets=("genes", "rmsk", "cgi", "cytoband"),
            verbose=False,
        )

    with pytest.warns(UserWarning, match="Skipping sets"):
        out = gdb_install_intervals(
            str(groot), source=src,
            sets=("genes", "rmsk", "cgi", "cytoband"),
            force=True,
            verbose=False,
        )
    assert set(out["skipped"]) == {"cgi", "cytoband"}
    names = {n for _, n in record["saved"]}
    assert "rmsk" in names
    assert {"tss", "exons"}.issubset(names)
    assert "cgi" not in names
    assert "cytoband" not in names


def test_gdb_install_intervals_force_hub_skips_cytoband(install_env, monkeypatch):
    """UCSC hubs never ship cytoband. force=True installs the subset; force=False raises."""
    groot, record = install_env
    monkeypatch.setattr(
        "pymisha.genome._hub._hub_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(cytoband=None),
    )
    src = {"source": "ucsc-hub", "accession": "GCA_009914755.4"}

    with pytest.raises(ValueError, match=r"does not provide sets.*\['cytoband'\]"):
        gdb_install_intervals(
            str(groot), source=src,
            sets=("genes", "rmsk", "cgi", "cytoband"),
            verbose=False,
        )

    with pytest.warns(UserWarning, match="Skipping sets"):
        out = gdb_install_intervals(
            str(groot), source=src,
            sets=("genes", "rmsk", "cgi", "cytoband"),
            force=True,
            verbose=False,
        )
    assert set(out["skipped"]) == {"cytoband"}
    names = {n for _, n in record["saved"]}
    assert "rmsk" in names
    assert "cgi" in names
    assert "cytoband" not in names


def test_gdb_install_intervals_force_install_only_available_subset(install_env, monkeypatch):
    """Plan C.4.3 matrix: request only ('genes','cgi') from a backend lacking cgi."""
    groot, record = install_env
    monkeypatch.setattr(
        "pymisha.genome._ucsc._ucsc_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(cgi=None),
    )
    src = {"source": "ucsc", "assembly": "hg38"}

    # force=False -> raises.
    with pytest.raises(ValueError, match=r"does not provide sets.*\['cgi'\]"):
        gdb_install_intervals(
            str(groot), source=src, sets=("genes", "cgi"), verbose=False,
        )

    # force=True -> warns, installs genes only.
    with pytest.warns(UserWarning, match="Skipping sets"):
        out = gdb_install_intervals(
            str(groot), source=src, sets=("genes", "cgi"),
            force=True, verbose=False,
        )
    names = {n for _, n in record["saved"]}
    assert {"tss", "exons", "utr3", "utr5"}.issubset(names)
    assert "cgi" not in names
    assert out["skipped"] == ["cgi"]


# ---------------------------------------------------------------------------
# 10. Atomic write: no .tmp.* files survive a successful run.
# ---------------------------------------------------------------------------

def test_gdb_install_intervals_writes_atomically(install_env, monkeypatch):
    groot, _record = install_env
    monkeypatch.setattr(
        "pymisha.genome._ucsc._ucsc_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(),
    )
    gdb_install_intervals(
        str(groot),
        source={"source": "ucsc", "assembly": "hg38"},
        sets=("genes",),
        verbose=False,
    )
    tracks_dir = groot / "tracks"
    leftover = list(tracks_dir.glob(".misha_install.json.tmp.*"))
    assert leftover == [], f"unexpected tmp files: {leftover}"
    assert (tracks_dir / ".misha_install.json").exists()


# ---------------------------------------------------------------------------
# naming="tgdb" and the blacklist set.
# ---------------------------------------------------------------------------

BLACKLIST_BED = "chr1\t100\t200\tHigh Signal Region\nchr2\t10\t50\tLow Mappability\nchrUn_x\t0\t5\tLow Mappability\n"


def _patch_assets(monkeypatch):
    monkeypatch.setattr(
        "pymisha.genome._ucsc._ucsc_fetch_assets",
        lambda recipe, sets, gtf_priority=(): _make_assets(),
    )


def test_naming_tgdb_uses_the_lab_names(install_env, monkeypatch, tmp_path):
    groot, record = install_env
    _patch_assets(monkeypatch)
    bed = tmp_path / "bl.bed"
    bed.write_text(BLACKLIST_BED)
    record["existing"].update({"intervs.global.rmsk_line", "ENCODE.blacklist"})

    out = gdb_install_intervals(
        str(groot), source={"source": "ucsc", "assembly": "hg38"},
        sets=("genes", "rmsk", "cgi", "cytoband", "blacklist"),
        naming="tgdb", blacklist=str(bed), overwrite=True,
    )

    g = "intervs.global."
    assert set(out["installed"]) == {
        g + "tss", g + "exon", g + "utr3", g + "utr5", g + "rmsk", g + "rmsk_sine", g + "rmsk_line",
        g + "rmsk_ltr", g + "rmsk_dna", g + "rmsk_simple_repeat", g + "rmsk_low_complexity",
        g + "cgi", g + "cytoband", "ENCODE.blacklist",
    }
    assert {n for _, n in record["saved"]} == set(out["installed"])
    assert set(record["removed"]) == {g + "rmsk_line", "ENCODE.blacklist"}


def test_rmsk_overwrite_removes_the_old_cased_set(install_env, monkeypatch):
    # earlier pymisha releases named the default sets with the class's case (rmsk_LINE)
    groot, record = install_env
    _patch_assets(monkeypatch)
    record["existing"].update({"rmsk_LINE", "rmsk_SINE", "rmsk_line"})

    gdb_install_intervals(
        str(groot), source={"source": "ucsc", "assembly": "hg38"}, sets=("rmsk",), overwrite=True,
    )

    assert set(record["removed"]) == {"rmsk_LINE", "rmsk_SINE", "rmsk_line"}
    assert {n for _, n in record["saved"]} >= {"rmsk_line", "rmsk_sine"}


def test_naming_tgdb_rejects_prefix_and_gene_sets(install_env):
    groot, _ = install_env
    src = {"source": "ucsc", "assembly": "hg38"}
    with pytest.raises(ValueError, match="naming"):
        gdb_install_intervals(str(groot), source=src, naming="tgdb", prefix="x.")
    with pytest.raises(ValueError, match="naming"):
        gdb_install_intervals(str(groot), source=src, naming="tgdb", gene_sets={"tss": "t"})
    with pytest.raises(ValueError, match="naming"):
        gdb_install_intervals(str(groot), source=src, naming="lab")


def test_blacklist_from_a_local_file(install_env, monkeypatch, tmp_path):
    import gzip

    groot, record = install_env
    _patch_assets(monkeypatch)
    bed = tmp_path / "bl.bed.gz"
    bed.write_bytes(gzip.compress(BLACKLIST_BED.encode()))

    out = gdb_install_intervals(
        str(groot), source={"source": "ucsc", "assembly": "hg38"},
        sets=("blacklist",), prefix="v2.", blacklist=str(bed),
    )

    assert out["installed"] == {"v2.blacklist": 2}   # chrUn_x is not in the database
    (df, name), = record["saved"]
    assert name == "v2.blacklist"
    assert df.to_dict("list") == {
        "chrom": ["1", "2"], "start": [100, 10], "end": [200, 50],
        "type": ["High Signal Region", "Low Mappability"],
    }


def test_blacklist_is_not_installed_by_default(install_env, monkeypatch):
    groot, record = install_env
    _patch_assets(monkeypatch)
    monkeypatch.setattr("pymisha.genome._http._open_url",
                        lambda *a, **kw: pytest.fail("no download expected"))
    out = gdb_install_intervals(str(groot), source={"source": "ucsc", "assembly": "hg38"})
    assert not any("blacklist" in n for n in out["installed"])


def test_blacklist_download_url_and_unsupported_assembly(install_env, monkeypatch):
    groot, record = install_env
    _patch_assets(monkeypatch)
    urls = []

    def fake_open(url, **kw):
        urls.append(url)
        return BLACKLIST_BED.encode()

    monkeypatch.setattr("pymisha.genome._http._open_url", fake_open)
    out = gdb_install_intervals(str(groot), source={"source": "ucsc", "assembly": "mm10"}, sets=("blacklist",))
    assert out["installed"] == {"blacklist": 2}
    assert urls == ["https://raw.githubusercontent.com/Boyle-Lab/Blacklist/master/lists/mm10-blacklist.v2.bed.gz"]

    # mm39 has no ENCODE blacklist: an error, or skipped with force
    with pytest.raises(ValueError, match="blacklist"):
        gdb_install_intervals(str(groot), source={"source": "ucsc", "assembly": "mm39"}, sets=("blacklist",))
    with pytest.warns(UserWarning, match="blacklist"):
        out = gdb_install_intervals(str(groot), source={"source": "ucsc", "assembly": "mm39"},
                                    sets=("blacklist",), force=True)
    assert out["skipped"] == ["blacklist"]


def _patch_assets_counting(monkeypatch):
    """_patch_assets, and the list of the calls of the fetcher of the other sets."""
    calls = []

    def fetch(recipe, sets, gtf_priority=()):
        calls.append(sets)
        return _make_assets()

    monkeypatch.setattr("pymisha.genome._ucsc._ucsc_fetch_assets", fetch)
    return calls


def test_a_blacklist_with_no_row_on_a_chromosome_of_the_database_is_an_error(install_env, monkeypatch, tmp_path):
    groot, record = install_env
    _patch_assets(monkeypatch)
    bed = tmp_path / "bl.bed"
    bed.write_text("chrUn_x\t0\t5\tLow Mappability\nscaffold_9\t1\t9\tHigh Signal Region\n")
    record["existing"].add("blacklist")
    with pytest.raises(ValueError, match="No row of the blacklist .* is on a chromosome of the database"):
        gdb_install_intervals(str(groot), source={"source": "ucsc", "assembly": "hg38"},
                              sets=("cgi", "blacklist"), blacklist=str(bed), overwrite=True)
    # nothing installed before the blacklist was read, and the old one kept
    assert record["saved"] == []
    assert record["removed"] == []
    assert not (groot / "tracks" / ".misha_install.json").exists()


def test_blacklist_header_track_and_browser_lines_and_comments_are_skipped(install_env, monkeypatch, tmp_path):
    groot, record = install_env
    _patch_assets(monkeypatch)
    bed = tmp_path / "bl.bed"
    rows = BLACKLIST_BED.splitlines()[:2]
    heads = (["chrom\tstart\tend\tname"], ["track\tname=bl"], ["track name=bl"], ["browser position chr1:1-100"],
             ["# a comment", "browser\thide all"])
    for head, eol in [(h, "\n") for h in heads] + [(["track name=bl", ""], "\r\n")]:
        bed.write_bytes(eol.join([*head, *rows, ""]).encode())
        record["saved"].clear()
        out = gdb_install_intervals(str(groot), source={"source": "ucsc", "assembly": "hg38"},
                                    sets=("cytoband", "blacklist"), blacklist=str(bed), overwrite=True)
        assert out["installed"]["blacklist"] == 2
        (df,) = [df for df, name in record["saved"] if name == "blacklist"]
        assert df.to_dict("list") == {
            "chrom": ["1", "2"], "start": [100, 10], "end": [200, 50],
            "type": ["High Signal Region", "Low Mappability"],
        }


def test_a_blacklist_line_that_is_not_a_bed_line_stops_the_call_up_front(install_env, monkeypatch, tmp_path):
    groot, record = install_env
    fetched = _patch_assets_counting(monkeypatch)
    bed = tmp_path / "bl.bed"
    record["existing"].add("blacklist")
    bl = BLACKLIST_BED.splitlines()

    def install():
        gdb_install_intervals(str(groot), source={"source": "ucsc", "assembly": "hg38"},
                              sets=("cytoband", "blacklist"), blacklist=str(bed), overwrite=True)

    def nothing_done():
        assert fetched == []        # before the other sets are downloaded
        assert record["saved"] == []
        assert record["removed"] == []
        assert not (groot / "tracks" / ".misha_install.json").exists()

    for lines in ([bl[0], "chr2\tten\t50"], ["chr1\t100\t200", "chr2 10 50"], ["chrom\tstart\tend", "chr1\tx\ty"],
                  ["chr1\t100\tabc"]):
        bed.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="Line [0-9]+ of the blacklist .* is not a BED line"):
            install()
        nothing_done()
    bed.write_text("# only a comment\n")
    with pytest.raises(ValueError, match="has no intervals"):
        install()
    nothing_done()

    # the line named: a first line is a header only when the next line is a BED line; a negative
    # start, an end before the start or a coordinate that is not finite is not a BED line
    for lines, no in [
        (["chr1 100 200", "chr2 10 50"], 1),
        (["# a comment", "chrom\tstart\tend"], 2),
        (["chrom\tstart\tend", "chr1 100 200"], 1),
        (["chr1\t-5\t200", bl[1]], 1),
        (["chrom\tstart\tend", bl[0], "chr2\t-1\t50"], 3),
        ([bl[0], "chr1\t20\t10"], 2),
        (["chr1\t5\t-10", bl[1]], 1),
        ([bl[0], "chr1\tInf\tInf"], 2),
        ([bl[0], "chr1\t10\tInf"], 2),
        ([bl[0], "chr1\t-Inf\t10"], 2),
    ]:
        bed.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match=f"Line {no} of the blacklist .* is not a BED line"):
            install()
        nothing_done()
