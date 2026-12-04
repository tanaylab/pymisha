"""Tests for the ``ucsc`` (UCSC Golden Path) sequence backend of ``gdb_build_genome``.

The download is mocked: ``pymisha.db_create._download_file`` is replaced by a
stub that records the URL and writes a tiny gzipped FASTA. The one real-network
test only sends a HEAD request and is marked ``network``.
"""

from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path

import pytest

import pymisha.db_create as db_create_mod
from pymisha.genome import gdb_build_genome
from pymisha.genome._build_seq import _build_seq
from pymisha.genome._ucsc import _ucsc_fasta_url
from pymisha.genome.registry import _resolve_genome

# Unplaced/random contigs are kept as-is, as R misha does.
TINY_FASTA = (
    ">chr1\nACGTACGTACGTNNNN\n"
    ">chr2\nTTTTAAAA\n"
    ">chr1_KI270706v1_random\nGGCC\n"
)
TINY_SIZES = {"chr1": 16, "chr2": 8, "chr1_KI270706v1_random": 4}


def _fake_download(calls: list):
    def fake(url, dst_path):
        calls.append({"url": url, "dst": Path(dst_path)})
        Path(dst_path).write_bytes(gzip.compress(TINY_FASTA.encode()))

    return fake


def _read_sizes(groot: Path) -> dict[str, int]:
    out = {}
    for line in (groot / "chrom_sizes.txt").read_text().splitlines():
        name, size = line.split("\t")
        out[name] = int(size)
    return out


@pytest.mark.parametrize(
    "assembly",
    ["hg19", "hg38", "mm9", "mm10", "mm39", "rn6", "rn7", "dm6", "ce11", "sacCer3", "danRer11"],
)
def test_ucsc_fasta_url_layout(assembly):
    assert _ucsc_fasta_url(assembly) == (
        f"https://hgdownload.soe.ucsc.edu/goldenPath/{assembly}/bigZips/{assembly}.fa.gz"
    )


def test_bundled_registry_ucsc_entries_dispatch(tmp_path, monkeypatch):
    """Every bundled ucsc recipe resolves and reaches the ucsc backend."""
    calls: list = []
    monkeypatch.setattr(db_create_mod, "_download_file", _fake_download(calls))
    for i, name in enumerate(["hg38", "mm10", "sacCer3"]):
        recipe = _resolve_genome(name, None)
        assert recipe["source"] == "ucsc"
        _build_seq(recipe, tmp_path / f"g{i}", verbose=False)
    assert [c["url"] for c in calls] == [
        _ucsc_fasta_url("hg38"), _ucsc_fasta_url("mm10"), _ucsc_fasta_url("sacCer3"),
    ]


def test_build_seq_ucsc_builds_indexed_groot(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(db_create_mod, "_download_file", _fake_download(calls))
    groot = tmp_path / "hg38"

    _build_seq({"source": "ucsc", "assembly": "hg38"}, groot, verbose=False)

    assert len(calls) == 1
    assert calls[0]["url"] == (
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"
    )
    assert calls[0]["dst"].name == "hg38.fa.gz"
    # The temporary download is removed once the groot is built.
    assert not calls[0]["dst"].exists()
    assert not calls[0]["dst"].parent.exists()
    # All contigs kept, under their UCSC names (no filtering, no renaming).
    assert _read_sizes(groot) == TINY_SIZES
    assert (groot / "seq" / "genome.seq").exists()
    assert (groot / "seq" / "genome.idx").exists()


def test_build_seq_ucsc_per_chromosome_format(tmp_path, monkeypatch):
    monkeypatch.setattr(db_create_mod, "_download_file", _fake_download([]))
    groot = tmp_path / "g"

    _build_seq(
        {"source": "ucsc", "assembly": "hg38"}, groot,
        format="per-chromosome", verbose=False,
    )

    assert _read_sizes(groot) == TINY_SIZES
    assert not (groot / "seq" / "genome.seq").exists()
    assert (groot / "seq" / "chr1.seq").exists()


def test_build_seq_ucsc_download_error_leaves_no_groot(tmp_path, monkeypatch):
    def boom(url, dst_path):
        raise OSError("HTTP Error 404: Not Found")

    monkeypatch.setattr(db_create_mod, "_download_file", boom)
    groot = tmp_path / "g"

    with pytest.raises(OSError, match="404"):
        _build_seq({"source": "ucsc", "assembly": "noSuchAsm1"}, groot, verbose=False)
    assert not groot.exists()


def test_gdb_build_genome_hg38_uses_ucsc_backend(tmp_path, monkeypatch):
    """``gdb_build_genome("hg38")`` resolves the bundled recipe and builds."""
    calls: list = []
    monkeypatch.setattr(db_create_mod, "_download_file", _fake_download(calls))
    inits: list = []
    monkeypatch.setattr("pymisha.db.gdb_init", lambda path, *a, **kw: inits.append(path))
    groot = tmp_path / "hg38"

    gdb_build_genome("hg38", path=str(groot), verbose=False)

    assert [c["url"] for c in calls] == [_ucsc_fasta_url("hg38")]
    assert inits == [str(groot)]
    assert _read_sizes(groot) == TINY_SIZES


@pytest.mark.network
def test_ucsc_hg38_fasta_url_exists():
    """HEAD the real hg38 FASTA URL (no download). Run with ``-m network``."""
    req = urllib.request.Request(_ucsc_fasta_url("hg38"), method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200
        assert int(resp.headers["Content-Length"]) > 500_000_000


def test_build_seq_ucsc_rejects_existing_target_before_download(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(db_create_mod, "_download_file", _fake_download(calls))
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        _build_seq({"source": "ucsc", "assembly": "hg38"}, dest)
    assert calls == []
