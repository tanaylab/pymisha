"""Text imports of valid UTF-8 files take no per-field path, the BED and tabular track parsers
hold one copy of the file text, and a chain source name that is not UTF-8 is not saved."""
import inspect
import os
import random
import shutil

import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared, tracks

SEED = 60427


@pytest.fixture
def db_copy(tmp_path):
    dst = tmp_path / "db"
    shutil.copytree(TESTDB_ROOT, dst, symlinks=True)
    for f in dst.rglob(".db.cache*"):
        f.unlink()
    pm.gdb_init(str(dst))
    yield dst
    pm.gdb_init(str(TESTDB_ROOT))


def _fields_per_field(line, sep, chrom_cols, errors="backslashreplace"):
    return [_shared._import_chrom(f) if i in chrom_cols else _shared._import_text(f, errors)
            for i, f in enumerate(line.split(sep))]


def test_import_fields_same_as_per_field():
    rng = random.Random(SEED)
    parts = [b"chr1", b"chr\xc3\xa9", b"n\xe9", b"\xc3\x9f", b"12", b"x\xff\xfey", b"a b", b"\xe2\x82\xac"]
    for _ in range(2000):
        raw = b"\t".join(rng.choice(parts) for _ in range(rng.randint(1, 6)))
        line = raw.decode("utf-8", "surrogateescape")
        for sep in ("\t", None):
            for cols in ((0,), (1, 2), ()):
                for errors in ("backslashreplace", "replace"):
                    assert _shared._import_fields(line, sep, cols, errors) == \
                        _fields_per_field(line, sep, cols, errors), (raw, sep, cols, errors)


def test_import_batches(tmp_path):
    p = tmp_path / "x.txt"
    good = b"chr1\t0\t10\tn\xc3\xa9\n" * 100000
    p.write_bytes(good + b"chr\xe9\t0\t10\tn\n" + good)
    with open(p, encoding="utf-8", errors="surrogateescape") as fh:
        batches = list(_shared._import_batches(fh))
    with open(p, encoding="utf-8", errors="surrogateescape") as fh:
        assert [line for lines, _ in batches for line in lines] == list(fh)
    assert len(batches) > 2
    for lines, utf8 in batches:
        assert utf8 == all(_shared._import_fields(line, "\t", (0,)) == line.split("\t") for line in lines)
    assert [utf8 for _, utf8 in batches].count(False) == 1


def test_import_chrom_lines_valid_utf8_returned_as_is():
    data = b"chr\xc3\xa9\t0\t10\tA\xc3\xa9A\n" * 3
    assert _shared._import_chrom_lines(data) is data
    # a character cut by the 1 MB slices of the check
    pad = b"chr1\t0\t10\t" + b"A" * ((1 << 20) - 10) + b"\n"
    data = pad[:-2] + b"\xc3\xa9\n" + b"chr\xe9\t0\t10\tB\n"
    assert len(pad[:-2]) == (1 << 20) - 1
    assert _shared._import_chrom_lines(data) == pad[:-2] + b"\xc3\xa9\nchr\\xe9 \t0\t10\tB\n"
    data = pad[:-2] + b"\xc3\xa9\n"
    assert _shared._import_chrom_lines(data) is data
    # a non-UTF-8 byte outside the chromosome column leaves the lines unchanged
    assert _shared._import_chrom_lines(b"chr1\t0\t10\tA\xe9\n") == b"chr1\t0\t10\tA\xe9\n"


@pytest.mark.parametrize("parser", ["bed", "tabular"])
@pytest.mark.parametrize("name", [b"n", b"n\xc3\xa9", b"n\xe9"])
def test_track_parsers_hold_one_copy_of_the_text(db_copy, tmp_path, monkeypatch, parser, name):
    if parser == "bed":
        rows = b"".join(b"chr1\t%d\t%d\t" % (i * 10, i * 10 + 10) + name + b"\t1\n" for i in range(200))
        path = tmp_path / "x.bed"
        path.write_bytes(rows)
    else:
        rows = b"".join(b"chr1\t%d\t%d\t1\n" % (i * 10, i * 10 + 10) for i in range(200))
        path = tmp_path / "x.tsv"
        path.write_bytes(b"chrom\tstart\tend\t" + name + b"\n" + rows)
    big = len(rows) // 2
    held = []
    real = tracks.pd.read_csv

    def read_csv(*args, **kwargs):
        for frame in inspect.stack()[1:4]:
            held.extend(k for k, v in frame.frame.f_locals.items() if isinstance(v, str) and len(v) > big)
        return real(*args, **kwargs)

    monkeypatch.setattr(tracks.pd, "read_csv", read_csv)
    if parser == "bed":
        df = tracks._parse_bed_fast_tab(tracks._filter_track_lines(str(path), ("#", "track", "browser")))
    else:
        df = tracks._parse_tabular_track(str(path))
    assert len(df) == 200
    assert held == []


def test_chain_source_name_not_utf8_is_not_saved(db_copy, tmp_path, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    p = tmp_path / "x.chain"
    p.write_bytes(b"chain 1 chr1 500000 + 0 10 chr2 300000 + 0 10 1\n10\n\n"
                  b"chain 1 chr\xe9 1000 + 0 10 chr1 500000 + 100 110 2\n10\n\n")
    for env in ("0", "1"):
        monkeypatch.setenv("PYMISHA_FORCE_PY_CHAIN_PARSER", env)
        ch = pm.gintervals_load_chain(str(p))
        with pytest.raises(ValueError, match="not UTF-8"):
            pm.gintervals_save(ch, "s_chain")
        assert not pm.gintervals_exists("s_chain")
        assert not os.path.exists(db_copy / "tracks" / "s_chain.interv")
        # without that row the chain is saved as before
        pm.gintervals_save(ch[ch["chromsrc"] == "chr1"], "s_chain")
        assert list(pm.gintervals_load("s_chain")["chromsrc"]) == ["chr1"]
        pm.gintervals_rm("s_chain", force=True)
