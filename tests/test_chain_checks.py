"""Chain files whose blocks do not fit their header, and policies given with a pre-loaded
chain, are refused as R misha refuses them."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm


@pytest.fixture(autouse=True)
def _ensure_db(_init_db):
    pass


@pytest.fixture(params=["cpp", "python"])
def load(request, monkeypatch, tmp_path):
    """gintervals_load_chain of a text, by each parser."""
    if request.param == "python":
        monkeypatch.setenv("PYMISHA_FORCE_PY_CHAIN_PARSER", "1")

    def _load(text, **kwargs):
        p = tmp_path / "c.chain"
        p.write_text(text)
        return pm.gintervals_load_chain(str(p), **kwargs)

    return _load


# source chr25 0-250, target chr1 1000-1300
HEAD = "chain 100 chr25 10000 + 0 250 {tgt} 500000 + 1000 1300 7\n"
CHR1 = HEAD.format(tgt="chr1")
GOOD = "100 50 100\n100\n"
SECOND = "\nchain 500 chr25 10000 + 5000 5100 chr1 500000 + 9000 9100 8\n100\n"

BAD = {
    "short": ("100 50 100\n90\n", 3, "reference chain was not fully mapped"),
    "short target": ("100 50 90\n100\n", 3, "query chain was not fully mapped"),
    "long source": ("100 60 100\n100\n", 3, "block exceeds chain size of the reference genome"),
    "long target": ("100 50 110\n100\n", 3, "block exceeds chain size of the query genome"),
    "one block too many": ("100 50 100\n100\n10\n", 4, "block exceeds chain size of the reference genome"),
    "no last block": ("100 50 100\n" + SECOND, 4,
                      "new chain is defined before the previous one finished to map reference sequence"),
}


@pytest.mark.parametrize("case", BAD)
def test_blocks_must_fill_the_header(load, case):
    blocks, line, msg = BAD[case]
    with pytest.raises(ValueError, match=f"line {line}: {msg}"):
        load(CHR1 + blocks)
    # a chain on a chromosome the database lacks is skipped, unchecked
    assert load(HEAD.format(tgt="chrUn_1") + blocks + ("" if case == "no last block" else SECOND))[
        "chain_id"].tolist() == [8]


@pytest.mark.parametrize("case", BAD)
def test_a_chain_below_min_score_is_checked_when_another_follows(load, case):
    text = CHR1 + BAD[case][0]
    if case == "no last block":
        text = text.removesuffix(SECOND)
    assert len(load(text, min_score=200)) == 0
    with pytest.raises(ValueError, match="new chain is defined before the previous one finished"):
        load(text + SECOND, min_score=200)
    with pytest.raises(ValueError, match="query chrom size"):   # its header too
        load(CHR1.replace("500000", "400000") + GOOD, min_score=200)


def test_good_chains_load(load):
    res = load(CHR1 + GOOD + SECOND)
    assert res[["start", "end", "startsrc", "endsrc", "chain_id"]].values.tolist() == [
        [1000, 1100, 0, 100, 7], [1200, 1300, 150, 250, 7], [9000, 9100, 5000, 5100, 8]]
    assert load(CHR1 + GOOD + SECOND, min_score=200)["chain_id"].tolist() == [8]
    # the strand codes are 1 and -1
    rev = load(CHR1.replace("500000 +", "500000 -") + GOOD)
    assert set(res["strand"]) == {1} and set(rev["strand"]) == {-1} and set(rev["strandsrc"]) == {1}


SRC = pd.DataFrame({"chrom": ["chr25", "chr25"], "start": [0, 160], "end": [50, 200]})
GIVEN = [{"tgt_overlap_policy": "keep"}, {"tgt_overlap_policy": "auto"}, {"src_overlap_policy": "error"},
         {"min_score": 10}]


@pytest.fixture
def chain(tmp_path):
    p = tmp_path / "ok.chain"
    p.write_text(CHR1 + GOOD)
    return pm.gintervals_load_chain(str(p))


@pytest.mark.parametrize("given", GIVEN)
def test_a_preloaded_chain_takes_no_policies(chain, given, tmp_path):
    msg = "When using a pre-loaded chain, overlap policies cannot be specified"
    with pytest.raises(ValueError, match=msg):
        pm.gintervals_liftover(SRC, chain, **given)
    with pytest.raises(ValueError, match=msg):
        pm.gtrack_liftover("lifted_never", "", str(tmp_path), chain, **given)
    # intervalID is the 1-based row
    assert pm.gintervals_liftover(SRC, chain)["intervalID"].tolist() == [1, 2]


@pytest.mark.parametrize("given", GIVEN)
def test_a_chain_without_policies_takes_them(chain, given):
    chain.attrs = {}
    assert len(pm.gintervals_liftover(SRC, chain, **given)) == 2


# --- the source track of gtrack_liftover --------------------------------------------------------

@pytest.mark.parametrize("pure_python", [False, True])
def test_track_liftover_refuses_a_missing_directory(chain, tmp_path, pure_python):
    with pytest.raises(ValueError, match="Source track directory does not exist: .*nothere"):
        pm.gtrack_liftover("lifted_never", "", str(tmp_path / "nothere.track"), chain, _force_pure_python=pure_python)
    assert not pm.gtrack_exists("lifted_never")


@pytest.mark.parametrize("pure_python", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
def test_track_liftover_refuses_an_array_track(chain, tmp_path, pure_python, indexed):
    """R's error; the lifted track was an empty sparse one."""
    root = pm.gdb_info()["path"]
    src = tmp_path / "src"
    (src / "tracks").mkdir(parents=True)
    (src / "seq").mkdir()
    (src / "seq" / "chr25.seq").write_bytes(b"A" * 10000)
    (src / "chrom_sizes.txt").write_text("chr25\t10000\n")
    pm.gdb_init(str(src))
    try:
        pm.gtrack_array_create("arr", "", pm.gintervals("chr25", 0, 10), np.array([[1.0, 2.0]]), ["a", "b"])
        if indexed:
            pm.gtrack_convert_to_indexed("arr")
        assert (src / "tracks" / "arr.track" / "track.idx").exists() == indexed
    finally:
        pm.gdb_init(root)
    with pytest.raises(ValueError, match="Source track type array is currently not supported in liftover"):
        pm.gtrack_liftover("lifted_never", "", str(src / "tracks" / "arr.track"), chain,
                           _force_pure_python=pure_python)
    assert not pm.gtrack_exists("lifted_never")
