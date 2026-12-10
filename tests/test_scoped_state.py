"""gwith_config, gwith_vtracks and gwith_db: state set inside a with block is undone on exit."""
import pytest

import pymisha as pm


class _Boom(Exception):
    pass


def test_gwith_config_restores_values():
    old = pm.CONFIG["max_processes"], pm.CONFIG["multitasking"]
    with pm.gwith_config(max_processes=3, multitasking=False):
        assert pm.CONFIG["max_processes"] == 3
        assert pm.CONFIG["multitasking"] is False
    assert (pm.CONFIG["max_processes"], pm.CONFIG["multitasking"]) == old


def test_gwith_config_restores_on_error():
    old = pm.CONFIG["max_processes"]
    with pytest.raises(_Boom), pm.gwith_config(max_processes=old + 1):
        raise _Boom
    assert pm.CONFIG["max_processes"] == old


def test_gwith_config_unknown_key_changes_nothing():
    old = dict(pm.CONFIG)
    with pytest.raises(KeyError, match="max_proceses"), pm.gwith_config(multitasking=False, max_proceses=2):
        pass
    assert old == pm.CONFIG


def test_gwith_config_nested():
    old = pm.CONFIG["max_processes"]
    with pm.gwith_config(max_processes=5):
        with pm.gwith_config(max_processes=2):
            assert pm.CONFIG["max_processes"] == 2
        assert pm.CONFIG["max_processes"] == 5
    assert pm.CONFIG["max_processes"] == old


def test_gwith_config_affects_computation():
    iv = pm.gintervals("chr1", 0, 100000)
    want = pm.gextract("dense_track", iv)
    with pm.gwith_config(multitasking=False):
        got = pm.gextract("dense_track", iv)
    assert got.equals(want)


def test_gwith_vtracks_removes_created_and_restores_shadowed():
    pm.gvtrack_clear()
    pm.gvtrack_create("keep", "dense_track", func="avg")
    pm.gvtrack_create("shadowed", "dense_track", func="avg")
    with pm.gwith_vtracks():
        pm.gvtrack_create("tmp", "dense_track", func="max")
        pm.gvtrack_create("shadowed", "dense_track", func="min")
        pm.gvtrack_iterator("keep", sshift=-10, eshift=10)  # modifies the entry in place
        assert set(pm.gvtrack_ls()) == {"keep", "shadowed", "tmp"}
    assert set(pm.gvtrack_ls()) == {"keep", "shadowed"}
    assert pm.gvtrack_info("shadowed")["func"] == "avg"
    assert pm.gvtrack_info("keep").get("sshift", 0) == 0
    pm.gvtrack_clear()


def test_gwith_vtracks_restores_removed_and_on_error():
    pm.gvtrack_clear()
    pm.gvtrack_create("v", "dense_track", func="avg")
    with pytest.raises(_Boom), pm.gwith_vtracks():
        pm.gvtrack_rm("v")
        pm.gvtrack_create("tmp", "dense_track", func="max")
        raise _Boom
    assert pm.gvtrack_ls() == ["v"]
    pm.gvtrack_clear()


def test_gwith_vtracks_extract_inside():
    iv = pm.gintervals("chr1", 0, 10000)
    with pm.gwith_vtracks():
        pm.gvtrack_create("v_avg", "dense_track", func="avg")
        got = pm.gextract("v_avg", iv, iterator=1000)
    want = pm.gextract("dense_track", iv, iterator=1000)
    assert got["v_avg"].to_numpy() == pytest.approx(want["dense_track"].to_numpy(), nan_ok=True)
    assert "v_avg" not in pm.gvtrack_ls()


@pytest.fixture
def other_db(tmp_path):
    fasta = tmp_path / "g.fa"
    fasta.write_text(">c1\n" + "ACGT" * 250 + "\n")
    root = tmp_path / "db"
    pm.gdb_create(str(root), fasta=str(fasta))
    return str(root)


def test_gwith_db_switches_and_restores(other_db):
    outer = pm._shared._GROOT
    pm.gvtrack_clear()
    pm.gvtrack_create("outer_v", "dense_track", func="avg")
    with pm.gwith_db(other_db):
        assert list(pm.gintervals_all()["chrom"]) == ["c1"]
        assert pm.gvtrack_ls() == []
    assert outer == pm._shared._GROOT
    assert "chr1" in set(pm.gintervals_all()["chrom"])
    assert pm.gvtrack_ls() == ["outer_v"]
    pm.gvtrack_clear()


def test_gwith_db_restores_on_error(other_db):
    outer = pm._shared._GROOT
    with pytest.raises(_Boom), pm.gwith_db(other_db):
        raise _Boom
    assert outer == pm._shared._GROOT
    assert "chr1" in set(pm.gintervals_all()["chrom"])


def test_gwith_db_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError), pm.gwith_db(str(tmp_path / "nope")):
        pass
