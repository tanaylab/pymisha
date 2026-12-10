"""gdb_init_genome: open a database by genome name, with misha.ext's configuration lookup."""
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha.genome import registry


@pytest.fixture
def env(tmp_path, monkeypatch):
    """An empty home and working directory, no environment variables, gdb_init recorded."""
    home, cwd = tmp_path / "home", tmp_path / "cwd"
    home.mkdir()
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(cwd)
    monkeypatch.delenv("MISHA_GENOMES", raising=False)
    monkeypatch.delenv("PYMISHA_GENOME_REGISTRY", raising=False)
    opened = []
    monkeypatch.setattr("pymisha.db.gdb_init", lambda path, *a, **kw: opened.append(path))
    return home, cwd, opened


def _yaml(path, **genomes):
    path.write_text("genome:\n" + "".join(f"  {k}: {v}\n" for k, v in genomes.items()))
    return str(path)


def test_lookup_order_follows_misha_ext(env, tmp_path, monkeypatch):
    home, cwd, opened = env
    monkeypatch.setenv("MISHA_GENOMES", _yaml(tmp_path / "lab.yaml", hg38="/env/hg38"))
    pm.gdb_init_genome("hg38")
    _yaml(home / ".misha.yaml", hg38="/home/hg38")
    pm.gdb_init_genome("hg38")
    _yaml(cwd / ".misha.yaml", hg38="/cwd/hg38")
    pm.gdb_init_genome("hg38")
    pm.gdb_init_genome("hg38", params_yaml=_yaml(tmp_path / "mine.yaml", hg38="/arg/hg38"))
    assert opened == ["/env/hg38", "/home/hg38", "/cwd/hg38", "/arg/hg38"]


def test_unknown_name_lists_the_known_names(env):
    home, _, opened = env
    _yaml(home / ".misha.yaml", mm10="/db/mm10", hg38="/db/hg38")
    with pytest.raises(KeyError, match=r"'hg19'.*\.misha\.yaml.*known genomes: hg38, mm10"):
        pm.gdb_init_genome("hg19")
    assert opened == []


def test_no_configuration(env):
    # the bundled registry has hg38 as a download recipe, not as a path
    with pytest.raises(KeyError, match="known genomes: none"):
        pm.gdb_init_genome("hg38")
    with pytest.raises(FileNotFoundError):
        pm.gdb_init_genome("hg38", params_yaml="/no/such/file.yaml")


def test_registry_local_entries_fill_in(env, tmp_path, monkeypatch):
    home, _, opened = env
    _yaml(home / ".misha.yaml", mm10="/db/mm10")
    reg = tmp_path / "registry.yaml"
    reg.write_text("genome:\n  mm10: /reg/mm10\n  rabbit: /reg/rabbit\n"
                   "  pig: {source: local, path: /reg/pig}\n")
    monkeypatch.setenv("PYMISHA_GENOME_REGISTRY", str(reg))
    for name in ("mm10", "rabbit", "pig"):
        pm.gdb_init_genome(name)
    assert opened == ["/db/mm10", "/reg/rabbit", "/reg/pig"]


def test_opens_the_database(tmp_path):
    try:
        pm.gdb_init_genome("test", params_yaml=_yaml(tmp_path / "g.yaml", test=TESTDB_ROOT))
        assert registry._genome_paths(str(tmp_path / "g.yaml"))[0]["test"] == str(TESTDB_ROOT)
        assert len(pm.gintervals_all()) > 0
    finally:
        pm.gdb_init(str(TESTDB_ROOT))
