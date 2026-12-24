"""gagent_guides_path: the agent guides are found, and are the repository's single copy."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import pymisha as pm

GUIDES = ["pymisha-core.md", "pymisha-advanced.md", "pymisha-anti-patterns.md",
          "skills/importing-tracks/SKILL.md"]


def test_gagent_guides_path_has_the_guides():
    path = Path(pm.gagent_guides_path())
    assert path.is_dir()
    for guide in GUIDES:
        assert (path / guide).is_file(), guide


def test_gagent_guides_path_is_the_repo_copy():
    repo_guides = Path(__file__).resolve().parents[1] / "agent-guides"
    if not repo_guides.is_dir():
        pytest.skip("not a repository checkout (the sdist carries only pymisha/agent_guides)")
    assert Path(pm.gagent_guides_path()).resolve() == repo_guides.resolve()


# ---------------------------------------------------------------------------------------------
# The 2D recipes of pymisha-advanced.md (sections 2 and 3), run as written on a database with
# contacts of known domains: they run, and they compute what they say.

_BORDERS = {"chr1": [0, 160_000, 300_000, 400_000, 500_000], "chr2": [0, 120_000, 200_000, 300_000]}


def _guide_blocks(first: str, last: str) -> list[str]:
    text = (Path(pm.gagent_guides_path()) / "pymisha-advanced.md").read_text()
    text = text[text.index(first):text.index(last)]
    blocks = []
    while "```python\n" in text:
        text = text[text.index("```python\n") + len("```python\n"):]
        blocks.append(text[:text.index("```\n")])
        text = text[text.index("```\n") + 4:]
    return blocks


@pytest.fixture(scope="module")
def hic_db(tmp_path_factory):
    """A copy of the test database with a contacts track whose cis contacts stay within the
    domains of _BORDERS (but for one in five), decaying with distance, and sets of sites."""
    import shutil

    import numpy as np
    import pandas as pd
    from _dbpath import TESTDB_ROOT

    from pymisha import _shared

    base = tmp_path_factory.mktemp("guide2d")
    root = base / "db"
    shutil.copytree(TESTDB_ROOT, root, ignore=shutil.ignore_patterns(".db.cache*", ".trash.*"))
    rng = np.random.default_rng(60427)
    rows = []
    for chrom, b in _BORDERS.items():
        n = 150_000 if chrom == "chr1" else 90_000
        x = rng.integers(0, b[-1], n)
        y = x + np.exp(rng.uniform(np.log(200), np.log(150_000), n)).astype(int)
        keep = y < b[-1]
        x, y = x[keep], y[keep]
        same = np.searchsorted(b, x, side="right") == np.searchsorted(b, y, side="right")
        keep = same | (rng.uniform(size=len(x)) < 0.2)
        rows.append(pd.DataFrame({"chrom1": chrom, "start1": x[keep], "end1": x[keep] + 1,
                                  "chrom2": chrom, "start2": y[keep], "end2": y[keep] + 1, "obs": 1}))
    contacts = base / "contacts.tsv"
    pd.concat(rows).to_csv(contacts, sep="\t", index=False)

    prev = _shared._GROOT
    pm.gdb_init(str(root))
    prev_progress = pm.CONFIG.get("progress")
    pm.CONFIG["progress"] = False
    pm.gtrack_2d_import_contacts("hic.es.obs", "contacts", str(contacts))
    pm.gtrack_2d_import_contacts("hic.es.score", "contacts", str(contacts))
    for rep in ("hic.es.rep1", "hic.es.rep2"):
        pm.gtrack_2d_import_contacts(rep, "contacts", str(contacts))

    def sites(n, width):
        out = []
        for chrom, size in (("chr1", 500_000), ("chr2", 300_000)):
            s = np.sort(rng.choice(np.arange(5_000, size - 5_000, 5_000), n, replace=False))
            out.append(pd.DataFrame({"chrom": chrom, "start": s, "end": s + width, "strand": 1}))
        return pd.concat(out, ignore_index=True)

    (root / "tracks" / "intervs").mkdir()
    pm.gintervals_save(sites(12, 300), "intervs.ctcf_peaks")
    pm.gintervals_save(sites(10, 1), "intervs.global.tss")
    yield root
    pm.CONFIG["progress"] = prev_progress
    pm.gvtrack_clear()
    if prev is not None:
        pm.gdb_init(prev)


def test_advanced_2d_pileup_recipes_run_and_count_the_contacts(hic_db, tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.chdir(tmp_path)     # the banded export writes to run/contacts

    ns = {"pm": pm, "np": np}
    for block in _guide_blocks("## 2. 2D contact pile-ups", "## 3. Insulation"):
        if "/path/to/" in block:   # a file of the reader's
            continue
        if "rects_with_value" in block:
            ns["rects"] = ns["pair_mat"]
        exec(block, ns)
    sites, pair_mat = ns["sites"], ns["pair_mat"]
    n = len(sites)
    # every pair of cis sites (12 + 12 sites: 66 pairs on each chromosome), each a contact count
    assert len(pair_mat) == 2 * 66 == n * (n // 2 - 1) // 2
    assert (pair_mat["obs"] >= 0).all() and pair_mat["obs"].sum() > 0
    assert (pair_mat["start1"] > pair_mat["start2"]).all()
    grid = ns["grid"]
    assert ns["mat"].shape == (len(grid) - 1, len(grid) - 1)
    assert pm.gtrack_exists("hic.derived")
    # the matrices: a region on the diagonal is symmetric, and a window's cells add up to its contacts
    m, stack, it = ns["m"], ns["stack"], ns["it"]
    assert m.shape == (40, 40) and (m == m.T).all() and m.sum() > 0
    assert stack.shape == (len(it), 10, 10)
    np.testing.assert_array_equal(stack.sum(axis=(1, 2)), [
        pm.gextract("obs", it.iloc[[i]], iterator=it.iloc[[i]])["obs"].iloc[0] for i in range(len(it))])
    # the banded export: a[i, d] is the count of the cell of bins i and i + d
    a = ns["a"]
    assert a.shape == (-(-500_000 // 2048), 512)
    cell = pm.gintervals_2d("chr1", 10 * 2048, 11 * 2048, "chr1", 13 * 2048, 14 * 2048)
    assert a[10, 3] == pm.gextract("obs", cell, iterator=cell)["obs"].iloc[0] > 0


def test_advanced_insulation_recipes_find_the_domain_borders(hic_db):
    import numpy as np

    ns = {"pm": pm, "np": np}
    for block in _guide_blocks("## 3. Insulation", "## 4. Sequence"):
        exec(block, ns)
    ins = pm.gextract(["hic.es.ins_100k", "hic.es.pool_ins_100k"], pm.gintervals_all(), iterator=1000,
                      colnames=["ins", "pool"])
    threshold = ns["threshold"]
    prof, res = ns["prof"], ns["res"]
    assert len(prof) == 25 + 15 + 10 and prof["di"].between(-1, 1).all()
    for chrom, b in _BORDERS.items():
        c = ins[ins["chrom"] == chrom].set_index("start")["ins"]
        p = prof[prof["chrom"] == chrom].set_index("start")["di"]
        for border in b[1:-1]:
            # the least insulated bin within 50 kb of a border is at the border, and the contacts of
            # the bin before it lean upstream, those of the bin after it downstream
            assert abs(c.loc[border - 50_000:border + 50_000].idxmin() - border) <= 3000, (chrom, border)
            assert p.loc[border - res] < 0 < p.loc[border], (chrom, border)
    # one border per valley: the minima below the threshold, at borders of the domains or, as the
    # guide says, at the ends of a chromosome
    borders = ns["borders"]
    called = {min(b, key=lambda at: abs(at - r.start)) for r in borders.itertuples() for b in [_BORDERS[r.chrom]]
              if min(abs(at - r.start) for at in b) <= 3000}
    assert called & {160_000, 300_000, 400_000, 120_000, 200_000}
    for r in borders.itertuples():
        assert any(abs(r.start - s) <= 3000 for s in _BORDERS[r.chrom]), (r.chrom, r.start)
    # the valleys and the domains share out the genome, the borders in the valleys
    valleys, domains = ns["valleys"], ns["domains"]
    assert pm.gintervals_intersect(valleys, domains) is None
    assert pm.gintervals_covered_bp(pm.gintervals_union(valleys, domains)) == pm.gintervals_all()["end"].sum()
    assert pm.gintervals_covered_bp(pm.gintervals_intersect(borders, valleys)) == pm.gintervals_covered_bp(borders)
    assert (ins["ins"] < threshold).sum() * 1000 == pm.gintervals_covered_bp(valleys)
    # two replicates with the contacts of one track: the same bins hold values, twice the counts
    np.testing.assert_array_equal(ins["ins"].isna(), ins["pool"].isna())
    assert (ins["pool"].dropna() >= ins["ins"].dropna()).all()
    for scale in (50, 100, 200, 500):
        assert pm.gtrack_exists(f"hic.es.ins_{scale}k")
    assert pm.gtrack_info("hic.es.di_100k")["bin_size"] == res


def test_schic_pooling_recipe_adds_up_the_cells(hic_db, tmp_path):
    """importing-tracks SKILL.md, scHi-C pooling: the pooled track holds each contact once, with
    the sum of the cells' counts (both orientations, as the cells hold them)."""
    import numpy as np
    import pandas as pd

    text = (Path(pm.gagent_guides_path()) / "skills" / "importing-tracks" / "SKILL.md").read_text()
    text = text[text.index("## scHi-C: pool"):]
    block = text[text.index("```python\n") + len("```python\n"):]
    block = block[:block.index("```\n")]
    contacts = pd.DataFrame({"chrom1": ["chr1", "chr1", "chr1", "chr1"], "start1": [1000, 5000, 7000, 1000],
                             "end1": [1001, 5001, 7001, 1001], "chrom2": ["chr1", "chr2", "chr1", "chr1"],
                             "start2": [9000, 3000, 7000, 9000], "end2": [9001, 3001, 7001, 9001], "obs": 1})
    cells = []
    for i, rows in enumerate(([0, 1, 2], [3, 1])):
        f = tmp_path / f"cell{i}.tsv"
        contacts.iloc[rows].to_csv(f, sep="\t", index=False)
        pm.gtrack_2d_import_contacts(f"cell{i}", "one cell", str(f))
        cells.append(f"cell{i}")
    # run as a script, with the default start method of macOS: the recipe has to ask for the forked
    # workers it needs (one that does not hangs here, and fails on Linux from Python 3.14)
    script = tmp_path / "recipe.py"
    script.write_text(
        "import multiprocessing\nimport sys\nimport pandas as pd\nimport pymisha as pm\n"
        "multiprocessing.set_start_method('spawn')\n"
        f"pm.gdb_init(sys.argv[1])\ncells = {cells!r}\npool_track = 'pool'\n" + block)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        filter(None, [str(Path(pm.__file__).resolve().parents[1]), os.environ.get("PYTHONPATH")]))}
    res = subprocess.run([sys.executable, str(script), str(hic_db)], env=env, capture_output=True, text=True,
                         timeout=120)
    assert res.returncode == 0, res.stderr
    pm.gdb_reload()
    scope = pm.gintervals_2d_all()
    pooled = pm.gextract("pool", intervals=scope).set_index(["chrom1", "start1", "chrom2", "start2"])["pool"]
    total = pd.concat([pm.gextract(c, intervals=scope).set_index(["chrom1", "start1", "chrom2", "start2"])[c]
                       for c in cells], axis=1).sum(axis=1)
    assert len(pooled) == len(total) == 5
    np.testing.assert_array_equal(pooled.sort_index().to_numpy(), total.sort_index().to_numpy())
    assert pooled.loc[("chr1", 1000, "chr1", 9000)] == 2 and pooled.loc[("chr1", 7000, "chr1", 7000)] == 1
