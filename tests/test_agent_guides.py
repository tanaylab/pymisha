"""gagent_guides_path: the agent guides are found, and are the repository's single copy."""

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
