import re
from pathlib import Path

import pymisha as pm


def test_version_of_a_checkout_is_that_of_its_pyproject():
    text = (Path(pm.__file__).resolve().parent.parent / "pyproject.toml").read_text()
    assert pm.__version__ == re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)
