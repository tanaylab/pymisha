"""The version of the package."""

from __future__ import annotations

import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _package_version() -> str:
    # In a source checkout the installed metadata may be that of another copy of the package
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    try:
        text = pyproject.read_text()
        if re.search(r'^name\s*=\s*"pymisha"', text, re.M):
            found = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
            if found:
                return found.group(1)
    except OSError:
        pass
    try:
        return version("pymisha")
    except PackageNotFoundError:
        return "0.0.0"


__version__ = _package_version()
