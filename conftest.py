"""Doctests run without progress bars: a bar printed by a slow call is unexpected doctest output."""

import pytest
from _pytest.doctest import DoctestItem


@pytest.fixture(autouse=True)
def _doctest_no_progress(request, monkeypatch):
    if isinstance(request.node, DoctestItem):
        import pymisha

        monkeypatch.setitem(pymisha.CONFIG, "progress", False)
