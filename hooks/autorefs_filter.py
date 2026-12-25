"""MkDocs hook that suppresses a false-positive warning in strict mode: griffe's about ``**kwargs``
parameters documented in NumPy-style docstrings but not present as explicit function signature
arguments.
"""

from __future__ import annotations

import logging


class _StrictModeFilter(logging.Filter):
    """Drop known false-positive warnings that break --strict builds."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if "does not appear in the function signature" in msg:
            return False
        return True


_filter = _StrictModeFilter()


def on_startup(**kwargs):  # noqa: ARG001
    for name in [
        "mkdocs.plugins.griffe",
        "mkdocs.plugins",
        "mkdocs",
        "griffe",
    ]:
        logging.getLogger(name).addFilter(_filter)
