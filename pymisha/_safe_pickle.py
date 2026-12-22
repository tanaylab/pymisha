"""Restricted pickle loading helpers."""

from __future__ import annotations

import functools
import importlib
import io
import pickle

_ALLOWED_GLOBALS = {
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "tuple"),
    ("builtins", "str"),
    ("builtins", "bytes"),
    ("builtins", "bytearray"),
    ("builtins", "int"),
    ("builtins", "float"),
    ("builtins", "bool"),
    ("builtins", "complex"),
    ("builtins", "slice"),
    ("builtins", "range"),
    ("numpy", "dtype"),
}

# An array pickles as a call of numpy's _frombuffer, named by the module that holds it:
# numpy._core.numeric under numpy 2, numpy.core.numeric under numpy 1.x. Either name loads as
# the installed numpy's function, so that a pickle written under one is read under the other
# (numpy 2 reaches the old name only through a deprecated module, numpy 1.x not the new one).
_NUMPY_FROMBUFFER = {
    ("numpy._core.numeric", "_frombuffer"),
    ("numpy.core.numeric", "_frombuffer"),
}


@functools.cache
def _numpy_frombuffer():
    try:
        return importlib.import_module("numpy._core.numeric")._frombuffer
    except ImportError:  # numpy 1.x
        return importlib.import_module("numpy.core.numeric")._frombuffer


class _RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, file_obj, allowed_globals):
        super().__init__(file_obj)
        self._allowed_globals = allowed_globals

    def find_class(self, module, name):
        if (module, name) in _NUMPY_FROMBUFFER:
            return _numpy_frombuffer()
        if (module, name) in self._allowed_globals:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Disallowed pickle global '{module}.{name}'"
        )


def restricted_load(file_obj, extra_allowed_globals=None):
    allowed = set(_ALLOWED_GLOBALS)
    if extra_allowed_globals:
        allowed.update(extra_allowed_globals)
    return _RestrictedUnpickler(file_obj, allowed).load()


def restricted_loads(data, extra_allowed_globals=None):
    return restricted_load(io.BytesIO(data), extra_allowed_globals=extra_allowed_globals)
