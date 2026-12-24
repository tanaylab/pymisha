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
    ("numpy", "ndarray"),
}

# An array pickles as a call of numpy's _frombuffer, or of _reconstruct when it is not contiguous
# or holds objects, and a numpy number as a call of scalar. Each is named by the module that holds
# it: numpy._core.numeric under numpy 2, numpy.core.numeric under numpy 1.x. Either name loads as
# the installed numpy's function, so that a pickle written under one is read under the other
# (numpy 2 reaches the old name only through a deprecated module, numpy 1.x not the new one).
_NUMPY_FUNCTIONS = {
    (f"{core}.{module}", name): (module, name)
    for core in ("numpy._core", "numpy.core")
    for module, name in (("numeric", "_frombuffer"), ("multiarray", "_reconstruct"), ("multiarray", "scalar"))
}


@functools.cache
def _numpy_function(module, name):
    try:
        core = importlib.import_module(f"numpy._core.{module}")
    except ImportError:  # numpy 1.x
        core = importlib.import_module(f"numpy.core.{module}")
    return getattr(core, name)


class _RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, file_obj, allowed_globals):
        super().__init__(file_obj)
        self._allowed_globals = allowed_globals

    def find_class(self, module, name):
        if (module, name) in _NUMPY_FUNCTIONS:
            return _numpy_function(*_NUMPY_FUNCTIONS[module, name])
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
