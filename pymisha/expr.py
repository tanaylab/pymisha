"""Expression parsing helpers."""

from __future__ import annotations

import ast
import inspect
import re
import sys
from collections.abc import Set as AbstractSet
from types import CodeType, FrameType
from typing import Any

from . import _shared
from ._log import get_logger
from ._shared import _pymisha

_logger = get_logger(__name__)

_BUILTIN_EXPR_NAMES: set[str] = {"np", "numpy", "CHROM", "START", "END", "True", "False", "None"}
_ALWAYS_ALLOWED_NAMES: set[str] = _BUILTIN_EXPR_NAMES | {"abs", "min", "max", "round", "float", "int", "bool"}

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_IDENTIFIER_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_TOKEN_RE = re.compile(
    r"""
    \s+|
    [A-Za-z_][A-Za-z0-9_.]*|
    \d+(?:\.\d*)?(?:[eE][+-]?\d+)?|
    \.\d+(?:[eE][+-]?\d+)?|
    ==|!=|<=|>=|//|\*\*|
    \S
    """,
    re.VERBOSE,
)


def _expr_safe_name(name: str) -> str:
    """Return a collision-proof identifier used in expression eval namespaces."""
    return "__pmv_" + name.encode("utf-8").hex()


def _register_expr_name(
    name: str,
    track_names: AbstractSet[str],
    vtrack_names: AbstractSet[str],
    used_tracks: set[str],
    used_vtracks: set[str],
    var_map: dict[str, str],
) -> str:
    safe = _expr_safe_name(name)
    if name in track_names:
        used_tracks.add(name)
    if name in vtrack_names:
        used_vtracks.add(name)
    var_map[safe] = name
    return safe


def _replace_identifier_token(
    token: str,
    track_names: AbstractSet[str],
    vtrack_names: AbstractSet[str],
    used_tracks: set[str],
    used_vtracks: set[str],
    var_map: dict[str, str],
) -> str | None:
    if token in track_names or token in vtrack_names:
        return _register_expr_name(
            token, track_names, vtrack_names, used_tracks, used_vtracks, var_map
        )

    # Tokenizer keeps dotted names together. If the full token is unknown,
    # resolve the longest known dotted prefix and preserve the suffix.
    if "." in token:
        parts = token.split(".")
        for i in range(len(parts) - 1, 0, -1):
            prefix = ".".join(parts[:i])
            if prefix in track_names or prefix in vtrack_names:
                safe = _register_expr_name(
                    prefix, track_names, vtrack_names, used_tracks, used_vtracks, var_map
                )
                return safe + token[len(prefix):]

    return None


def _find_vtracks_in_expr(expr: str) -> list[str]:
    """Find virtual track names used in an expression."""
    if not _shared._VTRACKS:
        return []
    known_vtracks = set(_shared._VTRACKS)
    matched = set()

    for token in set(_IDENTIFIER_TOKEN_RE.findall(expr)):
        if token in known_vtracks:
            matched.add(token)
            continue
        if "." in token:
            parts = token.split(".")
            for i in range(len(parts) - 1, 0, -1):
                prefix = ".".join(parts[:i])
                if prefix in known_vtracks:
                    matched.add(prefix)
                    break

    return [name for name in _shared._VTRACKS if name in matched]


def _expr_is_2d(exprs: str | list[str], iterator: Any = None) -> bool:
    """True if the iterator R would use for the expression(s) is 2D.

    That is an explicit 2D iterator - a ``(width, height)`` pair, 2D intervals,
    a cartesian grid, a 2D track or 2D intervals-set name - or, without one,
    a 2D physical track among the identifiers, or the 2D source of a virtual
    track. Used to choose the implicit whole-genome scope (2D
    ``gintervals_2d_all`` vs 1D ``gintervals_all``) when no intervals are
    given: R passes both (.misha$ALLGENOME) and the iterator picks one.
    """
    from .tracks import _track_dims

    def _is_2d_track(name: str) -> bool:
        try:
            return _track_dims(name) == 2
        except (_pymisha.error, ValueError):
            # The token is not a track name - the common case for any
            # identifier in an expression.
            _logger.debug("%r is not a resolvable track name", name, exc_info=True)
            return False

    if iterator is not None:
        import pandas as pd

        from ._iterator_policy import CartesianGridSpec

        if isinstance(iterator, CartesianGridSpec):
            return True
        if isinstance(iterator, (tuple, list)) and len(iterator) == 2:
            return True
        if isinstance(iterator, pd.DataFrame):
            return "chrom1" in iterator.columns
        if isinstance(iterator, str):
            if _is_2d_track(iterator):
                return True
            from .intervals import gintervals_exists, gintervals_load

            try:
                if gintervals_exists(iterator):
                    loaded = gintervals_load(iterator)
                    return isinstance(loaded, pd.DataFrame) and "chrom1" in loaded.columns
            except (_pymisha.error, ValueError):
                _logger.debug("%r is not a loadable intervals set", iterator, exc_info=True)
        return False

    names = exprs if isinstance(exprs, (list, tuple)) else [exprs]
    checked: set[str] = set()
    for e in names:
        for token in set(_IDENTIFIER_TOKEN_RE.findall(str(e))):
            candidates = [token]
            if "." in token:
                parts = token.split(".")
                candidates += [".".join(parts[:i]) for i in range(len(parts) - 1, 0, -1)]
            for cand in candidates:
                if cand in checked:
                    continue
                checked.add(cand)
                vt = _shared._VTRACKS.get(cand)
                if vt is not None:
                    src = vt.get("src")
                    if vt.get("dim") is None and isinstance(src, str) and _is_2d_track(src):
                        return True
                    continue
                if _is_2d_track(cand):
                    return True
    return False


def _parse_expr_vars(
    expr: str,
    track_names: AbstractSet[str],
    vtrack_names: AbstractSet[str],
) -> tuple[str, set[str], set[str], dict[str, str]]:
    """
    Parse an expression and replace track/vtrack names with safe Python identifiers.

    Returns:
        new_expr, used_tracks, used_vtracks, var_map
    """
    tokens = _TOKEN_RE.findall(expr)

    used_tracks: set[str] = set()
    used_vtracks: set[str] = set()
    var_map: dict[str, str] = {}
    out: list[str] = []

    for token in tokens:
        if _IDENTIFIER_RE.fullmatch(token):
            replaced = _replace_identifier_token(
                token, track_names, vtrack_names, used_tracks, used_vtracks, var_map
            )
            if replaced is not None:
                out.append(replaced)
                continue
        out.append(token)

    return ''.join(out), used_tracks, used_vtracks, var_map


def _caller_namespace(depth: int = 1) -> dict[str, Any]:
    """The names an expression sees from the user's calling frame: its module's globals, shadowed
    by its local variables, with the closure variables it uses (_frame_locals). A module variable
    that a function it is defined in has as a local is not seen (_hidden_globals). The local
    variables of the other functions that called it are not seen, as in R.

    Frames of pymisha's own modules are skipped: an expression never sees the variables of a
    pymisha function, also when one pymisha function calls another.
    """
    frame: FrameType | None = sys._getframe(depth + 1)
    while frame is not None and _is_pymisha_frame(frame):
        frame = frame.f_back
    if frame is None:
        return {}
    try:
        ns = dict(frame.f_globals)
        local_ns = _frame_locals(frame)
        if local_ns is not None:
            for name in _hidden_globals(frame, local_ns):
                del ns[name]
            ns.update(local_ns)
        return ns
    finally:
        del frame


def _frame_locals(frame: FrameType) -> dict[str, Any] | None:
    """The local variables an expression sees in frame (None at the top level of a module): those
    of frame, with the closure variables it uses (frame.f_locals). A variable of an enclosing
    function that the frame's function does not use itself is not seen: Python keeps no link from
    a frame to the activation of the function that defined it. Class bodies and generator
    expressions (and comprehensions that are not inlined) also see the variables of the frames
    they run in (_defining_frames_locals)."""
    local_ns = frame.f_locals
    if local_ns is frame.f_globals:
        return None
    local_ns = dict(local_ns)
    code = frame.f_code
    if code.co_name in _COMPREHENSION_NAMES or not code.co_flags & inspect.CO_OPTIMIZED:
        for k, v in _defining_frames_locals(frame).items():
            local_ns.setdefault(k, v)
    return local_ns


# the code objects of generator expressions, and of comprehensions on Python versions that do not
# inline them
_COMPREHENSION_NAMES = frozenset({"<genexpr>", "<listcomp>", "<setcomp>", "<dictcomp>"})


def _code_defines(frame: FrameType, code: CodeType) -> bool:
    """True if frame's code object holds *code* among its constants (defines it)."""
    return any(c is code for c in frame.f_code.co_consts)


def _defining_frames_locals(frame: FrameType) -> dict[str, Any]:
    """The variables a class body or a comprehension frame sees from the frames that run the code
    defining it, nearest first: a class body is run by the frame that defines it (its f_back), a
    comprehension by whichever frame iterates it, so the nearest frame up the stack whose code
    defines it is taken. A class body's own variables are not seen from the scopes inside it; the
    walk stops at a function frame (its own enclosing functions are reached only through its
    closure variables, already in its f_locals) or at a module frame."""
    found: dict[str, Any] = {}
    while True:
        code = frame.f_code
        parent = frame.f_back
        if code.co_name in _COMPREHENSION_NAMES:
            while parent is not None and not _code_defines(parent, code):
                parent = parent.f_back
        elif code.co_flags & inspect.CO_OPTIMIZED or parent is None or not _code_defines(parent, code):
            return found      # a function or lambda, or code run by exec
        if parent is None or parent.f_locals is parent.f_globals:
            return found
        frame = parent
        pcode = frame.f_code
        is_class = not pcode.co_flags & inspect.CO_OPTIMIZED
        if not is_class:
            for k, v in frame.f_locals.items():
                found.setdefault(k, v)
            if pcode.co_name not in _COMPREHENSION_NAMES:
                return found


_ENCLOSING_NAMES: dict[CodeType, frozenset[str]] = {}


def _enclosing_names(code: CodeType, globals_: dict[str, Any]) -> frozenset[str]:
    """The names local to the functions *code* is defined in, found from its qualified name in
    *globals_* (empty when they cannot be found, or for code not defined in a function)."""
    found = _ENCLOSING_NAMES.get(code)
    if found is not None:
        return found
    qualname = getattr(code, "co_qualname", "")
    names: set[str] = set()
    ok = False
    if "<locals>" in qualname:
        parts = qualname.split(".")
        cut = parts.index("<locals>")
        obj: Any = globals_.get(parts[0])
        for part in parts[1:cut]:
            obj = getattr(obj, part, None)
        obj = getattr(inspect.unwrap(obj), "__code__", None) if callable(obj) else None

        def walk(c: CodeType) -> bool:
            if c is code:
                return True
            if not qualname.startswith(getattr(c, "co_qualname", "") + "."):
                return False
            for k in c.co_consts:
                if isinstance(k, CodeType) and walk(k):
                    if c.co_flags & inspect.CO_OPTIMIZED:     # a function, not a class body
                        names.update(c.co_varnames, c.co_cellvars)
                    return True
            return False
        ok = isinstance(obj, CodeType) and walk(obj)
    elif not hasattr(code, "co_qualname"):
        # Python 3.10 has no qualified name on code: the functions and methods of the module
        # are searched for the one that holds the code
        def walk310(c: CodeType) -> bool:
            if c is code:
                return True
            for k in c.co_consts:
                if isinstance(k, CodeType) and walk310(k):
                    if c.co_flags & inspect.CO_OPTIMIZED:
                        names.update(c.co_varnames, c.co_cellvars)
                    return True
            return False

        def codes(ns: Any, depth: int = 0) -> Any:
            for v in list(ns.values()):
                v = getattr(v, "__func__", v)
                if isinstance(v, type) and depth < 3:
                    yield from codes(vars(v), depth + 1)
                elif callable(v):
                    c = getattr(inspect.unwrap(v), "__code__", None)
                    if isinstance(c, CodeType) and c.co_filename == code.co_filename:
                        yield c
        ok = any(c is not code and walk310(c) for c in codes(globals_))
    result = frozenset(names) if ok else frozenset()
    if len(_ENCLOSING_NAMES) > 4096:
        _ENCLOSING_NAMES.clear()
    _ENCLOSING_NAMES[code] = result
    return result


def _hidden_globals(frame: FrameType, local_ns: dict[str, Any] | None) -> frozenset[str]:
    """The module variables an expression in frame must not see: those named as a local of a
    function the frame's function is defined in, which it does not use itself. Their value is that
    of the enclosing function, which cannot be found: a name error, never the module's value."""
    if local_ns is None:
        return frozenset()
    names = _enclosing_names(frame.f_code, frame.f_globals)
    if not names:
        return names
    return frozenset(n for n in names if n not in local_ns and n in frame.f_globals)


def _is_pymisha_frame(frame: FrameType) -> bool:
    """True if the frame runs code of a pymisha module (not a copy of its globals, as doctest's)."""
    name = frame.f_globals.get("__name__")
    if not isinstance(name, str) or not (name == "pymisha" or name.startswith("pymisha.")):
        return False
    mod = sys.modules.get(name)
    return mod is not None and mod.__dict__ is frame.f_globals


def _scan_namespace() -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The namespace the C++ scan reads names other than tracks from (it asks for it when an
    expression has such a name): that of the user's calling frame, never of a pymisha frame, as
    _caller_namespace gives it, but as the frame's globals, not copied, and _frame_locals."""
    frame: FrameType | None = sys._getframe(1)
    while frame is not None and _is_pymisha_frame(frame):
        frame = frame.f_back
    if frame is None:
        return {}, None
    try:
        local_ns = _frame_locals(frame)
        hidden = _hidden_globals(frame, local_ns)
        if hidden:
            return {k: v for k, v in frame.f_globals.items() if k not in hidden}, local_ns
        return frame.f_globals, local_ns
    finally:
        del frame


def _resolve_user_vars(expr_eval: str, caller_ns: dict[str, Any]) -> dict[str, Any]:
    """Find non-track identifiers in the parsed expression and resolve from caller namespace."""
    tree = ast.parse(expr_eval, mode="eval")
    user_vars = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            name = node.id
            if name.startswith("__pmv_"):
                continue
            if name in _ALWAYS_ALLOWED_NAMES:
                continue
            if name in caller_ns:
                user_vars[name] = caller_ns[name]
    return user_vars
