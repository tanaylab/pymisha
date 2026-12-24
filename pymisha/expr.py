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


# The memos below keep what is a pure function of an expression's text, or of the text and
# whether each name it could hold is a track or a virtual track: a call repeats none of the work
# for expressions it was done for, and a name that becomes or stops being a track or a virtual
# track (or another database) gives another key. Each holds at most _MEMO_MAX entries and is
# emptied when full.
_MEMO_MAX = 4096


def _memo_put(memo: dict, key: Any, value: Any) -> None:
    if len(memo) >= _MEMO_MAX:
        memo.clear()
    memo[key] = value


# By expression: its tokens (_TOKEN_RE), and the names each identifier among them can stand for,
# the identifier then its dotted prefixes, longest first (_replace_identifier_token)
_EXPR_TOKENS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
# By expression and whether each name of _EXPR_TOKENS is a track and a virtual track:
# _parse_expr_vars's result, the sets frozen and the map as its items
_PARSED: dict[tuple, tuple[str, frozenset[str], frozenset[str], tuple[tuple[str, str], ...]]] = {}
# By expression: for each distinct identifier (_IDENTIFIER_TOKEN_RE), itself then its dotted
# prefixes, longest first (_find_vtracks_in_expr)
_VTRACK_TOKENS: dict[str, tuple[tuple[str, ...], ...]] = {}
# By expression (with safe names): the names _resolve_user_vars looks up, in their order
_USER_NAMES: dict[str, tuple[str, ...]] = {}


def _expr_tokens(expr: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    got = _EXPR_TOKENS.get(expr)
    if got is None:
        tokens = tuple(_TOKEN_RE.findall(expr))
        names: list[str] = []
        for token in tokens:
            if _IDENTIFIER_RE.fullmatch(token):
                parts = token.split(".")
                names.extend(".".join(parts[:i]) for i in range(len(parts), 0, -1))
        got = (tokens, tuple(dict.fromkeys(names)))
        _memo_put(_EXPR_TOKENS, expr, got)
    return got


def _expr_safe_name(name: str) -> str:
    """Return a collision-proof identifier used in expression eval namespaces."""
    return "__pmv_" + name.encode("utf-8").hex()


_SAFE_NAME_RE = re.compile(r"__pmv_([0-9a-f]+)")


def _source_names(expr_eval: str) -> str:
    """*expr_eval* with the names of _expr_safe_name as the user wrote them."""
    return _SAFE_NAME_RE.sub(lambda m: bytes.fromhex(m[1]).decode("utf-8", "replace"), expr_eval)


# R's functions and constants whose Python name in an expression is not np.<the same name>
_R_FUNCTIONS = {
    "is.na": "np.isnan(x)", "is.nan": "np.isnan(x)", "is.finite": "np.isfinite(x)", "is.infinite": "np.isinf(x)",
    "ifelse": "np.where(test, yes, no), which takes no where test is NaN,", "pmin": "np.minimum(x, y)",
    "pmax": "np.maximum(x, y)", "ceiling": "np.ceil(x)", "plogis": "1 / (1 + np.exp(-x))", "xor": "a != b",
    "c": "[x, y]"}
_R_CONSTANTS = {"TRUE": "True", "FALSE": "False", "NA": "np.nan", "NaN": "np.nan", "Inf": "np.inf", "NULL": "None"}
# R's operators that Python does not have, in the order they are looked for
_R_OPERATORS = (("&&", "&"), ("||", "|"), ("%in%", "(x == a) | (x == b)"), ("%/%", "//"), ("%%", "%"),
                ("!", "~(x > 1)"))
_STRING_RE = re.compile(r"""("[^"]*"|'[^']*')""")


def _r_function_hint(name: str) -> str | None:
    """How an expression names R's function *name*; None if it is not one known here."""
    import numpy as np

    python = _R_FUNCTIONS.get(name)
    if python is None and "." not in name and isinstance(getattr(np, name, None), np.ufunc):
        python = f"np.{name}(x)"
    return f"in a track expression write {python} for R's {name}()" if python else None


def _r_constant_hint(name: str) -> str | None:
    return f"in a track expression write {_R_CONSTANTS[name]} for R's {name}" if name in _R_CONSTANTS else None


def _r_syntax_hint(expr: str) -> str | None:
    """How an expression writes the R operators and functions of *expr* that are not Python's syntax;
    None if it has none."""
    text = _STRING_RE.sub("''", expr)
    found = []
    for op, python in _R_OPERATORS:
        if re.search(r"!(?!=)", text) if op == "!" else op in text:
            found.append(f"{python} for R's {'!(x > 1)' if op == '!' else op}")
            text = text.replace(op, " ") if op != "!" else text
    found += [f"{_R_FUNCTIONS[name]} for R's {name}()" for name in ("is.na", "is.nan", "is.finite", "is.infinite")
              if re.search(rf"(?<![\w.]){re.escape(name)}\s*\(", text)]
    return f"in a track expression write {', '.join(found)}" if found else None


def _with_r_syntax_hint(ex: SyntaxError, expr: str) -> SyntaxError:
    """The syntax error of *expr*, naming the Python spelling of what is R's in it."""
    hint = _r_syntax_hint(_source_names(expr))
    return SyntaxError(f"{ex.msg} in expression '{_source_names(expr)}': {hint}") if hint else ex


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
    registry = _shared._VTRACKS
    if not registry:
        return []
    chains = _VTRACK_TOKENS.get(expr)
    if chains is None:
        chains = tuple(tuple(".".join(token.split(".")[:i]) for i in range(token.count(".") + 1, 0, -1))
                       for token in set(_IDENTIFIER_TOKEN_RE.findall(expr)))
        _memo_put(_VTRACK_TOKENS, expr, chains)
    matched: set[str] = set()
    for chain in chains:
        for name in chain:
            # a registered name (not an in-memory source of a thread, _VtrackRegistry)
            if dict.__contains__(registry, name):
                matched.add(name)
                break
    if len(matched) < 2:
        return list(matched)
    return [name for name in registry if name in matched]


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
    tokens, names = _expr_tokens(expr)
    key = (expr, tuple(n in track_names for n in names), tuple(n in vtrack_names for n in names))
    got = _PARSED.get(key)
    if got is None:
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
        got = (''.join(out), frozenset(used_tracks), frozenset(used_vtracks), tuple(var_map.items()))
        _memo_put(_PARSED, key, got)

    return got[0], set(got[1]), set(got[2]), dict(got[3])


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


def _is_dunder(name: str) -> bool:
    """Whether *name* has the form __x__ (as __builtins__, __name__ and __loader__ of a module's
    globals): such a name is not a variable of the caller in an expression, unless
    CONFIG['validate_expressions'] is False."""
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _resolve_user_vars(expr_eval: str, caller_ns: dict[str, Any]) -> dict[str, Any]:
    """Find non-track identifiers in the parsed expression and resolve from caller namespace (not
    a name of the form __x__, _is_dunder, while expressions are validated)."""
    names = _USER_NAMES.get(expr_eval)
    if names is None:
        try:
            tree = ast.parse(expr_eval, mode="eval")
        except SyntaxError as ex:
            raise _with_r_syntax_hint(ex, expr_eval) from None
        names = tuple(dict.fromkeys(
            node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and not node.id.startswith("__pmv_")
            and node.id not in _ALWAYS_ALLOWED_NAMES))
        _memo_put(_USER_NAMES, expr_eval, names)
    dunders = not _shared._config_validate_expressions()
    return {name: caller_ns[name] for name in names if name in caller_ns and (dunders or not _is_dunder(name))}
