"""AST validation for expression evaluation."""

from __future__ import annotations

import ast
import builtins
import functools
import re
import types
import warnings
from types import ModuleType

import numpy as np

from . import _logic
from ._shared import (
    _config_validate_expressions,
    _expr_identifiers,
    _pymisha,
    _unsafe_expression_error,
    _with_unlisted_hint,
)
from .expr import (
    _ALWAYS_ALLOWED_NAMES,
    _is_dunder,
    _memo_put,
    _r_function_hint,
    _scan_namespace,
    _source_names,
    _with_r_syntax_hint,
)


class UnsafeExpressionError(ValueError):
    """Raised when an expression fails security validation. ``unknown_name`` is the identifier
    the expression does not know, when that is the reason (None otherwise)."""

    unknown_name: str | None = None


_ALLOWED_NODE_TYPES = (
    ast.Expression,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.Slice,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
    ast.keyword,
)

_ALLOWED_BINOPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub, ast.Not, ast.Invert)
_ALLOWED_BOOLOPS = (ast.And, ast.Or)
_ALLOWED_CMPOPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)
_ALLOWED_ROOT_ATTRS = {"np", "numpy"}
_ALLOWED_DIRECT_CALLS = {"abs", "min", "max", "round", "float", "int", "bool"}


# numpy modules an expression may not reach: C types and library loading, tests (which run code),
# the Fortran wrapper builder, file I/O, the Python 2/3 helpers (which open files and load modules),
# the raw LAPACK wrappers (which trust the sizes they are given), and the helpers that rewrite the
# module or docstring of numpy's functions
_DENIED_NUMPY_MODULES = ("numpy.ctypeslib", "numpy.testing", "numpy.f2py", "numpy.distutils",
                         "numpy.lib.npyio", "numpy.lib.format", "numpy.ma.mrecords", "numpy.ma.testutils",
                         "numpy.compat", "numpy.linalg.lapack_lite", "numpy.core.overrides",
                         "numpy._core.overrides", "numpy._utils")
# Names of numpy modules an expression may not use, in whichever module they are found: file I/O and
# printing (disp), the pytest runners, introspection, the modules above, the functions that change a
# process-wide setting of numpy (error handling, printing, buffer size, the type table, docstrings,
# the global random generator), add_newdoc (which imports a module by name), the unpickling helper,
# the functions that build an array over memory at a given address, and those that call a function
# they are given, which would call a function of the caller (apply_along_axis, apply_over_axes,
# piecewise, vectorize, frompyfunc, fromfunction, mask_indices, chebinterpolate, the formatter of
# array2string, the iterator of fromiter). Dotted names are refused as objects only.
_DENIED_NUMPY_ATTRS = ("load", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt",
                       "fromfile", "fromregex", "memmap", "DataSource", "info", "source", "lookfor",
                       "show_config", "show_runtime", "test", "bench", "tofile", "dump", "disp",
                       "recfromtxt", "recfromcsv", "mafromtxt", "ndfromtxt", "fromtextfile", "openfile",
                       "seterr", "seterrcall", "seterrobj", "setbufsize", "set_printoptions",
                       "set_string_function", "set_numeric_ops", "set_typeDict",
                       "set_datetimeparse_function", "set_default_printstyle", "set_module",
                       "set_legacy_print_mode", "seed", "set_state", "set_bit_generator",
                       "add_docstring", "add_newdoc", "add_newdoc_ufunc",
                       "apply_along_axis", "apply_over_axes", "piecewise", "vectorize", "frompyfunc",
                       "fromfunction", "fromiter", "mask_indices", "chebinterpolate", "array2string",
                       "f2py", "ctypeslib", "testing", "distutils",
                       "rec.fromfile", "core.multiarray.scalar",
                       "lib.stride_tricks.as_strided", "lib.stride_tricks.DummyArray")
_DENIED_ATTR_NAMES = frozenset(n for n in _DENIED_NUMPY_ATTRS if "." not in n)


@functools.cache
def _denied_numpy_objects():
    """ids of the objects of _DENIED_NUMPY_ATTRS that the installed numpy has (the objects are
    kept alive by numpy): an alias of one of them under another name is refused too."""
    ids = set()
    for name in _DENIED_NUMPY_ATTRS:
        obj = np
        for part in name.split("."):
            obj = getattr(obj, part, None)
        if obj is not None:
            ids.add(id(obj))
    return frozenset(ids)


def _is_numpy_name(name):
    return name == "numpy" or name.startswith("numpy.")


def _is_denied_numpy_module(name):
    return ("tests" in name.split(".")
            or any(name == m or name.startswith(m + ".") for m in _DENIED_NUMPY_MODULES))


def _is_denied_numpy_object(obj):
    """Whether ``obj``, an attribute of a numpy module, may not be named in an expression. A
    private numpy module (numpy._core.umath, which np.lib.mixins names um) is refused too, also
    under its name in numpy 1.x (numpy.core.umath)."""
    if isinstance(obj, ModuleType):
        return (not _is_numpy_name(obj.__name__) or _is_denied_numpy_module(obj.__name__)
                or obj.__name__ in ("numpy.core.umath", "numpy.core.multiarray")
                or any(part.startswith("_") for part in obj.__name__.split(".")))
    if id(obj) in _denied_numpy_objects():
        return True
    # numpy's own mutable data (np.sctypeDict, the arrays of np.polynomial): a function called
    # with it could change it for the whole process
    if isinstance(obj, np.ndarray):
        return bool(obj.flags.writeable)
    if isinstance(obj, (list, dict, set, bytearray)):
        return True
    # what a numpy module imported from elsewhere (functools.reduce, pathlib.Path) or from one of
    # the denied modules; Python's own types (np.long is int) are allowed
    mod = getattr(obj, "__module__", None)
    if not isinstance(mod, str):
        return False
    if mod == "builtins":
        return callable(obj) and not isinstance(obj, type)
    return not _is_numpy_name(mod) or _is_denied_numpy_module(mod)


# the attributes of a numpy ufunc an expression may name (np.add.reduce, np.add.nin): its methods
# and its numbers. No other attribute of an object that is not a module is allowed
_UFUNC_ATTRS = frozenset(("reduce", "accumulate", "outer", "reduceat", "at",
                          "nin", "nout", "nargs", "ntypes", "identity"))


def _validate_numpy_chain(attrs):
    """Resolve the attribute chain np.<attrs> on numpy. It is accepted as
    np(.<numpy module>)*.<name>, optionally followed by an attribute of _UFUNC_ATTRS when <name> is a
    ufunc: an attribute is taken only from a numpy module, and it is refused when
    _is_denied_numpy_object says so. Attributes of any other object (a class, a function, an array,
    a constant) are refused.
    A name a module lacks ends the check: the expression then fails when evaluated."""
    obj = np
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # numpy's deprecated aliases warn when evaluated
        for attr in attrs:
            if attr.startswith("_"):
                raise UnsafeExpressionError("Attributes starting with '_' are not allowed")
            if isinstance(obj, ModuleType):
                # a denied module is refused by name, before getattr would import it
                denied = _is_denied_numpy_module(f"{obj.__name__}.{attr}")
                if not denied:
                    try:
                        obj = getattr(obj, attr)
                    except Exception:
                        return
                    denied = _is_denied_numpy_object(obj)
            elif isinstance(obj, np.ufunc) and attr in _UFUNC_ATTRS:
                obj = getattr(obj, attr)
                denied = False
            else:
                raise UnsafeExpressionError(
                    f"Attribute '{attr}' is not allowed in an expression: only names of numpy modules "
                    "and the methods of numpy ufuncs can be used")
            if denied:
                raise UnsafeExpressionError(f"numpy attribute '{attr}' is not allowed in an expression")


def _validate_attribute(node, allowed_names, used):
    """Validate the whole attribute chain that ends at ``node`` (its outermost Attribute node).
    One of a name that is not allowed is the name of a missing track with dots in it, unless it is
    *used*: called or indexed."""
    if node.attr.startswith("_"):
        raise UnsafeExpressionError("Attributes starting with '_' are not allowed")
    attrs = []
    root = node
    while isinstance(root, ast.Attribute):
        attrs.append(root.attr)
        root = root.value
    if not isinstance(root, ast.Name) or root.id not in _ALLOWED_ROOT_ATTRS:
        if isinstance(root, ast.Name) and not used and (root.id not in allowed_names or
                                                          root.id.startswith("__pmv_")):
            name = ".".join([_source_names(root.id), *reversed(attrs)])
            err = UnsafeExpressionError(f"Unknown identifier '{name}' in expression")
            err.unknown_name = name
            raise err
        raise UnsafeExpressionError(
            "Attribute access is only allowed on numpy module aliases (np/numpy)"
        )
    attrs.reverse()
    _validate_numpy_chain(attrs)
    for attr in attrs:
        if attr.startswith("_"):      # past a name that numpy lacks
            raise UnsafeExpressionError("Attributes starting with '_' are not allowed")
        if attr in _DENIED_ATTR_NAMES:
            raise UnsafeExpressionError(f"numpy attribute '{attr}' is not allowed in an expression")


def _validate_call(node):
    for kw in node.keywords:
        # numpy 1.x's ufuncs call the error callback of extobj; ** would hide a keyword's name
        if kw.arg is None or kw.arg == "extobj":
            raise UnsafeExpressionError(f"Keyword '{kw.arg or '**'}' is not allowed in an expression")
    fn = node.func
    if isinstance(fn, ast.Name):
        if fn.id not in _ALLOWED_DIRECT_CALLS:
            hint = _r_function_hint(fn.id)
            raise UnsafeExpressionError(f"Function '{_source_names(fn.id)}' is not allowed"
                                        + (f": {hint}" if hint else ""))
        return

    # an Attribute is validated as a node of the tree
    if not isinstance(fn, ast.Attribute):
        raise UnsafeExpressionError("Only direct function calls are allowed")


def validate_expression_ast(expr, allowed_names):
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid expression syntax: {_with_r_syntax_hint(exc, expr)}") from exc
    _validate_tree(tree, allowed_names)


def _validate_tree(tree, allowed_names):
    """validate_expression_ast for the parsed expression *tree*."""
    allowed_names = set(allowed_names)
    inner_attrs: set[int] = set()
    used: set[int] = set()     # what is called or indexed: not the name of a track

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODE_TYPES):
            raise UnsafeExpressionError(
                f"Unsupported expression construct: {type(node).__name__}"
            )

        if isinstance(node, ast.Name) and node.id not in allowed_names and node.id not in _ALWAYS_ALLOWED_NAMES:
            err = UnsafeExpressionError(f"Unknown identifier '{node.id}' in expression")
            err.unknown_name = node.id
            raise err

        if isinstance(node, ast.Attribute):
            # ast.walk yields a chain's outermost node first: that validates the whole chain
            if isinstance(node.value, ast.Attribute):
                inner_attrs.add(id(node.value))
            if id(node) not in inner_attrs:
                _validate_attribute(node, allowed_names, id(node) in used)

        if isinstance(node, ast.Call):
            used.add(id(node.func))
            _validate_call(node)

        if isinstance(node, ast.Subscript):
            used.add(id(node.value))

        if isinstance(node, ast.BinOp) and not isinstance(node.op, _ALLOWED_BINOPS):
            raise UnsafeExpressionError(
                f"Operator '{type(node.op).__name__}' is not allowed"
            )

        if isinstance(node, ast.UnaryOp) and not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise UnsafeExpressionError(
                f"Unary operator '{type(node.op).__name__}' is not allowed"
            )

        if isinstance(node, ast.BoolOp) and not isinstance(node.op, _ALLOWED_BOOLOPS):
            raise UnsafeExpressionError(
                f"Boolean operator '{type(node.op).__name__}' is not allowed"
            )

        if isinstance(node, ast.Compare):
            for op in node.ops:
                if not isinstance(op, _ALLOWED_CMPOPS):
                    raise UnsafeExpressionError(
                        f"Comparison operator '{type(op).__name__}' is not allowed"
                    )


def _split_top_level(s, op):
    """Split ``s`` on top-level occurrences of single-char operator ``op``.

    Occurrences inside parentheses/brackets/braces or string literals are not
    split.
    """
    parts = []
    depth = 0
    instr = None
    last = 0
    for i, c in enumerate(s):
        if instr is not None:
            if c == instr:
                instr = None
        elif c in "\"'":
            instr = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif depth == 0 and c == op:
            parts.append(s[last:i])
            last = i + 1
    parts.append(s[last:])
    return parts


def _recurse_into_parens(atom):
    """Reassociate &/| inside top-level parenthesized groups of ``atom``.

    ``atom`` has no top-level ``&``/``|``; recurse so user-written parentheses
    like ``(a > x & b < y)`` are fixed too.
    """
    res = []
    instr = None
    i = 0
    n = len(atom)
    while i < n:
        c = atom[i]
        if instr is not None:
            res.append(c)
            if c == instr:
                instr = None
            i += 1
        elif c in "\"'":
            instr = c
            res.append(c)
            i += 1
        elif c == "(":
            depth = 1
            j = i + 1
            while j < n and depth:
                if atom[j] == "(":
                    depth += 1
                elif atom[j] == ")":
                    depth -= 1
                j += 1
            inner = atom[i + 1:j - 1]
            res.append("(" + _reassociate_logical(inner) + ")")
            i = j
        else:
            res.append(c)
            i += 1
    return "".join(res)


def _reassociate_logical(expr):
    """``expr`` with &/| reassociated in each of its top-level comma-separated parts (the
    arguments of a call, the elements of a tuple): an operand never extends across a comma."""
    parts = _split_top_level(expr.strip(), ",")
    if len(parts) == 1:
        return _reassociate_part(expr)
    res = []
    for p in parts:
        lead, trail = p[:len(p) - len(p.lstrip())], p[len(p.rstrip()):]
        res.append(lead + _reassociate_part(p) + trail if p.strip() else p)
    return ",".join(res)


def _reassociate_part(expr):
    out_or = []
    for or_part in _split_top_level(expr, "|"):
        and_parts = _split_top_level(or_part, "&")
        if len(and_parts) == 1:
            out_or.append(_recurse_into_parens(or_part.strip()))
        else:
            out_or.append(" & ".join(f"({_recurse_into_parens(p.strip())})" for p in and_parts))
    if len(out_or) == 1:
        return out_or[0]
    return " | ".join(f"({p})" for p in out_or)


def _translate_power(expr):
    """*expr* with R's ``^`` (outside strings) as ``** +``: Python's ``**`` has the precedence and
    the right associativity of R's ``^``, and the ``+`` tells _logic.rewrite which of the two it was
    (R's is of doubles, _logic.power)."""
    parts = re.split(r"""("[^"]*"|'[^']*')""", expr)
    parts[::2] = [p.replace("^", "**+") for p in parts[::2]]
    return "".join(parts)


def _normalize_logical_precedence(expr):
    """Reparenthesize ``&`` / ``|`` to R operator precedence, and translate ``^`` (_translate_power).

    In R, ``&`` and ``|`` bind *looser* than comparisons (and ``&`` tighter than
    ``|``), so ``track > a & track < b`` means ``(track > a) & (track < b)``.
    Python binds ``&``/``|`` *tighter* than comparisons, which mis-parses such
    expressions (and raises a bitwise ufunc error on floats). Reassociate the
    operands of ``|`` then ``&`` (recursing into parentheses) to restore R
    precedence. Track expressions are R, so this is the intended semantics.
    """
    if "^" in expr:
        expr = _translate_power(expr)
    if "&" not in expr and "|" not in expr:
        return expr
    # R's scalar && / || are element-wise here; treat them as & / |.
    expr = expr.replace("&&", "&").replace("||", "|")
    return _reassociate_logical(expr)


# The builtins of a track expression evaluated in Python: those validate_expression_ast allows, and
# __import__, with which numpy's C code imports what it needs on first use (np.add.outer imports
# numpy.matrix; without __import__ numpy crashes), and the functions _logic.rewrite calls
_EVAL_BUILTINS = {"abs": abs, "min": min, "max": max, "round": round, "float": float, "int": int, "bool": bool,
                  "__import__": __import__, **_logic.HELPERS}


def _eval_namespaces(local_ns):
    """The (globals, locals) a track expression is evaluated in Python with, its names in
    *local_ns*: _EVAL_BUILTINS as the builtins. With CONFIG['validate_expressions'] False, Python's
    builtins, and the names of local_ns as globals too, so that a lambda or a comprehension of the
    expression sees them as in plain Python."""
    if _config_validate_expressions():
        return {"__builtins__": _EVAL_BUILTINS}, local_ns
    ns = {"__builtins__": {**vars(builtins), **_logic.HELPERS}}
    ns.update(local_ns)
    return ns, ns


def _eval_values(code, local_ns, expr, n):
    """The values of compiled track expression ``expr`` over ``n`` iterator intervals, checked as
    the C++ scan checks them: a number is taken for every interval, anything else must be a
    one-dimensional array of n numbers or booleans (or of objects that convert to numbers, as
    Fraction vars give). An error raised by the expression is a pymisha.error."""
    try:
        with np.errstate(all="ignore"):   # no numpy warnings: NaN and inf as in C++
            vals = eval(code, *_eval_namespaces(local_ns))  # noqa: S307 - validated
    except Exception as ex:
        msg = f"Error while evaluating expression '{expr}': {ex}"
        if isinstance(ex, NameError):   # (the name may be a track created after the names were listed)
            msg = _with_unlisted_hint(msg, _expr_identifiers(expr))
        raise _pymisha.error(msg) from ex
    if np.isscalar(vals) or (isinstance(vals, np.ndarray) and vals.ndim == 0):
        try:
            v = float(vals)
        except (TypeError, ValueError):
            raise _pymisha.error(f"Evaluation of expression '{expr}' does not produce a numpy array") from None
        is_bool = isinstance(vals, (bool, np.bool_)) or (isinstance(vals, np.ndarray) and vals.dtype == bool)
        return np.full(n, v != 0) if is_bool else np.full(n, v)
    if not isinstance(vals, np.ndarray) or vals.ndim != 1:
        raise _pymisha.error(f"Evaluation of expression '{expr}' does not produce a numpy array")
    if len(vals) != n:
        raise _pymisha.error(f"Evaluation of expression '{expr}' produces array of size {len(vals)}, expected {n}")
    if vals.dtype.kind not in "biufc":
        try:
            return vals.astype(float)
        except (TypeError, ValueError):
            raise _pymisha.error(f"Evaluation of expression '{expr}' produces array of unsupported type "
                                 f"{vals.dtype.char}") from None
    return vals


# By the Python code of an expression of the C++ scan: the names it reads (but numpy's and the
# functions always allowed); and the pairs of a code and those of its names that were allowed when
# _validate_tree passed it, which is a function of the two alone (expr._memo_put bounds both). A
# refused expression is not kept. And by the code and whether it is wanted as booleans, its
# code object, whether validated or not (_SCAN_CODE).
_SCAN_NAMES: dict[str, frozenset[str]] = {}
_SCAN_VALID: dict[tuple[str, frozenset[str]], bool] = {}
_SCAN_CODE: dict[tuple[str, bool], types.CodeType] = {}


def _compile_scan_expression(expr, expr_eval, var_names, caller_names, check_names, logical):
    """Called by the C++ scan (PMTrackExprScanner::compile_expr): the code of *expr_eval*, the
    Python code of track expression *expr*, as compile_safe_expression gives it (*logical*: gscreen).
    Raises the ValueError that gextract raises for an unsafe expression ("Unsafe expression
    '<expr>': ...") unless validate_expression_ast allows it with the names the scan defines
    (*var_names*: its track and virtual track variables) and, when *caller_names*, the variables
    of the user's calling frame that the scan reads (_scan_namespace), other than those named
    __x__. With *check_names* False (a scan that is not evaluated) a name is not checked. Nothing
    is checked with CONFIG['validate_expressions'] False. A syntax error is a SyntaxError."""
    normalized = _normalize_logical_precedence(expr_eval)
    if _config_validate_expressions():
        try:
            _validate_scan_expression(expr, normalized, var_names, caller_names, check_names)
        except SyntaxError as exc:
            raise _with_r_syntax_hint(exc, expr) from None
    code = _SCAN_CODE.get((normalized, bool(logical)))
    if code is None:
        try:
            code = _compile_expression(normalized, bool(logical))
        except SyntaxError as exc:
            raise _with_r_syntax_hint(exc, expr) from None
        _memo_put(_SCAN_CODE, (normalized, bool(logical)), code)
    return code


def _validate_scan_expression(expr, expr_eval, var_names, caller_names, check_names):
    """The validation of _compile_scan_expression."""
    tree = None
    names = _SCAN_NAMES.get(expr_eval)
    if names is None:
        tree = ast.parse(expr_eval, mode="eval")
        names = frozenset(n.id for n in ast.walk(tree) if isinstance(n, ast.Name)) - _ALWAYS_ALLOWED_NAMES
        _memo_put(_SCAN_NAMES, expr_eval, names)
    allowed = names.intersection(var_names)
    other = names - allowed
    if other and not check_names:
        allowed = names
    elif other and caller_names:
        globals_, locals_ = _scan_namespace()
        allowed |= {n for n in other
                    if not _is_dunder(n) and (n in globals_ or (locals_ is not None and n in locals_))}
    if (expr_eval, allowed) in _SCAN_VALID:
        return
    try:
        _validate_tree(tree or ast.parse(expr_eval, mode="eval"), allowed)
    except UnsafeExpressionError as exc:
        raise _unsafe_expression_error(expr, exc) from exc
    _memo_put(_SCAN_VALID, (expr_eval, allowed), True)


# By whether the expression was validated, whether it is wanted as booleans, the expression and the
# allowed names: the code of an expression that passed validate_expression_ast, which is a function
# of the last three alone, or of one compiled unvalidated (its names left empty;
# CONFIG['validate_expressions'] False), which is never given to a call that validates.
# expr._memo_put bounds it. A refused one is not kept.
_COMPILED: dict[tuple[bool, bool, str, frozenset], types.CodeType] = {}


def _compile_expression(normalized, logical=False):
    """The code of an expression of _normalize_logical_precedence, with R's comparisons, logical
    operators and ^ (_logic.rewrite, which says what *logical* is). It calls _logic.HELPERS."""
    return compile(_logic.rewrite(ast.parse(normalized, mode="eval"), logical), "<string>", "eval")


def compile_safe_expression(expr, allowed_names, always=False, logical=False):
    """The code of track expression *expr* (_normalize_logical_precedence, _compile_expression),
    after validate_expression_ast allows it with *allowed_names*, to evaluate in
    _eval_namespaces. With *logical* its value is booleans, False where the expression is missing
    (gscreen); else numbers. With CONFIG['validate_expressions'] False only a syntax error
    is refused (UnsafeExpressionError, as validate_expression_ast refuses it), unless *always*: a
    path that evaluates only what the validation allows (the torch path) or chooses a path by it."""
    validate = bool(always or _config_validate_expressions())
    key = (validate, logical, expr, frozenset(allowed_names) if validate else frozenset())
    code = _COMPILED.get(key)
    if code is None:
        normalized = _normalize_logical_precedence(expr)
        if validate:
            validate_expression_ast(normalized, allowed_names)
        try:
            code = _compile_expression(normalized, logical)
        except SyntaxError as exc:
            if validate:
                raise
            raise UnsafeExpressionError(f"Invalid expression syntax: {_with_r_syntax_hint(exc, expr)}") from exc
        _memo_put(_COMPILED, key, code)
    return code
