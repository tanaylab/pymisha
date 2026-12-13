"""AST validation for expression evaluation."""

from __future__ import annotations

import ast
import functools
import warnings
from types import ModuleType

import numpy as np

from ._shared import _pymisha
from .expr import _ALWAYS_ALLOWED_NAMES


class UnsafeExpressionError(ValueError):
    """Raised when an expression fails security validation."""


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
# Names of numpy modules an expression may not use, in whichever module they are found: file I/O,
# the pytest runners, introspection, the modules above, the functions that change a process-wide
# setting of numpy (error handling, printing, buffer size, the type table, docstrings), add_newdoc
# (which imports a module by name), the unpickling helper, and the functions that build an array
# over memory at a given address. Dotted names are refused as objects only.
_DENIED_NUMPY_ATTRS = ("load", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt",
                       "fromfile", "fromregex", "memmap", "DataSource", "info", "source", "lookfor",
                       "show_config", "show_runtime", "test", "bench", "tofile", "dump",
                       "recfromtxt", "recfromcsv", "mafromtxt", "ndfromtxt", "fromtextfile", "openfile",
                       "seterr", "seterrcall", "seterrobj", "setbufsize", "set_printoptions",
                       "set_string_function", "set_numeric_ops", "set_typeDict",
                       "set_datetimeparse_function", "set_default_printstyle", "set_module",
                       "add_docstring", "add_newdoc", "add_newdoc_ufunc",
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
    """Whether ``obj``, an attribute of a numpy module, may not be named in an expression."""
    if isinstance(obj, ModuleType):
        return not _is_numpy_name(obj.__name__) or _is_denied_numpy_module(obj.__name__)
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


def _validate_attribute(node):
    """Validate the whole attribute chain that ends at ``node`` (its outermost Attribute node)."""
    if node.attr.startswith("_"):
        raise UnsafeExpressionError("Attributes starting with '_' are not allowed")
    attrs = []
    root = node
    while isinstance(root, ast.Attribute):
        attrs.append(root.attr)
        root = root.value
    if not isinstance(root, ast.Name) or root.id not in _ALLOWED_ROOT_ATTRS:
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
    fn = node.func
    if isinstance(fn, ast.Name):
        if fn.id not in _ALLOWED_DIRECT_CALLS:
            raise UnsafeExpressionError(f"Function '{fn.id}' is not allowed")
        return

    # an Attribute is validated as a node of the tree
    if not isinstance(fn, ast.Attribute):
        raise UnsafeExpressionError("Only direct function calls are allowed")


def validate_expression_ast(expr, allowed_names):
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid expression syntax: {exc}") from exc

    allowed_names = set(allowed_names)
    inner_attrs: set[int] = set()

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODE_TYPES):
            raise UnsafeExpressionError(
                f"Unsupported expression construct: {type(node).__name__}"
            )

        if isinstance(node, ast.Name) and node.id not in allowed_names and node.id not in _ALWAYS_ALLOWED_NAMES:
            raise UnsafeExpressionError(f"Unknown identifier '{node.id}' in expression")

        if isinstance(node, ast.Attribute):
            # ast.walk yields a chain's outermost node first: that validates the whole chain
            if isinstance(node.value, ast.Attribute):
                inner_attrs.add(id(node.value))
            if id(node) not in inner_attrs:
                _validate_attribute(node)

        if isinstance(node, ast.Call):
            _validate_call(node)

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


def _normalize_logical_precedence(expr):
    """Reparenthesize ``&`` / ``|`` to R operator precedence.

    In R, ``&`` and ``|`` bind *looser* than comparisons (and ``&`` tighter than
    ``|``), so ``track > a & track < b`` means ``(track > a) & (track < b)``.
    Python binds ``&``/``|`` *tighter* than comparisons, which mis-parses such
    expressions (and raises a bitwise ufunc error on floats). Reassociate the
    operands of ``|`` then ``&`` (recursing into parentheses) to restore R
    precedence. Track expressions are R, so this is the intended semantics.
    """
    if "&" not in expr and "|" not in expr:
        return expr
    # R's scalar && / || are element-wise here; treat them as & / |.
    expr = expr.replace("&&", "&").replace("||", "|")
    return _reassociate_logical(expr)


# The builtins of a track expression evaluated in Python: those validate_expression_ast allows, and
# __import__, with which numpy's C code imports what it needs on first use (np.add.outer imports
# numpy.matrix; without __import__ numpy crashes)
_EVAL_BUILTINS = {"abs": abs, "min": min, "max": max, "round": round, "float": float, "int": int, "bool": bool,
                  "__import__": __import__}


def _eval_values(code, local_ns, expr, n):
    """The values of compiled track expression ``expr`` over ``n`` iterator intervals, checked as
    the C++ scan checks them: a number is taken for every interval, anything else must be a
    one-dimensional array of n numbers or booleans (or of objects that convert to numbers, as
    Fraction vars give). An error raised by the expression is a pymisha.error."""
    try:
        with np.errstate(all="ignore"):   # no numpy warnings: NaN and inf as in C++
            vals = eval(code, {"__builtins__": _EVAL_BUILTINS}, local_ns)  # noqa: S307 - validated
    except Exception as ex:
        raise _pymisha.error(f"Error while evaluating expression '{expr}': {ex}") from ex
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


def compile_safe_expression(expr, allowed_names):
    expr = _normalize_logical_precedence(expr)
    validate_expression_ast(expr, allowed_names)
    return compile(expr, "<string>", "eval")
