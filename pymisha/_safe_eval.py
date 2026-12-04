"""AST validation for expression evaluation."""

from __future__ import annotations

import ast
import builtins
import sys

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

# The numpy names a track expression may use, as ``np.<name>`` or ``numpy.<name>``.
# Only elementwise functions, reductions, constants and scalar types: nothing that
# reads or writes files, touches the OS, loads pickles or allocates an array from a
# size argument (``np.load``, ``np.fromfile``, ``np.save``, ``np.ones``, ``np.lib``,
# ``np.ctypeslib``, ``np.testing`` ... are all rejected). Paths deeper than
# ``np.<name>`` (``np.random.rand``, ``np.add.at``, ``np.char.lower``) are rejected too.
ALLOWED_NUMPY_NAMES = frozenset({
    # constants
    "nan", "inf", "pi", "e", "euler_gamma", "True_", "False_",
    # scalar types, for dtype= arguments and casts
    "bool_", "float16", "float32", "float64",
    "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
    # rounding, sign, clipping, selection
    "abs", "absolute", "sign", "signbit", "copysign", "floor", "ceil", "round", "around",
    "rint", "trunc", "fix", "clip", "where", "minimum", "maximum", "fmin", "fmax",
    "nan_to_num", "interp", "isin", "heaviside", "take",
    # tests
    "isnan", "isinf", "isfinite", "isneginf", "isposinf", "isclose",
    # exponents and logarithms
    "log", "log2", "log10", "log1p", "exp", "exp2", "expm1", "sqrt", "cbrt", "square",
    "power", "float_power", "reciprocal", "logaddexp", "logaddexp2",
    # trigonometric and hyperbolic
    "sin", "cos", "tan", "arcsin", "arccos", "arctan", "arctan2", "hypot",
    "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh",
    "deg2rad", "rad2deg", "degrees", "radians",
    # arithmetic and comparison ufuncs
    "add", "subtract", "multiply", "divide", "true_divide", "floor_divide", "mod",
    "remainder", "fmod", "negative", "positive",
    "equal", "not_equal", "less", "less_equal", "greater", "greater_equal",
    # logical and bitwise
    "logical_and", "logical_or", "logical_not", "logical_xor",
    "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not", "invert",
    # reductions
    "sum", "prod", "mean", "median", "std", "var", "min", "max", "amin", "amax",
    "all", "any", "count_nonzero", "argmin", "argmax", "cumsum", "cumprod", "size",
    "quantile", "percentile",
    "nansum", "nanprod", "nanmean", "nanmedian", "nanstd", "nanvar", "nanmin", "nanmax",
    "nanargmin", "nanargmax", "nancumsum", "nanquantile", "nanpercentile",
})

_ISSUES_URL = "https://github.com/tanaylab/pymisha/issues"


def _get_attribute_root(node):
    cur = node
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return cur


def _attribute_path(node):
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def _validate_attribute(node):
    if node.attr.startswith("_"):
        raise UnsafeExpressionError("Attributes starting with '_' are not allowed")

    root = _get_attribute_root(node)
    if not isinstance(root, ast.Name) or root.id not in _ALLOWED_ROOT_ATTRS:
        raise UnsafeExpressionError(
            "Attribute access is only allowed on numpy module aliases (np/numpy)"
        )

    if node.value is not root:
        raise UnsafeExpressionError(
            f"'{_attribute_path(node)}' is not allowed in an expression: only "
            f"'{root.id}.<name>' is, for the numpy names in "
            "pymisha._safe_eval.ALLOWED_NUMPY_NAMES"
        )

    if node.attr not in ALLOWED_NUMPY_NAMES:
        raise UnsafeExpressionError(
            f"'{root.id}.{node.attr}' is not allowed in an expression; the numpy names "
            "allowed are elementwise functions, reductions and constants, listed in "
            "pymisha._safe_eval.ALLOWED_NUMPY_NAMES. To ask for another one, open an "
            f"issue at {_ISSUES_URL}"
        )


def _validate_call(node):
    fn = node.func
    if isinstance(fn, ast.Name):
        if fn.id not in _ALLOWED_DIRECT_CALLS:
            raise UnsafeExpressionError(f"Function '{fn.id}' is not allowed")
        return

    if isinstance(fn, ast.Attribute):
        _validate_attribute(fn)
        return

    raise UnsafeExpressionError("Only direct function calls are allowed")


def validate_expression_ast(expr, allowed_names):
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid expression syntax: {exc}") from exc

    allowed_names = set(allowed_names)

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODE_TYPES):
            raise UnsafeExpressionError(
                f"Unsupported expression construct: {type(node).__name__}"
            )

        if isinstance(node, ast.Name) and node.id not in allowed_names and node.id not in _ALWAYS_ALLOWED_NAMES:
            raise UnsafeExpressionError(f"Unknown identifier '{node.id}' in expression")

        if isinstance(node, ast.Attribute):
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


def validate_scanner_expression(expr, scanner_vars=()):
    """Validate an expression the C++ track-expression scanner is about to compile.

    The scanner evaluates the expression against ``__main__``'s globals and the
    track variables it defines, so a name is allowed unless it is a Python builtin
    not defined in ``__main__`` (``__import__``, ``open``, ``getattr``, ...) or a
    track/vtrack variable the scanner binds (``scanner_vars``: a track named
    ``input`` or ``sum`` is bound as a local of that name); the
    construct, call and attribute rules are those of :func:`validate_expression_ast`.
    A syntax error is left to the scanner's compile step, which reports it.
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return
    main_ns = getattr(sys.modules.get("__main__"), "__dict__", {})
    builtin_names = set(dir(builtins))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    scanner_vars = set(scanner_vars)
    allowed = {n for n in names if n not in builtin_names or n in main_ns or n in scanner_vars}
    validate_expression_ast(expr, allowed)


def compile_safe_expression(expr, allowed_names):
    expr = _normalize_logical_precedence(expr)
    validate_expression_ast(expr, allowed_names)
    return compile(expr, "<string>", "eval")
