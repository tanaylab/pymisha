"""R misha's rules for the comparisons, logical operators and ``^`` of a track expression.

numpy has no missing logical value: ``NaN > 0.1`` is False, so ``~(t > 0.1)`` is True in a NaN bin,
where R gives NA for both. An expression is therefore compiled from a rewritten tree (rewrite()): a
comparison gives a Logical, which knows where a side of it was NaN, and ``^`` a power of doubles.
The C++ evaluation of a forked process (PMTrackExprScanner::CppExpr) and the torch path (_gpu)
follow the same rules.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

import numpy as np

_COMPARE: dict[str, Any] = {"Lt": operator.lt, "LtE": operator.le, "Gt": operator.gt, "GtE": operator.ge,
                            "Eq": operator.eq, "NotEq": operator.ne}


class Logical(np.lib.mixins.NDArrayOperatorsMixin):
    """Logical values, some of them missing: ``true`` (booleans, False where missing) and ``na``
    (where missing, or None: nowhere). ``& | ~`` follow R (NA & FALSE is FALSE, NA | TRUE is
    TRUE, the rest of NA is NA). Any other operator or numpy function gets value(): 1, 0 and NaN;
    but the condition of np.where and what else numpy reads as booleans (_TRUTH) get ``true``."""

    __slots__ = ("na", "true")

    def __init__(self, true: Any, na: Any = None):
        self.true = np.bool_(true) if isinstance(true, bool) else true      # ~True is -2
        self.na = np.bool_(na) if isinstance(na, bool) else na

    def value(self) -> Any:
        v = np.asarray(self.true).astype(np.float64)
        if self.na is None:
            return v if v.ndim else v[()]
        if v.ndim and np.shape(self.na) in ((), v.shape):
            np.copyto(v, np.nan, where=self.na)
            return v
        v = np.where(self.na, np.nan, v)
        return v if v.ndim else v[()]

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self.value(), dtype=dtype)

    def __getitem__(self, i: Any) -> Logical:
        true: Any = self.true
        return Logical(true[i], None if self.na is None else np.broadcast_to(self.na, np.shape(self.true))[i])

    def __bool__(self) -> bool:
        return bool(self.true)

    def __float__(self) -> float:
        return float(self.value())

    def __int__(self) -> int:
        return int(self.value())

    def __round__(self, *args: Any) -> Any:
        return round(self.value(), *args)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if method == "__call__" and not kwargs:
            f = _LOGICAL_UFUNCS.get(ufunc.__name__)
            if f is not None:
                return f(*(_as_logical(x, ufunc.__name__) for x in inputs))
            if ufunc is np.multiply and all(map(_is_logical, inputs)):
                return product(*map(_as_logical, inputs))
        return getattr(ufunc, method)(*map(value, inputs), **{k: value(v) for k, v in kwargs.items()})

    def __array_function__(self, func: Any, types: Any, args: tuple, kwargs: dict) -> Any:
        name = func.__name__
        if name == "where" and len(args) == 3 and not kwargs:
            cond, x, y = true(args[0]), args[1], args[2]
            if _is_logical(x) and _is_logical(y):
                x, y = _as_logical(x), _as_logical(y)
                return Logical(np.where(cond, x.true, y.true), _na_where(np.where, cond, x, y))
            return np.where(cond, value(x), value(y))
        first = true if name in _TRUTH else value
        return func(*(first(a) if i == 0 else value(a) for i, a in enumerate(args)),
                    **{k: true(v) if k in ("where", "condlist", "condition") else value(v) for k, v in kwargs.items()})


# numpy functions whose first argument is read as booleans
_TRUTH = frozenset(("where", "select", "any", "all", "count_nonzero", "nonzero", "flatnonzero", "argwhere",
                    "extract", "compress"))


def _na_where(where: Any, cond: Any, x: Logical, y: Logical) -> Any:
    if x.na is None and y.na is None:
        return None
    return where(cond, False if x.na is None else x.na, False if y.na is None else y.na)


def _map(f: Any, x: Any) -> Any:
    if isinstance(x, Logical):
        return f(x)
    if type(x) in (list, tuple):
        return type(x)(_map(f, y) for y in x)
    return x


def value(x: Any) -> Any:
    """x with a Logical, also in a list or a tuple, as 1, 0 and NaN."""
    return _map(Logical.value, x)


def true(x: Any) -> Any:
    """x with a Logical, also in a list or a tuple, as booleans, False where it is missing."""
    def f(v: Logical) -> Any:
        return v.true if np.ndim(v.true) else bool(v.true)
    return _map(f, x)


def _is_logical(x: Any) -> bool:
    return isinstance(x, (Logical, bool, np.bool_)) or (isinstance(x, np.ndarray) and x.dtype == bool)


def _as_logical(x: Any, name: str = "") -> Logical:
    """An operand of a logical operator: an integer is True where it is not 0, as in R; another
    number is refused by & and | (as numpy refuses it), and taken by np.logical_and and the others."""
    if isinstance(x, Logical):
        return x
    if _is_logical(x):
        return Logical(x)
    kind = np.asarray(x).dtype.kind
    if kind in "iu":
        return Logical(np.asarray(x) != 0)
    if kind == "f" and name.startswith("logical_"):
        na = np.isnan(x)
        return Logical((np.asarray(x) != 0) & ~na, na)
    raise TypeError("&, | and ~ take logical values (comparisons), not numbers: compare the number, as (x != 0)")


def and_(a: Logical, b: Logical) -> Logical:
    t = a.true & b.true
    if a.na is None and b.na is None:
        return Logical(t)
    # missing unless a side is False: each side is True or missing, and not both are True
    return Logical(t, (a.true if a.na is None else a.true | a.na) & (b.true if b.na is None else b.true | b.na) & ~t)


def or_(a: Logical, b: Logical) -> Logical:
    t = a.true | b.true
    na = a.na if b.na is None else b.na if a.na is None else a.na | b.na
    return Logical(t, None if na is None else na & ~t)


def not_(a: Logical) -> Logical:
    return Logical(~a.true if a.na is None else ~(a.true | a.na), a.na)


def xor(a: Logical, b: Logical) -> Logical:
    na = a.na if b.na is None else b.na if a.na is None else a.na | b.na
    t = a.true ^ b.true
    return Logical(t if na is None else t & ~na, na)


def product(a: Logical, b: Logical) -> Logical:
    """The product of two logicals, 1, 0 or NaN: kept a Logical, for a gscreen of
    ``(x > 1) * (x < 2)``, which takes it as numpy's product of booleans is a boolean."""
    return Logical(a.true & b.true, a.na if b.na is None else b.na if a.na is None else a.na | b.na)


_LOGICAL_UFUNCS: dict[str, Any] = {"bitwise_and": and_, "logical_and": and_, "bitwise_or": or_, "logical_or": or_,
                                  "invert": not_, "logical_not": not_, "bitwise_xor": xor, "logical_xor": xor}


def _missing(x: Any, other: Any) -> Any:
    """Where x is NaN, None if it cannot be. NaNs among Python objects are looked for unless the other
    side is a string (CHROM == "chr1")."""
    if isinstance(x, (bool, int, str)) or x is None:
        return None
    if isinstance(x, float):
        return None if x == x else np.True_     # noqa: PLR0124 - only NaN differs from itself
    x = np.asarray(x)
    if x.dtype.kind in "fc":
        return np.isnan(x)
    if x.dtype.kind == "O" and not isinstance(other, str):
        return np.asarray(x != x, dtype=bool)   # noqa: PLR0124
    return None


def compare(op: str, a: Any, b: Any) -> Any:
    """a <op> b (an ast name: Lt, Eq): a Logical, missing where a or b is NaN."""
    a, b = value(a), value(b)
    r = _COMPARE[op](a, b)
    if not (isinstance(r, (bool, np.bool_)) or (isinstance(r, np.ndarray) and r.dtype == bool)):
        return r        # numpy could not compare them, or an object of the caller answered
    x, y = _missing(a, b), _missing(b, a)
    na = x if y is None else y if x is None else x | y
    return Logical(r if na is None or op != "NotEq" else r & ~na, na)


def power(a: Any, b: Any) -> Any:
    """R's a^b: of doubles, also for integers (START^3 does not wrap, 2^-1 is 0.5)."""
    a, b = value(a), value(b)
    if isinstance(a, np.ndarray) and a.ndim:
        a = a.astype(np.float64) if a.dtype.kind in "biu" else a
    elif isinstance(a, (bool, int, float, np.number, np.bool_, np.ndarray)) and not np.iscomplexobj(a):
        a = np.float64(a)
    if isinstance(b, np.ndarray) and b.ndim:
        b = b.astype(np.float64) if b.dtype.kind in "biu" else b
    elif isinstance(b, (bool, int, float, np.number, np.bool_, np.ndarray)) and not np.iscomplexobj(b):
        b = float(b)
    r = a ** b
    # R's power is NaN for a negative base with an infinite exponent, and for -Inf with an exponent
    # that is not whole; the C library's pow gives Inf, 0 or 1
    nan = (np.less(a, 0) & (np.isinf(b) | (np.isinf(a) & (b != np.floor(b))))
           if _any_inf(b) or _any_inf(a) else False)
    return np.where(nan, np.nan, r)[()] if np.any(nan) else r


def _any_inf(x: Any) -> bool:
    return bool(np.any(np.isinf(x))) if np.asarray(x).dtype.kind == "f" else False


# the functions rewrite() calls, by the names it gives them, which the validation refuses in an
# expression
HELPERS: dict[str, Any] = {"__pm_compare": compare, "__pm_power": power, "__pm_value": value, "__pm_true": true}


def _call(name: str, *args: ast.expr) -> ast.Call:
    return ast.Call(ast.Name(name, ast.Load()), list(args), [])


def _is_compare(node: ast.AST) -> bool:
    return isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]).__name__ in _COMPARE


def _gives_logical(node: ast.AST) -> bool:
    """Whether node is a comparison, or & | ~ of comparisons, by its form alone."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
        return _gives_logical(node.left) and _gives_logical(node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        return _gives_logical(node.operand)
    return _is_compare(node)


class _Rewrite(ast.NodeTransformer):
    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        # a chained comparison, in and is stay Python's
        single = _is_compare(node)
        self.generic_visit(node)
        if not single:
            return node
        return _call("__pm_compare", ast.Constant(type(node.ops[0]).__name__), node.left, node.comparators[0])

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        # x ^ y is parsed as x ** +y (_safe_eval._translate_power)
        power_of_r = isinstance(node.op, ast.Pow) and isinstance(node.right, ast.UnaryOp) and \
            isinstance(node.right.op, ast.UAdd)
        self.generic_visit(node)
        if power_of_r:
            assert isinstance(node.right, ast.UnaryOp)
            return _call("__pm_power", node.left, node.right.operand)
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        logical = _gives_logical(node.slice)
        self.generic_visit(node)
        if logical:
            node.slice = _call("__pm_true", node.slice)
        return node

    def visit_Call(self, node: ast.Call) -> ast.expr:
        root: ast.expr = node.func
        while isinstance(root, ast.Attribute):
            root = root.value
        name = root.id if isinstance(root, ast.Name) else ""
        is_where = name in ("np", "numpy") and isinstance(node.func, ast.Attribute) and node.func.attr == "where"
        # a function of the caller (CONFIG['validate_expressions'] False) gets booleans
        own = name not in ("np", "numpy", "abs", "min", "max", "round", "float", "int", "bool")
        node.func = self.visit(node.func)
        node.args = [self.true(a) if own and _gives_logical(a) or is_where and i == 0 else self.visit(a)
                     for i, a in enumerate(node.args)]
        for kw in node.keywords:
            kw.value = self.true(kw.value) if own and _gives_logical(kw.value) else self.visit(kw.value)
        return node

    def true(self, node: ast.expr) -> ast.expr:
        """node as booleans, False where missing. numpy's comparisons but != are False with NaN,
        and so are & and | of them: they are left as they are, at no cost."""
        if _is_compare(node) and not isinstance(node.ops[0], ast.NotEq):  # type: ignore[attr-defined]
            self.generic_visit(node)
            return node
        if isinstance(node, ast.BinOp) and _gives_logical(node):
            node.left, node.right = self.true(node.left), self.true(node.right)
            return node
        return _call("__pm_true", self.visit(node))


def rewrite(tree: ast.Expression, logical: bool = False) -> ast.Expression:
    """The tree to compile for the parsed expression *tree* (which it changes). Its value is
    numbers, 1, 0 and NaN for a logical expression; with *logical* booleans, False where missing,
    or numbers for an expression that is not logical."""
    r = _Rewrite()
    tree.body = r.true(tree.body) if logical else _call("__pm_value", r.visit(tree.body))
    return ast.fix_missing_locations(tree)
