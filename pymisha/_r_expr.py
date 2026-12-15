"""Translate numeric R calls before normal expression validation."""
from __future__ import annotations

import ast
import re

from ._safe_eval import _normalize_logical_precedence

_CALL = re.compile(r"(?<![\w.])(?:ifelse|plogis|pmax|pmin)\s*\(")


def _np(name: str, *args: ast.expr) -> ast.Call:
    return ast.Call(ast.Attribute(ast.Name("np", ast.Load()), name, ast.Load()), list(args), [])


class _Translate(ast.NodeTransformer):
    def visit_Call(self, node: ast.Call) -> ast.expr:
        self.generic_visit(node)
        if not isinstance(node.func, ast.Name):
            return node
        name, args = node.func.id, node.args
        if name == "plogis":
            if len(args) != 1 or node.keywords:
                raise ValueError("plogis takes one argument")
            neg = ast.BinOp(ast.Constant(-1.0), ast.Mult(), args[0])
            return ast.BinOp(ast.Constant(1.0), ast.Div(), ast.BinOp(ast.Constant(1.0), ast.Add(), _np("exp", neg)))
        if name == "ifelse":
            if len(args) != 3 or node.keywords:
                raise ValueError("ifelse takes a condition and two values")
            test, yes, no = args
            # Comparisons turn NaN into True or False. Check both operands before that loss.
            if any(isinstance(n, (ast.BoolOp, ast.BitAnd, ast.BitOr, ast.Invert)) for n in ast.walk(test)):
                raise ValueError("ifelse requires a numeric test or a single comparison")
            missing: ast.expr
            if isinstance(test, ast.Compare):
                if len(test.ops) != 1:
                    raise ValueError("ifelse requires a single comparison")
                missing = ast.BinOp(_np("isnan", test.left), ast.BitOr(), _np("isnan", test.comparators[0]))
            else:
                missing = _np("isnan", test)
                test = ast.Compare(test, [ast.NotEq()], [ast.Constant(0)])
            return _np("where", missing, ast.Attribute(ast.Name("np", ast.Load()), "nan", ast.Load()),
                       _np("where", test, yes, no))
        if name in ("pmin", "pmax"):
            if not args or len(node.keywords) > 1:
                raise ValueError(f"{name} needs values and optionally na.rm")
            remove = False
            if node.keywords:
                kw = node.keywords[0]
                if kw.arg != "na_rm" or not isinstance(kw.value, ast.Name) or kw.value.id not in ("TRUE", "FALSE"):
                    raise ValueError(f"{name} expects na.rm=TRUE or na.rm=FALSE")
                remove = kw.value.id == "TRUE"
            fn = ("f" + name[1:]) if remove else name[1:] + "imum"
            out = args[0]
            for arg in args[1:]:
                out = _np(fn, out, arg)
            return out
        return node


def translate(expr: str) -> str:
    """Preserve ordinary Python expressions. Only handle R's numeric, elementwise subset."""
    if not isinstance(expr, str) or not _CALL.search(expr):
        return expr
    source = re.sub(r"\bna\.rm\s*=", "na_rm=", expr.strip())
    try:
        tree = ast.parse(_normalize_logical_precedence(source), mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid expression containing an R function") from exc
    return ast.unparse(_Translate().visit(tree))
