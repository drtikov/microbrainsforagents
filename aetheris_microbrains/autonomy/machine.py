"""Restricted integer expression interpreter. Never imports or evaluates subject code."""

import ast
import copy
import json
import operator
import sys

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
SWAPS = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
}


def scalar(value):
    if value is not None and (type(value) is not int or abs(value) > 2**31 - 1):
        raise ValueError("expected bounded integer or null")
    return value


def parse(source):
    if (
        type(source) is not str
        or len(source) > 2048
        or not source.isascii()
        or len(source.splitlines()) > 40
    ):
        raise ValueError("unsupported source")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("invalid source") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("expected one function")
    fn = tree.body[0]
    a = fn.args
    names = [p.arg for p in a.args]
    if (
        fn.decorator_list
        or fn.returns
        or getattr(fn, "type_params", None)
        or a.posonlyargs
        or a.kwonlyargs
        or a.defaults
        or a.kwarg
        or a.vararg
        or any(p.annotation for p in a.args)
        or not 1 <= len(names) <= 3
        or len(set(names)) != len(names)
        or len(fn.body) != 1
        or not isinstance(fn.body[0], ast.Return)
    ):
        raise ValueError("unsupported signature or body")
    expr = fn.body[0].value
    if expr is None or sum(1 for _ in ast.walk(expr)) > 64:
        raise ValueError("expression size")
    for n in ast.walk(expr):
        if isinstance(n, ast.Constant):
            scalar(n.value)
        elif isinstance(n, ast.Name):
            if n.id not in names:
                raise ValueError("unknown variable")
        elif isinstance(n, ast.Compare):
            if len(n.ops) != 1:
                raise ValueError("chained comparison")
        elif type(n) not in (
            *OPS,
            ast.Load,
            ast.BinOp,
            ast.UnaryOp,
            ast.USub,
            ast.IfExp,
        ):
            raise ValueError("unsupported operation")
    return (fn.name, names), expr


def compute(source, inputs):
    (_, names), expr = parse(source)

    def visit(n, env):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, ast.IfExp):
            return visit(n.body if visit(n.test, env) else n.orelse, env)
        if isinstance(n, ast.UnaryOp):
            return scalar(-visit(n.operand, env))
        if isinstance(n, ast.Compare):
            return OPS[type(n.ops[0])](visit(n.left, env), visit(n.comparators[0], env))
        return scalar(OPS[type(n.op)](visit(n.left, env), visit(n.right, env)))

    out = []
    for args in inputs:
        if len(args) != len(names):
            raise ValueError("wrong arity")
        out.append(scalar(visit(expr, dict(zip(names, map(scalar, args))))))
    return out


def mutations(source, expected):
    """Finite search over constants, branch boundaries and nullable alternatives."""
    (name, args), expr = parse(source)

    def render(body):
        return f"def {name}({', '.join(args)}):\n    return {ast.unparse(body)}\n"

    yield "constant", render(ast.Constant(value=expected))
    for index, node in enumerate(ast.walk(expr)):
        if isinstance(node, ast.IfExp):
            for field in ("orelse", "body"):
                if (
                    not isinstance(getattr(node, field), ast.Constant)
                    or getattr(node, field).value != expected
                ):
                    changed = copy.deepcopy(expr)
                    setattr(
                        list(ast.walk(changed))[index],
                        field,
                        ast.Constant(value=expected),
                    )
                    yield "branch", render(changed)
        if isinstance(node, (ast.BinOp, ast.Compare)):
            changed = copy.deepcopy(expr)
            n = list(ast.walk(changed))[index]
            if isinstance(n, ast.Compare):
                n.ops[0] = SWAPS[type(n.ops[0])]()
            elif type(n.op) in SWAPS:
                n.op = SWAPS[type(n.op)]()
            else:
                continue
            yield "operator", render(changed)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            for delta in (1, -1):
                changed = copy.deepcopy(expr)
                list(ast.walk(changed))[index].value += delta
                yield "boundary", render(changed)


if __name__ == "__main__":
    source, batch = json.loads(sys.stdin.buffer.read(32768))
    try:
        print(json.dumps(compute(source, batch)))
    except (TypeError, ValueError, ArithmeticError):
        print("null")
