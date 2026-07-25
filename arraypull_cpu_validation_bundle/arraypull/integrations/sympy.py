"""SymPy import and export for native expression programs."""

from __future__ import annotations

from collections.abc import Sequence

from arraypull.expression.native_ir import NativeExpressionIR, NativeNode, Opcode


def native_ir_from_sympy(
    expression,
    *,
    variables: Sequence,
    parameters: Sequence,
) -> NativeExpressionIR:
    """Convert a disciplined SymPy scalar expression to ArrayPull native IR."""
    import sympy as sp

    variable_symbols = tuple(sp.Symbol(str(item)) if isinstance(item, str) else item for item in variables)
    parameter_symbols = tuple(sp.Symbol(str(item)) if isinstance(item, str) else item for item in parameters)
    variable_lookup = {symbol: index for index, symbol in enumerate(variable_symbols)}
    parameter_lookup = {symbol: index for index, symbol in enumerate(parameter_symbols)}
    nodes: list[NativeNode] = []
    memo: dict[object, int] = {}

    def append(expr) -> int:
        if expr in memo:
            return memo[expr]
        if expr in variable_lookup:
            node = NativeNode(Opcode.VARIABLE, index=variable_lookup[expr])
        elif expr in parameter_lookup:
            node = NativeNode(Opcode.PARAMETER, index=parameter_lookup[expr])
        elif expr.is_Number:
            node = NativeNode(Opcode.CONSTANT, value=float(expr))
        elif expr.func == sp.Add:
            args = list(expr.args)
            current = append(args[0])
            for item in args[1:]:
                rhs = append(item)
                nodes.append(NativeNode(Opcode.ADD, lhs=current, rhs=rhs))
                current = len(nodes) - 1
            memo[expr] = current
            return current
        elif expr.func == sp.Mul:
            args = list(expr.args)
            current = append(args[0])
            for item in args[1:]:
                rhs = append(item)
                nodes.append(NativeNode(Opcode.MUL, lhs=current, rhs=rhs))
                current = len(nodes) - 1
            memo[expr] = current
            return current
        elif expr.func == sp.Pow and expr.args[1] == 2:
            node = NativeNode(Opcode.SQUARE, lhs=append(expr.args[0]))
        elif expr.func == sp.Pow and expr.args[1] == -1:
            one = append(sp.Integer(1))
            node = NativeNode(Opcode.DIV, lhs=one, rhs=append(expr.args[0]))
        elif expr.func == sp.exp:
            node = NativeNode(Opcode.EXP, lhs=append(expr.args[0]))
        elif expr.func == sp.log:
            node = NativeNode(Opcode.LOG, lhs=append(expr.args[0]))
        elif expr.func == sp.sin:
            node = NativeNode(Opcode.SIN, lhs=append(expr.args[0]))
        elif expr.func == sp.cos:
            node = NativeNode(Opcode.COS, lhs=append(expr.args[0]))
        else:
            unsupported = sorted(str(symbol) for symbol in expr.free_symbols - set(variable_symbols) - set(parameter_symbols))
            detail = f"; undeclared symbols: {unsupported}" if unsupported else ""
            raise ValueError(f"unsupported SymPy expression node {expr.func}{detail}")
        nodes.append(node)
        index = len(nodes) - 1
        memo[expr] = index
        return index

    root = append(sp.sympify(expression))
    return NativeExpressionIR(
        nodes=tuple(nodes),
        root=root,
        variable_names=tuple(str(symbol) for symbol in variable_symbols),
        parameter_names=tuple(str(symbol) for symbol in parameter_symbols),
    )


def native_ir_to_sympy(
    ir: NativeExpressionIR,
    *,
    parameter_values: Sequence[float] | None = None,
):
    """Export native IR as a simplifiable SymPy expression."""
    import sympy as sp

    variables = tuple(sp.Symbol(name) for name in ir.variable_names)
    parameters = tuple(sp.Symbol(name) for name in ir.parameter_names)
    expressions: list[object] = []
    for node in ir.nodes:
        if node.opcode == Opcode.VARIABLE:
            value = variables[node.index]
        elif node.opcode == Opcode.PARAMETER:
            value = (
                sp.Float(float(parameter_values[node.index]))
                if parameter_values is not None
                else parameters[node.index]
            )
        elif node.opcode == Opcode.CONSTANT:
            value = sp.Float(node.value)
        elif node.opcode == Opcode.ADD:
            value = expressions[node.lhs] + expressions[node.rhs]
        elif node.opcode == Opcode.SUB:
            value = expressions[node.lhs] - expressions[node.rhs]
        elif node.opcode == Opcode.MUL:
            value = expressions[node.lhs] * expressions[node.rhs]
        elif node.opcode == Opcode.DIV:
            value = expressions[node.lhs] / expressions[node.rhs]
        elif node.opcode == Opcode.NEG:
            value = -expressions[node.lhs]
        elif node.opcode == Opcode.SQUARE:
            value = expressions[node.lhs] ** 2
        elif node.opcode == Opcode.EXP:
            value = sp.exp(expressions[node.lhs])
        elif node.opcode == Opcode.LOG:
            value = sp.log(expressions[node.lhs])
        elif node.opcode == Opcode.SIN:
            value = sp.sin(expressions[node.lhs])
        elif node.opcode == Opcode.COS:
            value = sp.cos(expressions[node.lhs])
        else:  # pragma: no cover - IR validation prevents this branch.
            raise AssertionError(node.opcode)
        expressions.append(value)
    return sp.simplify(expressions[ir.root])
