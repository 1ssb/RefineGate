"""Compact native mixed-operator expression IR."""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
from collections.abc import Iterable, Sequence


class Opcode(str, enum.Enum):
    VARIABLE = "variable"
    PARAMETER = "parameter"
    CONSTANT = "constant"
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    NEG = "neg"
    SQUARE = "square"
    EXP = "exp"
    LOG = "log"
    SIN = "sin"
    COS = "cos"


UNARY_OPS = frozenset({Opcode.NEG, Opcode.SQUARE, Opcode.EXP, Opcode.LOG, Opcode.SIN, Opcode.COS})
BINARY_OPS = frozenset({Opcode.ADD, Opcode.SUB, Opcode.MUL, Opcode.DIV})
LEAF_OPS = frozenset({Opcode.VARIABLE, Opcode.PARAMETER, Opcode.CONSTANT})


@dataclasses.dataclass(frozen=True)
class NativeNode:
    opcode: Opcode
    lhs: int = -1
    rhs: int = -1
    index: int = -1
    value: float = 0.0

    def to_metadata(self) -> dict[str, int | float | str]:
        return {
            "opcode": self.opcode.value,
            "lhs": self.lhs,
            "rhs": self.rhs,
            "index": self.index,
            "value": self.value,
        }


@dataclasses.dataclass(frozen=True)
class NativeExpressionIR:
    """Topologically ordered scalar expression graph."""

    nodes: tuple[NativeNode, ...]
    root: int
    variable_names: tuple[str, ...]
    parameter_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.nodes:
            raise ValueError("an expression must contain at least one node")
        if self.root < 0 or self.root >= len(self.nodes):
            raise ValueError("root is outside the node table")
        for node_index, node in enumerate(self.nodes):
            if node.opcode in UNARY_OPS:
                if node.lhs < 0 or node.lhs >= node_index:
                    raise ValueError(f"unary node {node_index} has a non-topological operand")
            elif node.opcode in BINARY_OPS:
                if node.lhs < 0 or node.lhs >= node_index or node.rhs < 0 or node.rhs >= node_index:
                    raise ValueError(f"binary node {node_index} has non-topological operands")
            elif node.opcode == Opcode.VARIABLE:
                if node.index < 0 or node.index >= len(self.variable_names):
                    raise ValueError(f"variable node {node_index} has invalid index {node.index}")
            elif node.opcode == Opcode.PARAMETER:
                if node.index < 0 or node.index >= len(self.parameter_names):
                    raise ValueError(f"parameter node {node_index} has invalid index {node.index}")
            elif node.opcode == Opcode.CONSTANT:
                if not math.isfinite(node.value):
                    raise ValueError("IR constants must be finite")
            else:
                raise ValueError(f"unsupported opcode {node.opcode}")

    @property
    def parameter_count(self) -> int:
        return len(self.parameter_names)

    @property
    def variable_count(self) -> int:
        return len(self.variable_names)

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def topology_hash(self) -> str:
        payload = {
            "nodes": [node.to_metadata() for node in self.nodes],
            "root": self.root,
            "variables": self.variable_names,
            "parameters": self.parameter_names,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def render(self, parameter_values: Sequence[float] | None = None) -> str:
        rendered: list[str] = []
        for node in self.nodes:
            if node.opcode == Opcode.VARIABLE:
                text = self.variable_names[node.index]
            elif node.opcode == Opcode.PARAMETER:
                text = (
                    f"{float(parameter_values[node.index]):.9g}"
                    if parameter_values is not None
                    else self.parameter_names[node.index]
                )
            elif node.opcode == Opcode.CONSTANT:
                text = f"{node.value:.9g}"
            elif node.opcode == Opcode.NEG:
                text = f"(-{rendered[node.lhs]})"
            elif node.opcode == Opcode.SQUARE:
                text = f"({rendered[node.lhs]}**2)"
            elif node.opcode in {Opcode.EXP, Opcode.LOG, Opcode.SIN, Opcode.COS}:
                text = f"{node.opcode.value}({rendered[node.lhs]})"
            else:
                symbol = {
                    Opcode.ADD: "+",
                    Opcode.SUB: "-",
                    Opcode.MUL: "*",
                    Opcode.DIV: "/",
                }[node.opcode]
                text = f"({rendered[node.lhs]} {symbol} {rendered[node.rhs]})"
            rendered.append(text)
        return rendered[self.root]

    def to_metadata(self) -> dict[str, object]:
        return {
            "nodes": [node.to_metadata() for node in self.nodes],
            "root": self.root,
            "variable_names": list(self.variable_names),
            "parameter_names": list(self.parameter_names),
            "topology_hash": self.topology_hash,
        }

    @classmethod
    def from_postfix(
        cls,
        tokens: Iterable[str | float | int],
        *,
        variables: Sequence[str],
        parameters: Sequence[str],
    ) -> "NativeExpressionIR":
        variable_names = tuple(str(name) for name in variables)
        parameter_names = tuple(str(name) for name in parameters)
        variable_lookup = {name: index for index, name in enumerate(variable_names)}
        parameter_lookup = {name: index for index, name in enumerate(parameter_names)}
        operator_lookup = {opcode.value: opcode for opcode in (*UNARY_OPS, *BINARY_OPS)}
        nodes: list[NativeNode] = []
        stack: list[int] = []

        for raw_token in tokens:
            token = str(raw_token)
            normalized = token.lower()
            if normalized in operator_lookup:
                opcode = operator_lookup[normalized]
                if opcode in UNARY_OPS:
                    if not stack:
                        raise ValueError(f"postfix operator {token!r} has no operand")
                    lhs = stack.pop()
                    nodes.append(NativeNode(opcode=opcode, lhs=lhs))
                else:
                    if len(stack) < 2:
                        raise ValueError(f"postfix operator {token!r} has fewer than two operands")
                    rhs = stack.pop()
                    lhs = stack.pop()
                    nodes.append(NativeNode(opcode=opcode, lhs=lhs, rhs=rhs))
                stack.append(len(nodes) - 1)
            elif token in variable_lookup:
                nodes.append(NativeNode(opcode=Opcode.VARIABLE, index=variable_lookup[token]))
                stack.append(len(nodes) - 1)
            elif token in parameter_lookup:
                nodes.append(NativeNode(opcode=Opcode.PARAMETER, index=parameter_lookup[token]))
                stack.append(len(nodes) - 1)
            else:
                try:
                    value = float(raw_token)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"unknown postfix token {raw_token!r}") from exc
                nodes.append(NativeNode(opcode=Opcode.CONSTANT, value=value))
                stack.append(len(nodes) - 1)

        if len(stack) != 1:
            raise ValueError(f"postfix expression left {len(stack)} values on the stack")
        return cls(
            nodes=tuple(nodes),
            root=stack[0],
            variable_names=variable_names,
            parameter_names=parameter_names,
        )
