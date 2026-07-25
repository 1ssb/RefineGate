"""Packed postfix representation for heterogeneous expression populations."""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import struct
from collections.abc import Sequence

import torch

from arraypull.expression.native_ir import (
    BINARY_OPS,
    LEAF_OPS,
    UNARY_OPS,
    NativeExpressionIR,
    NativeNode,
    Opcode,
)


class PackedOpcode(enum.IntEnum):
    PAD = 0
    VARIABLE = 1
    PARAMETER = 2
    CONSTANT = 3
    ADD = 4
    SUB = 5
    MUL = 6
    DIV = 7
    NEG = 8
    SQUARE = 9
    EXP = 10
    LOG = 11
    SIN = 12
    COS = 13


PACKED_OPCODE = {
    Opcode.VARIABLE: PackedOpcode.VARIABLE,
    Opcode.PARAMETER: PackedOpcode.PARAMETER,
    Opcode.CONSTANT: PackedOpcode.CONSTANT,
    Opcode.ADD: PackedOpcode.ADD,
    Opcode.SUB: PackedOpcode.SUB,
    Opcode.MUL: PackedOpcode.MUL,
    Opcode.DIV: PackedOpcode.DIV,
    Opcode.NEG: PackedOpcode.NEG,
    Opcode.SQUARE: PackedOpcode.SQUARE,
    Opcode.EXP: PackedOpcode.EXP,
    Opcode.LOG: PackedOpcode.LOG,
    Opcode.SIN: PackedOpcode.SIN,
    Opcode.COS: PackedOpcode.COS,
}


def _postorder_nodes(ir: NativeExpressionIR) -> list[NativeNode]:
    nodes: list[NativeNode] = []

    def visit(index: int) -> None:
        node = ir.nodes[index]
        if node.opcode in UNARY_OPS:
            visit(node.lhs)
        elif node.opcode in BINARY_OPS:
            visit(node.lhs)
            visit(node.rhs)
        nodes.append(node)

    visit(ir.root)
    return nodes


def _stack_depth(nodes: Sequence[NativeNode]) -> int:
    pointer = 0
    maximum = 0
    for node in nodes:
        if node.opcode in LEAF_OPS:
            pointer += 1
        elif node.opcode in UNARY_OPS:
            if pointer < 1:
                raise ValueError("postfix program has a unary stack underflow")
        elif node.opcode in BINARY_OPS:
            if pointer < 2:
                raise ValueError("postfix program has a binary stack underflow")
            pointer -= 1
        else:  # pragma: no cover - NativeExpressionIR validates opcodes.
            raise ValueError(f"unsupported opcode {node.opcode}")
        maximum = max(maximum, pointer)
    if pointer != 1:
        raise ValueError(f"postfix program ends with stack depth {pointer}, expected one")
    return maximum


def _signature(nodes: Sequence[NativeNode], variable_count: int, parameter_count: int) -> str:
    digest = hashlib.sha256()
    digest.update(struct.pack("<HH", variable_count, parameter_count))
    for node in nodes:
        packed = PACKED_OPCODE[node.opcode]
        digest.update(struct.pack("<B", int(packed)))
        if node.opcode in {Opcode.VARIABLE, Opcode.PARAMETER}:
            digest.update(struct.pack("<h", int(node.index)))
        elif node.opcode == Opcode.CONSTANT:
            digest.update(struct.pack("<d", float(node.value)))
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class ProgramBatch:
    """A padded batch of valid postfix programs."""

    opcodes: torch.Tensor
    operands: torch.Tensor
    constants: torch.Tensor
    lengths: torch.Tensor
    parameters: torch.Tensor
    active_parameter_mask: torch.Tensor
    complexities: torch.Tensor
    variable_names: tuple[str, ...]
    parameter_names: tuple[str, ...]
    signatures: tuple[str, ...]
    irs: tuple[NativeExpressionIR, ...] = dataclasses.field(repr=False)
    max_stack: int = 0

    def __post_init__(self) -> None:
        if self.opcodes.ndim != 2:
            raise ValueError("opcodes must be [programs, max_nodes]")
        if tuple(self.operands.shape) != tuple(self.opcodes.shape):
            raise ValueError("operands must match opcodes")
        if tuple(self.constants.shape) != tuple(self.opcodes.shape):
            raise ValueError("constants must match opcodes")
        programs, max_nodes = map(int, self.opcodes.shape)
        if tuple(self.lengths.shape) != (programs,):
            raise ValueError("lengths must be [programs]")
        if self.parameters.ndim != 2 or int(self.parameters.shape[0]) != programs:
            raise ValueError("parameters must be [programs, parameter_slots]")
        if tuple(self.active_parameter_mask.shape) != tuple(self.parameters.shape):
            raise ValueError("active_parameter_mask must match parameters")
        if tuple(self.complexities.shape) != (programs,):
            raise ValueError("complexities must be [programs]")
        if len(self.signatures) != programs or len(self.irs) != programs:
            raise ValueError("signature and IR metadata must contain one item per program")
        if programs <= 0 or max_nodes <= 0:
            raise ValueError("ProgramBatch cannot be empty")
        if self.max_stack <= 0:
            raise ValueError("max_stack must be positive")
        if int(torch.min(self.lengths).detach().cpu()) <= 0:
            raise ValueError("program lengths must be positive")
        if int(torch.max(self.lengths).detach().cpu()) > max_nodes:
            raise ValueError("a program length exceeds max_nodes")
        if self.opcodes.dtype != torch.int8:
            raise TypeError("opcodes must use int8")
        if self.operands.dtype != torch.int16 or self.lengths.dtype != torch.int16:
            raise TypeError("operands and lengths must use int16")
        if self.parameters.dtype != self.constants.dtype:
            raise TypeError("parameters and constants must have the same dtype")

    @property
    def programs(self) -> int:
        return int(self.opcodes.shape[0])

    @property
    def max_nodes(self) -> int:
        return int(self.opcodes.shape[1])

    @property
    def parameter_slots(self) -> int:
        return int(self.parameters.shape[1])

    @property
    def variable_count(self) -> int:
        return len(self.variable_names)

    @property
    def unique_signatures(self) -> int:
        return len(set(self.signatures))

    @property
    def reuse_ratio(self) -> float:
        return self.programs / self.unique_signatures

    @property
    def signature_entropy(self) -> float:
        counts: dict[str, int] = {}
        for signature in self.signatures:
            counts[signature] = counts.get(signature, 0) + 1
        probabilities = torch.tensor(
            [count / self.programs for count in counts.values()],
            dtype=torch.float64,
        )
        return float(-(probabilities * torch.log(probabilities)).sum())

    def to(self, device: torch.device | str) -> "ProgramBatch":
        return dataclasses.replace(
            self,
            opcodes=self.opcodes.to(device),
            operands=self.operands.to(device),
            constants=self.constants.to(device),
            lengths=self.lengths.to(device),
            parameters=self.parameters.to(device),
            active_parameter_mask=self.active_parameter_mask.to(device),
            complexities=self.complexities.to(device),
        )

    def with_parameters(self, parameters: torch.Tensor) -> "ProgramBatch":
        if tuple(parameters.shape) != tuple(self.parameters.shape):
            raise ValueError(
                f"expected parameters shaped {tuple(self.parameters.shape)}, got {tuple(parameters.shape)}"
            )
        return dataclasses.replace(self, parameters=parameters)

    @classmethod
    def from_irs(
        cls,
        irs: Sequence[NativeExpressionIR],
        parameters: torch.Tensor | Sequence[Sequence[float]],
        *,
        max_nodes: int | None = None,
        max_stack: int | None = None,
        parameter_slots: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> "ProgramBatch":
        if not irs:
            raise ValueError("at least one IR is required")
        variable_names = irs[0].variable_names
        if any(ir.variable_names != variable_names for ir in irs):
            raise ValueError("all programs must use the same ordered variable names")
        inferred_slots = max(ir.parameter_count for ir in irs)
        slots = inferred_slots if parameter_slots is None else int(parameter_slots)
        if slots < inferred_slots:
            raise ValueError("parameter_slots is smaller than an IR parameter count")
        if slots <= 0 or slots > 8:
            raise ValueError("heterogeneous execution currently supports 1-8 parameter slots")

        postfix = [_postorder_nodes(ir) for ir in irs]
        lengths_list = [len(nodes) for nodes in postfix]
        padded_nodes = max(lengths_list) if max_nodes is None else int(max_nodes)
        if padded_nodes < max(lengths_list):
            raise ValueError("max_nodes is smaller than a program")
        stack_depths = [_stack_depth(nodes) for nodes in postfix]
        required_stack = max(stack_depths)
        padded_stack = required_stack if max_stack is None else int(max_stack)
        if padded_stack < required_stack:
            raise ValueError("max_stack is smaller than a program stack requirement")
        if padded_stack > 12:
            raise ValueError("max_stack exceeds the fused interpreter limit")
        programs = len(irs)

        opcodes = torch.zeros((programs, padded_nodes), dtype=torch.int8)
        operands = torch.full((programs, padded_nodes), -1, dtype=torch.int16)
        constants = torch.zeros((programs, padded_nodes), dtype=dtype)
        active = torch.zeros((programs, slots), dtype=torch.bool)
        signatures: list[str] = []
        for program_index, (ir, nodes) in enumerate(zip(irs, postfix, strict=True)):
            for node_index, node in enumerate(nodes):
                opcodes[program_index, node_index] = int(PACKED_OPCODE[node.opcode])
                if node.opcode in {Opcode.VARIABLE, Opcode.PARAMETER}:
                    operands[program_index, node_index] = int(node.index)
                elif node.opcode == Opcode.CONSTANT:
                    constants[program_index, node_index] = float(node.value)
                if node.opcode == Opcode.PARAMETER:
                    active[program_index, node.index] = True
            signatures.append(_signature(nodes, len(variable_names), slots))

        parameter_tensor = torch.as_tensor(parameters, dtype=dtype)
        if parameter_tensor.ndim != 2 or int(parameter_tensor.shape[0]) != programs:
            raise ValueError("parameters must have one row per program")
        if int(parameter_tensor.shape[1]) > slots:
            raise ValueError("parameters contain more columns than parameter_slots")
        if int(parameter_tensor.shape[1]) < slots:
            padded = torch.zeros((programs, slots), dtype=dtype)
            padded[:, : int(parameter_tensor.shape[1])] = parameter_tensor
            parameter_tensor = padded

        return cls(
            opcodes=opcodes.to(device),
            operands=operands.to(device),
            constants=constants.to(device),
            lengths=torch.tensor(lengths_list, dtype=torch.int16, device=device),
            parameters=parameter_tensor.to(device),
            active_parameter_mask=active.to(device),
            complexities=torch.tensor(lengths_list, dtype=dtype, device=device),
            variable_names=tuple(variable_names),
            parameter_names=tuple(f"p{index}" for index in range(slots)),
            signatures=tuple(signatures),
            irs=tuple(irs),
            max_stack=padded_stack,
        )
