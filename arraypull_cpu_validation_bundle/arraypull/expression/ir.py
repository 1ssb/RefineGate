"""Compact expression IR for the explicit ArrayPull runtime."""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Any

import torch


EML_OPCODE = 1


@dataclasses.dataclass(frozen=True)
class ExpressionIR:
    """Static expression topology.

    The current executable subset is a balanced homogeneous EML tree.  The
    fields are intentionally shaped like the planned mixed-operator IR so tests
    and benchmarks can start depending on preserved topology instead of an
    expanded FX graph.
    """

    opcodes: torch.Tensor
    lhs: torch.Tensor
    rhs: torch.Tensor
    leaf_sources: torch.Tensor
    parameter_slots: torch.Tensor
    root: int
    topology_hash: str
    domain_contracts: tuple[str, ...] = ("log_right_positive_or_nan",)
    operator_family: str = "eml"
    depth: int | None = None
    alpha: float = 0.01

    @property
    def leaf_count(self) -> int:
        return int(self.leaf_sources.numel())

    @classmethod
    def balanced_eml(cls, depth: int, *, alpha: float = 0.01) -> "ExpressionIR":
        depth = int(depth)
        if depth < 1:
            raise ValueError("depth must be positive")
        leaf_count = 1 << depth
        internal_count = leaf_count - 1
        opcodes = torch.full((internal_count,), EML_OPCODE, dtype=torch.int16)
        lhs = torch.empty((internal_count,), dtype=torch.int32)
        rhs = torch.empty((internal_count,), dtype=torch.int32)
        next_node = leaf_count
        row = list(range(leaf_count))
        cursor = 0
        while len(row) > 1:
            next_row = []
            for index in range(0, len(row), 2):
                lhs[cursor] = row[index]
                rhs[cursor] = row[index + 1]
                next_row.append(next_node)
                cursor += 1
                next_node += 1
            row = next_row
        root = row[0]
        digest = hashlib.sha256()
        digest.update(b"balanced_eml")
        digest.update(str(depth).encode("ascii"))
        digest.update(str(float(alpha)).encode("ascii"))
        return cls(
            opcodes=opcodes,
            lhs=lhs,
            rhs=rhs,
            leaf_sources=torch.arange(leaf_count, dtype=torch.int32),
            parameter_slots=torch.empty((0,), dtype=torch.int32),
            root=int(root),
            topology_hash=digest.hexdigest(),
            depth=depth,
            alpha=float(alpha),
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "operator_family": self.operator_family,
            "depth": self.depth,
            "leaf_count": self.leaf_count,
            "root": int(self.root),
            "topology_hash": self.topology_hash,
            "domain_contracts": list(self.domain_contracts),
            "parameter_slots": int(self.parameter_slots.numel()),
        }
