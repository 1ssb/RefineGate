"""PyTorch compatibility helpers.

The direct ``ExpressionProgram`` runtime is the performance path.  These
helpers are intentionally explicit compatibility/advisory surfaces.
"""

from __future__ import annotations

from typing import Any

import torch

from arraypull.expression.ir import ExpressionIR
from arraypull.runtime.program import ExpressionProgram


def tree_fold(leaves: torch.Tensor, spec: ExpressionIR | ExpressionProgram) -> torch.Tensor:
    program = spec if isinstance(spec, ExpressionProgram) else ExpressionProgram(spec)
    return program.evaluate(leaves)


def inspect_backend_record(record: dict[str, Any]) -> str:
    regions = record.get("regions", [])
    if not regions:
        return "No supported ArrayPull expression regions were matched."
    lines = []
    for index, region in enumerate(regions):
        decision = region.get("decision", {})
        lines.extend(
            [
                f"Matched expression region {index}:",
                f"  nodes: {region.get('used_nodes')}",
                f"  topology: balanced binary tree",
                f"  depth: {region.get('depth')}",
                f"  supported direct kernel: {decision.get('strategy') in {'whole_tree', 'chunked'} or int(region.get('depth', 99)) <= 5}",
                f"  automatic rewrite: {decision.get('rewrite')}",
                f"  decision: {decision.get('reason')}",
                "  suggested replacement: arraypull.ExpressionProgram.balanced_eml(...).value_and_grad(...)",
            ]
        )
    return "\n".join(lines)
