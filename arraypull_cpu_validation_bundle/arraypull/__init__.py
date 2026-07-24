"""ArrayPull expression-program runtime.

The public GPU-facing product boundary is an explicit static expression
program, not a transparent PyTorch backend.  The initial implementation here
supports balanced homogeneous EML trees and expression forests; broader native
operator IR/codegen is tracked in ``EXPRESSION_PROGRAM_ROADMAP.md``.
"""

from __future__ import annotations

from .expression.forest import ExpressionForest
from .expression.ir import ExpressionIR
from .runtime.program import ExpressionProgram, compile_expression

__all__ = ["ExpressionForest", "ExpressionIR", "ExpressionProgram", "compile_expression"]
