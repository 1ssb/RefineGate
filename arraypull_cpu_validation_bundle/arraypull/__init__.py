"""ArrayPull expression-program runtime.

The public GPU-facing product boundary is an explicit static expression
program, not a transparent PyTorch backend. The runtime supports fused
homogeneous EML forests and a mixed-operator materialized correctness tier.
"""

from __future__ import annotations

from .expression.forest import (
    LEAF_ONE,
    LEAF_PARAMETER,
    LEAF_VARIABLE,
    ExpressionForest,
    ExpressionForestCollection,
    random_eml_forest,
    score_and_grad,
)
from .expression.ir import ExpressionIR
from .expression.mixed_ir import PackedOpcode, ProgramBatch
from .expression.native_ir import NativeExpressionIR, NativeNode, Opcode
from .runtime.constant_refiner import ConstantRefiner, refine_constants
from .runtime.formula import FormulaProgram, compile_formula, compile_sympy
from .runtime.program import ExpressionProgram, compile_expression
from .search.lookahead import LookaheadResult, gauss_newton_lookahead

__all__ = [
    "ConstantRefiner",
    "ExpressionForest",
    "ExpressionForestCollection",
    "ExpressionIR",
    "ExpressionProgram",
    "FormulaProgram",
    "LEAF_ONE",
    "LEAF_PARAMETER",
    "LEAF_VARIABLE",
    "LookaheadResult",
    "NativeExpressionIR",
    "NativeNode",
    "Opcode",
    "PackedOpcode",
    "ProgramBatch",
    "compile_expression",
    "compile_formula",
    "compile_sympy",
    "random_eml_forest",
    "refine_constants",
    "score_and_grad",
    "gauss_newton_lookahead",
]
