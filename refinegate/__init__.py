"""RefineGate: budgeted high-fidelity evaluation for symbolic regression."""

from refinegate.budget import Budget, BudgetAllocation
from refinegate.evaluation import GateDecision, ReplayReport, evaluate_replay
from refinegate.features import CandidateFeatures, ProbeObservation
from refinegate.oracle_fit import OracleFitResult
from refinegate.trajectory import CandidateRecord, PoolKey

__all__ = [
    "Budget",
    "BudgetAllocation",
    "CandidateFeatures",
    "CandidateRecord",
    "GateDecision",
    "OracleFitResult",
    "PoolKey",
    "ProbeObservation",
    "ReplayReport",
    "evaluate_replay",
]

__version__ = "0.1.0"
