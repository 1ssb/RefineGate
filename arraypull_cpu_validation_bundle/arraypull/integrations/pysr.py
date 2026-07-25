"""Optional PySR integration for the CurvSift transfer experiment.

PySR is deliberately not an ArrayPull dependency.  This module imports PySR
only when :class:`PySRAdapter` constructs an estimator, so configuration,
planning, and unit tests remain usable without Julia or PySR installed.

PySR's documented custom-scoring surface is the ``loss_function`` (or
``loss_function_expression``) constructor argument.  Both accept Julia source,
not an arbitrary Python callback.  The protocol below models that boundary
directly.  A backend bridge must therefore provide a tested Julia objective;
post-hoc reranking of ``equations_`` is intentionally not presented as a
CurvSift search arm because it cannot affect PySR's evolutionary decisions.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, runtime_checkable


OBJECTIVE_PROTOCOL_VERSION = "curvsift-pysr-objective-v1"
_OBJECTIVE_ARGUMENTS = frozenset({"loss_function", "loss_function_expression"})


class TransferArm(str, Enum):
    """Predeclared arms in the PySR transfer study."""

    NATIVE = "pysr_native"
    MATCHED_XLA = "pysr_xla_curvsift"
    ARRAYPULL = "pysr_arraypull_curvsift"

    @property
    def uses_curvsift(self) -> bool:
        return self is not TransferArm.NATIVE


class PySRUnavailableError(RuntimeError):
    """Raised only when execution is requested without a usable PySR install."""


class InvalidScoringHookError(ValueError):
    """Raised when a hook cannot represent the requested study arm."""


@dataclasses.dataclass(frozen=True)
class ScoringContext:
    """Immutable identifiers available to a scoring-hook implementation."""

    task_id: str
    seed: int
    run_id: str
    precision_bits: int


@dataclasses.dataclass(frozen=True)
class ObjectiveBinding:
    """Public PySR objective arguments plus auditable backend provenance."""

    arm: TransferArm
    implementation_id: str
    pysr_arguments: Mapping[str, str]
    protocol_version: str = OBJECTIVE_PROTOCOL_VERSION
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.arm.uses_curvsift:
            raise InvalidScoringHookError(
                "the native arm must use PySR's native objective"
            )
        if self.protocol_version != OBJECTIVE_PROTOCOL_VERSION:
            raise InvalidScoringHookError(
                f"unsupported objective protocol {self.protocol_version!r}"
            )
        if not self.implementation_id.strip():
            raise InvalidScoringHookError(
                "implementation_id must identify the backend bridge"
            )
        arguments = dict(self.pysr_arguments)
        if set(arguments) not in (
            {"loss_function"},
            {"loss_function_expression"},
        ):
            raise InvalidScoringHookError(
                "a hook must provide exactly one documented PySR objective "
                "argument: loss_function or loss_function_expression"
            )
        source = next(iter(arguments.values()))
        if not isinstance(source, str) or not source.strip():
            raise InvalidScoringHookError(
                "the PySR objective must be non-empty Julia source"
            )

    @property
    def source_sha256(self) -> str:
        source = next(iter(self.pysr_arguments.values()))
        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    def provenance(self) -> dict[str, Any]:
        return {
            "arm": self.arm.value,
            "implementation_id": self.implementation_id,
            "protocol_version": self.protocol_version,
            "objective_argument": next(iter(self.pysr_arguments)),
            "objective_source_sha256": self.source_sha256,
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class PySRScoringHook(Protocol):
    """Backend bridge that binds CurvSift to PySR's public objective API."""

    arm: TransferArm

    def bind(self, context: ScoringContext) -> ObjectiveBinding:
        """Return the objective used for every search decision in this run."""


@dataclasses.dataclass(frozen=True)
class StaticJuliaObjectiveHook:
    """A file-backed, checksum-audited PySR objective hook.

    The source is injected only through PySR's documented constructor
    arguments.  The implementation ID must distinguish the matched-XLA and
    ArrayPull bridges in result provenance.
    """

    arm: TransferArm
    implementation_id: str
    source: str
    objective_argument: str = "loss_function"
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.arm.uses_curvsift:
            raise InvalidScoringHookError(
                "StaticJuliaObjectiveHook is only valid for CurvSift arms"
            )
        if self.objective_argument not in _OBJECTIVE_ARGUMENTS:
            raise InvalidScoringHookError(
                f"unsupported objective argument {self.objective_argument!r}"
            )

    @classmethod
    def from_file(
        cls,
        *,
        arm: TransferArm | str,
        implementation_id: str,
        path: str | Path,
        objective_argument: str = "loss_function",
        metadata: Mapping[str, Any] | None = None,
    ) -> StaticJuliaObjectiveHook:
        objective_path = Path(path).resolve()
        source = objective_path.read_text(encoding="utf-8")
        provenance = dict(metadata or {})
        provenance["objective_source_path"] = str(objective_path)
        return cls(
            arm=TransferArm(arm),
            implementation_id=implementation_id,
            source=source,
            objective_argument=objective_argument,
            metadata=provenance,
        )

    def bind(self, context: ScoringContext) -> ObjectiveBinding:
        metadata = {
            **dict(self.metadata),
            "task_id": context.task_id,
            "seed": int(context.seed),
            "precision_bits": int(context.precision_bits),
        }
        return ObjectiveBinding(
            arm=self.arm,
            implementation_id=self.implementation_id,
            pysr_arguments={self.objective_argument: self.source},
            metadata=metadata,
        )


def _load_pysr() -> ModuleType:
    try:
        return importlib.import_module("pysr")
    except Exception as exc:
        raise PySRUnavailableError(
            "PySR execution requires the optional `pysr` package and a "
            "working Julia runtime; planning and dry-runs do not"
        ) from exc


def pysr_version() -> str | None:
    """Return the installed PySR version without importing PySR, if available."""

    try:
        from importlib.metadata import version

        return version("pysr")
    except Exception:
        return None


class PySRAdapter:
    """Construct and fit PySR through documented ``PySRRegressor`` methods."""

    def __init__(
        self,
        *,
        arm: TransferArm | str,
        estimator_arguments: Mapping[str, Any],
        scoring_hook: PySRScoringHook | None = None,
        regressor_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.arm = TransferArm(arm)
        self.estimator_arguments = dict(estimator_arguments)
        self.scoring_hook = scoring_hook
        self._regressor_factory = regressor_factory
        self._last_binding: ObjectiveBinding | None = None
        self._validate_static_configuration()

    def _validate_static_configuration(self) -> None:
        forbidden = _OBJECTIVE_ARGUMENTS.intersection(self.estimator_arguments)
        if forbidden:
            raise InvalidScoringHookError(
                "objective arguments belong to the scoring hook, not the "
                f"shared estimator configuration: {sorted(forbidden)}"
            )
        if self.arm.uses_curvsift and self.scoring_hook is None:
            raise InvalidScoringHookError(
                f"{self.arm.value} requires an explicit scoring hook"
            )
        if not self.arm.uses_curvsift and self.scoring_hook is not None:
            raise InvalidScoringHookError(
                "pysr_native must use PySR's native objective"
            )
        if self.scoring_hook is not None:
            hook_arm = TransferArm(self.scoring_hook.arm)
            if hook_arm is not self.arm:
                raise InvalidScoringHookError(
                    f"hook for {hook_arm.value} cannot run {self.arm.value}"
                )

    def build_estimator(self, context: ScoringContext) -> Any:
        arguments = dict(self.estimator_arguments)
        if self.scoring_hook is not None:
            binding = self.scoring_hook.bind(context)
            if binding.arm is not self.arm:
                raise InvalidScoringHookError(
                    "hook binding changed arms during construction"
                )
            arguments.update(binding.pysr_arguments)
            self._last_binding = binding
        factory = self._regressor_factory
        if factory is None:
            module = _load_pysr()
            try:
                factory = module.PySRRegressor
            except AttributeError as exc:
                raise PySRUnavailableError(
                    "installed `pysr` does not expose PySRRegressor"
                ) from exc
        return factory(**arguments)

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        variable_names: Sequence[str],
        context: ScoringContext,
    ) -> Any:
        estimator = self.build_estimator(context)
        return estimator.fit(X, y, variable_names=list(variable_names))

    def provenance(self) -> dict[str, Any]:
        return {
            "arm": self.arm.value,
            "pysr_version": pysr_version(),
            "objective": (
                self._last_binding.provenance()
                if self._last_binding is not None
                else {
                    "implementation_id": "pysr-native-l2",
                    "protocol_version": None,
                    "objective_argument": None,
                    "objective_source_sha256": None,
                }
            ),
        }


__all__ = [
    "InvalidScoringHookError",
    "OBJECTIVE_PROTOCOL_VERSION",
    "ObjectiveBinding",
    "PySRAdapter",
    "PySRScoringHook",
    "PySRUnavailableError",
    "ScoringContext",
    "StaticJuliaObjectiveHook",
    "TransferArm",
    "pysr_version",
]
