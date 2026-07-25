from __future__ import annotations

import hashlib

import pytest

import arraypull.integrations.pysr as pysr_integration
from arraypull.integrations.pysr import (
    InvalidScoringHookError,
    PySRAdapter,
    PySRUnavailableError,
    ScoringContext,
    StaticJuliaObjectiveHook,
    TransferArm,
)


class _FakeRegressor:
    def __init__(self, **arguments):
        self.arguments = arguments
        self.fit_call = None

    def fit(self, X, y, *, variable_names):
        self.fit_call = (X, y, variable_names)
        return self


def _context() -> ScoringContext:
    return ScoringContext(
        task_id="polynomial_affine_1d",
        seed=1729,
        run_id="test-run",
        precision_bits=32,
    )


def test_native_adapter_uses_no_custom_objective() -> None:
    adapter = PySRAdapter(
        arm=TransferArm.NATIVE,
        estimator_arguments={"niterations": 10, "random_state": 1729},
        regressor_factory=_FakeRegressor,
    )

    estimator = adapter.fit([[1.0]], [2.0], variable_names=("x0",), context=_context())

    assert "loss_function" not in estimator.arguments
    assert "loss_function_expression" not in estimator.arguments
    assert estimator.fit_call == ([[1.0]], [2.0], ["x0"])
    assert adapter.provenance()["objective"]["implementation_id"] == ("pysr-native-l2")


@pytest.mark.parametrize(
    ("arm", "implementation_id"),
    [
        (TransferArm.MATCHED_XLA, "matched-xla-test-v1"),
        (TransferArm.ARRAYPULL, "arraypull-test-v1"),
    ],
)
def test_curvsift_arms_bind_through_documented_loss_function(
    arm: TransferArm,
    implementation_id: str,
) -> None:
    source = "function curvsift_loss(tree, dataset, options)\n    return 0.0f0\nend\n"
    hook = StaticJuliaObjectiveHook(
        arm=arm,
        implementation_id=implementation_id,
        source=source,
    )
    adapter = PySRAdapter(
        arm=arm,
        estimator_arguments={"niterations": 10},
        scoring_hook=hook,
        regressor_factory=_FakeRegressor,
    )

    estimator = adapter.build_estimator(_context())
    provenance = adapter.provenance()["objective"]

    assert estimator.arguments["loss_function"] == source
    assert provenance["implementation_id"] == implementation_id
    assert (
        provenance["objective_source_sha256"]
        == hashlib.sha256(source.encode("utf-8")).hexdigest()
    )


def test_adapter_rejects_missing_mismatched_or_hidden_objectives() -> None:
    with pytest.raises(InvalidScoringHookError, match="requires an explicit"):
        PySRAdapter(
            arm=TransferArm.MATCHED_XLA,
            estimator_arguments={},
            regressor_factory=_FakeRegressor,
        )

    hook = StaticJuliaObjectiveHook(
        arm=TransferArm.MATCHED_XLA,
        implementation_id="matched-xla-test-v1",
        source="loss(tree, dataset, options) = 0.0f0",
    )
    with pytest.raises(InvalidScoringHookError, match="cannot run"):
        PySRAdapter(
            arm=TransferArm.ARRAYPULL,
            estimator_arguments={},
            scoring_hook=hook,
            regressor_factory=_FakeRegressor,
        )
    with pytest.raises(InvalidScoringHookError, match="belong to the scoring hook"):
        PySRAdapter(
            arm=TransferArm.NATIVE,
            estimator_arguments={
                "loss_function": "loss(tree, dataset, options) = 0.0f0"
            },
            regressor_factory=_FakeRegressor,
        )


def test_module_is_importable_without_pysr_or_julia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(name: str):
        assert name == "pysr"
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(pysr_integration.importlib, "import_module", unavailable)
    adapter = PySRAdapter(
        arm=TransferArm.NATIVE,
        estimator_arguments={},
    )

    with pytest.raises(PySRUnavailableError, match="optional `pysr`"):
        adapter.build_estimator(_context())
