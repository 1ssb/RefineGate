from __future__ import annotations

import pytest
import torch

from gpu.backend.registration import ensure_registered_ops, registration_status


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_registered_chunked_op_passes_basic_opcheck() -> None:
    op = ensure_registered_ops()
    assert op is not None
    leaves = (1.7 + 0.008 * torch.randn(4, 3, device="cuda")).requires_grad_(True)
    result = torch.library.opcheck(
        op,
        (leaves, 2, 2, 0.01, 1, 1, 0),
        test_utils=("test_schema", "test_faketensor", "test_autograd_registration"),
        raise_exception=True,
    )
    assert set(result.values()) == {"SUCCESS"}


def test_registration_status_reports_active_operator() -> None:
    status = registration_status()
    assert status["all_required_available"] is True
    assert status["active_traceable_operator"] is True
