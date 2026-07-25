from __future__ import annotations

from pathlib import Path

import pytest

from gpu.scripts.validate_paper_environment import _declared_versions


ROOT = Path(__file__).resolve().parents[2]


def test_paper_environment_declares_only_exact_direct_pins() -> None:
    declared = _declared_versions(
        ROOT / "gpu/environment-paper-py311-cu128.yml"
    )

    assert declared["pytest"] == "9.1.1"
    assert declared["setuptools"] == "81.0.0"
    assert declared["torch"] == "2.11.0+cu128"


def test_environment_validator_rejects_unpinned_pip_entries(
    tmp_path: Path,
) -> None:
    spec = tmp_path / "environment.yml"
    spec.write_text(
        "dependencies:\n  - pip:\n      - numpy>=2\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not exactly pinned"):
        _declared_versions(spec)
