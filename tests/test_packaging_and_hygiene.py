"""Packaging, typing, public API, schema, and hygiene tests for `fortchuck`."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np
import pytest

import fortchuck as fc

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_py_typed_marker_and_public_exports() -> None:
    pkg_dir = Path(fc.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file(), "PEP 561 py.typed marker is missing"
    assert fc.__all__, "__all__ must be non-empty"
    for sym in fc.__all__:
        assert hasattr(fc, sym), f"Missing exported symbol in fortchuck.__all__: {sym}"


def test_non_finite_and_empty_edge_cases() -> None:
    bad_x = np.array([[np.nan, 0.0], [0.0, 1.0]], dtype=np.float64, order="F")
    with pytest.raises(ValueError, match="FC_ERR_INVALID_X0"):
        fc.project_stiefel(bad_x)

    inf_x = np.array([[np.inf, 0.0], [0.0, 1.0]], dtype=np.float64, order="F")
    with pytest.raises(ValueError, match="FC_ERR_INVALID_X0"):
        fc.project_stiefel(inf_x)

    with pytest.raises(ValueError, match="FC_ERR_INVALID_X0"):
        fc.project_linear_box([math.nan, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], 1.0)

    with pytest.raises(ValueError, match="FC_ERR_INVALID_DIM"):
        fc.project_linear_box([], [], [], [], 0.0)

    with pytest.raises(ValueError, match="At least one of z"):
        fc.kkt_residual(z=None, X_list=None)


def test_blind_benchmark_summary_schema_and_zero_path_leaks() -> None:
    summary_path = REPO_ROOT / "results" / "blind_benchmark_summary.json"
    assert summary_path.is_file()
    raw = summary_path.read_text(encoding="utf-8")

    # Zero local filesystem or forbidden prose leaks in JSON receipts
    leak_re = re.compile(r"(?:[A-Za-z]:[/\\]Users[/\\]|/home/sneed|stealth)", re.IGNORECASE)
    assert not leak_re.search(raw), "Found forbidden path/prose leak in blind_benchmark_summary.json"

    data = json.loads(raw)
    for key in ("generated_at_utc", "environment", "config", "overall_by_solver", "by_problem", "holdout", "blind3", "blind4"):
        assert key in data, f"Missing top-level schema key: {key}"

    assert data["overall_by_solver"]["fortchuck"]["solve_rate_evaluated"] == 1.0
    assert data["holdout"]["overall_by_solver"]["fortchuck"]["solve_rate_evaluated"] == 1.0
    assert data["blind3"]["overall_by_solver"]["fortchuck"]["solve_rate_evaluated"] == 1.0
    assert data["blind4"]["overall_by_solver"]["fortchuck"]["solve_rate_evaluated"] == 1.0


def test_zero_path_leaks_across_docs() -> None:
    leak_re = re.compile(r"(?:[A-Za-z]:[/\\]Users[/\\]|/home/sneed|stealth)", re.IGNORECASE)
    doc_paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "results" / "blind_benchmark_report.md",
        REPO_ROOT / "docs" / "ARCHITECTURE_SPEC.md",
        REPO_ROOT / "docs" / "research" / "TOOLCHAIN_AND_STANDARDS.md",
        REPO_ROOT / "docs" / "research" / "ARXIV_MANIFOLD_SURVEY.md",
        REPO_ROOT / "docs" / "research" / "ARXIV_COUPLED_BOX_MANIFOLD_SURVEY.md",
    ]
    for path in doc_paths:
        text = path.read_text(encoding="utf-8")
        assert not leak_re.search(text), f"Leak found in {path.relative_to(REPO_ROOT)}"
