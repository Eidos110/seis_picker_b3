"""M0 tests: repository contract, PRD budgets and weight provenance.

These tests are intentionally dependency-light so CI can run them without
downloading models or datasets.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def load_config(name: str) -> dict:
    with open(CONFIGS / f"{name}.yaml", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict), f"{name}.yaml must be a mapping"
    return data


def test_repository_structure_matches_prd():
    required = [
        "configs",
        "src/spicker/data",
        "src/spicker/qc",
        "src/spicker/models",
        "src/spicker/eval",
        "src/spicker/serve",
        "scripts",
        "tests",
        "results",
        "reports",
        "docs",
        ".github/workflows/ci.yml",
        "Makefile",
        "pyproject.toml",
        "README.md",
    ]
    missing = [item for item in required if not (ROOT / item).exists()]
    assert not missing, f"missing repository paths: {missing}"


def test_all_configs_parse_and_are_non_empty():
    for name in ("data", "qc", "train", "serve"):
        assert load_config(name)


def test_disk_budget_matches_prd_section_7():
    budget = load_config("data")["disk_budget_gb"]
    assert sum(budget.values()) == pytest.approx(1.9)
    assert budget["venv"] == 0.5
    assert budget["train"] == 0.8
    assert budget["eval"] == 0.1
    assert budget["checkpoints"] == 0.2
    assert budget["tmp"] == 0.3


def test_window_is_at_least_30_seconds_at_100_hz():
    data = load_config("data")
    assert data["sampling_rate_hz"] == 100
    assert data["window_samples"] == 3001
    assert data["window_samples"] / data["sampling_rate_hz"] >= 30.0


def test_qc_consensus_rule_is_two_of_three_with_tt_015():
    qc = load_config("qc")
    consensus = qc["consensus"]
    assert len(consensus["models"]) == 3
    assert set(consensus["models"]) == {"phasenet", "eqtransformer", "gpd"}
    assert consensus["min_models_agree"] == 2
    assert consensus["catalog_tolerance_s"] == 0.15
    assert consensus["cross_model_tolerance_s"] == 0.15


def test_physics_gates_are_configured():
    gates = load_config("qc")["physics_gates"]
    assert gates["sampling_rate_hz"] == 100
    assert gates["min_duration_s"] >= 30
    assert gates["min_snr_db"] == 3.0
    assert gates["max_gap_samples"] == 0


def test_lomo_is_enabled():
    assert load_config("qc")["lomo"]["enabled"] is True


def test_weights_manifest_provenance_when_present():
    manifest_path = ROOT / "cache" / "weights" / "MANIFEST.json"
    if not manifest_path.exists():
        pytest.skip("run `make doctor` to generate the weights manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["models"]) == {"phasenet", "eqtransformer", "gpd"}
    for entry in manifest["models"].values():
        assert entry["license"] == "MIT"
        assert entry["sha256"] and len(entry["sha256"]) == 64
        assert entry["size_bytes"] == entry["expected_bytes"]
        assert entry["local_pt"].startswith("cache/seisbench/")
