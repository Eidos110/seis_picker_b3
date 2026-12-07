"""M3 contract tests: config, experiment budget, checkpoint window helper."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from spicker.eval.streams import stored_stream
from spicker.models.train_utils import reorder_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_b3  # noqa: E402


def load_config(name: str) -> dict:
    with open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_m3_config_obeys_prd_contract():
    config = load_config("train")
    assert config["seed"] == 42
    assert config["max_experiments"] == 2  # PRD §6 M3
    assert config["device"] == "cpu"
    assert config["component_order"] == "ZNE"
    assert config["model_component_order"] == "ENZ"
    assert config["epochs"] >= 5
    assert config["split"]["by"] == "event"
    assert config["split"]["seed"] == config["seed"]
    assert config["split"]["exclude_gold_events"] is True
    assert config["split"]["eval_gold_sets"] == ["gold_PhaseNet"]
    assert 0.0 < config["split"]["val_fraction"] < 0.5
    assert config["labels"]["allow_catalog"] is False
    assert config["labels"]["agreement_s"] == 0.15
    assert config["eval"]["tolerances_s"] == [0.1, 0.2]


def test_m3_label_uncertainty_increases_with_weaker_source():
    sigma = load_config("train")["labels"]["sigma_s"]
    assert 0.0 < sigma["consensus"] < sigma["single"] < sigma["catalog"]


def test_m3_augmentation_matches_the_spec_and_breaks_the_centring_shortcut():
    augment = load_config("train")["augment"]
    assert augment["jitter_s"] > 0.0
    # The stored windows are P-centred; >=1 s of position jitter is required so
    # a "pick at 5 s" shortcut cannot pass the ±0.2 s metric.
    assert augment["position_jitter_s"] >= 1.0
    low, high = augment["noise_snr_db"]
    assert 0.0 < low < high
    gain_low, gain_high = augment["channel_gain"]
    assert 0.0 < gain_low < gain_high


def test_m3_eval_tolerances_match_m2_baselines():
    train = load_config("train")
    baseline = load_config("baseline")
    assert train["eval"]["tolerances_s"] == baseline["metrics"]["tolerances_s"]
    assert train["eval"]["mae_tolerance_s"] == baseline["metrics"]["mae_tolerance_s"]
    qc = load_config("qc")
    assert train["labels"]["agreement_s"] == qc["consensus"]["cross_model_tolerance_s"]


def test_experiment_guard_enforces_the_two_experiment_budget(tmp_path):
    (tmp_path / "exp1").mkdir()
    (tmp_path / "exp2").mkdir()
    with pytest.raises(SystemExit):
        train_b3.experiment_guard(tmp_path, "exp3", 2, overwrite=False)
    # Re-running an existing experiment needs --overwrite, not a new slot.
    with pytest.raises(SystemExit):
        train_b3.experiment_guard(tmp_path, "exp1", 2, overwrite=False)
    train_b3.experiment_guard(tmp_path, "exp1", 2, overwrite=True)
    # A non-experiment run name is not counted.
    train_b3.experiment_guard(tmp_path, "debug", 2, overwrite=False)


def test_component_order_matches_phaseNet_enz():
    import numpy as np

    waveform = np.zeros((1, 3, 5), dtype=np.float32)
    waveform[0, 0] = 1.0  # Z
    waveform[0, 1] = 2.0  # N
    waveform[0, 2] = 3.0  # E
    reordered = reorder_components(waveform, "ZNE", "ENZ")
    assert np.allclose(reordered[0, 0], 3.0)  # E
    assert np.allclose(reordered[0, 1], 2.0)  # N
    assert np.allclose(reordered[0, 2], 1.0)  # Z
    assert reorder_components(waveform, "ENZ", "ENZ") is waveform
    with pytest.raises(ValueError):
        reorder_components(waveform, "ZNE", "XYZ")


def test_stored_stream_shift_moves_content_and_keeps_window_length():
    record = {"window_start_utc": "2020-01-01T00:00:00.000000Z"}
    waveform = np.zeros((3, 3001), dtype=np.int16)
    waveform[:, 1000] = 1000
    right = stored_stream(record, waveform, 1.0, shift_s=2.0)
    data = np.stack([trace.data for trace in right])
    assert data.shape == (3, 3001)
    assert int(np.argmax(data[0])) == 1200
    assert data[0, 0] == 0.0

    left = stored_stream(record, waveform, 1.0, shift_s=-2.0)
    data_left = np.stack([trace.data for trace in left])
    assert int(np.argmax(data_left[0])) == 800
    assert data_left[0, -1] == 0.0
