"""Serving tests: input contract, config, and ONNX parity smoke."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from spicker.serve.picks import OnnxPicker, validate_waveform

ROOT = Path(__file__).resolve().parents[1]
ONNX = ROOT / "artifacts" / "phasenet_b3.onnx"
GOLD = ROOT / "data" / "gold.h5"


def test_serve_config_contract():
    with open(ROOT / "configs" / "serve.yaml", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    assert config["onnx_path"].endswith("phasenet_b3.onnx")
    assert config["max_window_samples"] == 3001
    assert config["sampling_rate_hz"] == 100
    assert config["component_order"] == "ZNE"
    assert config["edge_blind_samples"] == 250
    assert 0.0 < config["pick_threshold"] < 1.0


def test_validate_waveform_accepts_valid_shape():
    waveform = np.random.default_rng(1).normal(size=(3, 3001)).astype(np.float32)
    checked = validate_waveform(waveform)
    assert checked.shape == (3, 3001)
    assert checked.dtype == np.float32


def test_validate_waveform_rejects_bad_inputs():
    good = np.random.default_rng(2).normal(size=(3, 3001)).astype(np.float32)
    with pytest.raises(ValueError):
        validate_waveform(good[:2])
    with pytest.raises(ValueError):
        validate_waveform(good[:, :3000])
    with pytest.raises(ValueError):
        bad = good.copy()
        bad[0, 10] = np.nan
        validate_waveform(bad)
    with pytest.raises(ValueError):
        validate_waveform(np.zeros((3, 3001), dtype=np.float32))
    with pytest.raises(ValueError):
        validate_waveform(good, sampling_rate=50.0)


@pytest.mark.skipif(not ONNX.exists(), reason="private ONNX artifact not present")
def test_onnx_picker_runs_on_gold_windows():
    from spicker.eval.goldset import load_gold
    from spicker.eval.lomo import gold_for_model

    if not GOLD.exists():
        pytest.skip("M1 gold dataset not present")
    gold = load_gold(GOLD)
    items = gold_for_model(gold["records"], "phasenet")[:5]
    picker = OnnxPicker(ONNX, threshold=0.3, edge_blind_samples=250)
    for item in items:
        record = item["record"]
        waveform, scale, _ = gold["by_id"][record["window_id"]]
        result = picker.pick(waveform.astype(np.float32) * float(scale))
        assert result.probabilities.shape == (3, 3001)
        assert np.allclose(result.probabilities.sum(axis=0), 1.0, atol=1e-4)
        assert result.p_time is None or 0.0 <= result.p_time <= 30.0
        assert result.s_time is None or 0.0 <= result.s_time <= 30.0
