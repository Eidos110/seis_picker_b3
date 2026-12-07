"""Anti-circularity (LOMO), metrics and B0 unit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from obspy import UTCDateTime

from spicker.eval.lomo import gold_for_model, reference_pair, reference_picks
from spicker.eval.metrics import score_picks
from spicker.models.sta_lta import pick_b0

ROOT = Path(__file__).resolve().parents[1]


def record(
    pair: str = "eqtransformer+gpd",
    *,
    lomo_phasenet: bool = True,
    lomo_eqtransformer: bool = False,
    lomo_gpd: bool = False,
) -> dict:
    return {
        "window_id": "w1",
        "lomo_phasenet": lomo_phasenet,
        "lomo_eqtransformer": lomo_eqtransformer,
        "lomo_gpd": lomo_gpd,
        "pair_assoc_models": pair,
        "p_catalog_utc": "2020-01-01T00:00:10.000000Z",
        "s_catalog_utc": "2020-01-01T00:00:22.000000Z",
        "p_off_phasenet": 0.1,
        "s_off_phasenet": 0.1,
        "p_off_eqtransformer": 0.2,
        "s_off_eqtransformer": 0.2,
        "p_off_gpd": 0.4,
        "s_off_gpd": 0.4,
    }


def test_lomo_reference_pair_excludes_evaluated_model():
    pair = reference_pair(record("eqtransformer+gpd"), "phasenet")
    assert pair == ("eqtransformer", "gpd")
    assert "phasenet" not in pair


def test_lomo_rejects_gold_built_by_evaluated_model():
    # Flag claims LOMO-ready, but the only pair includes PhaseNet.
    bad = record("phasenet+eqtransformer", lomo_phasenet=True)
    assert reference_pair(bad, "phasenet") is None
    assert gold_for_model([bad], "phasenet") == []


def test_lomo_reference_is_mean_of_non_evaluated_picks():
    p_ref, s_ref = reference_picks(record(), "phasenet")
    assert abs(p_ref - UTCDateTime("2020-01-01T00:00:10.300000Z")) < 1e-6
    assert abs(s_ref - UTCDateTime("2020-01-01T00:00:22.300000Z")) < 1e-6


def test_each_model_uses_its_own_reference_pair():
    rec = record(
        "eqtransformer+gpd;phasenet+gpd;phasenet+eqtransformer",
        lomo_phasenet=True,
        lomo_eqtransformer=True,
        lomo_gpd=True,
    )
    assert reference_pair(rec, "phasenet") == ("eqtransformer", "gpd")
    assert reference_pair(rec, "eqtransformer") == ("phasenet", "gpd")
    assert reference_pair(rec, "gpd") == ("phasenet", "eqtransformer")


def test_metrics_perfect_and_miss():
    perfect = score_picks([10.05, 20.0], [10.0, 20.0], 0.1)
    assert perfect.f1 == 1.0
    assert perfect.mae_s == pytest.approx(0.025)
    missed = score_picks([None, None], [10.0, 20.0], 0.1)
    assert missed.recall == 0.0
    assert missed.f1 == 0.0


def test_metrics_tolerance_and_wrong_pick():
    at_01 = score_picks([10.2], [10.0], 0.1)
    at_02 = score_picks([10.2], [10.0], 0.2)
    assert at_01.f1 == 0.0
    assert at_02.f1 == 1.0
    wrong = score_picks([12.0], [10.0], 0.2)
    assert wrong.tp == 0 and wrong.fp == 1 and wrong.fn == 1


def test_metrics_residuals_are_signed():
    score = score_picks([10.05, 19.95], [10.0, 20.0], 0.1)
    assert score.residuals == pytest.approx([0.05, -0.05], abs=1e-9)


def synthetic_window(p_time_s: float = 15.0, s_time_s: float = 26.0):
    fs = 100.0
    n = 6001
    rng = np.random.default_rng(11)
    data = rng.normal(0, 0.01, (3, n))
    p_index = int(p_time_s * fs)
    s_index = int(s_time_s * fs)
    # Damped P wavelet on Z, damped S wavelet on horizontals.
    t = np.arange(200) / fs
    p_wave = 3.0 * np.exp(-3.0 * t) * np.sin(2 * np.pi * 8.0 * t)
    s_wave = 2.5 * np.exp(-2.0 * t) * np.sin(2 * np.pi * 4.0 * t)
    data[0, p_index : p_index + 200] += p_wave
    data[1, s_index : s_index + 200] += s_wave
    data[2, s_index : s_index + 200] += s_wave
    return data


def test_b0_picks_synthetic_p_arrival():
    config = {
        "b0_sta_lta": {
            "bandpass_hz": [1.0, 20.0],
            "filter_order": 4,
            "sta_seconds": 1.0,
            "lta_seconds": 10.0,
            "p_threshold": 8.0,
            "detect_s": False,
            "search_start_s": 0.0,
            "pick_latency_s": 0.3,
        }
    }
    start = UTCDateTime("2020-01-01T00:00:00")
    trigger = pick_b0(synthetic_window(), start, config)
    assert trigger.p_time is not None
    assert abs((trigger.p_time - start) - 15.0) < 1.0
