"""Unit tests for physics gates, consensus, buckets and LOMO (PRD §4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from obspy import Stream, Trace, UTCDateTime

from spicker.qc.consensus import evaluate_consensus, strict_catalog_verdict, unassessed_verdict
from spicker.qc.physics import check_window

ROOT = Path(__file__).resolve().parents[1]


def qc_config() -> dict:
    with open(ROOT / "configs" / "qc.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def make_stream(
    npts: int = 3001,
    sampling_rate: float = 100.0,
    snr: float = 10.0,
    nan: bool = False,
    clip: bool = False,
) -> Stream:
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1.0, npts)
    data = noise.copy()
    p_index = 500
    if snr > 0:
        data[p_index:] += snr
    if nan:
        data[100] = np.nan
    if clip:
        data[:] = 32000.0
    start = UTCDateTime("2020-01-01T00:00:00")
    traces = [
        Trace(data=data.copy(), header={"network": "YS", "station": "TEST", "channel": channel})
        for channel in ("BHZ", "BH1", "BH2")
    ]
    stream = Stream(traces=traces)
    for trace in stream:
        trace.stats.starttime = start
        trace.stats.sampling_rate = sampling_rate
    return stream


def picks(
    phasenet=(0.0, 0.0),
    eqtransformer=(0.0, 0.0),
    gpd=(0.0, 0.0),
) -> dict:
    result = {}
    for key, value in (
        ("phasenet", phasenet),
        ("eqtransformer", eqtransformer),
        ("gpd", gpd),
    ):
        p_offset, s_offset = value
        result[key] = {
            "p_offset": p_offset,
            "s_offset": s_offset,
            "p_confidence": 0.9,
            "s_confidence": 0.9,
        }
    return result


def test_thresholds_live_in_yaml():
    config = qc_config()
    assert config["consensus"]["cross_model_tolerance_s"] == 0.15
    assert config["consensus"]["catalog_tolerance_s"] == 0.15
    assert config["consensus"]["catalog_association_tolerance_s"] == 3.0
    assert config["coverage"]["sample_fraction"] == 0.4
    assert config["physics_gates"]["min_snr_db"] == 3.0


def test_good_window_passes_all_physics_gates():
    result = check_window(make_stream(), p_index=500, config=qc_config())
    assert result.ok, result.reasons
    assert result.snr_db is not None and result.snr_db > 3.0


def test_low_snr_window_is_rejected():
    result = check_window(make_stream(snr=0.0), p_index=500, config=qc_config())
    assert not result.ok
    assert "snr" in result.reasons


def test_nan_window_is_rejected():
    result = check_window(make_stream(nan=True), p_index=500, config=qc_config())
    assert not result.ok
    assert "nan" in result.reasons


def test_clipped_window_is_rejected():
    result = check_window(make_stream(clip=True), p_index=500, config=qc_config())
    assert not result.ok
    assert "clipping" in result.reasons


def test_wrong_sampling_rate_and_length_are_rejected():
    wrong_rate = check_window(
        make_stream(sampling_rate=50.0), p_index=500, config=qc_config()
    )
    assert "sampling_rate" in wrong_rate.reasons
    wrong_length = check_window(make_stream(npts=3000), p_index=500, config=qc_config())
    assert "length" in wrong_length.reasons


def test_same_pair_both_phases_yields_gold_and_lomo():
    result = evaluate_consensus(
        picks(phasenet=(0.05, 0.05), eqtransformer=(0.10, 0.10), gpd=(1.0, 1.0)),
        qc_config(),
    )
    # PhaseNet+EQTransformer agree and are within strict catalog tolerance.
    assert result["bucket"] == "gold"
    assert result["cross_model_pass"] is True
    assert result["catalog_strict_pass"] is True
    assert result["lomo_gpd"] is True
    assert result["gold_lomo_ready"] is True


def test_lomo_excludes_the_model_under_evaluation():
    # EQTransformer + GPD agree -> gold set for PhaseNet.
    result = evaluate_consensus(
        picks(phasenet=(2.0, 2.0), eqtransformer=(0.05, 0.05), gpd=(0.06, 0.06)),
        qc_config(),
    )
    assert result["bucket"] == "gold"
    assert result["lomo_phasenet"] is True
    assert result["lomo_eqtransformer"] is False
    assert result["lomo_gpd"] is False


def test_catalog_association_widens_gold_but_not_strict_flag():
    result = evaluate_consensus(
        picks(
            phasenet=(1.0, 1.0),
            eqtransformer=(1.05, 1.05),
            gpd=(1.0, 1.0),
        ),
        qc_config(),
    )
    assert result["cross_model_pass"] is True
    assert result["catalog_assoc_pass"] is True   # within ±3 s association
    assert result["catalog_strict_pass"] is False  # outside PRD ±0.15 s
    assert result["bucket"] == "gold"


def test_cross_model_disagreement_is_ambiguous():
    result = evaluate_consensus(
        picks(phasenet=(0.0, 0.0), eqtransformer=(1.0, 1.0), gpd=(2.0, 2.0)),
        qc_config(),
    )
    assert result["cross_model_pass"] is False
    assert result["ambiguous"] is True
    assert result["bucket"] == "train"
    assert "p_disagree" in result["reasons"] or "s_disagree" in result["reasons"]


def test_phase_pairs_from_different_models_do_not_pass_same_pair_rule():
    # P agrees for PhaseNet+EQT; S agrees for EQT+GPD; no single pair agrees.
    result = evaluate_consensus(
        picks(
            phasenet=(0.0, 3.0),
            eqtransformer=(0.05, 0.05),
            gpd=(2.0, 0.06),
        ),
        qc_config(),
    )
    assert result["cross_model_pass"] is False
    assert result["ambiguous"] is True


def test_unassessed_verdict_is_weak_train():
    result = unassessed_verdict()
    assert result["bucket"] == "train"
    assert result["ambiguous"] is False
    assert result["reasons"] == ["not_qc_sampled"]


def test_strict_catalog_verdict_reports_phase_models():
    verdict = strict_catalog_verdict(
        picks(phasenet=(0.1, 0.1), eqtransformer=(0.1, 0.1), gpd=(2.0, 2.0)),
        qc_config(),
    )
    assert set(verdict["strict_p_models"]) == {"phasenet", "eqtransformer"}
    assert set(verdict["strict_s_models"]) == {"phasenet", "eqtransformer"}
    assert verdict["strict_catalog_pass"] is True
