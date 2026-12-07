"""Gold-set loading and per-model scoring shared by M2 and M3."""

from __future__ import annotations

import json
from pathlib import Path

import h5py

from spicker.eval.metrics import score_phase_set


def load_gold(path: Path) -> dict:
    with h5py.File(path, "r") as handle:
        waveforms = handle["waveforms"][:]
        ids = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in handle["window_ids"][()]
        ]
        scales = handle["scales"][:]
        records = [json.loads(value) for value in handle["records"][()]]
    return {
        "waveforms": waveforms,
        "scales": scales,
        "records": records,
        "by_id": {
            record["window_id"]: (waveform, float(scale), record)
            for waveform, scale, record in zip(waveforms, scales, records)
        },
    }


def evaluate_items(items: list[dict], predictions: dict[str, dict], config: dict) -> dict:
    """P/S P-R-F1 at each tolerance and MAE for one model on one gold set."""
    metrics = config["metrics"]
    tolerances = [float(value) for value in metrics["tolerances_s"]]
    mae_tolerance = float(metrics["mae_tolerance_s"])
    references_p = [item["p_reference"].timestamp for item in items]
    references_s = [item["s_reference"].timestamp for item in items]
    predictions_p = [
        predictions.get(item["record"]["window_id"], {}).get("p") for item in items
    ]
    predictions_s = [
        predictions.get(item["record"]["window_id"], {}).get("s") for item in items
    ]
    return {
        "n": len(items),
        "P": score_phase_set(predictions_p, references_p, tolerances, mae_tolerance),
        "S": score_phase_set(predictions_s, references_s, tolerances, mae_tolerance),
    }
