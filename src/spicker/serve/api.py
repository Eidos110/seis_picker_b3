"""Minimal FastAPI serving for the B3 ONNX picker (M5, local evidence)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from spicker.serve.picks import OnnxPicker

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "configs" / "serve.yaml"


def load_serve_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def onnx_path() -> Path:
    return Path(os.environ.get("SPICKER_ONNX", str(ROOT / load_serve_config()["onnx_path"])))


app = FastAPI(title="SeisPicker B3", version="0.1.0")
_picker: OnnxPicker | None = None


def get_picker() -> OnnxPicker:
    global _picker
    if _picker is None:
        config = load_serve_config()
        path = onnx_path()
        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"ONNX model not found at {path}; set SPICKER_ONNX",
            )
        _picker = OnnxPicker(
            path,
            threshold=float(config.get("pick_threshold", 0.30)),
            edge_blind_samples=int(config.get("edge_blind_samples", 250)),
            sampling_rate=float(config.get("sampling_rate_hz", 100)),
            n_samples=int(config.get("max_window_samples", 3001)),
        )
    return _picker


class PickRequest(BaseModel):
    waveform: list[list[float]] = Field(..., description="3 x 3001, ZNE, 100 Hz")
    sampling_rate: float = 100.0


class PickResponse(BaseModel):
    p_time: float | None
    s_time: float | None
    p_confidence: float | None
    s_confidence: float | None
    threshold: float


@app.get("/health")
def health() -> dict:
    path = onnx_path()
    return {
        "status": "ok" if path.exists() else "model_missing",
        "onnx_path": str(path),
        "onnx_bytes": path.stat().st_size if path.exists() else None,
    }


@app.post("/pick", response_model=PickResponse)
def pick(request: PickRequest) -> PickResponse:
    try:
        waveform = np.asarray(request.waveform, dtype=np.float32)
        picker = get_picker()
        result = picker.pick(waveform, request.sampling_rate)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PickResponse(
        p_time=result.p_time,
        s_time=result.s_time,
        p_confidence=result.p_confidence,
        s_confidence=result.s_confidence,
        threshold=picker.threshold,
    )
