"""SeisBench model wrappers and deterministic pick selection for QC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from obspy import Stream, UTCDateTime


@dataclass
class ModelPicks:
    p_offset: float | None
    s_offset: float | None
    p_confidence: float | None
    s_confidence: float | None
    error: str | None = None

    def as_dict(self) -> dict:
        return {
            "p_offset": self.p_offset,
            "s_offset": self.s_offset,
            "p_confidence": self.p_confidence,
            "s_confidence": self.s_confidence,
            "error": self.error,
        }


class ModelEnsemble:
    """Loads PhaseNet, EQTransformer and GPD once, then classifies windows."""

    MODEL_CLASSES = {
        "phasenet": "PhaseNet",
        "eqtransformer": "EQTransformer",
        "gpd": "GPD",
    }

    def __init__(self, config: dict):
        self.config = config
        self.models: dict[str, Any] = {}
        self.load_errors: dict[str, str] = {}

    def load(self) -> None:
        from seisbench import models as seisbench_models

        for key in self.config["consensus"]["models"]:
            class_name = self.MODEL_CLASSES[key]
            try:
                model = getattr(seisbench_models, class_name).from_pretrained(
                    "original"
                )
                model.eval()
                self.models[key] = model
            except Exception as exc:  # pragma: no cover - environment dependent
                self.load_errors[key] = f"{type(exc).__name__}: {exc}"

    def classify(
        self, st: Stream, p_catalog: UTCDateTime, s_catalog: UTCDateTime
    ) -> dict[str, ModelPicks]:
        streams = {key: st for key in self.config["consensus"]["models"]}
        return self.classify_models(streams, p_catalog, s_catalog)

    def classify_models(
        self,
        streams: dict[str, Stream],
        p_catalog: UTCDateTime,
        s_catalog: UTCDateTime,
    ) -> dict[str, ModelPicks]:
        """Classify using a per-model stream (e.g. 60 s for EQTransformer)."""
        min_confidence = float(self.config["consensus"]["min_pick_confidence"])
        output: dict[str, ModelPicks] = {}
        for key in self.config["consensus"]["models"]:
            model = self.models.get(key)
            st = streams.get(key) or streams.get("default")
            if model is None or st is None:
                output[key] = ModelPicks(
                    None,
                    None,
                    None,
                    None,
                    error=self.load_errors.get(key, "model_not_loaded"),
                )
                continue
            try:
                kwargs = {}
                if key == "gpd" and self.config["consensus"].get("gpd_stride"):
                    kwargs["stride"] = int(self.config["consensus"]["gpd_stride"])
                picks = model.classify(st, **kwargs).picks
            except Exception as exc:  # pragma: no cover - model dependent
                output[key] = ModelPicks(
                    None, None, None, None, error=f"{type(exc).__name__}: {exc}"
                )
                continue

            p_candidates = [
                pick
                for pick in picks
                if pick.phase == "P"
                and pick.peak_time is not None
                and float(pick.peak_value) >= min_confidence
            ]
            p_pick = (
                max(p_candidates, key=lambda pick: float(pick.peak_value))
                if p_candidates
                else None
            )
            after = p_pick.peak_time + 1.0 if p_pick is not None else None
            s_candidates = [
                pick
                for pick in picks
                if pick.phase == "S"
                and pick.peak_time is not None
                and float(pick.peak_value) >= min_confidence
                and (after is None or pick.peak_time > after)
            ]
            s_pick = (
                max(s_candidates, key=lambda pick: float(pick.peak_value))
                if s_candidates
                else None
            )

            output[key] = ModelPicks(
                p_offset=(
                    float(p_pick.peak_time - p_catalog) if p_pick is not None else None
                ),
                s_offset=(
                    float(s_pick.peak_time - s_catalog) if s_pick is not None else None
                ),
                p_confidence=(
                    float(p_pick.peak_value) if p_pick is not None else None
                ),
                s_confidence=(
                    float(s_pick.peak_value) if s_pick is not None else None
                ),
            )
        return output


def offsets_array(
    picks: dict[str, ModelPicks], models: list[str], phase: str
) -> dict[str, float]:
    """Return phase offsets, with NaN for models that produced no pick."""
    result: dict[str, float] = {}
    for key in models:
        item = picks.get(key)
        value = getattr(item, f"{phase}_offset") if item is not None else None
        result[key] = float(value) if value is not None else float("nan")
    return result
