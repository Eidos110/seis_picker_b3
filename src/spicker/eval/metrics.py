"""P/R/F1 at a tolerance and MAE for one pick per window/phase."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean


@dataclass
class PickScore:
    n_reference: int
    n_predicted: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mae_s: float | None
    residuals: list[float] | None = None

    def as_dict(self) -> dict:
        return {
            "n_reference": self.n_reference,
            "n_predicted": self.n_predicted,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "mae_s": round(self.mae_s, 4) if self.mae_s is not None else None,
            "residuals": [round(value, 4) for value in (self.residuals or [])],
        }


def score_picks(
    predictions: list[float | None],
    references: list[float | None],
    tolerance_s: float,
) -> PickScore:
    """Score one predicted pick per window against one reference time.

    Times are seconds in any common frame. A wrong prediction counts as both
    FP and FN, which is the standard one-to-one detection convention.
    """
    tp = fp = fn = 0
    errors: list[float] = []
    signed_errors: list[float] = []
    n_predicted = 0
    n_reference = 0
    for prediction, reference in zip(predictions, references):
        if reference is None:
            continue
        n_reference += 1
        if prediction is not None:
            n_predicted += 1
        if prediction is not None and abs(prediction - reference) <= tolerance_s:
            tp += 1
            errors.append(abs(prediction - reference))
            signed_errors.append(prediction - reference)
        elif prediction is not None:
            fp += 1
            fn += 1
        else:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return PickScore(
        n_reference=n_reference,
        n_predicted=n_predicted,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        mae_s=mean(errors) if errors else None,
        residuals=signed_errors,
    )


def score_phase_set(
    predictions: list[float | None],
    references: list[float | None],
    tolerances: list[float],
    mae_tolerance: float,
) -> dict:
    output = {}
    for tolerance in tolerances:
        key = f"at_{tolerance:g}s"
        output[key] = score_picks(predictions, references, tolerance).as_dict()
    output["mae"] = _mae(predictions, references, mae_tolerance)
    return output


def _mae(
    predictions: list[float | None],
    references: list[float | None],
    tolerance: float,
) -> dict:
    errors = [
        abs(prediction - reference)
        for prediction, reference in zip(predictions, references)
        if prediction is not None
        and reference is not None
        and abs(prediction - reference) <= tolerance
    ]
    return {
        "tolerance_s": tolerance,
        "n": len(errors),
        "mae_s": round(mean(errors), 4) if errors else None,
    }
