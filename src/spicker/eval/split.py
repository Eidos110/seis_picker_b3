"""By-event data splits with structural anti-leakage (PRD §6 M3/M4).

Splits are keyed on ``event_id`` only. A record (including the correlated
S-centred secondary windows) can therefore never move between train and
validation, and a split is stable across reruns because ordering is derived
from ``sha256(seed:event_id)`` rather than from record order.

The gold evaluation sets are handled as *excluded events*: when a model is
evaluated on ``gold_PhaseNet``, every train record from an event that
contributes to ``gold_PhaseNet`` is removed before the train/val split. That
makes the M3 headline ``B3`` score event-disjoint from its training data, the
same property M4 documents for the full evaluation.
"""

from __future__ import annotations

import hashlib

GOLD_FLAGS = {
    "gold_PhaseNet": "lomo_phasenet",
    "gold_EQTransformer": "lomo_eqtransformer",
    "gold_GPD": "lomo_gpd",
}


def _truthy(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def event_ids(records: list[dict]) -> list[str]:
    return sorted({str(record["event_id"]) for record in records})


def split_rank(seed: int, event_id: str) -> str:
    """Stable per-event rank; independent of record order and platform."""
    return hashlib.sha256(f"{seed}:{event_id}".encode("utf-8")).hexdigest()


def split_events(events, val_fraction: float, seed: int) -> set[str]:
    """Choose validation events deterministically; events are never shared."""
    unique = sorted({str(event) for event in events})
    n_events = len(unique)
    if n_events < 2 or val_fraction <= 0.0:
        return set()
    n_val = int(round(n_events * float(val_fraction)))
    n_val = min(max(n_val, 1), n_events - 1)
    ranked = sorted(unique, key=lambda event: (split_rank(seed, event), event))
    return set(ranked[:n_val])


def split_records_by_event(
    records: list[dict], val_fraction: float, seed: int
) -> tuple[list[dict], list[dict]]:
    val_events = split_events(event_ids(records), val_fraction, seed)
    train = [record for record in records if str(record["event_id"]) not in val_events]
    val = [record for record in records if str(record["event_id"]) in val_events]
    return train, val


def exclude_events(records: list[dict], excluded: set[str]) -> list[dict]:
    excluded = {str(event) for event in excluded}
    return [
        record for record in records if str(record["event_id"]) not in excluded
    ]


def gold_event_ids(gold_records: list[dict], gold_sets: list[str]) -> set[str]:
    """Event ids that contribute to the named LOMO gold sets."""
    try:
        flags = [GOLD_FLAGS[name] for name in gold_sets]
    except KeyError as exc:
        raise ValueError(
            f"unknown gold set {exc.args[0]!r}; expected one of {sorted(GOLD_FLAGS)}"
        ) from exc
    events = set()
    for record in gold_records:
        if any(_truthy(record.get(flag)) for flag in flags):
            events.add(str(record["event_id"]))
    return events


def event_overlap(left: list[dict], right: list[dict]) -> set[str]:
    return set(event_ids(left)) & set(event_ids(right))


def assert_disjoint(train: list[dict], val: list[dict]) -> None:
    overlap = event_overlap(train, val)
    if overlap:
        sample = ", ".join(sorted(overlap)[:5])
        raise ValueError(
            f"event leakage: {len(overlap)} event(s) in both train and val ({sample})"
        )


def assert_no_excluded_events(records: list[dict], excluded: set[str]) -> None:
    excluded = {str(event) for event in excluded}
    found = {str(record["event_id"]) for record in records} & excluded
    if found:
        sample = ", ".join(sorted(found)[:5])
        raise ValueError(
            f"{len(found)} excluded (gold eval) event(s) present in training data "
            f"({sample})"
        )


def split_signature(train: list[dict], val: list[dict]) -> str:
    """Short digest of both event sets, stored in run metadata."""
    digest = hashlib.sha256()
    for label, records in (("train", train), ("val", val)):
        for event in event_ids(records):
            digest.update(f"{label}:{event}\n".encode("utf-8"))
    return digest.hexdigest()


def split_summary(train: list[dict], val: list[dict]) -> dict:
    return {
        "train_windows": len(train),
        "val_windows": len(val),
        "train_events": len(event_ids(train)),
        "val_events": len(event_ids(val)),
        "train_event_ids": event_ids(train),
        "val_event_ids": event_ids(val),
        "signature": split_signature(train, val),
    }
