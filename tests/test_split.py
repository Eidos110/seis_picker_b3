"""By-event split and anti-leakage tests (PRD §6 M3, PRD §11 R4)."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import pytest

from spicker.eval.split import (
    assert_disjoint,
    assert_no_excluded_events,
    event_ids,
    exclude_events,
    gold_event_ids,
    split_events,
    split_records_by_event,
    split_signature,
)

ROOT = Path(__file__).resolve().parents[1]


def record(event_id: str, window_id: str | None = None) -> dict:
    return {
        "event_id": event_id,
        "window_id": window_id or f"{event_id}_w",
        "station": "TEST",
    }


def make_records(event_counts: dict[str, int]) -> list[dict]:
    records = []
    for event_id, count in event_counts.items():
        for index in range(count):
            records.append(record(event_id, f"{event_id}_{index}"))
    return records


def test_split_is_deterministic_and_order_independent():
    records = make_records({f"ev{index:03d}": 3 for index in range(60)})
    first = split_records_by_event(records, 0.2, seed=42)
    reversed_records = list(reversed(records))
    second = split_records_by_event(reversed_records, 0.2, seed=42)
    assert event_ids(first[0]) == event_ids(second[0])
    assert event_ids(first[1]) == event_ids(second[1])
    assert split_signature(*first) == split_signature(*second)


def test_split_has_no_shared_events_and_covers_everything():
    records = make_records({f"ev{index:03d}": index % 4 + 1 for index in range(120)})
    train, val = split_records_by_event(records, 0.15, seed=42)
    assert_disjoint(train, val)
    assert len(train) + len(val) == len(records)
    assert {r["window_id"] for r in train} | {r["window_id"] for r in val} == {
        r["window_id"] for r in records
    }
    # Validation is a by-event subset, so multi-window events stay together.
    for event in event_ids(val):
        val_windows = [r for r in records if r["event_id"] == event]
        assert len([r for r in val if r["event_id"] == event]) == len(val_windows)


def test_val_fraction_is_respected_within_one_event():
    events = [f"ev{index:03d}" for index in range(100)]
    val = split_events(events, 0.15, seed=7)
    assert len(val) == 15
    assert len(split_events(events, 0.0, seed=7)) == 0


def test_split_falls_back_to_no_validation_for_a_single_event():
    assert split_events(["only"], 0.2, seed=1) == set()
    train, val = split_records_by_event([record("only")], 0.2, seed=1)
    assert len(train) == 1 and val == []


def test_exclude_events_removes_all_windows_of_the_event():
    records = make_records({"a": 3, "b": 2, "c": 1})
    kept = exclude_events(records, {"a", "c"})
    assert event_ids(kept) == ["b"]
    assert len(kept) == 2


def test_gold_event_ids_follows_the_lomo_flag():
    gold = [
        {**record("g1"), "lomo_phasenet": True, "lomo_eqtransformer": False},
        {**record("g2"), "lomo_phasenet": False, "lomo_eqtransformer": True},
        {**record("g3"), "lomo_phasenet": False, "lomo_eqtransformer": False},
    ]
    assert gold_event_ids(gold, ["gold_PhaseNet"]) == {"g1"}
    assert gold_event_ids(gold, ["gold_EQTransformer"]) == {"g2"}
    assert gold_event_ids(gold, ["gold_PhaseNet", "gold_EQTransformer"]) == {"g1", "g2"}
    with pytest.raises(ValueError):
        gold_event_ids(gold, ["gold_unknown"])


def test_assert_helpers_raise_on_leakage():
    with pytest.raises(ValueError):
        assert_disjoint([record("a")], [record("a")])
    with pytest.raises(ValueError):
        assert_no_excluded_events([record("a")], {"a"})
    assert_disjoint([record("a")], [record("b")])  # no raise


def load_records(path: Path) -> list[dict]:
    with h5py.File(path, "r") as handle:
        return [json.loads(value) for value in handle["records"][()]]


@pytest.mark.skipif(
    not (ROOT / "data" / "gold.h5").exists(),
    reason="M1 dataset not present (gitignored); synthetic tests cover the logic",
)
def test_real_dataset_split_is_event_disjoint_from_headline_gold():
    """The actual M3 contract: no gold_PhaseNet event may enter train or val."""
    train_records = load_records(ROOT / "data" / "train.h5")
    gold_records = load_records(ROOT / "data" / "gold.h5")
    gold_events = gold_event_ids(gold_records, ["gold_PhaseNet"])
    assert gold_events, "gold_PhaseNet is empty"

    eligible = exclude_events(train_records, gold_events)
    train, val = split_records_by_event(eligible, 0.15, seed=42)
    assert_disjoint(train, val)
    assert_no_excluded_events(train, gold_events)
    assert_no_excluded_events(val, gold_events)
    assert len(train) > 0 and len(val) > 0
