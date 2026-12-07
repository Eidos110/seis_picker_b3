"""Leave-one-model-out (LOMO) gold sets and reference picks (PRD §4.2).

The anti-circularity rule is enforced structurally: a gold set used to
evaluate model M may only be built from the reference pair that **excludes**
M. ``reference_pair`` refuses any pair containing M, and ``gold_for_model``
drops records without a valid reference pair.
"""

from __future__ import annotations

from statistics import mean

from obspy import UTCDateTime

REFERENCE_PAIRS = {
    "phasenet": ("eqtransformer", "gpd"),
    "eqtransformer": ("phasenet", "gpd"),
    "gpd": ("phasenet", "eqtransformer"),
}


def reference_pair(record: dict, evaluated_model: str) -> tuple[str, str] | None:
    """Return the agreement pair that built this gold window, excluding M."""
    wanted = set(REFERENCE_PAIRS[evaluated_model])
    for raw in str(record.get("pair_assoc_models", "")).split(";"):
        pair = tuple(part for part in raw.split("+") if part)
        if len(pair) != 2:
            continue
        if set(pair) == wanted and evaluated_model not in pair:
            return pair  # type: ignore[return-value]
    return None


def reference_picks(record: dict, evaluated_model: str):
    """Consensus P/S times (UTCDateTime) from the two models excluding M."""
    pair = reference_pair(record, evaluated_model)
    if pair is None:
        return None
    try:
        p_catalog = UTCDateTime(record["p_catalog_utc"])
        s_catalog = UTCDateTime(record["s_catalog_utc"])
        p_offsets = [float(record[f"p_off_{model}"]) for model in pair]
        s_offsets = [float(record[f"s_off_{model}"]) for model in pair]
    except (KeyError, TypeError, ValueError):
        return None
    return (
        p_catalog + mean(p_offsets),
        s_catalog + mean(s_offsets),
    )


def gold_for_model(records: list[dict], evaluated_model: str) -> list[dict]:
    """Gold records with a valid LOMO reference pair excluding the model."""
    selected = []
    for record in records:
        if not record.get(f"lomo_{evaluated_model}"):
            continue
        pair = reference_pair(record, evaluated_model)
        references = reference_picks(record, evaluated_model)
        if pair is None or references is None:
            continue
        selected.append(
            {
                "record": record,
                "pair": pair,
                "p_reference": references[0],
                "s_reference": references[1],
            }
        )
    return selected
