#!/usr/bin/env python
"""M3: evaluate B3 (fine-tuned PhaseNet) on gold_PhaseNet LOMO.

The evaluation is deliberately identical to the M2 B1 pipeline: the same
stored 30 s window, the same seisbench ``classify`` call, the same
one-pick-per-phase aggregation and the same tolerances. Only the weights
differ, so B3 - B1 is an apples-to-apples domain-adaptation delta.

An optional centring check re-scores both B3 and the original PhaseNet on
copies of the gold windows shifted by +/-2 s (zero-filled). Because the stored
windows are centred on the automatic-QC P pick, a large B3-specific drop would
expose a positional shortcut rather than real onset detection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SEISBENCH_CACHE_ROOT", str(ROOT / "cache" / "seisbench"))

from spicker.eval.goldset import evaluate_items, load_gold  # noqa: E402
from spicker.eval.lomo import gold_for_model, reference_pair  # noqa: E402
from spicker.eval.split import (  # noqa: E402
    exclude_events,
    gold_event_ids,
    split_records_by_event,
    split_signature,
)
from spicker.eval.streams import best_picks, stored_stream  # noqa: E402


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_records(path: Path) -> list[dict]:
    import h5py

    with h5py.File(path, "r") as handle:
        return [json.loads(value) for value in handle["records"][()]]


def make_model(pretrained: str, checkpoint: Path | None):
    import torch
    from seisbench.models import PhaseNet

    model = PhaseNet.from_pretrained(pretrained)
    info = {}
    if checkpoint is not None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
        info = {
            "epoch": int(payload.get("epoch", -1)),
            "val_f1": float(payload.get("val_f1", float("nan"))),
            "split_signature": payload.get("split_signature", ""),
            "train_loss": payload.get("train_loss"),
            "torch_version": payload.get("torch_version"),
        }
    model.eval()
    return model, info


def classify_window(model, record: dict, waveform, scale: float, min_confidence: float, shift_s: float = 0.0) -> dict:
    stream = stored_stream(record, waveform, scale, shift_s=shift_s)
    picks = model.classify(stream).picks
    return best_picks(picks, min_confidence)


def collect(model, items: list[dict], gold: dict, min_confidence: float, shift_s: float = 0.0, limit: int | None = None) -> dict:
    predictions = {}
    used = items[: int(limit)] if limit else items
    started = time.perf_counter()
    for index, item in enumerate(used, start=1):
        record = item["record"]
        waveform, scale, _ = gold["by_id"][record["window_id"]]
        predictions[record["window_id"]] = classify_window(
            model, record, waveform, scale, min_confidence, shift_s
        )
        if index % 50 == 0:
            elapsed = time.perf_counter() - started
            print(f"  {index}/{len(used)} windows ({index / elapsed:.1f} win/s)", flush=True)
    return predictions


def shifted_items(items: list[dict], shift_s: float) -> list[dict]:
    shifted = []
    for item in items:
        shifted.append(
            {
                **item,
                "p_reference": item["p_reference"] + float(shift_s),
                "s_reference": item["s_reference"] + float(shift_s),
            }
        )
    return shifted


def summary_row(result: dict) -> dict:
    s_block = result.get("S") if isinstance(result.get("S"), dict) else {}
    s_01 = s_block.get("at_0.1s", {}) if s_block else {}
    s_02 = s_block.get("at_0.2s", {}) if s_block else {}
    s_mae = s_block.get("mae", {}) if s_block else {}
    return {
        "n": result["n"],
        "P_f1_0.1": result["P"]["at_0.1s"]["f1"],
        "P_f1_0.2": result["P"]["at_0.2s"]["f1"],
        "P_mae_0.2": result["P"]["mae"]["mae_s"],
        "S_f1_0.1": s_01.get("f1"),
        "S_f1_0.2": s_02.get("f1"),
        "S_mae_0.2": s_mae.get("mae_s"),
    }


def find_m2_rows(path: Path) -> dict:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    output = {}
    for row in rows:
        key = f"{row['model']}@{row['gold_set']}"
        output[key] = summary_row(row)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/M3/exp1/best.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--baseline", default="configs/baseline.yaml")
    parser.add_argument("--qc", default="configs/qc.yaml")
    parser.add_argument("--out", default="results/M3-metrics.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-split-check", action="store_true")
    parser.add_argument("--skip-centering-check", action="store_true")
    parser.add_argument("--shift-s", type=float, default=2.0)
    args = parser.parse_args()

    data_dir = ROOT / args.data_dir
    baseline_config = load_config(ROOT / args.baseline)
    qc_config = load_config(ROOT / args.qc)
    train_config = load_config(ROOT / args.train_config)
    min_confidence = float(qc_config["consensus"]["min_pick_confidence"])

    checkpoint = ROOT / args.checkpoint
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    gold = load_gold(data_dir / "gold.h5")
    items = gold_for_model(gold["records"], "phasenet")
    if not items:
        raise SystemExit("gold_PhaseNet is empty (check lomo_phasenet flags)")
    print(f"gold_PhaseNet: {len(items)} windows, reference pair {reference_pair(items[0]['record'], 'phasenet')}")

    model, checkpoint_info = make_model(train_config.get("pretrained", "original"), checkpoint)

    if not args.skip_split_check:
        train_records = load_records(data_dir / "train.h5")
        gold_sets = list(train_config.get("split", {}).get("eval_gold_sets", ["gold_PhaseNet"]))
        gold_events = gold_event_ids(gold["records"], gold_sets)
        eligible = exclude_events(train_records, gold_events)
        records_train, records_val = split_records_by_event(
            eligible,
            float(train_config.get("split", {}).get("val_fraction", 0.15)),
            int(train_config.get("split", {}).get("seed", train_config["seed"])),
        )
        signature = split_signature(records_train, records_val)
        expected = checkpoint_info.get("split_signature")
        if expected and signature != expected:
            raise SystemExit(
                "split mismatch: checkpoint was trained on a different event split "
                f"({expected[:12]} != {signature[:12]})"
            )
        print(f"split check: OK ({len(records_train)} train win / {len(records_val)} val win, {signature[:12]})")

    predictions = collect(model, items, gold, min_confidence, limit=args.limit)
    result = evaluate_items(items, predictions, baseline_config)
    row = summary_row(result)

    centering = {}
    if not args.skip_centering_check and args.limit is None:
        original, _ = make_model(train_config.get("pretrained", "original"), None)
        for shift in (-float(args.shift_s), float(args.shift_s)):
            shifted = shifted_items(items, shift)
            b3 = collect(model, items, gold, min_confidence, shift_s=shift)
            b1 = collect(original, items, gold, min_confidence, shift_s=shift)
            centering[f"{shift:+.1f}s"] = {
                "shift_s": shift,
                "B3": summary_row(evaluate_items(shifted, b3, baseline_config)),
                "B1": summary_row(evaluate_items(shifted, b1, baseline_config)),
            }
            print(
                f"centring {shift:+.1f}s: B3 P F1@0.2={centering[f'{shift:+.1f}s']['B3']['P_f1_0.2']:.3f} "
                f"B1={centering[f'{shift:+.1f}s']['B1']['P_f1_0.2']:.3f}",
                flush=True,
            )

    m2 = find_m2_rows(ROOT / "results" / "M2-metrics.json")
    b1 = m2.get("B1 PhaseNet@gold_PhaseNet")
    b0 = m2.get("B0 STA/LTA@gold_PhaseNet")
    b2 = m2.get("B2 EQTransformer@gold_EQTransformer")
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": "B3 PhaseNet fine-tuned",
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_info": checkpoint_info,
        "train_config": str(Path(args.train_config)).replace("\\", "/"),
        "gold_set": "gold_PhaseNet",
        "lomo": {
            "evaluated_model": "phasenet",
            "reference_pair": list(reference_pair(items[0]["record"], "phasenet") or ()),
            "reference": "mean of EQTransformer and GPD M1 QC picks",
        },
        "n": len(items),
        "row": row,
        "P": result["P"],
        "S": result["S"],
        "comparison": {
            "B1 PhaseNet@gold_PhaseNet": b1,
            "B0 STA/LTA@gold_PhaseNet": b0,
            "B2 EQTransformer@gold_EQTransformer (different gold set)": b2,
        },
        "deltas_p_f1_0.2": {
            "B3_minus_B1": round(row["P_f1_0.2"] - b1["P_f1_0.2"], 4) if b1 else None,
            "B3_minus_B0": round(row["P_f1_0.2"] - b0["P_f1_0.2"], 4) if b0 else None,
        },
        "centering_check": centering,
        "notes": {
            "waveform": "stored 30 s gold window (identical to B1)",
            "picker": "seisbench classify + one pick per phase, min_confidence=%.3f" % min_confidence,
            "tolerances_s": baseline_config["metrics"]["tolerances_s"],
        },
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print()
    print("B3 PhaseNet fine-tuned   n=%3d  P F1@.1=%.3f F1@.2=%.3f MAE=%s  S F1@.2=%.3f"
          % (row["n"], row["P_f1_0.1"], row["P_f1_0.2"], row["P_mae_0.2"], row["S_f1_0.2"]))
    if b1:
        print("B1 PhaseNet zero-shot    n=%3d  P F1@.1=%.3f F1@.2=%.3f MAE=%s  S F1@.2=%.3f"
              % (b1["n"], b1["P_f1_0.1"], b1["P_f1_0.2"], b1["P_mae_0.2"], b1["S_f1_0.2"]))
    if b0:
        print("B0 STA/LTA (matched)     n=%3d  P F1@.1=%.3f F1@.2=%.3f MAE=%s"
              % (b0["n"], b0["P_f1_0.1"], b0["P_f1_0.2"], b0["P_mae_0.2"]))
    if b2:
        print("B2 EQTransformer (gold_EQT) n=%3d  P F1@.2=%.3f  S F1@.2=%.3f"
              % (b2["n"], b2["P_f1_0.2"], b2["S_f1_0.2"]))
    if b1:
        print(f"delta B3 - B1 (P F1@0.2): {row['P_f1_0.2'] - b1['P_f1_0.2']:+.3f}")
    if b0:
        print(f"delta B3 - B0 (P F1@0.2): {row['P_f1_0.2'] - b0['P_f1_0.2']:+.3f}")
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
