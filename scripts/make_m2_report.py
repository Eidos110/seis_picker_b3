#!/usr/bin/env python
"""Write results/M2-results.md from results/M2-metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "M2-metrics.json"
OUT = ROOT / "results" / "M2-results.md"


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def get(metrics: dict, model: str, gold_set: str) -> dict | None:
    for row in metrics["rows"]:
        if row["model"] == model and row["gold_set"] == gold_set:
            return row
    return None


def phase_table(metrics: dict, phase: str) -> list[str]:
    lines = [
        f"| Model | Gold set | n | {phase}@0.1 | R@0.1 | F1@0.1 | {phase}@0.2 | R@0.2 | F1@0.2 | MAE@0.2 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["rows"]:
        item = row[phase]
        if item.get("not_attempted"):
            values = ["—"] * 7
        else:
            values = [
                fmt(item["at_0.1s"]["precision"]),
                fmt(item["at_0.1s"]["recall"]),
                fmt(item["at_0.1s"]["f1"]),
                fmt(item["at_0.2s"]["precision"]),
                fmt(item["at_0.2s"]["recall"]),
                fmt(item["at_0.2s"]["f1"]),
                fmt(item["mae"]["mae_s"]),
            ]
        lines.append(
            f"| {row['model']} | {row['gold_set']} | {row['n']} | "
            + " | ".join(values)
            + " |"
        )
    return lines


def main() -> int:
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    rows = metrics["rows"]
    b1 = get(metrics, "B1 PhaseNet", "gold_PhaseNet")
    b2 = get(metrics, "B2 EQTransformer", "gold_EQTransformer")
    b0_pn = get(metrics, "B0 STA/LTA", "gold_PhaseNet")
    gpd = get(metrics, "GPD (bonus)", "gold_GPD")

    lines: list[str] = []
    lines.append("# M2 Results — Baselines on LOMO Gold")
    lines.append("")
    lines.append("| | |")
    lines.append("|---|---|")
    lines.append("| **Milestone** | M2 — Baseline & Metrik Pertama (PRD v0.3) |")
    lines.append("| **Status** | ✅ Tabel baseline tersimpan; M3 belum dimulai |")
    lines.append("| **Tanggal** | 2026-12-04 |")
    lines.append("")
    lines.append("## Ringkasan")
    lines.append("")
    lines.append(
        f"- B1 PhaseNet zero-shot: P F1@±0.2 = **{fmt(b1['P']['at_0.2s']['f1'])}** "
        f"(n={b1['n']}), S F1@±0.2 = **{fmt(b1['S']['at_0.2s']['f1'])}**"
    )
    lines.append(
        f"- B2 EQTransformer zero-shot: P F1@±0.2 = **{fmt(b2['P']['at_0.2s']['f1'])}** "
        f"(n={b2['n']}), S F1@±0.2 = **{fmt(b2['S']['at_0.2s']['f1'])}**"
    )
    lines.append(
        f"- B0 STA/LTA on the PhaseNet LOMO gold: P F1@±0.2 = "
        f"**{fmt(b0_pn['P']['at_0.2s']['f1'])}** (n={b0_pn['n']}); "
        f"B0 is P-only (S not attempted)."
    )
    if gpd:
        lines.append(
            f"- GPD (bonus, not a headline model): P F1@±0.2 = "
            f"**{fmt(gpd['P']['at_0.2s']['f1'])}** (n={gpd['n']})"
        )
    lines.append("")
    lines.append("## LOMO gold sets (anti-circularity, PRD §4.2)")
    lines.append("")
    lines.append("| Evaluated model | Gold built from | n |")
    lines.append("|---|---|---:|")
    lines.append(f"| PhaseNet (B1) | EQTransformer + GPD | {metrics['lomo_counts']['gold_PhaseNet']} |")
    lines.append(f"| EQTransformer (B2) | PhaseNet + GPD | {metrics['lomo_counts']['gold_EQTransformer']} |")
    lines.append(f"| GPD (bonus) | PhaseNet + EQTransformer | {metrics['lomo_counts']['gold_GPD']} |")
    lines.append("")
    lines.append(
        "A model **never** evaluates a gold set it helped build. Reference P/S "
        "times are the mean of the two non-evaluated models' M1 QC picks; the "
        "unit test `test_lomo_...` enforces this structurally."
    )
    lines.append("")
    lines.append("## Tabel utama (siap copy ke README)")
    lines.append("")
    lines.append("| Model | Gold eval (LOMO) | n | P F1@0.1 | P F1@0.2 | P MAE | S F1@0.1 | S F1@0.2 | S MAE |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        s_values = (
            ["—", "—", "—"]
            if row["S"].get("not_attempted")
            else [
                fmt(row["S"]["at_0.1s"]["f1"]),
                fmt(row["S"]["at_0.2s"]["f1"]),
                fmt(row["S"]["mae"]["mae_s"]),
            ]
        )
        lines.append(
            f"| {row['model']} | {row['gold_set']} | {row['n']} | "
            f"{fmt(row['P']['at_0.1s']['f1'])} | {fmt(row['P']['at_0.2s']['f1'])} | "
            f"{fmt(row['P']['mae']['mae_s'])} | "
            + " | ".join(s_values)
            + " |"
        )
    lines.append("")
    lines.append(
        "B0 is shown on each model's LOMO set so its comparison is matched; "
        "B1/B2 are only shown on the gold set built without them."
    )
    lines.append("")
    lines.append("## P-phase metrics (precision / recall / F1)")
    lines.append("")
    lines.extend(phase_table(metrics, "P"))
    lines.append("")
    lines.append("## S-phase metrics (precision / recall / F1)")
    lines.append("")
    lines.extend(phase_table(metrics, "S"))
    lines.append("")
    lines.append("## Stratifikasi F1@±0.2")
    lines.append("")
    for key in (
        "B1 PhaseNet@gold_PhaseNet",
        "B2 EQTransformer@gold_EQTransformer",
        "B0@gold_PhaseNet",
    ):
        block = metrics["stratification"].get(key)
        if not block:
            continue
        lines.append(f"### {key}")
        lines.append("")
        lines.append("| SNR bin (dB) | n | P F1 | S F1 |")
        lines.append("|---|---:|---:|---:|")
        for label, item in block["snr"].items():
            lines.append(
                f"| {label} | {item['n']} | {fmt(item['P_f1_0.2'])} | "
                f"{fmt(item['S_f1_0.2'])} |"
            )
        lines.append("")
        lines.append("| Distance bin (deg) | n | P F1 | S F1 |")
        lines.append("|---|---:|---:|---:|")
        for label, item in block["distance"].items():
            lines.append(
                f"| {label} | {item['n']} | {fmt(item['P_f1_0.2'])} | "
                f"{fmt(item['S_f1_0.2'])} |"
            )
        lines.append("")
    lines.append("## Figures")
    lines.append("")
    lines.append("- [P/S F1@±0.2 per model](../docs/figures/M2_f1_by_model.png)")
    lines.append("- [P/S residual distributions](../docs/figures/M2_residuals.png)")
    lines.append("- [P F1 by SNR and distance](../docs/figures/M2_stratified.png)")
    lines.append("")
    lines.append("## Metode singkat")
    lines.append("")
    lines.append(
        "- **B0:** 60 s re-downloaded gold windows, 1–20 Hz Butterworth, "
        "STA 1 s / LTA 10 s, P on vertical, S on horizontal energy; "
        "causal LTA with 15 s pre-P."
    )
    lines.append(
        "- **B1:** PhaseNet `original` zero-shot on the stored 30 s gold window."
    )
    lines.append(
        "- **B2:** EQTransformer `original` zero-shot on the stored 30 s gold "
        "window zero-padded symmetrically to 60 s (native EQT length)."
    )
    lines.append(
        "- **GPD:** zero-shot on the stored 30 s window, stride 0.5 s (bonus)."
    )
    lines.append(
        "- **Matching:** one prediction per phase/window; tolerance ±0.1 s and "
        "±0.2 s; precision/recall/F1; MAE over matched picks at ±0.2 s."
    )
    lines.append("")
    lines.append("## Keterbatasan")
    lines.append("")
    lines.append(
        "- Gold references are **model consensus**, not analyst picks. LOMO "
        "removes self-evaluation but cannot remove shared model bias."
    )
    lines.append(
        "- B2 uses a zero-padded 60 s copy; real 60 s data would likely be "
        "better. B1/B2 use stored 30 s windows; B0 uses re-downloaded 60 s."
    )
    lines.append(
        "- B0 is a simple, untuned STA/LTA baseline; its S detector is "
        "deliberately naive and can trigger on P coda."
    )
    lines.append(
        "- Gold sets are small (197/265/321); treat differences of a few "
        "points as indicative, not conclusive."
    )
    lines.append("")
    lines.append("## Acceptance (PRD §6 M2)")
    lines.append("")
    lines.append("- [x] B0, B1, B2 evaluated on gold eval (LOMO where applicable)")
    lines.append("- [x] P/R/F1 @ ±0.1 s & ±0.2 s + MAE")
    lines.append("- [x] Stratifikasi SNR/jarak + 3 figur")
    lines.append("- [x] `results/M2-results.md` + `results/M2-metrics.json`")
    lines.append("- [ ] **M3 belum dimulai**")
    lines.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
