#!/usr/bin/env python
"""Create M2 baseline figures from results/M2-metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "M2-metrics.json"
OUT = ROOT / "docs" / "figures"


def row(metrics: dict, model: str, gold_set: str) -> dict | None:
    for item in metrics["rows"]:
        if item["model"] == model and item["gold_set"] == gold_set:
            return item
    return None


def main() -> int:
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [
        ("B0", "B0 STA/LTA", "gold_PhaseNet"),
        ("B1", "B1 PhaseNet", "gold_PhaseNet"),
        ("B0", "B0 STA/LTA", "gold_EQTransformer"),
        ("B2", "B2 EQTransformer", "gold_EQTransformer"),
        ("B0", "B0 STA/LTA", "gold_GPD"),
        ("GPD", "GPD (bonus)", "gold_GPD"),
    ]
    labels = ["B0\n(PN gold)", "B1\nPhaseNet", "B0\n(EQT gold)", "B2\nEQT", "B0\n(GPD gold)", "GPD"]
    p_f1 = [row(metrics, model, gold_set)["P"]["at_0.2s"]["f1"] for _, model, gold_set in rows]
    s_f1 = []
    for _, model, gold_set in rows:
        item = row(metrics, model, gold_set)
        s_f1.append(
            np.nan
            if item["S"].get("not_attempted")
            else item["S"]["at_0.2s"]["f1"]
        )
    x = np.arange(len(rows))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - width / 2, p_f1, width, label="P F1 @ ±0.2 s", color="#1f77b4")
    ax.bar(x + width / 2, s_f1, width, label="S F1 @ ±0.2 s", color="#ff7f0e")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("F1")
    ax.set_title("M2 baselines on LOMO gold (gold built by the other models)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "M2_f1_by_model.png", dpi=160)
    plt.close(fig)

    b1 = row(metrics, "B1 PhaseNet", "gold_PhaseNet")
    b2 = row(metrics, "B2 EQTransformer", "gold_EQTransformer")
    b0 = row(metrics, "B0 STA/LTA", "gold_PhaseNet")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for axis, phase in zip(axes, ("P", "S")):
        for item, label, colour in (
            (b0, "B0 STA/LTA", "#7f7f7f"),
            (b1, "B1 PhaseNet", "#1f77b4"),
            (b2, "B2 EQTransformer", "#d62728"),
        ):
            if item[phase].get("not_attempted"):
                continue
            values = item[phase]["at_0.2s"].get("residuals", [])
            if values:
                axis.hist(values, bins=30, range=(-0.2, 0.2), alpha=0.45, label=label, color=colour)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title(f"{phase}-pick residuals (matched @ ±0.2 s)")
        axis.set_xlabel("predicted − reference (s)")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("windows")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "M2_residuals.png", dpi=160)
    plt.close(fig)

    strat = metrics["stratification"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, field, title in (
        (axes[0], "snr", "SNR bins (dB)"),
        (axes[1], "distance", "distance bins (deg)"),
    ):
        for key, label, colour in (
            ("B1 PhaseNet@gold_PhaseNet", "B1 PhaseNet", "#1f77b4"),
            ("B2 EQTransformer@gold_EQTransformer", "B2 EQTransformer", "#d62728"),
            ("B0@gold_PhaseNet", "B0 STA/LTA", "#7f7f7f"),
        ):
            table = strat.get(key, {}).get(field, {})
            labels = list(table)
            values = [table[label]["P_f1_0.2"] for label in labels]
            axis.plot(labels, values, marker="o", label=label, color=colour)
        axis.set_title(f"P F1 @ ±0.2 s by {title}")
        axis.set_ylim(0, 1.02)
        axis.tick_params(axis="x", rotation=20, labelsize=8)
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "M2_stratified.png", dpi=160)
    plt.close(fig)
    print("wrote", OUT / "M2_f1_by_model.png", OUT / "M2_residuals.png", OUT / "M2_stratified.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
