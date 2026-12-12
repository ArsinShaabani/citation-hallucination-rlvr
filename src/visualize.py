# رسم نمودارهای تحلیلی با کیفیت 300 DPI برای گزارش نهایی، اسلایدها و مقاله

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    # خواندن فایل‌های JSONL خروجی ارزیابی
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def plot_training_trajectory(
    curves: Dict[str, List[Dict[str, float]]],
    save_path: str,
    title: str = "Eval Reward R Across GRPO Training Steps (MedAESQA)",
    ylabel: str = "Eval Reward R (+/- 1 SEM)",
) -> str:
    # نمودار روند پاداش در طول گام‌های آموزش GRPO (مشابه شکل 2 مقاله)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]

    for i, (label, pts) in enumerate(curves.items()):
        pts = sorted(pts, key=lambda x: x["step"])
        ax.errorbar(
            [p["step"] for p in pts],
            [p["mean"] for p in pts],
            yerr=[p.get("sem", 0.0) for p in pts],
            marker="o", linewidth=2.2, capsize=4, label=label, color=colors[i % len(colors)],
        )

    ax.set_title(title)
    ax.set_xlabel("GRPO Training Step (COVID-QA Prompts)")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_per_question_delta(
    comparison: Dict[str, Any], save_path: str, title: Optional[str] = None
) -> str:
    # نمودار تغییر پاداش به ازای هر سؤال MedAESQA برای نشان دادن گستردگی بهبود (شکل 3 مقاله)
    deltas = [x["delta"] for x in comparison["per_question_deltas"]]
    improved = comparison["improved_questions"]
    regressed = comparison["regressed_questions"]
    total = comparison["num_common_questions"]

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    colors = ["#2e8b57" if d >= 0 else "#c0392b" for d in deltas]
    ax.bar(np.arange(1, len(deltas) + 1), deltas, color=colors, width=0.8)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title(title or f"{improved} of {total} MedAESQA Questions Improve")
    ax.set_xlabel("MedAESQA Question (Sorted by Change)")
    ax.set_ylabel("Change in Reward (Delta R)")
    ax.text(
        0.97, 0.92, f"{improved}/{total} better\n{regressed}/{total} worse",
        transform=ax.transAxes, ha="right", va="top",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9},
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_citation_density(
    audit_by_label: Dict[str, Dict[str, Any]],
    save_path: str,
    title: str = "Positive-Reward Rollouts Preserve Normal Citation Density",
) -> str:
    # مقایسه تراکم ارجاعات در پاسخ‌های با پاداش مثبت در برابر میانگین کل (شکل 4 مقاله)
    labels = list(audit_by_label.keys())
    pos_vals = [audit_by_label[k]["six_part_audit"]["mean_refs_positive_reward_rollouts"] for k in labels]
    all_vals = [audit_by_label[k]["six_part_audit"]["mean_refs_all_rollouts"] for k in labels]

    x, w = np.arange(len(labels)), 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    b1 = ax.bar(x - w / 2, pos_vals, width=w, label="Rollouts with R > 0", color="#e69f00")
    b2 = ax.bar(x + w / 2, all_vals, width=w, label="All Rollouts", color="#7f8c8d")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Citations per Rollout")
    ax.set_title(title)
    ax.legend(frameon=True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_reward_distribution(
    baseline_rollouts: List[Dict[str, Any]],
    trained_rollouts: List[Dict[str, Any]],
    save_path: str,
    reward_key: str = "existence_reward",
    trained_label: str = "Trained GRPO",
) -> str:
    # هیستوگرام توزیع پاداش پاسخ‌ها (نشان‌دهنده کاهش دم پایینی پاسخ‌های کاملاً جعلی — شکل 5 مقاله)
    b_r = [float(r[reward_key]) for r in baseline_rollouts]
    t_r = [float(r[reward_key]) for r in trained_rollouts]
    bins = np.linspace(-2.15, 1.05, 17)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.hist(b_r, bins=bins, alpha=0.55, color="#95a5a6", label=f"Baseline (mean {np.mean(b_r):.2f})")
    ax.hist(t_r, bins=bins, alpha=0.65, color="#2980b9", label=f"{trained_label} (mean {np.mean(t_r):.2f})")
    ax.axvline(0.0, color="#27ae60", linestyle="--", linewidth=1.4, label="R = 0")
    ax.set_title("Reward Distribution Over Rollouts (Lower-Tail Collapse)")
    ax.set_xlabel("Reward R per Rollout")
    ax.set_ylabel("Number of Rollouts")
    ax.legend(frameon=True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_method_comparison(audits: Dict[str, Dict[str, Any]], save_path: str) -> str:
    # نمودار 4پنلی مقایسه مدل پایه، روش مقاله (Existence-GRPO) و روش پیشنهادی ما (Relevance-GRPO)
    labels = list(audits.keys())
    halluc = [audits[k]["summary"]["hallucination_rate"] * 100.0 for k in labels]
    off_topic = [audits[k]["summary"]["off_topic_valid_rate"] * 100.0 for k in labels]
    mean_rel = [audits[k]["summary"]["mean_valid_relevance"] for k in labels]
    doi_rate = [audits[k]["behavioral"]["explicit_doi_rate"] * 100.0 for k in labels]

    palette = ["#7f8c8d", "#2980b9", "#27ae60", "#8e44ad"][: len(labels)]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    panels = [
        (axes[0, 0], halluc, "Hallucination Rate (%) ↓", "% Invalid Citations"),
        (axes[0, 1], off_topic, "Off-Topic Valid Citations (%) ↓", "% Valid Citations Off-Topic"),
        (axes[1, 0], mean_rel, "Mean Semantic Relevance (Valid) ↑", "Relevance Score [0, 1]"),
        (axes[1, 1], doi_rate, "Explicit DOI Rate (%)", "% References with Explicit DOI"),
    ]

    for ax, vals, title, ylabel in panels:
        bars = ax.bar(labels, vals, color=palette, width=0.55)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        for bar in bars:
            h = bar.get_height()
            fmt = f"{h:.2f}" if max(vals, default=0) <= 1.5 else f"{h:.1f}%"
            ax.annotate(fmt, xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=9.5, fontweight="bold")
        ax.tick_params(axis="x", rotation=10)

    fig.suptitle("Baseline vs. Existence-Only GRPO vs. Relevance-Aware GRPO (MedAESQA)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path
