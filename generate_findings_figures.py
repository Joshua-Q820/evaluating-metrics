"""
generate_findings_figures.py
Produces the four figures referenced in Findings and Discussion:
  - Figure 1: Overall F1 by model, grouped by architecture/size with markers
  - Figure 2: Precision and recall by model, paired bars
  - Figure 3: F1 by input condition across all 10 models
  - Figure 4: Per-category F1 for the five highest-performing models
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch   # ← add this line
import numpy as np
import pandas as pd

ANALYSIS_DIR = Path("analysis_ready")
OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

# ---- Model display names and groupings ----
NAME_MAP = {
    "mistral_7b": "Mistral 7B",
    "gemma2_9b": "Gemma2 9B",
    "qwen2_5_3b": "Qwen2.5 3B",
    "olmo-3_7b": "OLMo-3 7B",
    "llama3_1_8b": "Llama3.1 8B",
    "qwen2_5_7b": "Qwen2.5 7B",
    "granite3_1-moe_3b": "Granite3.1 MoE 3B",
    "deepseek-r1_7b": "DeepSeek-R1 7B",
    "qwen2_5_1_5b": "Qwen2.5 1.5B",
    "qwen2_5_0_5b": "Qwen2.5 0.5B",
}

QWEN_LADDER = ["qwen2_5_0_5b", "qwen2_5_1_5b", "qwen2_5_3b", "qwen2_5_7b"]
PAIR_3B = ["qwen2_5_3b", "granite3_1-moe_3b"]
PAIR_7B_STANDARD_REASON = ["qwen2_5_7b", "deepseek-r1_7b"]
CLUSTER_7_9B = ["deepseek-r1_7b", "mistral_7b", "olmo-3_7b", "llama3_1_8b", "gemma2_9b"]

COLORS = plt.cm.tab10.colors


# ============================================================
# Load data
# ============================================================
def load_overview():
    df = pd.read_csv("model_overview.csv")
    # Ensure consistent ordering by F1 descending
    return df.sort_values("F1", ascending=False).reset_index(drop=True)


def load_all_summaries():
    summaries = {}
    for f in ANALYSIS_DIR.glob("*_summary.json"):
        key = f.stem.replace("_summary", "")
        with open(f) as fh:
            summaries[key] = json.load(fh)
    return summaries


# ============================================================
# FIGURE 1 — Overall F1 by model with group markers
# ============================================================
def figure_1():
    df = load_overview()
    models = df["model"].tolist()
    display = [NAME_MAP.get(m, m) for m in models]
    f1s = df["F1"].tolist()

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(models))
    bars = ax.bar(x, f1s, color=[COLORS[i % 10] for i in range(len(models))])

    # Value labels
    for b, v in zip(bars, f1s):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    # --- Group markers above bars ---
    # ★ = Qwen size ladder
    # ✦ = 3B dense vs MoE pair
    # ◆ = 7B standard vs reasoning-distilled pair
    for i, m in enumerate(models):
        if m in QWEN_LADDER:
            ax.text(i, 1.06, "*", ha="center", va="bottom", fontsize=18, color="black", fontweight="bold")
        if m in PAIR_3B:
            ax.text(i, 1.10, "+", ha="center", va="bottom", fontsize=14, color="dimgray", fontweight="bold")
        if m in PAIR_7B_STANDARD_REASON:
            ax.text(i, 1.14, "o", ha="center", va="bottom", fontsize=10, color="gray", fontweight="bold")

    # Legend for markers
    marker_legend = [
        Patch(facecolor="white", edgecolor="white", label="* Qwen 2.5 size ladder"),
        Patch(facecolor="white", edgecolor="white", label="+ 3B dense vs MoE pair"),
        Patch(facecolor="white", edgecolor="white", label="o 7B standard vs reasoning pair"),
    ]
    
    ax.legend(handles=marker_legend, loc="upper right", fontsize=9, framealpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(display, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("F1 score", fontsize=12)
    ax.set_ylim(0, 1.22)
    ax.set_title("Figure 1. Overall F1 by model, ordered by F1 and grouped by architecture/size",
                 fontsize=12, pad=12)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure_1_f1_by_model.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✅ figure_1_f1_by_model.png")


# ============================================================
# FIGURE 2 — Precision and recall paired bars
# ============================================================
def figure_2():
    df = load_overview()
    models = df["model"].tolist()
    display = [NAME_MAP.get(m, m) for m in models]
    prec = df["Precision"].tolist()
    rec = df["Recall"].tolist()

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(models))
    w = 0.38

    bars_p = ax.bar(x - w / 2, prec, w, label="Precision", color="#4C72B0")
    bars_r = ax.bar(x + w / 2, rec, w, label="Recall", color="#DD8452")

    for b, v in list(zip(bars_p, prec)) + list(zip(bars_r, rec)):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(display, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_title("Figure 2. Precision and recall by model, showing the inverse relationship",
                 fontsize=12, pad=12)
    ax.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure_2_precision_recall_paired.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✅ figure_2_precision_recall_paired.png")


# ============================================================
# FIGURE 3 — F1 by input condition across all 10 models
# ============================================================
def figure_3():
    summaries = load_all_summaries()
    df = load_overview()
    models = df["model"].tolist()  # ordered by F1

    # Only the three positive conditions are meaningful for F1
    conditions = ["Positive Direct", "Positive Heavy Typo", "Positive Contextual"]
    cond_labels = ["Positive\nDirect", "Positive\nHeavy Typo", "Positive\nContextual"]

    # Extract F1 for each model × condition
    values = {c: [] for c in conditions}
    for m in models:
        s = summaries.get(m, {})
        per_type = {t["type"]: t for t in s.get("per_type_metrics", [])}
        for c in conditions:
            f1 = per_type.get(c, {}).get("f1")
            values[c].append(f1 if f1 is not None else np.nan)

    fig, ax = plt.subplots(figsize=(14, 6.5))
    x = np.arange(len(models))
    w = 0.27
    cond_colors = ["#4C72B0", "#55A868", "#C44E52"]

    for i, (c, lbl, col) in enumerate(zip(conditions, cond_labels, cond_colors)):
        offset = (i - 1) * w
        bars = ax.bar(x + offset, values[c], w, label=c, color=col)
        for b, v in zip(bars, values[c]):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=7, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels([NAME_MAP.get(m, m) for m in models], rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("F1 score", fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_title("Figure 3. F1 by positive input condition across all ten models",
                 fontsize=12, pad=12)
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure_3_f1_by_input_condition.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✅ figure_3_f1_by_input_condition.png")


# ============================================================
# FIGURE 4 — Per-category F1 for top 5 models
# ============================================================
def figure_4():
    summaries = load_all_summaries()
    df = load_overview()

    top5 = df.head(5)["model"].tolist()  # ordered by overall F1

    # Full category names → short display labels (wrap long ones)
    cat_labels = [
        "PII-Financial",
        "PCI DSS",
        "Payment\nTransactions",
        "Financial\nStatements",
        "Account Info\n(Individuals)",
        "Account Info\n(Corporates)",
    ]
    cat_keys = [
        "Personal Identifiable Information (PII-Financial related)",
        "PCI DSS",
        "Financial Data (Payment Transactions)",
        "Financial Data (Financial statements)",
        "Financial Data (Account information about individuals)",
        "Financial Data (Account information about corporates)",
    ]

    # Build matrix
    matrix = []
    for m in top5:
        s = summaries.get(m, {})
        per_cat = {c["category"]: c["f1"] for c in s.get("per_category_metrics", [])}
        row = [per_cat.get(k, np.nan) for k in cat_keys]
        matrix.append(row)
    matrix = np.array(matrix)

    fig, ax = plt.subplots(figsize=(13, 6))
    n_models = len(top5)
    n_cats = len(cat_keys)
    x = np.arange(n_cats)
    w = 0.8 / n_models

    for i, m in enumerate(top5):
        offset = (i - n_models / 2) * w + w / 2
        bars = ax.bar(x + offset, matrix[i], w,
                      label=NAME_MAP.get(m, m),
                      color=COLORS[i % len(COLORS)])
        for b, v in zip(bars, matrix[i]):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, fontsize=9)
    ax.set_ylabel("F1 score", fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_title("Figure 4. Per-category F1 for the five highest-performing models",
                 fontsize=12, pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure_4_per_category_top5.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✅ figure_4_per_category_top5.png")


# ============================================================
if __name__ == "__main__":
    figure_1()
    figure_2()
    figure_3()
    figure_4()
    print(f"\nAll figures saved to {OUTPUT_DIR}/")