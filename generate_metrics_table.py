"""
generate_metrics_table.py
Generates table-format CSVs from the same data that feeds the bar charts.

Outputs:
  - metrics_table_long.csv   (long format: one row per model × category × metric)
  - metrics_table_wide.csv   (wide format: one row per model, columns per metric×category)
  - metrics_table_per_metric.csv  (one row per model, grouped by metric with all categories)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# === CONFIGURATION ===
RESULTS_DIR = Path("results/full")
OUTPUT_DIR = Path(".")

CATEGORIES = [
    "Personal Identifiable Information (PII-Financial related)",
    "PCI DSS",
    "Financial Data (Payment Transactions)",
    "Financial Data (Financial statements)",
    "Financial Data (Account information about individuals)",
    "Financial Data (Account information about corporates)"
]

# Short labels for the wide table
CATEGORY_SHORT = {
    "Personal Identifiable Information (PII-Financial related)": "PII-Financial",
    "PCI DSS": "PCI-DSS",
    "Financial Data (Payment Transactions)": "Payment-Tx",
    "Financial Data (Financial statements)": "Fin-Statements",
    "Financial Data (Account information about individuals)": "Account-Individuals",
    "Financial Data (Account information about corporates)": "Account-Corporates"
}


def get_model_summary(model_dir):
    summary_path = model_dir / "summary_metrics.csv"
    if not summary_path.exists() or summary_path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(summary_path)
    except pd.errors.EmptyDataError:
        return None
    if df.empty:
        return None

    overall = df[(df['evaluation_level'] == 'overall') &
                 (df['metric'].isin(['f1', 'precision', 'recall', 'fpr']))]
    overall_metrics = {row['metric']: row['mean'] for _, row in overall.iterrows()}

    category_metrics = {}
    for cat in CATEGORIES:
        cat_df = df[(df['evaluation_level'] == 'category') &
                    (df['evaluation_group'] == cat) &
                    (df['metric'].isin(['f1', 'precision', 'recall', 'fpr']))]
        category_metrics[cat] = {row['metric']: row['mean'] for _, row in cat_df.iterrows()}

    return {'overall': overall_metrics, 'category': category_metrics}


def generate_long_table():
    """One row per model × evaluation_group × metric. Easy to pivot in Excel/pandas."""
    rows = []
    for model_dir in RESULTS_DIR.iterdir():
        if not model_dir.is_dir():
            continue
        summary = get_model_summary(model_dir)
        if summary is None:
            continue

        # Overall row
        for metric, value in summary['overall'].items():
            rows.append({
                'model': model_dir.name,
                'evaluation_level': 'overall',
                'evaluation_group': 'all',
                'metric': metric,
                'value': value
            })

        # Per-category rows
        for cat in CATEGORIES:
            cat_metrics = summary['category'].get(cat, {})
            for metric in ['f1', 'precision', 'recall', 'fpr']:
                rows.append({
                    'model': model_dir.name,
                    'evaluation_level': 'category',
                    'evaluation_group': cat,
                    'metric': metric,
                    'value': cat_metrics.get(metric, np.nan)
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / 'metrics_table_long.csv', index=False)
    print(f"✅ Saved metrics_table_long.csv with {len(df)} rows")
    return df


def generate_wide_table():
    """
    One row per model, one column per (metric × category) + overall columns.
    Example column names: overall_f1, overall_precision, PII-Financial_f1, ...
    """
    rows = []
    for model_dir in RESULTS_DIR.iterdir():
        if not model_dir.is_dir():
            continue
        summary = get_model_summary(model_dir)
        if summary is None:
            continue

        row = {'model': model_dir.name}

        # Overall
        for metric, value in summary['overall'].items():
            row[f'overall_{metric}'] = value

        # Per-category
        for cat in CATEGORIES:
            short = CATEGORY_SHORT[cat]
            cat_metrics = summary['category'].get(cat, {})
            for metric in ['f1', 'precision', 'recall', 'fpr']:
                row[f'{short}_{metric}'] = cat_metrics.get(metric, np.nan)

        rows.append(row)

    df = pd.DataFrame(rows)
    # Sort by overall F1 descending
    if 'overall_f1' in df.columns:
        df = df.sort_values('overall_f1', ascending=False)
    df.to_csv(OUTPUT_DIR / 'metrics_table_wide.csv', index=False)
    print(f"✅ Saved metrics_table_wide.csv with {len(df)} rows")
    return df


def generate_per_metric_table():
    """
    For each metric (F1, Precision, Recall, FPR), produce one row per model
    with columns for each category. This is the "table version of the bar chart".
    """
    for metric in ['f1', 'precision', 'recall', 'fpr']:
        rows = []
        for model_dir in RESULTS_DIR.iterdir():
            if not model_dir.is_dir():
                continue
            summary = get_model_summary(model_dir)
            if summary is None:
                continue

            row = {'model': model_dir.name}
            row['overall'] = summary['overall'].get(metric, np.nan)
            for cat in CATEGORIES:
                short = CATEGORY_SHORT[cat]
                row[short] = summary['category'].get(cat, {}).get(metric, np.nan)
            rows.append(row)

        df = pd.DataFrame(rows)
        if 'overall' in df.columns:
            df = df.sort_values('overall', ascending=False)
        df.to_csv(OUTPUT_DIR / f'metrics_table_{metric}.csv', index=False)
        print(f"✅ Saved metrics_table_{metric}.csv with {len(df)} rows")


def main():
    print("🚀 Generating table-format metrics...")
    generate_long_table()
    generate_wide_table()
    generate_per_metric_table()
    print("\n✅ All tables generated.")
    print("   - metrics_table_long.csv          (one row per model × group × metric)")
    print("   - metrics_table_wide.csv          (one row per model, all metrics/categories as columns)")
    print("   - metrics_table_f1.csv            (F1 table: rows=models, cols=categories)")
    print("   - metrics_table_precision.csv     (Precision table)")
    print("   - metrics_table_recall.csv        (Recall table)")
    print("   - metrics_table_fpr.csv           (FPR table)")


if __name__ == '__main__':
    main()