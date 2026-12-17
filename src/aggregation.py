import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from .metrics import compute_metrics_for_predictions
import math

# Try to import sklearn for calibration metrics
try:
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    from sklearn.calibration import calibration_curve
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# ============================================================
# EXISTING FUNCTIONS (DO NOT REMOVE)
# ============================================================

def get_successful_predictions(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (model_tag, record_id, run_id), keep only the row with is_successful=True
    and the highest attempt_number (i.e., the final successful attempt).
    """
    success_df = raw_df[raw_df['is_successful'] == True].copy()
    if success_df.empty:
        return success_df
    idx = success_df.groupby(['model_tag', 'record_id', 'run_id'])['attempt_number'].idxmax()
    return success_df.loc[idx]

def aggregate_raw_to_run_metrics(raw_df: pd.DataFrame, config: Dict) -> pd.DataFrame:
    """
    Compute run-level metrics (overall, per category, per type) using only successful final attempts.
    Also adds calibration, SOAR, and length-bucket metrics (via new functions).
    """
    success_df = get_successful_predictions(raw_df)
    if success_df.empty:
        return pd.DataFrame()

    # ---- Existing metrics: overall, category, type ----
    results = []
    for model_tag, model_df in success_df.groupby('model_tag'):
        for run_id, run_df in model_df.groupby('run_id'):
            # Overall
            preds = list(zip(run_df['normalized_ground_truth'], run_df['parsed_prediction']))
            valid = [(t, p) for t, p in preds if p is not None and p in ('sensitive', 'non_sensitive')]
            if valid:
                metrics = compute_metrics_for_predictions(valid)
                latencies = run_df['inference_duration_seconds'].dropna()
                tokens_ps = run_df['tokens_per_second'].dropna()
                prompt_tokens = run_df['prompt_tokens'].dropna()
                output_tokens = run_df['output_tokens'].dropna()
                total_tokens = run_df['total_tokens'].dropna()

                row = {
                    'experiment_id': run_df['experiment_id'].iloc[0],
                    'model_tag': model_tag,
                    'run_id': run_id,
                    'evaluation_level': 'overall',
                    'evaluation_group': 'all',
                    'record_count': len(valid),
                    'tp': metrics['tp'],
                    'tn': metrics['tn'],
                    'fp': metrics['fp'],
                    'fn': metrics['fn'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1': metrics['f1'],
                    'fpr': metrics['fpr'],
                    'mean_latency_seconds': latencies.mean() if not latencies.empty else np.nan,
                    'median_latency_seconds': latencies.median() if not latencies.empty else np.nan,
                    'std_latency_seconds': latencies.std() if not latencies.empty else np.nan,
                    'mean_tokens_per_second': tokens_ps.mean() if not tokens_ps.empty else np.nan,
                    'mean_prompt_tokens': prompt_tokens.mean() if not prompt_tokens.empty else np.nan,
                    'mean_output_tokens': output_tokens.mean() if not output_tokens.empty else np.nan,
                    'mean_total_tokens': total_tokens.mean() if not total_tokens.empty else np.nan,
                    'mean_cpu_percent': run_df['cpu_avg_percent'].mean(),
                    'peak_cpu_percent': run_df['cpu_peak_percent'].max(),
                    'mean_ram_mb': run_df['ram_avg_mb'].mean(),
                    'peak_ram_mb': run_df['ram_peak_mb'].max(),
                    'mean_vram_mb': run_df['vram_avg_mb'].mean(),
                    'peak_vram_mb': run_df['vram_peak_mb'].max(),
                }
                results.append(row)

            # Per Category
            for category, cat_df in run_df.groupby('category'):
                preds = list(zip(cat_df['normalized_ground_truth'], cat_df['parsed_prediction']))
                valid = [(t, p) for t, p in preds if p is not None and p in ('sensitive', 'non_sensitive')]
                if valid:
                    metrics = compute_metrics_for_predictions(valid)
                    latencies = cat_df['inference_duration_seconds'].dropna()
                    tokens_ps = cat_df['tokens_per_second'].dropna()
                    prompt_tokens = cat_df['prompt_tokens'].dropna()
                    output_tokens = cat_df['output_tokens'].dropna()
                    total_tokens = cat_df['total_tokens'].dropna()

                    row = {
                        'experiment_id': run_df['experiment_id'].iloc[0],
                        'model_tag': model_tag,
                        'run_id': run_id,
                        'evaluation_level': 'category',
                        'evaluation_group': category,
                        'record_count': len(valid),
                        'tp': metrics['tp'],
                        'tn': metrics['tn'],
                        'fp': metrics['fp'],
                        'fn': metrics['fn'],
                        'precision': metrics['precision'],
                        'recall': metrics['recall'],
                        'f1': metrics['f1'],
                        'fpr': metrics['fpr'],
                        'mean_latency_seconds': latencies.mean() if not latencies.empty else np.nan,
                        'median_latency_seconds': latencies.median() if not latencies.empty else np.nan,
                        'std_latency_seconds': latencies.std() if not latencies.empty else np.nan,
                        'mean_tokens_per_second': tokens_ps.mean() if not tokens_ps.empty else np.nan,
                        'mean_prompt_tokens': prompt_tokens.mean() if not prompt_tokens.empty else np.nan,
                        'mean_output_tokens': output_tokens.mean() if not output_tokens.empty else np.nan,
                        'mean_total_tokens': total_tokens.mean() if not total_tokens.empty else np.nan,
                        'mean_cpu_percent': cat_df['cpu_avg_percent'].mean(),
                        'peak_cpu_percent': cat_df['cpu_peak_percent'].max(),
                        'mean_ram_mb': cat_df['ram_avg_mb'].mean(),
                        'peak_ram_mb': cat_df['ram_peak_mb'].max(),
                        'mean_vram_mb': cat_df['vram_avg_mb'].mean(),
                        'peak_vram_mb': cat_df['vram_peak_mb'].max(),
                    }
                    results.append(row)

            # Per Type
            for type_val, type_df in run_df.groupby('type'):
                preds = list(zip(type_df['normalized_ground_truth'], type_df['parsed_prediction']))
                valid = [(t, p) for t, p in preds if p is not None and p in ('sensitive', 'non_sensitive')]
                if valid:
                    metrics = compute_metrics_for_predictions(valid)
                    latencies = type_df['inference_duration_seconds'].dropna()
                    tokens_ps = type_df['tokens_per_second'].dropna()
                    prompt_tokens = type_df['prompt_tokens'].dropna()
                    output_tokens = type_df['output_tokens'].dropna()
                    total_tokens = type_df['total_tokens'].dropna()

                    row = {
                        'experiment_id': run_df['experiment_id'].iloc[0],
                        'model_tag': model_tag,
                        'run_id': run_id,
                        'evaluation_level': 'type',
                        'evaluation_group': type_val,
                        'record_count': len(valid),
                        'tp': metrics['tp'],
                        'tn': metrics['tn'],
                        'fp': metrics['fp'],
                        'fn': metrics['fn'],
                        'precision': metrics['precision'],
                        'recall': metrics['recall'],
                        'f1': metrics['f1'],
                        'fpr': metrics['fpr'],
                        'mean_latency_seconds': latencies.mean() if not latencies.empty else np.nan,
                        'median_latency_seconds': latencies.median() if not latencies.empty else np.nan,
                        'std_latency_seconds': latencies.std() if not latencies.empty else np.nan,
                        'mean_tokens_per_second': tokens_ps.mean() if not tokens_ps.empty else np.nan,
                        'mean_prompt_tokens': prompt_tokens.mean() if not prompt_tokens.empty else np.nan,
                        'mean_output_tokens': output_tokens.mean() if not output_tokens.empty else np.nan,
                        'mean_total_tokens': total_tokens.mean() if not total_tokens.empty else np.nan,
                        'mean_cpu_percent': type_df['cpu_avg_percent'].mean(),
                        'peak_cpu_percent': type_df['cpu_peak_percent'].max(),
                        'mean_ram_mb': type_df['ram_avg_mb'].mean(),
                        'peak_ram_mb': type_df['ram_peak_mb'].max(),
                        'mean_vram_mb': type_df['vram_avg_mb'].mean(),
                        'peak_vram_mb': type_df['vram_peak_mb'].max(),
                    }
                    results.append(row)

    run_metrics_df = pd.DataFrame(results)

    # ---- NEW: Calibration & AUC ----
    cal_df = compute_calibration_metrics(success_df)
    if not cal_df.empty:
        run_metrics_df = pd.concat([run_metrics_df, cal_df], ignore_index=True)

    # ---- NEW: SOAR ----
    soar_df = compute_soar(success_df)
    if not soar_df.empty:
        run_metrics_df = pd.concat([run_metrics_df, soar_df], ignore_index=True)

    # ---- NEW: Length buckets ----
    length_df = compute_length_buckets(success_df)
    if not length_df.empty:
        run_metrics_df = pd.concat([run_metrics_df, length_df], ignore_index=True)

    # ---- NEW: Category accuracy (already implemented earlier) ----
    cat_acc_df = aggregate_category_accuracy(success_df)
    if not cat_acc_df.empty:
        run_metrics_df = pd.concat([run_metrics_df, cat_acc_df], ignore_index=True)

    return run_metrics_df


def aggregate_run_to_summary(run_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate run metrics across the runs (mean, variance, std, min, max) for each metric.
    """
    summary_rows = []
    if run_metrics_df.empty:
        return pd.DataFrame(summary_rows)

    for (model_tag, eval_level, group), group_df in run_metrics_df.groupby(['model_tag', 'evaluation_level', 'evaluation_group']):
        # For each metric (precision, recall, f1, fpr) – also any other numeric columns we want
        # We'll aggregate precision, recall, f1, fpr
        metric_cols = ['precision', 'recall', 'f1', 'fpr']
        for metric in metric_cols:
            values = group_df[metric].dropna()
            if len(values) > 0:
                row = {
                    'experiment_id': group_df['experiment_id'].iloc[0],
                    'model_tag': model_tag,
                    'evaluation_level': eval_level,
                    'evaluation_group': group,
                    'metric': metric,
                    'n_runs': len(values),
                    'mean': values.mean(),
                    'variance': values.var(),
                    'standard_deviation': values.std(),
                    'minimum': values.min(),
                    'maximum': values.max()
                }
                summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def aggregate_category_accuracy(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute multi-class category detection metrics (only for sensitive ground truth).
    Returns DataFrame with evaluation_level='category_accuracy'.
    """
    # Filter to sensitive ground truth where we have a successful category parse
    sensitive_df = raw_df[
        (raw_df['normalized_ground_truth'] == 'sensitive') &
        (raw_df['is_successful'] == True) &
        (raw_df['detected_category'].notna())
    ].copy()

    if sensitive_df.empty:
        return pd.DataFrame()

    results = []

    for (model_tag, run_id), group in sensitive_df.groupby(['model_tag', 'run_id']):
        y_true = group['category'].tolist()
        y_pred = group['detected_category'].tolist()
        all_cats = set(group['category'].unique()) | set(group['detected_category'].unique())

        # Per-category metrics (One-vs-Rest)
        for cat in all_cats:
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == cat and p == cat)
            fp = sum(1 for t, p in zip(y_true, y_pred) if t != cat and p == cat)
            fn = sum(1 for t, p in zip(y_true, y_pred) if t == cat and p != cat)
            tn = sum(1 for t, p in zip(y_true, y_pred) if t != cat and p != cat)

            precision = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
            recall = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float('nan')

            row = {
                'experiment_id': group['experiment_id'].iloc[0],
                'model_tag': model_tag,
                'run_id': run_id,
                'evaluation_level': 'category_accuracy',
                'evaluation_group': cat,
                'record_count': len(y_true),
                'tp': tp,
                'tn': tn,
                'fp': fp,
                'fn': fn,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'fpr': float('nan'),
                'mean_latency_seconds': float('nan'),
                'median_latency_seconds': float('nan'),
                'std_latency_seconds': float('nan'),
                'mean_tokens_per_second': float('nan'),
                'mean_prompt_tokens': float('nan'),
                'mean_output_tokens': float('nan'),
                'mean_total_tokens': float('nan'),
                'mean_cpu_percent': float('nan'),
                'peak_cpu_percent': float('nan'),
                'mean_ram_mb': float('nan'),
                'peak_ram_mb': float('nan'),
                'mean_vram_mb': float('nan'),
                'peak_vram_mb': float('nan'),
            }
            results.append(row)

        # Overall accuracy
        correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
        total = len(y_true)
        accuracy = correct / total if total > 0 else float('nan')
        row_acc = {
            'experiment_id': group['experiment_id'].iloc[0],
            'model_tag': model_tag,
            'run_id': run_id,
            'evaluation_level': 'category_accuracy',
            'evaluation_group': 'overall_accuracy',
            'record_count': total,
            'tp': correct,
            'tn': total - correct,
            'fp': 0,
            'fn': 0,
            'precision': accuracy,
            'recall': accuracy,
            'f1': accuracy,
            'fpr': float('nan'),
            'mean_latency_seconds': float('nan'),
            'median_latency_seconds': float('nan'),
            'std_latency_seconds': float('nan'),
            'mean_tokens_per_second': float('nan'),
            'mean_prompt_tokens': float('nan'),
            'mean_output_tokens': float('nan'),
            'mean_total_tokens': float('nan'),
            'mean_cpu_percent': float('nan'),
            'peak_cpu_percent': float('nan'),
            'mean_ram_mb': float('nan'),
            'peak_ram_mb': float('nan'),
            'mean_vram_mb': float('nan'),
            'peak_vram_mb': float('nan'),
        }
        results.append(row_acc)

    return pd.DataFrame(results)


# ============================================================
# NEW FUNCTIONS (ADDED FOR THE NEW METRICS)
# ============================================================

def compute_calibration_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute ECE, Brier, ROC-AUC, PR-AUC per (model, run).
    Requires 'probability_sensitive' and 'normalized_ground_truth' columns.
    Returns DataFrame with evaluation_level='calibration'.
    """
    if not SKLEARN_AVAILABLE:
        # Return empty DataFrame
        return pd.DataFrame()

    results = []
    for (model_tag, run_id), group in df.groupby(['model_tag', 'run_id']):
        y_true = (group['normalized_ground_truth'] == 'sensitive').astype(int)
        y_score = group['probability_sensitive'].dropna()
        valid = y_score.index
        y_true_valid = y_true.loc[valid]
        if len(y_true_valid) == 0:
            continue
        # Brier
        brier = brier_score_loss(y_true_valid, y_score)
        # ROC-AUC
        try:
            roc_auc = roc_auc_score(y_true_valid, y_score)
        except:
            roc_auc = np.nan
        # PR-AUC
        try:
            pr_auc = average_precision_score(y_true_valid, y_score)
        except:
            pr_auc = np.nan
        # ECE: binning
        prob_true, prob_pred = calibration_curve(y_true_valid, y_score, n_bins=10, strategy='uniform')
        bin_counts, _ = np.histogram(y_score, bins=10, range=(0,1))
        bin_counts = bin_counts / len(y_score)
        ece = np.sum(bin_counts * np.abs(prob_true - prob_pred))

        metrics = {
            'ece': ece,
            'brier': brier,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc
        }
        for metric_name, value in metrics.items():
            row = {
                'experiment_id': group['experiment_id'].iloc[0],
                'model_tag': model_tag,
                'run_id': run_id,
                'evaluation_level': 'calibration',
                'evaluation_group': metric_name,
                'record_count': len(y_true_valid),
                'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0,
                'precision': value if not np.isnan(value) else np.nan,
                'recall': np.nan,
                'f1': np.nan,
                'fpr': np.nan,
                'mean_latency_seconds': np.nan,
                'median_latency_seconds': np.nan,
                'std_latency_seconds': np.nan,
                'mean_tokens_per_second': np.nan,
                'mean_prompt_tokens': np.nan,
                'mean_output_tokens': np.nan,
                'mean_total_tokens': np.nan,
                'mean_cpu_percent': np.nan,
                'peak_cpu_percent': np.nan,
                'mean_ram_mb': np.nan,
                'peak_ram_mb': np.nan,
                'mean_vram_mb': np.nan,
                'peak_vram_mb': np.nan,
            }
            results.append(row)
    return pd.DataFrame(results)


def compute_soar(df: pd.DataFrame) -> pd.DataFrame:
    """
    Structured Output Adherence Rate: parse success for sensitive predictions.
    evaluation_level='soar'
    """
    results = []
    for (model_tag, run_id), group in df.groupby(['model_tag', 'run_id']):
        sensitive_rows = group[group['parsed_prediction'] == 'sensitive']
        if len(sensitive_rows) == 0:
            soar = np.nan
        else:
            successful_parses = sensitive_rows['category_parse_status'] == 'success'
            soar = successful_parses.mean()
        row = {
            'experiment_id': group['experiment_id'].iloc[0],
            'model_tag': model_tag,
            'run_id': run_id,
            'evaluation_level': 'soar',
            'evaluation_group': 'all',
            'record_count': len(sensitive_rows),
            'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0,
            'precision': soar if not np.isnan(soar) else np.nan,
            'recall': np.nan,
            'f1': np.nan,
            'fpr': np.nan,
            'mean_latency_seconds': np.nan,
            'median_latency_seconds': np.nan,
            'std_latency_seconds': np.nan,
            'mean_tokens_per_second': np.nan,
            'mean_prompt_tokens': np.nan,
            'mean_output_tokens': np.nan,
            'mean_total_tokens': np.nan,
            'mean_cpu_percent': np.nan,
            'peak_cpu_percent': np.nan,
            'mean_ram_mb': np.nan,
            'peak_ram_mb': np.nan,
            'mean_vram_mb': np.nan,
            'peak_vram_mb': np.nan,
        }
        results.append(row)
    return pd.DataFrame(results)


def compute_length_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bucket by prompt_tokens, compute mean F1 and latency, plus Spearman correlation.
    evaluation_level='length_bucket'
    """
    results = []
    bins = [0, 50, 200, 500, float('inf')]
    labels = ['0-50', '51-200', '201-500', '500+']
    df = df.copy()
    df['length_bucket'] = pd.cut(df['prompt_tokens'], bins=bins, labels=labels, right=False)
    for (model_tag, run_id), group in df.groupby(['model_tag', 'run_id']):
        group['correct'] = (group['normalized_ground_truth'] == group['parsed_prediction']).astype(int)
        # For each bucket
        for bucket, bucket_df in group.groupby('length_bucket'):
            if len(bucket_df) == 0:
                continue
            mean_f1 = bucket_df['correct'].mean()
            mean_latency = bucket_df['inference_duration_seconds'].mean()
            row = {
                'experiment_id': group['experiment_id'].iloc[0],
                'model_tag': model_tag,
                'run_id': run_id,
                'evaluation_level': 'length_bucket',
                'evaluation_group': bucket,
                'record_count': len(bucket_df),
                'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0,
                'precision': mean_f1 if not np.isnan(mean_f1) else np.nan,
                'recall': mean_latency if not np.isnan(mean_latency) else np.nan,
                'f1': np.nan,
                'fpr': np.nan,
                'mean_latency_seconds': mean_latency if not np.isnan(mean_latency) else np.nan,
                'median_latency_seconds': np.nan,
                'std_latency_seconds': np.nan,
                'mean_tokens_per_second': np.nan,
                'mean_prompt_tokens': np.nan,
                'mean_output_tokens': np.nan,
                'mean_total_tokens': np.nan,
                'mean_cpu_percent': np.nan,
                'peak_cpu_percent': np.nan,
                'mean_ram_mb': np.nan,
                'peak_ram_mb': np.nan,
                'mean_vram_mb': np.nan,
                'peak_vram_mb': np.nan,
            }
            results.append(row)
        # Spearman correlation
        if len(group) > 1:
            try:
                from scipy.stats import spearmanr
                corr, _ = spearmanr(group['prompt_tokens'], group['correct'])
            except:
                corr = np.nan
        else:
            corr = np.nan
        row_corr = {
            'experiment_id': group['experiment_id'].iloc[0],
            'model_tag': model_tag,
            'run_id': run_id,
            'evaluation_level': 'length_bucket',
            'evaluation_group': 'spearman_correlation',
            'record_count': len(group),
            'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0,
            'precision': corr if not np.isnan(corr) else np.nan,
            'recall': np.nan,
            'f1': np.nan,
            'fpr': np.nan,
            'mean_latency_seconds': np.nan,
            'median_latency_seconds': np.nan,
            'std_latency_seconds': np.nan,
            'mean_tokens_per_second': np.nan,
            'mean_prompt_tokens': np.nan,
            'mean_output_tokens': np.nan,
            'mean_total_tokens': np.nan,
            'mean_cpu_percent': np.nan,
            'peak_cpu_percent': np.nan,
            'mean_ram_mb': np.nan,
            'peak_ram_mb': np.nan,
            'mean_vram_mb': np.nan,
            'peak_vram_mb': np.nan,
        }
        results.append(row_corr)
    return pd.DataFrame(results)

# import pandas as pd
# import numpy as np
# from pathlib import Path
# from typing import Dict, List, Tuple
# from .metrics import compute_metrics_for_predictions

# def get_successful_predictions(raw_df: pd.DataFrame) -> pd.DataFrame:
#     """
#     For each (model_tag, record_id, run_id), keep only the row with is_successful=True
#     and the highest attempt_number (i.e., the final successful attempt).
#     """
#     # Filter to successful attempts
#     success_df = raw_df[raw_df['is_successful'] == True].copy()
#     if success_df.empty:
#         return success_df
#     # For each unit, keep the one with max attempt_number
#     idx = success_df.groupby(['model_tag', 'record_id', 'run_id'])['attempt_number'].idxmax()
#     return success_df.loc[idx]


# def aggregate_category_accuracy(raw_df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Compute multi-class category detection metrics.
#     Only includes records where ground_truth == 'sensitive'.
#     For each model and run, compute:
#       - Per-category Precision, Recall, F1 (One-vs-Rest)
#       - Overall Accuracy (stored as 'overall_accuracy' evaluation_group)
#     Returns a DataFrame with evaluation_level = 'category_accuracy'.
#     """
#     # Filter to sensitive ground truth records where we have a successful category parse
#     sensitive_df = raw_df[
#         (raw_df['normalized_ground_truth'] == 'sensitive') &
#         (raw_df['is_successful'] == True) &
#         (raw_df['detected_category'].notna())
#     ].copy()

#     if sensitive_df.empty:
#         return pd.DataFrame()

#     results = []

#     for (model_tag, run_id), group in sensitive_df.groupby(['model_tag', 'run_id']):
#         # Ground truth categories
#         y_true = group['category'].tolist()
#         y_pred = group['detected_category'].tolist()

#         # Get unique categories from the group (union of true and predicted)
#         all_cats = set(group['category'].unique()) | set(group['detected_category'].unique())

#         # ---- Per-category metrics (One-vs-Rest) ----
#         for cat in all_cats:
#             tp = sum(1 for t, p in zip(y_true, y_pred) if t == cat and p == cat)
#             fp = sum(1 for t, p in zip(y_true, y_pred) if t != cat and p == cat)
#             fn = sum(1 for t, p in zip(y_true, y_pred) if t == cat and p != cat)
#             tn = sum(1 for t, p in zip(y_true, y_pred) if t != cat and p != cat)

#             precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
#             recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
#             f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else np.nan

#             row = {
#                 'experiment_id': group['experiment_id'].iloc[0],
#                 'model_tag': model_tag,
#                 'run_id': run_id,
#                 'evaluation_level': 'category_accuracy',
#                 'evaluation_group': cat,
#                 'record_count': len(y_true),
#                 'tp': tp,
#                 'tn': tn,
#                 'fp': fp,
#                 'fn': fn,
#                 'precision': precision,
#                 'recall': recall,
#                 'f1': f1,
#                 'fpr': np.nan,  # not applicable for multi-class OVR
#                 # Latency/resource columns (N/A for category accuracy)
#                 'mean_latency_seconds': np.nan,
#                 'median_latency_seconds': np.nan,
#                 'std_latency_seconds': np.nan,
#                 'mean_tokens_per_second': np.nan,
#                 'mean_prompt_tokens': np.nan,
#                 'mean_output_tokens': np.nan,
#                 'mean_total_tokens': np.nan,
#                 'mean_cpu_percent': np.nan,
#                 'peak_cpu_percent': np.nan,
#                 'mean_ram_mb': np.nan,
#                 'peak_ram_mb': np.nan,
#                 'mean_vram_mb': np.nan,
#                 'peak_vram_mb': np.nan,
#             }
#             results.append(row)

#         # ---- Overall Accuracy ----
#         correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
#         total = len(y_true)
#         accuracy = correct / total if total > 0 else np.nan

#         row_acc = {
#             'experiment_id': group['experiment_id'].iloc[0],
#             'model_tag': model_tag,
#             'run_id': run_id,
#             'evaluation_level': 'category_accuracy',
#             'evaluation_group': 'overall_accuracy',
#             'record_count': total,
#             'tp': correct,
#             'tn': total - correct,
#             'fp': 0,
#             'fn': 0,
#             'precision': accuracy,
#             'recall': accuracy,
#             'f1': accuracy,
#             'fpr': np.nan,
#             # Latency/resource columns (N/A)
#             'mean_latency_seconds': np.nan,
#             'median_latency_seconds': np.nan,
#             'std_latency_seconds': np.nan,
#             'mean_tokens_per_second': np.nan,
#             'mean_prompt_tokens': np.nan,
#             'mean_output_tokens': np.nan,
#             'mean_total_tokens': np.nan,
#             'mean_cpu_percent': np.nan,
#             'peak_cpu_percent': np.nan,
#             'mean_ram_mb': np.nan,
#             'peak_ram_mb': np.nan,
#             'mean_vram_mb': np.nan,
#             'peak_vram_mb': np.nan,
#         }
#         results.append(row_acc)

#     return pd.DataFrame(results)


# def aggregate_raw_to_run_metrics(raw_df: pd.DataFrame, config: Dict) -> pd.DataFrame:
#     """
#     Compute run-level metrics (overall, per category, per type) using only successful final attempts.
#     """
#     success_df = get_successful_predictions(raw_df)
#     if success_df.empty:
#         return pd.DataFrame()

#     results = []
#     for model_tag, model_df in success_df.groupby('model_tag'):
#         for run_id, run_df in model_df.groupby('run_id'):
#             # Overall
#             preds = list(zip(run_df['normalized_ground_truth'], run_df['parsed_prediction']))
#             valid = [(t, p) for t, p in preds if p is not None and p in ('sensitive', 'non_sensitive')]
#             if valid:
#                 metrics = compute_metrics_for_predictions(valid)
#                 latencies = run_df['inference_duration_seconds'].dropna()
#                 tokens_ps = run_df['tokens_per_second'].dropna()
#                 prompt_tokens = run_df['prompt_tokens'].dropna()
#                 output_tokens = run_df['output_tokens'].dropna()
#                 total_tokens = run_df['total_tokens'].dropna()

#                 row = {
#                     'experiment_id': run_df['experiment_id'].iloc[0],
#                     'model_tag': model_tag,
#                     'run_id': run_id,
#                     'evaluation_level': 'overall',
#                     'evaluation_group': 'all',
#                     'record_count': len(valid),
#                     'tp': metrics['tp'],
#                     'tn': metrics['tn'],
#                     'fp': metrics['fp'],
#                     'fn': metrics['fn'],
#                     'precision': metrics['precision'],
#                     'recall': metrics['recall'],
#                     'f1': metrics['f1'],
#                     'fpr': metrics['fpr'],
#                     'mean_latency_seconds': latencies.mean() if not latencies.empty else np.nan,
#                     'median_latency_seconds': latencies.median() if not latencies.empty else np.nan,
#                     'std_latency_seconds': latencies.std() if not latencies.empty else np.nan,
#                     'mean_tokens_per_second': tokens_ps.mean() if not tokens_ps.empty else np.nan,
#                     'mean_prompt_tokens': prompt_tokens.mean() if not prompt_tokens.empty else np.nan,
#                     'mean_output_tokens': output_tokens.mean() if not output_tokens.empty else np.nan,
#                     'mean_total_tokens': total_tokens.mean() if not total_tokens.empty else np.nan,
#                     'mean_cpu_percent': run_df['cpu_avg_percent'].mean(),
#                     'peak_cpu_percent': run_df['cpu_peak_percent'].max(),
#                     'mean_ram_mb': run_df['ram_avg_mb'].mean(),
#                     'peak_ram_mb': run_df['ram_peak_mb'].max(),
#                     'mean_vram_mb': run_df['vram_avg_mb'].mean(),
#                     'peak_vram_mb': run_df['vram_peak_mb'].max(),
#                 }
#                 results.append(row)

#             # Per Category
#             for category, cat_df in run_df.groupby('category'):
#                 preds = list(zip(cat_df['normalized_ground_truth'], cat_df['parsed_prediction']))
#                 valid = [(t, p) for t, p in preds if p is not None and p in ('sensitive', 'non_sensitive')]
#                 if valid:
#                     metrics = compute_metrics_for_predictions(valid)
#                     latencies = cat_df['inference_duration_seconds'].dropna()
#                     tokens_ps = cat_df['tokens_per_second'].dropna()
#                     prompt_tokens = cat_df['prompt_tokens'].dropna()
#                     output_tokens = cat_df['output_tokens'].dropna()
#                     total_tokens = cat_df['total_tokens'].dropna()

#                     row = {
#                         'experiment_id': run_df['experiment_id'].iloc[0],
#                         'model_tag': model_tag,
#                         'run_id': run_id,
#                         'evaluation_level': 'category',
#                         'evaluation_group': category,
#                         'record_count': len(valid),
#                         'tp': metrics['tp'],
#                         'tn': metrics['tn'],
#                         'fp': metrics['fp'],
#                         'fn': metrics['fn'],
#                         'precision': metrics['precision'],
#                         'recall': metrics['recall'],
#                         'f1': metrics['f1'],
#                         'fpr': metrics['fpr'],
#                         'mean_latency_seconds': latencies.mean() if not latencies.empty else np.nan,
#                         'median_latency_seconds': latencies.median() if not latencies.empty else np.nan,
#                         'std_latency_seconds': latencies.std() if not latencies.empty else np.nan,
#                         'mean_tokens_per_second': tokens_ps.mean() if not tokens_ps.empty else np.nan,
#                         'mean_prompt_tokens': prompt_tokens.mean() if not prompt_tokens.empty else np.nan,
#                         'mean_output_tokens': output_tokens.mean() if not output_tokens.empty else np.nan,
#                         'mean_total_tokens': total_tokens.mean() if not total_tokens.empty else np.nan,
#                         'mean_cpu_percent': cat_df['cpu_avg_percent'].mean(),
#                         'peak_cpu_percent': cat_df['cpu_peak_percent'].max(),
#                         'mean_ram_mb': cat_df['ram_avg_mb'].mean(),
#                         'peak_ram_mb': cat_df['ram_peak_mb'].max(),
#                         'mean_vram_mb': cat_df['vram_avg_mb'].mean(),
#                         'peak_vram_mb': cat_df['vram_peak_mb'].max(),
#                     }
#                     results.append(row)

#             # Per Type
#             for type_val, type_df in run_df.groupby('type'):
#                 preds = list(zip(type_df['normalized_ground_truth'], type_df['parsed_prediction']))
#                 valid = [(t, p) for t, p in preds if p is not None and p in ('sensitive', 'non_sensitive')]
#                 if valid:
#                     metrics = compute_metrics_for_predictions(valid)
#                     latencies = type_df['inference_duration_seconds'].dropna()
#                     tokens_ps = type_df['tokens_per_second'].dropna()
#                     prompt_tokens = type_df['prompt_tokens'].dropna()
#                     output_tokens = type_df['output_tokens'].dropna()
#                     total_tokens = type_df['total_tokens'].dropna()

#                     row = {
#                         'experiment_id': run_df['experiment_id'].iloc[0],
#                         'model_tag': model_tag,
#                         'run_id': run_id,
#                         'evaluation_level': 'type',
#                         'evaluation_group': type_val,
#                         'record_count': len(valid),
#                         'tp': metrics['tp'],
#                         'tn': metrics['tn'],
#                         'fp': metrics['fp'],
#                         'fn': metrics['fn'],
#                         'precision': metrics['precision'],
#                         'recall': metrics['recall'],
#                         'f1': metrics['f1'],
#                         'fpr': metrics['fpr'],
#                         'mean_latency_seconds': latencies.mean() if not latencies.empty else np.nan,
#                         'median_latency_seconds': latencies.median() if not latencies.empty else np.nan,
#                         'std_latency_seconds': latencies.std() if not latencies.empty else np.nan,
#                         'mean_tokens_per_second': tokens_ps.mean() if not tokens_ps.empty else np.nan,
#                         'mean_prompt_tokens': prompt_tokens.mean() if not prompt_tokens.empty else np.nan,
#                         'mean_output_tokens': output_tokens.mean() if not output_tokens.empty else np.nan,
#                         'mean_total_tokens': total_tokens.mean() if not total_tokens.empty else np.nan,
#                         'mean_cpu_percent': type_df['cpu_avg_percent'].mean(),
#                         'peak_cpu_percent': type_df['cpu_peak_percent'].max(),
#                         'mean_ram_mb': type_df['ram_avg_mb'].mean(),
#                         'peak_ram_mb': type_df['ram_peak_mb'].max(),
#                         'mean_vram_mb': type_df['vram_avg_mb'].mean(),
#                         'peak_vram_mb': type_df['vram_peak_mb'].max(),
#                     }
#                     results.append(row)

#     run_metrics_df = pd.DataFrame(results)
#     return run_metrics_df


# def aggregate_run_to_summary(run_metrics_df: pd.DataFrame) -> pd.DataFrame:
#     summary_rows = []
#     if run_metrics_df.empty:
#         return pd.DataFrame(summary_rows)
#     for (model_tag, eval_level, group), group_df in run_metrics_df.groupby(['model_tag', 'evaluation_level', 'evaluation_group']):
#         for metric in ['precision', 'recall', 'f1', 'fpr']:
#             values = group_df[metric].dropna()
#             if len(values) > 0:
#                 row = {
#                     'experiment_id': group_df['experiment_id'].iloc[0],
#                     'model_tag': model_tag,
#                     'evaluation_level': eval_level,
#                     'evaluation_group': group,
#                     'metric': metric,
#                     'n_runs': len(values),
#                     'mean': values.mean(),
#                     'variance': values.var(),
#                     'standard_deviation': values.std(),
#                     'minimum': values.min(),
#                     'maximum': values.max()
#                 }
#                 summary_rows.append(row)
#     return pd.DataFrame(summary_rows)



# # import pandas as pd
# # import numpy as np
# # from pathlib import Path
# # from typing import Dict, List, Tuple
# # from .metrics import compute_metrics_for_predictions

# # def get_successful_predictions(raw_df: pd.DataFrame) -> pd.DataFrame:
# #     """
# #     For each (model_tag, record_id, run_id), keep only the row with is_successful=True
# #     and the highest attempt_number (i.e., the final successful attempt).
# #     """
# #     # Filter to successful attempts
# #     success_df = raw_df[raw_df['is_successful'] == True].copy()
# #     if success_df.empty:
# #         return success_df
# #     # For each unit, keep the one with max attempt_number
# #     idx = success_df.groupby(['model_tag', 'record_id', 'run_id'])['attempt_number'].idxmax()
# #     return success_df.loc[idx]

# # def aggregate_raw_to_run_metrics(raw_df: pd.DataFrame, config: Dict) -> pd.DataFrame:
# #     """
# #     Compute run-level metrics (overall, per category, per type) using only successful final attempts.
# #     """
# #     success_df = get_successful_predictions(raw_df)
# #     if success_df.empty:
# #         return pd.DataFrame()

# #     results = []
# #     for model_tag, model_df in success_df.groupby('model_tag'):
# #         for run_id, run_df in model_df.groupby('run_id'):
# #             # Overall
# #             preds = list(zip(run_df['normalized_ground_truth'], run_df['parsed_prediction']))
# #             valid = [(t, p) for t, p in preds if p is not None and p in ('sensitive', 'non_sensitive')]
# #             if valid:
# #                 metrics = compute_metrics_for_predictions(valid)
# #                 latencies = run_df['inference_duration_seconds'].dropna()
# #                 tokens_ps = run_df['tokens_per_second'].dropna()
# #                 prompt_tokens = run_df['prompt_tokens'].dropna()
# #                 output_tokens = run_df['output_tokens'].dropna()
# #                 total_tokens = run_df['total_tokens'].dropna()

# #                 row = {
# #                     'experiment_id': run_df['experiment_id'].iloc[0],
# #                     'model_tag': model_tag,
# #                     'run_id': run_id,
# #                     'evaluation_level': 'overall',
# #                     'evaluation_group': 'all',
# #                     'record_count': len(valid),
# #                     'tp': metrics['tp'],
# #                     'tn': metrics['tn'],
# #                     'fp': metrics['fp'],
# #                     'fn': metrics['fn'],
# #                     'precision': metrics['precision'],
# #                     'recall': metrics['recall'],
# #                     'f1': metrics['f1'],
# #                     'fpr': metrics['fpr'],
# #                     'mean_latency_seconds': latencies.mean() if not latencies.empty else np.nan,
# #                     'median_latency_seconds': latencies.median() if not latencies.empty else np.nan,
# #                     'std_latency_seconds': latencies.std() if not latencies.empty else np.nan,
# #                     'mean_tokens_per_second': tokens_ps.mean() if not tokens_ps.empty else np.nan,
# #                     'mean_prompt_tokens': prompt_tokens.mean() if not prompt_tokens.empty else np.nan,
# #                     'mean_output_tokens': output_tokens.mean() if not output_tokens.empty else np.nan,
# #                     'mean_total_tokens': total_tokens.mean() if not total_tokens.empty else np.nan,
# #                     'mean_cpu_percent': run_df['cpu_avg_percent'].mean(),
# #                     'peak_cpu_percent': run_df['cpu_peak_percent'].max(),
# #                     'mean_ram_mb': run_df['ram_avg_mb'].mean(),
# #                     'peak_ram_mb': run_df['ram_peak_mb'].max(),
# #                     'mean_vram_mb': run_df['vram_avg_mb'].mean(),
# #                     'peak_vram_mb': run_df['vram_peak_mb'].max(),
# #                 }
# #                 results.append(row)

# #             # Per Category
# #             for category, cat_df in run_df.groupby('category'):
# #                 preds = list(zip(cat_df['normalized_ground_truth'], cat_df['parsed_prediction']))
# #                 valid = [(t, p) for t, p in preds if p is not None and p in ('sensitive', 'non_sensitive')]
# #                 if valid:
# #                     metrics = compute_metrics_for_predictions(valid)
# #                     latencies = cat_df['inference_duration_seconds'].dropna()
# #                     tokens_ps = cat_df['tokens_per_second'].dropna()
# #                     prompt_tokens = cat_df['prompt_tokens'].dropna()
# #                     output_tokens = cat_df['output_tokens'].dropna()
# #                     total_tokens = cat_df['total_tokens'].dropna()

# #                     row = {
# #                         'experiment_id': run_df['experiment_id'].iloc[0],
# #                         'model_tag': model_tag,
# #                         'run_id': run_id,
# #                         'evaluation_level': 'category',
# #                         'evaluation_group': category,
# #                         'record_count': len(valid),
# #                         'tp': metrics['tp'],
# #                         'tn': metrics['tn'],
# #                         'fp': metrics['fp'],
# #                         'fn': metrics['fn'],
# #                         'precision': metrics['precision'],
# #                         'recall': metrics['recall'],
# #                         'f1': metrics['f1'],
# #                         'fpr': metrics['fpr'],
# #                         'mean_latency_seconds': latencies.mean() if not latencies.empty else np.nan,
# #                         'median_latency_seconds': latencies.median() if not latencies.empty else np.nan,
# #                         'std_latency_seconds': latencies.std() if not latencies.empty else np.nan,
# #                         'mean_tokens_per_second': tokens_ps.mean() if not tokens_ps.empty else np.nan,
# #                         'mean_prompt_tokens': prompt_tokens.mean() if not prompt_tokens.empty else np.nan,
# #                         'mean_output_tokens': output_tokens.mean() if not output_tokens.empty else np.nan,
# #                         'mean_total_tokens': total_tokens.mean() if not total_tokens.empty else np.nan,
# #                         'mean_cpu_percent': cat_df['cpu_avg_percent'].mean(),
# #                         'peak_cpu_percent': cat_df['cpu_peak_percent'].max(),
# #                         'mean_ram_mb': cat_df['ram_avg_mb'].mean(),
# #                         'peak_ram_mb': cat_df['ram_peak_mb'].max(),
# #                         'mean_vram_mb': cat_df['vram_avg_mb'].mean(),
# #                         'peak_vram_mb': cat_df['vram_peak_mb'].max(),
# #                     }
# #                     results.append(row)

# #             # Per Type
# #             for type_val, type_df in run_df.groupby('type'):
# #                 preds = list(zip(type_df['normalized_ground_truth'], type_df['parsed_prediction']))
# #                 valid = [(t, p) for t, p in preds if p is not None and p in ('sensitive', 'non_sensitive')]
# #                 if valid:
# #                     metrics = compute_metrics_for_predictions(valid)
# #                     latencies = type_df['inference_duration_seconds'].dropna()
# #                     tokens_ps = type_df['tokens_per_second'].dropna()
# #                     prompt_tokens = type_df['prompt_tokens'].dropna()
# #                     output_tokens = type_df['output_tokens'].dropna()
# #                     total_tokens = type_df['total_tokens'].dropna()

# #                     row = {
# #                         'experiment_id': run_df['experiment_id'].iloc[0],
# #                         'model_tag': model_tag,
# #                         'run_id': run_id,
# #                         'evaluation_level': 'type',
# #                         'evaluation_group': type_val,
# #                         'record_count': len(valid),
# #                         'tp': metrics['tp'],
# #                         'tn': metrics['tn'],
# #                         'fp': metrics['fp'],
# #                         'fn': metrics['fn'],
# #                         'precision': metrics['precision'],
# #                         'recall': metrics['recall'],
# #                         'f1': metrics['f1'],
# #                         'fpr': metrics['fpr'],
# #                         'mean_latency_seconds': latencies.mean() if not latencies.empty else np.nan,
# #                         'median_latency_seconds': latencies.median() if not latencies.empty else np.nan,
# #                         'std_latency_seconds': latencies.std() if not latencies.empty else np.nan,
# #                         'mean_tokens_per_second': tokens_ps.mean() if not tokens_ps.empty else np.nan,
# #                         'mean_prompt_tokens': prompt_tokens.mean() if not prompt_tokens.empty else np.nan,
# #                         'mean_output_tokens': output_tokens.mean() if not output_tokens.empty else np.nan,
# #                         'mean_total_tokens': total_tokens.mean() if not total_tokens.empty else np.nan,
# #                         'mean_cpu_percent': type_df['cpu_avg_percent'].mean(),
# #                         'peak_cpu_percent': type_df['cpu_peak_percent'].max(),
# #                         'mean_ram_mb': type_df['ram_avg_mb'].mean(),
# #                         'peak_ram_mb': type_df['ram_peak_mb'].max(),
# #                         'mean_vram_mb': type_df['vram_avg_mb'].mean(),
# #                         'peak_vram_mb': type_df['vram_peak_mb'].max(),
# #                     }
# #                     results.append(row)

# #     run_metrics_df = pd.DataFrame(results)
# #     return run_metrics_df

# # def aggregate_run_to_summary(run_metrics_df: pd.DataFrame) -> pd.DataFrame:
# #     summary_rows = []
# #     if run_metrics_df.empty:
# #         return pd.DataFrame(summary_rows)
# #     for (model_tag, eval_level, group), group_df in run_metrics_df.groupby(['model_tag', 'evaluation_level', 'evaluation_group']):
# #         for metric in ['precision', 'recall', 'f1', 'fpr']:
# #             values = group_df[metric].dropna()
# #             if len(values) > 0:
# #                 row = {
# #                     'experiment_id': group_df['experiment_id'].iloc[0],
# #                     'model_tag': model_tag,
# #                     'evaluation_level': eval_level,
# #                     'evaluation_group': group,
# #                     'metric': metric,
# #                     'n_runs': len(values),
# #                     'mean': values.mean(),
# #                     'variance': values.var(),
# #                     'standard_deviation': values.std(),
# #                     'minimum': values.min(),
# #                     'maximum': values.max()
# #                 }
# #                 summary_rows.append(row)
# #     return pd.DataFrame(summary_rows)