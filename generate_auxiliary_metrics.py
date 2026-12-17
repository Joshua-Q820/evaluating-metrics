"""
generate_auxiliary_metrics.py
Compiles auxiliary metrics (ECE, Brier, ROC-AUC, SOAR, Spearman,
agreement_rate, TTFT, ITL, latency, etc.) into a single CSV.
"""

import pandas as pd
import numpy as np
from pathlib import Path

RESULTS_DIR = Path("results/full")
OUTPUT_DIR = Path(".")

def safe_mean(series):
    if series is None or len(series) == 0:
        return np.nan
    clean = series.replace([np.inf, -np.inf], np.nan).dropna()
    return clean.mean() if len(clean) > 0 else np.nan

def get_model_auxiliary(model_dir):
    # ---- summary_metrics.csv ----
    sum_path = model_dir / "summary_metrics.csv"
    if not sum_path.exists() or sum_path.stat().st_size == 0:
        return None
    try:
        sum_df = pd.read_csv(sum_path)
    except pd.errors.EmptyDataError:
        return None
    if sum_df.empty:
        return None

    # ---- raw_results.csv ----
    raw_path = model_dir / "raw_results.csv"
    if raw_path.exists() and raw_path.stat().st_size > 0:
        try:
            raw_df = pd.read_csv(raw_path)
            ttft_avg = safe_mean(raw_df['ttft_seconds']) if 'ttft_seconds' in raw_df else np.nan
            itl_avg = safe_mean(raw_df['itl_seconds']) if 'itl_seconds' in raw_df else np.nan
            latency_avg = safe_mean(raw_df['inference_duration_seconds']) if 'inference_duration_seconds' in raw_df else np.nan
        except:
            ttft_avg = itl_avg = latency_avg = np.nan
    else:
        ttft_avg = itl_avg = latency_avg = np.nan

    # ---- record_consistency.csv ----
    rec_path = model_dir / "record_consistency.csv"
    if rec_path.exists() and rec_path.stat().st_size > 0:
        try:
            rec_df = pd.read_csv(rec_path)
            agreement_avg = safe_mean(rec_df['agreement_rate']) if 'agreement_rate' in rec_df else np.nan
        except:
            agreement_avg = np.nan
    else:
        agreement_avg = np.nan

    # ---- calibration metrics from summary ----
    cal_df = sum_df[sum_df['evaluation_level'] == 'calibration']
    ece = cal_df[cal_df['evaluation_group'] == 'ece']['mean'].values[0] if not cal_df[cal_df['evaluation_group'] == 'ece'].empty else np.nan
    brier = cal_df[cal_df['evaluation_group'] == 'brier']['mean'].values[0] if not cal_df[cal_df['evaluation_group'] == 'brier'].empty else np.nan
    roc_auc = cal_df[cal_df['evaluation_group'] == 'roc_auc']['mean'].values[0] if not cal_df[cal_df['evaluation_group'] == 'roc_auc'].empty else np.nan

    # ---- SOAR ----
    soar_df = sum_df[(sum_df['evaluation_level'] == 'soar') & (sum_df['metric'] == 'precision')]
    soar = soar_df['mean'].values[0] if not soar_df.empty else np.nan

    # ---- Spearman ----
    spear_df = sum_df[(sum_df['evaluation_level'] == 'length_bucket') & (sum_df['evaluation_group'] == 'spearman_correlation')]
    spearman = spear_df['mean'].values[0] if not spear_df.empty else np.nan

    # ---- per-category accuracy from run_metrics ----
    run_path = model_dir / "run_metrics.csv"
    cat_acc = {}
    if run_path.exists() and run_path.stat().st_size > 0:
        try:
            run_df = pd.read_csv(run_path)
            cat_acc_df = run_df[run_df['evaluation_level'] == 'category_accuracy']
            for _, row in cat_acc_df.iterrows():
                group = row['evaluation_group']
                if group == 'overall_accuracy':
                    continue
                cat_acc[group] = {
                    'cat_acc_precision': row.get('precision', np.nan),
                    'cat_acc_recall': row.get('recall', np.nan),
                    'cat_acc_f1': row.get('f1', np.nan)
                }
        except:
            pass

    return {
        'model_tag': model_dir.name,
        'ece': ece,
        'brier': brier,
        'roc_auc': roc_auc,
        'soar': soar,
        'spearman': spearman,
        'agreement_rate': agreement_avg,
        'ttft_avg': ttft_avg,
        'itl_avg': itl_avg,
        'latency_avg': latency_avg,
        'cat_acc': cat_acc
    }

def generate_auxiliary_metrics():
    all_rows = []
    for model_dir in RESULTS_DIR.iterdir():
        if not model_dir.is_dir():
            continue
        aux = get_model_auxiliary(model_dir)
        if aux is None:
            continue
        
        row = {
            'model_tag': aux['model_tag'],
            'level': 'overall',
            'group': 'all',
            'ece': aux['ece'],
            'brier': aux['brier'],
            'roc_auc': aux['roc_auc'],
            'soar': aux['soar'],
            'spearman': aux['spearman'],
            'agreement_rate': aux['agreement_rate'],
            'ttft_avg': aux['ttft_avg'],
            'itl_avg': aux['itl_avg'],
            'latency_avg': aux['latency_avg'],
            'cat_acc_precision': np.nan,
            'cat_acc_recall': np.nan,
            'cat_acc_f1': np.nan
        }
        all_rows.append(row)
        
        for cat, cat_metrics in aux['cat_acc'].items():
            row_cat = {
                'model_tag': aux['model_tag'],
                'level': 'category',
                'group': cat,
                'ece': np.nan,
                'brier': np.nan,
                'roc_auc': np.nan,
                'soar': np.nan,
                'spearman': np.nan,
                'agreement_rate': np.nan,
                'ttft_avg': np.nan,
                'itl_avg': np.nan,
                'latency_avg': np.nan,
                'cat_acc_precision': cat_metrics.get('cat_acc_precision', np.nan),
                'cat_acc_recall': cat_metrics.get('cat_acc_recall', np.nan),
                'cat_acc_f1': cat_metrics.get('cat_acc_f1', np.nan)
            }
            all_rows.append(row_cat)
    
    df = pd.DataFrame(all_rows)
    df.to_csv(OUTPUT_DIR / 'auxiliary_metrics.csv', index=False)
    print(f"✅ Saved auxiliary_metrics.csv with {len(df)} rows")
    return df

if __name__ == '__main__':
    print("🚀 Generating auxiliary metrics...")
    generate_auxiliary_metrics()
    print("✅ Done!")

# """
# generate_auxiliary_metrics.py
# Compiles auxiliary metrics (ECE, Brier, ROC-AUC, SOAR, Spearman,
# agreement_rate, TTFT, ITL, latency, etc.) into a single CSV.
# """

# import pandas as pd
# import numpy as np
# from pathlib import Path

# RESULTS_DIR = Path("results/full")
# OUTPUT_DIR = Path(".")

# def safe_mean(series):
#     if series is None or len(series) == 0:
#         return np.nan
#     clean = series.replace([np.inf, -np.inf], np.nan).dropna()
#     return clean.mean() if len(clean) > 0 else np.nan

# def get_model_auxiliary(model_dir):
#     sum_path = model_dir / "summary_metrics.csv"
#     if not sum_path.exists():
#         return None
    
#     sum_df = pd.read_csv(sum_path)
    
#     raw_path = model_dir / "raw_results.csv"
#     if raw_path.exists():
#         raw_df = pd.read_csv(raw_path)
#         ttft_avg = safe_mean(raw_df['ttft_seconds']) if 'ttft_seconds' in raw_df else np.nan
#         itl_avg = safe_mean(raw_df['itl_seconds']) if 'itl_seconds' in raw_df else np.nan
#         latency_avg = safe_mean(raw_df['inference_duration_seconds']) if 'inference_duration_seconds' in raw_df else np.nan
#     else:
#         ttft_avg = itl_avg = latency_avg = np.nan
    
#     rec_path = model_dir / "record_consistency.csv"
#     if rec_path.exists():
#         rec_df = pd.read_csv(rec_path)
#         agreement_avg = safe_mean(rec_df['agreement_rate']) if 'agreement_rate' in rec_df else np.nan
#     else:
#         agreement_avg = np.nan
    
#     cal_df = sum_df[sum_df['evaluation_level'] == 'calibration']
#     ece = cal_df[cal_df['evaluation_group'] == 'ece']['mean'].values[0] if not cal_df[cal_df['evaluation_group'] == 'ece'].empty else np.nan
#     brier = cal_df[cal_df['evaluation_group'] == 'brier']['mean'].values[0] if not cal_df[cal_df['evaluation_group'] == 'brier'].empty else np.nan
#     roc_auc = cal_df[cal_df['evaluation_group'] == 'roc_auc']['mean'].values[0] if not cal_df[cal_df['evaluation_group'] == 'roc_auc'].empty else np.nan
    
#     soar_df = sum_df[(sum_df['evaluation_level'] == 'soar') & (sum_df['metric'] == 'precision')]
#     soar = soar_df['mean'].values[0] if not soar_df.empty else np.nan
    
#     spear_df = sum_df[(sum_df['evaluation_level'] == 'length_bucket') & (sum_df['evaluation_group'] == 'spearman_correlation')]
#     spearman = spear_df['mean'].values[0] if not spear_df.empty else np.nan
    
#     run_path = model_dir / "run_metrics.csv"
#     cat_acc = {}
#     if run_path.exists():
#         run_df = pd.read_csv(run_path)
#         cat_acc_df = run_df[run_df['evaluation_level'] == 'category_accuracy']
#         for _, row in cat_acc_df.iterrows():
#             group = row['evaluation_group']
#             if group == 'overall_accuracy':
#                 continue
#             cat_acc[group] = {
#                 'cat_acc_precision': row.get('precision', np.nan),
#                 'cat_acc_recall': row.get('recall', np.nan),
#                 'cat_acc_f1': row.get('f1', np.nan)
#             }
    
#     return {
#         'model_tag': model_dir.name,
#         'ece': ece,
#         'brier': brier,
#         'roc_auc': roc_auc,
#         'soar': soar,
#         'spearman': spearman,
#         'agreement_rate': agreement_avg,
#         'ttft_avg': ttft_avg,
#         'itl_avg': itl_avg,
#         'latency_avg': latency_avg,
#         'cat_acc': cat_acc
#     }

# def generate_auxiliary_metrics():
#     all_rows = []
#     for model_dir in RESULTS_DIR.iterdir():
#         if not model_dir.is_dir():
#             continue
#         aux = get_model_auxiliary(model_dir)
#         if aux is None:
#             continue
        
#         row = {
#             'model_tag': aux['model_tag'],
#             'level': 'overall',
#             'group': 'all',
#             'ece': aux['ece'],
#             'brier': aux['brier'],
#             'roc_auc': aux['roc_auc'],
#             'soar': aux['soar'],
#             'spearman': aux['spearman'],
#             'agreement_rate': aux['agreement_rate'],
#             'ttft_avg': aux['ttft_avg'],
#             'itl_avg': aux['itl_avg'],
#             'latency_avg': aux['latency_avg'],
#             'cat_acc_precision': np.nan,
#             'cat_acc_recall': np.nan,
#             'cat_acc_f1': np.nan
#         }
#         all_rows.append(row)
        
#         for cat, cat_metrics in aux['cat_acc'].items():
#             row_cat = {
#                 'model_tag': aux['model_tag'],
#                 'level': 'category',
#                 'group': cat,
#                 'ece': np.nan,
#                 'brier': np.nan,
#                 'roc_auc': np.nan,
#                 'soar': np.nan,
#                 'spearman': np.nan,
#                 'agreement_rate': np.nan,
#                 'ttft_avg': np.nan,
#                 'itl_avg': np.nan,
#                 'latency_avg': np.nan,
#                 'cat_acc_precision': cat_metrics.get('cat_acc_precision', np.nan),
#                 'cat_acc_recall': cat_metrics.get('cat_acc_recall', np.nan),
#                 'cat_acc_f1': cat_metrics.get('cat_acc_f1', np.nan)
#             }
#             all_rows.append(row_cat)
    
#     df = pd.DataFrame(all_rows)
#     df.to_csv(OUTPUT_DIR / 'auxiliary_metrics.csv', index=False)
#     print(f"✅ Saved auxiliary_metrics.csv with {len(df)} rows")
#     return df

# if __name__ == '__main__':
#     print("🚀 Generating auxiliary metrics...")
#     generate_auxiliary_metrics()
#     print("✅ Done!")

# # """
# # generate_auxiliary_metrics.py
# # Compiles auxiliary metrics (ECE, Brier, ROC-AUC, SOAR, Spearman,
# # agreement_rate, TTFT, ITL, latency, etc.) into a single CSV.
# # """

# # import pandas as pd
# # import numpy as np
# # from pathlib import Path

# # RESULTS_DIR = Path("results/full")
# # OUTPUT_DIR = Path(".")

# # def safe_mean(series):
# #     """Return mean, ignoring NaN and inf values."""
# #     if series is None or len(series) == 0:
# #         return np.nan
# #     clean = series.replace([np.inf, -np.inf], np.nan).dropna()
# #     return clean.mean() if len(clean) > 0 else np.nan

# # def get_model_auxiliary(model_dir):
# #     """Extract all auxiliary metrics for one model."""
    
# #     # 1. Read summary_metrics.csv
# #     sum_path = model_dir / "summary_metrics.csv"
# #     if not sum_path.exists():
# #         return None
    
# #     sum_df = pd.read_csv(sum_path)
    
# #     # 2. Read raw_results.csv for TTFT, ITL, latency
# #     raw_path = model_dir / "raw_results.csv"
# #     if raw_path.exists():
# #         raw_df = pd.read_csv(raw_path)
# #         ttft_avg = safe_mean(raw_df['ttft_seconds']) if 'ttft_seconds' in raw_df else np.nan
# #         itl_avg = safe_mean(raw_df['itl_seconds']) if 'itl_seconds' in raw_df else np.nan
# #         latency_avg = safe_mean(raw_df['inference_duration_seconds']) if 'inference_duration_seconds' in raw_df else np.nan
# #     else:
# #         ttft_avg = itl_avg = latency_avg = np.nan
    
# #     # 3. Read record_consistency.csv for agreement_rate
# #     rec_path = model_dir / "record_consistency.csv"
# #     if rec_path.exists():
# #         rec_df = pd.read_csv(rec_path)
# #         agreement_avg = safe_mean(rec_df['agreement_rate']) if 'agreement_rate' in rec_df else np.nan
# #     else:
# #         agreement_avg = np.nan
    
# #     # 4. Extract calibration metrics (ECE, Brier, ROC-AUC) from summary_metrics
# #     cal_df = sum_df[sum_df['evaluation_level'] == 'calibration']
    
# #     ece = cal_df[cal_df['evaluation_group'] == 'ece']['mean'].values[0] if not cal_df[cal_df['evaluation_group'] == 'ece'].empty else np.nan
# #     brier = cal_df[cal_df['evaluation_group'] == 'brier']['mean'].values[0] if not cal_df[cal_df['evaluation_group'] == 'brier'].empty else np.nan
# #     roc_auc = cal_df[cal_df['evaluation_group'] == 'roc_auc']['mean'].values[0] if not cal_df[cal_df['evaluation_group'] == 'roc_auc'].empty else np.nan
# #     # PR-AUC is intentionally excluded per mentor's request
    
# #     # 5. Extract SOAR from summary_metrics
# #     soar_df = sum_df[(sum_df['evaluation_level'] == 'soar') & (sum_df['metric'] == 'precision')]
# #     soar = soar_df['mean'].values[0] if not soar_df.empty else np.nan
    
# #     # 6. Extract Spearman correlation from length_bucket
# #     spear_df = sum_df[(sum_df['evaluation_level'] == 'length_bucket') & (sum_df['evaluation_group'] == 'spearman_correlation')]
# #     spearman = spear_df['mean'].values[0] if not spear_df.empty else np.nan
    
# #     # 7. Extract per-category accuracy metrics (from run_metrics.csv)
# #     run_path = model_dir / "run_metrics.csv"
# #     cat_acc = {}
# #     if run_path.exists():
# #         run_df = pd.read_csv(run_path)
# #         cat_acc_df = run_df[run_df['evaluation_level'] == 'category_accuracy']
# #         # For each category, get precision, recall, f1
# #         # We'll take the mean across runs (or use the values from run_metrics)
# #         for _, row in cat_acc_df.iterrows():
# #             group = row['evaluation_group']
# #             if group == 'overall_accuracy':
# #                 continue
# #             cat_acc[group] = {
# #                 'cat_acc_precision': row.get('precision', np.nan),
# #                 'cat_acc_recall': row.get('recall', np.nan),
# #                 'cat_acc_f1': row.get('f1', np.nan)
# #             }
    
# #     # Build the result dictionary
# #     result = {
# #         'model_tag': model_dir.name,
# #         'ece': ece,
# #         'brier': brier,
# #         'roc_auc': roc_auc,
# #         'soar': soar,
# #         'spearman': spearman,
# #         'agreement_rate': agreement_avg,
# #         'ttft_avg': ttft_avg,
# #         'itl_avg': itl_avg,
# #         'latency_avg': latency_avg,
# #         'cat_acc': cat_acc  # nested dict for category-level
# #     }
    
# #     return result

# # def generate_auxiliary_metrics():
# #     """Create auxiliary_metrics.csv with rows for overall and per-category."""
    
# #     all_rows = []
    
# #     for model_dir in RESULTS_DIR.iterdir():
# #         if not model_dir.is_dir():
# #             continue
        
# #         aux = get_model_auxiliary(model_dir)
# #         if aux is None:
# #             continue
        
# #         # --- Overall row ---
# #         row = {
# #             'model_tag': aux['model_tag'],
# #             'level': 'overall',
# #             'group': 'all',
# #             'ece': aux['ece'],
# #             'brier': aux['brier'],
# #             'roc_auc': aux['roc_auc'],
# #             'soar': aux['soar'],
# #             'spearman': aux['spearman'],
# #             'agreement_rate': aux['agreement_rate'],
# #             'ttft_avg': aux['ttft_avg'],
# #             'itl_avg': aux['itl_avg'],
# #             'latency_avg': aux['latency_avg'],
# #             'cat_acc_precision': np.nan,
# #             'cat_acc_recall': np.nan,
# #             'cat_acc_f1': np.nan
# #         }
# #         all_rows.append(row)
        
# #         # --- Per-category rows ---
# #         for cat, cat_metrics in aux['cat_acc'].items():
# #             row_cat = {
# #                 'model_tag': aux['model_tag'],
# #                 'level': 'category',
# #                 'group': cat,
# #                 'ece': np.nan,
# #                 'brier': np.nan,
# #                 'roc_auc': np.nan,
# #                 'soar': np.nan,
# #                 'spearman': np.nan,
# #                 'agreement_rate': np.nan,
# #                 'ttft_avg': np.nan,
# #                 'itl_avg': np.nan,
# #                 'latency_avg': np.nan,
# #                 'cat_acc_precision': cat_metrics.get('cat_acc_precision', np.nan),
# #                 'cat_acc_recall': cat_metrics.get('cat_acc_recall', np.nan),
# #                 'cat_acc_f1': cat_metrics.get('cat_acc_f1', np.nan)
# #             }
# #             all_rows.append(row_cat)
    
# #     df = pd.DataFrame(all_rows)
# #     df.to_csv(OUTPUT_DIR / 'auxiliary_metrics.csv', index=False)
# #     print(f"✅ Saved auxiliary_metrics.csv with {len(df)} rows")
# #     return df

# # if __name__ == '__main__':
# #     print("🚀 Generating auxiliary metrics...")
# #     generate_auxiliary_metrics()
# #     print("✅ Done!")