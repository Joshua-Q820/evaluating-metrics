import pandas as pd
from pathlib import Path

def generate_overview():
    results = []
    base_dir = Path('results/full')

    print("🔍 Scanning model folders...")
    for model_dir in base_dir.iterdir():
        if not model_dir.is_dir():
            continue
        
        summary_path = model_dir / 'summary_metrics.csv'
        record_path = model_dir / 'record_consistency.csv'
        
        if not summary_path.exists():
            print(f"⏭️  Skipping {model_dir.name} (no summary_metrics.csv found)")
            continue

        print(f"📊 Processing {model_dir.name}...")
        df = pd.read_csv(summary_path)

        # --- 1. OLD METRICS (Primary Classification) ---
        overall = df[df['evaluation_level'] == 'overall']
        if not overall.empty:
            f1 = overall[overall['metric'] == 'f1']['mean'].values[0]
            precision = overall[overall['metric'] == 'precision']['mean'].values[0]
            recall = overall[overall['metric'] == 'recall']['mean'].values[0]
            fpr = overall[overall['metric'] == 'fpr']['mean'].values[0] if not overall[overall['metric'] == 'fpr'].empty else None
        else:
            f1 = precision = recall = fpr = None

        # --- 2. NEW METRICS (Calibration) ---
        cal = df[df['evaluation_level'] == 'calibration']
        if not cal.empty:
            ece = cal[cal['evaluation_group'] == 'ece']['mean'].values[0] if not cal[cal['evaluation_group'] == 'ece'].empty else None
            brier = cal[cal['evaluation_group'] == 'brier']['mean'].values[0] if not cal[cal['evaluation_group'] == 'brier'].empty else None
            roc_auc = cal[cal['evaluation_group'] == 'roc_auc']['mean'].values[0] if not cal[cal['evaluation_group'] == 'roc_auc'].empty else None
            pr_auc = cal[cal['evaluation_group'] == 'pr_auc']['mean'].values[0] if not cal[cal['evaluation_group'] == 'pr_auc'].empty else None
        else:
            ece = brier = roc_auc = pr_auc = None

        # --- 3. INSTRUCTION FOLLOWING (SOAR - JSON Adherence) ---
        soar_df = df[df['evaluation_level'] == 'soar']
        # SOAR is stored under the 'precision' metric in the summary
        soar = soar_df[soar_df['metric'] == 'precision']['mean'].values[0] if not soar_df.empty else None

        # --- 4. CONSISTENCY (Agreement Rate from record_consistency.csv) ---
        avg_agreement = None
        if record_path.exists():
            rec_df = pd.read_csv(record_path)
            if not rec_df.empty:
                avg_agreement = rec_df['agreement_rate'].mean()

        results.append({
            'Model': model_dir.name,
            'F1 (Overall)': f1,
            'Precision': precision,
            'Recall': recall,
            'FPR': fpr,
            'ECE (↓ better)': ece,
            'Brier (↓ better)': brier,
            'ROC-AUC': roc_auc,
            'PR-AUC': pr_auc,
            'SOAR (JSON Adherence)': soar,          # <-- INSTRUCTION FOLLOWING
            'Avg Agreement Rate (Consistency)': avg_agreement  # <-- STABILITY
        })

    if not results:
        print("❌ No summary files found. Run aggregate_all.py first.")
        return

    overview_df = pd.DataFrame(results)
    
    # Sort by F1 (best first)
    overview_df = overview_df.sort_values('F1 (Overall)', ascending=False)
    
    print("\n" + "="*90)
    print("📈 MODEL PERFORMANCE OVERVIEW (Including Instruction Following & Consistency)")
    print("="*90)
    print(overview_df.to_string(index=False, float_format="%.4f"))
    
    # Save to CSV
    overview_df.to_csv('model_overview.csv', index=False)
    print("\n✅ Saved to model_overview.csv")

if __name__ == '__main__':
    generate_overview()

# import pandas as pd
# from pathlib import Path

# def generate_overview():
#     results = []
#     base_dir = Path('results/full')

#     print("🔍 Scanning model folders...")
#     for model_dir in base_dir.iterdir():
#         if not model_dir.is_dir():
#             continue
        
#         summary_path = model_dir / 'summary_metrics.csv'
#         if not summary_path.exists():
#             print(f"⏭️  Skipping {model_dir.name} (no summary_metrics.csv found)")
#             continue

#         print(f"📊 Processing {model_dir.name}...")
#         df = pd.read_csv(summary_path)

#         # --- OLD METRICS (Primary Classification) ---
#         overall = df[df['evaluation_level'] == 'overall']
#         if not overall.empty:
#             f1 = overall[overall['metric'] == 'f1']['mean'].values[0]
#             precision = overall[overall['metric'] == 'precision']['mean'].values[0]
#             recall = overall[overall['metric'] == 'recall']['mean'].values[0]
#             fpr = overall[overall['metric'] == 'fpr']['mean'].values[0] if not overall[overall['metric'] == 'fpr'].empty else None
#         else:
#             f1 = precision = recall = fpr = None

#         # --- NEW METRICS (Calibration) ---
#         cal = df[df['evaluation_level'] == 'calibration']
#         if not cal.empty:
#             ece = cal[cal['evaluation_group'] == 'ece']['mean'].values[0] if not cal[cal['evaluation_group'] == 'ece'].empty else None
#             brier = cal[cal['evaluation_group'] == 'brier']['mean'].values[0] if not cal[cal['evaluation_group'] == 'brier'].empty else None
#             roc_auc = cal[cal['evaluation_group'] == 'roc_auc']['mean'].values[0] if not cal[cal['evaluation_group'] == 'roc_auc'].empty else None
#             pr_auc = cal[cal['evaluation_group'] == 'pr_auc']['mean'].values[0] if not cal[cal['evaluation_group'] == 'pr_auc'].empty else None
#         else:
#             ece = brier = roc_auc = pr_auc = None

#         # --- NEW METRICS (SOAR) ---
#         soar_df = df[df['evaluation_level'] == 'soar']
#         soar = soar_df[soar_df['metric'] == 'precision']['mean'].values[0] if not soar_df.empty else None

#         # --- NEW METRICS (Length Scaling: Spearman Correlation) ---
#         length_df = df[df['evaluation_level'] == 'length_bucket']
#         spearman = length_df[length_df['evaluation_group'] == 'spearman_correlation']['mean'].values[0] if not length_df[length_df['evaluation_group'] == 'spearman_correlation'].empty else None

#         results.append({
#             'Model': model_dir.name,
#             'F1 (Overall)': f1,
#             'Precision': precision,
#             'Recall': recall,
#             'FPR': fpr,
#             'ECE (↓ better)': ece,
#             'Brier (↓ better)': brier,
#             'ROC-AUC': roc_auc,
#             'PR-AUC': pr_auc,
#             'SOAR (↑ better)': soar,
#             'Length-Spearman': spearman
#         })

#     if not results:
#         print("❌ No summary files found. Run aggregate_all.py first.")
#         return

#     overview_df = pd.DataFrame(results)
    
#     # Sort by F1 (best first)
#     overview_df = overview_df.sort_values('F1 (Overall)', ascending=False)
    
#     print("\n" + "="*80)
#     print("📈 MODEL PERFORMANCE OVERVIEW")
#     print("="*80)
#     print(overview_df.to_string(index=False))
    
#     # Save to CSV
#     overview_df.to_csv('model_overview.csv', index=False)
#     print("\n✅ Saved to model_overview.csv")

# if __name__ == '__main__':
#     generate_overview()