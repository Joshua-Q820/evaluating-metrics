import logging
import pandas as pd
from typing import Dict
from pathlib import Path
from .runner import Runner
from .aggregation import (
    aggregate_raw_to_run_metrics,
    aggregate_run_to_summary,
    get_successful_predictions,
    aggregate_category_accuracy   # <-- NEW import
)
from .record_consistency import generate_record_consistency

logger = logging.getLogger(__name__)

def run_validation(config: Dict, model_tag: str, limit: int = 20):
    logger.info(f"Starting validation with model {model_tag}, limit {limit}")
    runner = Runner(config, mode='validation')
    runner.run_model(model_tag, limit=limit)

    # Now aggregate
    raw_path = runner.raw_results_file
    if not raw_path.exists():
        logger.error("No raw results found; validation failed.")
        return

    raw_df = pd.read_csv(raw_path)
    # Compute run metrics (overall, category, type)
    run_metrics_df = aggregate_raw_to_run_metrics(raw_df, config)

    # ---- NEW: Compute category accuracy metrics ----
    cat_acc_df = aggregate_category_accuracy(raw_df)
    if not cat_acc_df.empty:
        run_metrics_df = pd.concat([run_metrics_df, cat_acc_df], ignore_index=True)

    # Save run metrics
    run_metrics_path = runner.results_dir / config['output']['run_metrics_file']
    run_metrics_df.to_csv(run_metrics_path, index=False)

    # Summary metrics (now includes category_accuracy rows)
    summary_df = aggregate_run_to_summary(run_metrics_df)
    summary_path = runner.results_dir / config['output']['summary_metrics_file']
    summary_df.to_csv(summary_path, index=False)

    # Record-level consistency
    record_consistency_df = generate_record_consistency(raw_df)
    record_consistency_path = runner.results_dir / config['output']['record_consistency_file']
    record_consistency_df.to_csv(record_consistency_path, index=False)

    # Save metadata
    runner.save_metadata([model_tag])

    # ---- Generate validation report ----
    report_lines = []
    report_lines.append("=== VALIDATION REPORT ===")
    report_lines.append(f"Model: {model_tag}")
    report_lines.append(f"Number of records: {limit}")
    total_attempts = len(raw_df)
    success_df = get_successful_predictions(raw_df)
    successful_units = len(success_df)
    failed_units = len(raw_df[raw_df['is_successful'] == False].drop_duplicates(subset=['model_tag','record_id','run_id']))
    invalid_outputs = raw_df[raw_df['parse_status'] == 'invalid']
    report_lines.append(f"Total attempts: {total_attempts}")
    report_lines.append(f"Successful experimental units: {successful_units}")
    report_lines.append(f"Failed units (all attempts failed): {failed_units}")
    report_lines.append(f"Invalid outputs: {len(invalid_outputs)}")

    # Overall metrics from run_metrics
    overall = run_metrics_df[run_metrics_df['evaluation_level'] == 'overall']
    if not overall.empty:
        avg_prec = overall['precision'].mean()
        avg_rec = overall['recall'].mean()
        avg_f1 = overall['f1'].mean()
        avg_fpr = overall['fpr'].mean()
        report_lines.append(f"Overall average precision: {avg_prec:.4f}")
        report_lines.append(f"Overall average recall: {avg_rec:.4f}")
        report_lines.append(f"Overall average F1: {avg_f1:.4f}")
        report_lines.append(f"Overall average FPR: {avg_fpr:.4f}")
        mean_lat = overall['mean_latency_seconds'].mean()
        report_lines.append(f"Mean latency (sec): {mean_lat:.4f}")

    # Per-category F1 from summary
    cat_summary = summary_df[summary_df['evaluation_level'] == 'category']
    if not cat_summary.empty:
        report_lines.append("\n--- Per Category (F1) ---")
        for _, row in cat_summary[cat_summary['metric'] == 'f1'].iterrows():
            report_lines.append(f"  {row['evaluation_group']}: mean F1 = {row['mean']:.4f} (std={row['standard_deviation']:.4f})")

    # Per-Type F1 from summary
    type_summary = summary_df[summary_df['evaluation_level'] == 'type']
    if not type_summary.empty:
        report_lines.append("\n--- Per Type (F1) ---")
        for _, row in type_summary[type_summary['metric'] == 'f1'].iterrows():
            report_lines.append(f"  {row['evaluation_group']}: mean F1 = {row['mean']:.4f} (std={row['standard_deviation']:.4f})")

    # ---- NEW: Category Accuracy (detected category) ----
    cat_acc_summary = summary_df[summary_df['evaluation_level'] == 'category_accuracy']
    if not cat_acc_summary.empty:
        # Overall accuracy
        acc_row = cat_acc_summary[cat_acc_summary['evaluation_group'] == 'overall_accuracy']
        if not acc_row.empty:
            mean_acc = acc_row[acc_row['metric'] == 'precision']['mean'].iloc[0]
            report_lines.append(f"\nCategory detection overall accuracy (avg across runs): {mean_acc:.4f}")

        # Per-category F1
        per_cat = cat_acc_summary[cat_acc_summary['evaluation_group'] != 'overall_accuracy']
        if not per_cat.empty:
            report_lines.append("\n--- Per-Category Detection F1 ---")
            for _, row in per_cat[per_cat['metric'] == 'f1'].iterrows():
                report_lines.append(f"  {row['evaluation_group']}: mean F1 = {row['mean']:.4f} (std={row['standard_deviation']:.4f})")

    # Example outputs
    sample = raw_df[raw_df['is_successful'] == True].head(3)
    if not sample.empty:
        report_lines.append("\n--- Example successful predictions ---")
        for _, row in sample.iterrows():
            report_lines.append(f"Record {row['record_id']} (GT: {row['normalized_ground_truth']}) -> Pred: {row['parsed_prediction']}")
            # If there is a detected category, show it
            if 'detected_category' in row and pd.notna(row['detected_category']):
                report_lines.append(f"  Detected category: {row['detected_category']}")
            report_lines.append(f"  Raw: {row['raw_model_output'][:200]}...")

    report_text = "\n".join(report_lines)
    report_path = runner.results_dir / config['output']['validation_report']
    with open(report_path, 'w') as f:
        f.write(report_text)

    logger.info(f"Validation report saved to {report_path}")
    print(report_text)


# import logging
# import pandas as pd
# from typing import Dict
# from pathlib import Path
# from .runner import Runner
# from .aggregation import aggregate_raw_to_run_metrics, aggregate_run_to_summary, get_successful_predictions
# from .record_consistency import generate_record_consistency

# logger = logging.getLogger(__name__)

# def run_validation(config: Dict, model_tag: str, limit: int = 20):
#     logger.info(f"Starting validation with model {model_tag}, limit {limit}")
#     runner = Runner(config, mode='validation')
#     runner.run_model(model_tag, limit=limit)

#     # Now aggregate
#     raw_path = runner.raw_results_file
#     if not raw_path.exists():
#         logger.error("No raw results found; validation failed.")
#         return

#     raw_df = pd.read_csv(raw_path)
#     # Compute run metrics
#     run_metrics_df = aggregate_raw_to_run_metrics(raw_df, config)
#     run_metrics_path = runner.results_dir / config['output']['run_metrics_file']
#     run_metrics_df.to_csv(run_metrics_path, index=False)

#     # Summary metrics
#     summary_df = aggregate_run_to_summary(run_metrics_df)
#     summary_path = runner.results_dir / config['output']['summary_metrics_file']
#     summary_df.to_csv(summary_path, index=False)

#     # Record-level consistency
#     record_consistency_df = generate_record_consistency(raw_df)
#     record_consistency_path = runner.results_dir / config['output']['record_consistency_file']
#     record_consistency_df.to_csv(record_consistency_path, index=False)

#     # Save metadata
#     runner.save_metadata([model_tag])

#     # Generate validation report
#     report_lines = []
#     report_lines.append("=== VALIDATION REPORT ===")
#     report_lines.append(f"Model: {model_tag}")
#     report_lines.append(f"Number of records: {limit}")
#     total_attempts = len(raw_df)
#     success_df = get_successful_predictions(raw_df)
#     successful_units = len(success_df)
#     failed_units = len(raw_df[raw_df['is_successful'] == False].drop_duplicates(subset=['model_tag','record_id','run_id']))
#     invalid_outputs = raw_df[raw_df['parse_status'] == 'invalid']
#     report_lines.append(f"Total attempts: {total_attempts}")
#     report_lines.append(f"Successful experimental units: {successful_units}")
#     report_lines.append(f"Failed units (all attempts failed): {failed_units}")
#     report_lines.append(f"Invalid outputs: {len(invalid_outputs)}")

#     # Overall metrics from run_metrics
#     overall = run_metrics_df[run_metrics_df['evaluation_level'] == 'overall']
#     if not overall.empty:
#         avg_prec = overall['precision'].mean()
#         avg_rec = overall['recall'].mean()
#         avg_f1 = overall['f1'].mean()
#         avg_fpr = overall['fpr'].mean()
#         report_lines.append(f"Overall average precision: {avg_prec:.4f}")
#         report_lines.append(f"Overall average recall: {avg_rec:.4f}")
#         report_lines.append(f"Overall average F1: {avg_f1:.4f}")
#         report_lines.append(f"Overall average FPR: {avg_fpr:.4f}")
#         mean_lat = overall['mean_latency_seconds'].mean()
#         report_lines.append(f"Mean latency (sec): {mean_lat:.4f}")

#     # Per-category F1 from summary
#     cat_summary = summary_df[summary_df['evaluation_level'] == 'category']
#     if not cat_summary.empty:
#         report_lines.append("\n--- Per Category (F1) ---")
#         for _, row in cat_summary[cat_summary['metric'] == 'f1'].iterrows():
#             report_lines.append(f"  {row['evaluation_group']}: mean F1 = {row['mean']:.4f} (std={row['standard_deviation']:.4f})")
#     type_summary = summary_df[summary_df['evaluation_level'] == 'type']
#     if not type_summary.empty:
#         report_lines.append("\n--- Per Type (F1) ---")
#         for _, row in type_summary[type_summary['metric'] == 'f1'].iterrows():
#             report_lines.append(f"  {row['evaluation_group']}: mean F1 = {row['mean']:.4f} (std={row['standard_deviation']:.4f})")

#     # Example outputs
#     sample = raw_df[raw_df['is_successful'] == True].head(3)
#     if not sample.empty:
#         report_lines.append("\n--- Example successful predictions ---")
#         for _, row in sample.iterrows():
#             report_lines.append(f"Record {row['record_id']} (GT: {row['normalized_ground_truth']}) -> Pred: {row['parsed_prediction']}")
#             report_lines.append(f"  Raw: {row['raw_model_output'][:200]}...")

#     report_text = "\n".join(report_lines)
#     report_path = runner.results_dir / config['output']['validation_report']
#     with open(report_path, 'w') as f:
#         f.write(report_text)

#     logger.info(f"Validation report saved to {report_path}")
#     print(report_text)