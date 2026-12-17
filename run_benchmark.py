import argparse
import logging
import yaml
import pandas as pd
from pathlib import Path
from src.runner import Runner
from src.validation import run_validation
from src.aggregation import aggregate_raw_to_run_metrics, aggregate_run_to_summary, get_successful_predictions
from src.record_consistency import generate_record_consistency
import sys

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/experiment.yaml')
    parser.add_argument('--validation', action='store_true', help='Run validation mode')
    parser.add_argument('--model', type=str, help='Specific model tag to run')
    parser.add_argument('--limit', type=int, help='Limit number of records to process')
    parser.add_argument('--full', action='store_true', help='Run full benchmark (all models)')
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    if args.validation:
        model_tag = args.model if args.model else config['models'][0]
        limit = args.limit if args.limit else config['experiment']['validation_limit']
        run_validation(config, model_tag, limit)
    elif args.full:
        # For full, we need to run each model with its own subdirectory.
        # We'll use the Runner's run_all_models, which now creates a new Runner per model.
        runner = Runner(config, mode='full', model_tag=None)  # dummy runner for metadata
        runner.run_all_models(limit=args.limit)
        # After all models, we can optionally combine summaries, but the mentor wants per-model outputs.
        logger.info("Full benchmark completed. Results are in per-model subdirectories under results/full/.")
    else:
        # Single model run
        model_tag = args.model if args.model else config['models'][0]
        limit = args.limit if args.limit else None
        runner = Runner(config, mode='full', model_tag=model_tag)
        runner.run_model(model_tag, limit=limit)
        # Aggregation happens inside runner? We'll do it here.
        raw_path = runner.raw_results_file
        if raw_path.exists():
            raw_df = pd.read_csv(raw_path)
            run_metrics_df = aggregate_raw_to_run_metrics(raw_df, config)
            run_metrics_path = runner.results_dir / config['output']['run_metrics_file']
            run_metrics_df.to_csv(run_metrics_path, index=False)
            summary_df = aggregate_run_to_summary(run_metrics_df)
            summary_path = runner.results_dir / config['output']['summary_metrics_file']
            summary_df.to_csv(summary_path, index=False)
            record_consistency_df = generate_record_consistency(raw_df)
            record_consistency_path = runner.results_dir / config['output']['record_consistency_file']
            record_consistency_df.to_csv(record_consistency_path, index=False)

if __name__ == '__main__':
    main()
# #!/usr/bin/env python3
# import argparse
# import logging
# import yaml
# import pandas as pd  # needed for reading
# from pathlib import Path
# from src.runner import Runner
# from src.validation import run_validation
# from src.aggregation import (
#     aggregate_raw_to_run_metrics,
#     aggregate_run_to_summary,
#     aggregate_category_accuracy  # <-- NEW import
# )
# from src.record_consistency import generate_record_consistency
# import sys

# def setup_logging():
#     logging.basicConfig(
#         level=logging.INFO,
#         format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
#         handlers=[logging.StreamHandler(sys.stdout)]
#     )

# def main():
#     parser = argparse.ArgumentParser(description="Sensitive-Information Detection Benchmark")
#     parser.add_argument('--config', type=str, default='config/experiment.yaml', help='Path to config file')
#     parser.add_argument('--validation', action='store_true', help='Run validation mode')
#     parser.add_argument('--model', type=str, help='Specific model tag to run (for validation or single model)')
#     parser.add_argument('--limit', type=int, help='Limit number of records to process')
#     parser.add_argument('--full', action='store_true', help='Run full benchmark (all models, all records)')
#     args = parser.parse_args()

#     setup_logging()
#     logger = logging.getLogger(__name__)

#     with open(args.config, 'r') as f:
#         config = yaml.safe_load(f)

#     if args.validation:
#         model_tag = args.model if args.model else config['models'][0]
#         limit = args.limit if args.limit else config['experiment']['validation_limit']
#         run_validation(config, model_tag, limit)
#     elif args.full:
#         runner = Runner(config, mode='full')
#         runner.run_all_models()
#         # Aggregation
#         raw_path = runner.raw_results_file
#         if raw_path.exists():
#             raw_df = pd.read_csv(raw_path)

#             # ---- Existing metrics (overall, category, type) ----
#             run_metrics_df = aggregate_raw_to_run_metrics(raw_df, config)

#             # ---- NEW: Add category accuracy metrics ----
#             cat_acc_df = aggregate_category_accuracy(raw_df)
#             if not cat_acc_df.empty:
#                 run_metrics_df = pd.concat([run_metrics_df, cat_acc_df], ignore_index=True)

#             # Save run metrics
#             run_metrics_path = runner.results_dir / config['output']['run_metrics_file']
#             run_metrics_df.to_csv(run_metrics_path, index=False)

#             # ---- Summary metrics ----
#             summary_df = aggregate_run_to_summary(run_metrics_df)
#             summary_path = runner.results_dir / config['output']['summary_metrics_file']
#             summary_df.to_csv(summary_path, index=False)

#             # ---- Record-level consistency ----
#             record_consistency_df = generate_record_consistency(raw_df)
#             record_consistency_path = runner.results_dir / config['output']['record_consistency_file']
#             record_consistency_df.to_csv(record_consistency_path, index=False)

#             runner.save_metadata(config['models'])
#             logger.info("Full benchmark completed. Results saved.")
#         else:
#             logger.error("No raw results found.")
#     else:
#         # Default: run a single model with optional limit
#         model_tag = args.model if args.model else config['models'][0]
#         limit = args.limit if args.limit else None
#         runner = Runner(config, mode='full')  # but we can allow custom
#         runner.run_model(model_tag, limit=limit)

#         # Aggregate after
#         raw_path = runner.raw_results_file
#         if raw_path.exists():
#             raw_df = pd.read_csv(raw_path)

#             # ---- Existing metrics ----
#             run_metrics_df = aggregate_raw_to_run_metrics(raw_df, config)

#             # ---- NEW: Add category accuracy metrics ----
#             cat_acc_df = aggregate_category_accuracy(raw_df)
#             if not cat_acc_df.empty:
#                 run_metrics_df = pd.concat([run_metrics_df, cat_acc_df], ignore_index=True)

#             # Save run metrics
#             run_metrics_path = runner.results_dir / config['output']['run_metrics_file']
#             run_metrics_df.to_csv(run_metrics_path, index=False)

#             # ---- Summary metrics ----
#             summary_df = aggregate_run_to_summary(run_metrics_df)
#             summary_path = runner.results_dir / config['output']['summary_metrics_file']
#             summary_df.to_csv(summary_path, index=False)

#             # ---- Record-level consistency ----
#             record_consistency_df = generate_record_consistency(raw_df)
#             record_consistency_path = runner.results_dir / config['output']['record_consistency_file']
#             record_consistency_df.to_csv(record_consistency_path, index=False)

# if __name__ == '__main__':
#     main()



# # #!/usr/bin/env python3
# # import argparse
# # import logging
# # import yaml
# # import pandas as pd  # needed for reading
# # from pathlib import Path
# # from src.runner import Runner
# # from src.validation import run_validation
# # from src.aggregation import aggregate_raw_to_run_metrics, aggregate_run_to_summary
# # from src.record_consistency import generate_record_consistency
# # import sys

# # def setup_logging():
# #     logging.basicConfig(
# #         level=logging.INFO,
# #         format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
# #         handlers=[logging.StreamHandler(sys.stdout)]
# #     )

# # def main():
# #     parser = argparse.ArgumentParser(description="Sensitive-Information Detection Benchmark")
# #     parser.add_argument('--config', type=str, default='config/experiment.yaml', help='Path to config file')
# #     parser.add_argument('--validation', action='store_true', help='Run validation mode')
# #     parser.add_argument('--model', type=str, help='Specific model tag to run (for validation or single model)')
# #     parser.add_argument('--limit', type=int, help='Limit number of records to process')
# #     parser.add_argument('--full', action='store_true', help='Run full benchmark (all models, all records)')
# #     args = parser.parse_args()

# #     setup_logging()
# #     logger = logging.getLogger(__name__)

# #     with open(args.config, 'r') as f:
# #         config = yaml.safe_load(f)

# #     if args.validation:
# #         model_tag = args.model if args.model else config['models'][0]
# #         limit = args.limit if args.limit else config['experiment']['validation_limit']
# #         run_validation(config, model_tag, limit)
# #     elif args.full:
# #         runner = Runner(config, mode='full')
# #         runner.run_all_models()
# #         # Aggregation
# #         raw_path = runner.raw_results_file
# #         if raw_path.exists():
# #             raw_df = pd.read_csv(raw_path)
# #             run_metrics_df = aggregate_raw_to_run_metrics(raw_df, config)
# #             run_metrics_path = runner.results_dir / config['output']['run_metrics_file']
# #             run_metrics_df.to_csv(run_metrics_path, index=False)
# #             summary_df = aggregate_run_to_summary(run_metrics_df)
# #             summary_path = runner.results_dir / config['output']['summary_metrics_file']
# #             summary_df.to_csv(summary_path, index=False)
# #             record_consistency_df = generate_record_consistency(raw_df)
# #             record_consistency_path = runner.results_dir / config['output']['record_consistency_file']
# #             record_consistency_df.to_csv(record_consistency_path, index=False)
# #             runner.save_metadata(config['models'])
# #             logger.info("Full benchmark completed. Results saved.")
# #         else:
# #             logger.error("No raw results found.")
# #     else:
# #         # Default: run a single model with optional limit
# #         model_tag = args.model if args.model else config['models'][0]
# #         limit = args.limit if args.limit else None
# #         runner = Runner(config, mode='full')  # but we can allow custom
# #         runner.run_model(model_tag, limit=limit)
# #         # Aggregate after
# #         raw_path = runner.raw_results_file
# #         if raw_path.exists():
# #             raw_df = pd.read_csv(raw_path)
# #             run_metrics_df = aggregate_raw_to_run_metrics(raw_df, config)
# #             run_metrics_path = runner.results_dir / config['output']['run_metrics_file']
# #             run_metrics_df.to_csv(run_metrics_path, index=False)
# #             summary_df = aggregate_run_to_summary(run_metrics_df)
# #             summary_path = runner.results_dir / config['output']['summary_metrics_file']
# #             summary_df.to_csv(summary_path, index=False)
# #             record_consistency_df = generate_record_consistency(raw_df)
# #             record_consistency_path = runner.results_dir / config['output']['record_consistency_file']
# #             record_consistency_df.to_csv(record_consistency_path, index=False)

# # if __name__ == '__main__':
# #     main()