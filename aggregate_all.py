import pandas as pd
import yaml
from pathlib import Path
from src.aggregation import aggregate_raw_to_run_metrics, aggregate_run_to_summary
from src.record_consistency import generate_record_consistency

def main():
    config = yaml.safe_load(open('config/experiment.yaml'))
    results_dir = Path('results/full')

    print("🔍 Scanning for model subdirectories...")

    for model_dir in results_dir.iterdir():
        if not model_dir.is_dir():
            continue
        
        raw_path = model_dir / 'raw_results.csv'
        if not raw_path.exists():
            print(f"⏭️  Skipping {model_dir.name} (no raw_results.csv found)")
            continue

        print(f"📊 Aggregating {model_dir.name}...")
        
        try:
            raw_df = pd.read_csv(raw_path)
            
            print(f"   → Computing run metrics...")
            run_metrics = aggregate_raw_to_run_metrics(raw_df, config)
            run_metrics.to_csv(model_dir / 'run_metrics.csv', index=False)
            
            print(f"   → Computing summary metrics...")
            summary = aggregate_run_to_summary(run_metrics)
            summary.to_csv(model_dir / 'summary_metrics.csv', index=False)
            
            print(f"   → Computing record consistency...")
            record_consistency = generate_record_consistency(raw_df)
            record_consistency.to_csv(model_dir / 'record_consistency.csv', index=False)
            
            print(f"   ✅ Done for {model_dir.name}")
        
        except Exception as e:
            print(f"   ❌ Error aggregating {model_dir.name}: {e}")

    print("\n🎉 All models aggregated. Check each model folder for the new CSV files.")

if __name__ == '__main__':
    main()


    # import pandas as pd
# import yaml
# from pathlib import Path
# from src.aggregation import aggregate_raw_to_run_metrics, aggregate_run_to_summary
# from src.record_consistency import generate_record_consistency

# def main():
#     config = yaml.safe_load(open('config/experiment.yaml'))
#     results_dir = Path('results/full')

#     print("🔍 Scanning for model subdirectories...")

#     for model_dir in results_dir.iterdir():
#         if not model_dir.is_dir():
#             continue
        
#         raw_path = model_dir / 'raw_results.csv'
#         if not raw_path.exists():
#             print(f"⏭️  Skipping {model_dir.name} (no raw_results.csv found)")
#             continue

#         print(f"📊 Aggregating {model_dir.name}...")
        
#         try:
#             raw_df = pd.read_csv(raw_path)
            
#             print(f"   → Computing run metrics...")
#             run_metrics = aggregate_raw_to_run_metrics(raw_df, config)
#             run_metrics.to_csv(model_dir / 'run_metrics.csv', index=False)
            
#             print(f"   → Computing summary metrics...")
#             summary = aggregate_run_to_summary(run_metrics)
#             summary.to_csv(model_dir / 'summary_metrics.csv', index=False)
            
#             print(f"   → Computing record consistency...")
#             record_consistency = generate_record_consistency(raw_df)
#             record_consistency.to_csv(model_dir / 'record_consistency.csv', index=False)
            
#             print(f"   ✅ Done for {model_dir.name}")
        
#         except Exception as e:
#             print(f"   ❌ Error aggregating {model_dir.name}: {e}")

#     print("\n🎉 All models aggregated. Check each model folder for the new CSV files.")

# if __name__ == '__main__':
#     main()