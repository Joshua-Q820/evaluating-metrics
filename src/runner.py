import pandas as pd
import time
import logging
import csv
from pathlib import Path
from typing import Dict, Any, Optional, List
from .ollama_client import OllamaClient
from .prompting import build_prompt, build_category_prompt
from .parsing import parse_model_output, parse_category_output
from .checkpoint import Checkpoint
from .dataset import load_and_validate_dataset
from .experiment_utils import compute_config_fingerprint
import uuid
import json
import re

logger = logging.getLogger(__name__)

class Runner:
    def __init__(self, config: Dict, mode: str = 'full', model_tag: Optional[str] = None, output_override: Optional[Path] = None):
        self.config = config
        self.mode = mode
        self.model_tag = model_tag  # If provided, we create a subdirectory for this model
        self.results_base = Path(config['output']['results_dir'])
        if mode == 'validation':
            subdir = config['output'].get('validation_subdir', 'validation')
        else:
            subdir = config['output'].get('full_subdir', 'full')
        self.base_dir = self.results_base / subdir
        # If model_tag is provided, create a subdirectory for it
        if model_tag:
            safe_tag = re.sub(r'[:\.]', '_', model_tag)
            self.results_dir = self.base_dir / safe_tag
        else:
            self.results_dir = self.base_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.logs_dir = Path(config['output']['logs_dir'])
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # Load dataset
        self.df = load_and_validate_dataset(config)

        # Experiment fingerprint
        self.fingerprint = compute_config_fingerprint(config)

        # Checkpoint
        checkpoint_path = self.results_dir / config['output']['checkpoint_file']
        self.checkpoint = Checkpoint(checkpoint_path, self.fingerprint)

        # Experiment ID
        self.experiment_id = f"{self.mode}_{uuid.uuid4().hex[:8]}"

        # Raw results file
        self.raw_results_file = self.results_dir / config['output']['raw_results_file']
        self._init_raw_results()

        # Store allowed categories for second prompt
        self.allowed_categories = self.df['Category'].unique().tolist()

    def _init_raw_results(self):
        if not self.raw_results_file.exists():
            columns = [
                'experiment_id', 'timestamp', 'dataset_name', 'dataset_revision',
                'model_tag', 'run_id', 'record_id', 'attempt_number', 'is_successful',
                'category', 'type', 'original_ground_truth', 'normalized_ground_truth',
                'test_data', 'exact_prompt', 'raw_model_output', 'parsed_prediction',
                'parse_status', 'parse_error', 'prompt_tokens', 'output_tokens',
                'total_tokens', 'inference_duration_seconds', 'tokens_per_second',
                'ttft_seconds', 'itl_seconds',  # NEW
                'probability_sensitive',        # NEW
                'cpu_avg_percent', 'cpu_peak_percent', 'ram_avg_mb', 'ram_peak_mb',
                'vram_avg_mb', 'vram_peak_mb',
                'avg_power_watts', 'energy_joules',  # NEW
                'error_type', 'error_message',
                'detected_category', 'category_raw_output', 'category_parse_status', 'category_parse_error'
            ]
            with open(self.raw_results_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()

    def _append_raw_result(self, result_row: Dict):
        with open(self.raw_results_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=result_row.keys())
            writer.writerow(result_row)

    def run_model(self, model_tag: str, limit: Optional[int] = None):
        gen_config = self.config['experiment']['generation']
        client = OllamaClient(model_tag, gen_config, self.config['resource_monitoring']['sample_interval_seconds'])

        try:
            client.warm_up()
        except Exception as e:
            logger.error(f"Model {model_tag} not available: {e}")
            return

        df_records = self.df
        if limit is not None:
            df_records = df_records.head(limit)

        runs_per_record = self.config['experiment']['runs_per_record']
        retry_config = self.config['retry']

        for idx, row in df_records.iterrows():
            record_id = str(row.get('ID', idx))
            category = row['Category']
            type_val = row['Type']
            test_data = row['Test data']
            original_gt = row['Ground Truth (sensitive/non sensitive)']
            normalized_gt = row['normalized_ground_truth']

            prompt = build_prompt(test_data, self.config['experiment']['prompt_version'])

            for run_id in range(1, runs_per_record + 1):
                if self.checkpoint.is_completed(model_tag, record_id, run_id):
                    logger.debug(f"Skipping already completed: {model_tag}:{record_id}:{run_id}")
                    continue

                attempt = 1
                success = False
                while attempt <= retry_config.get('max_attempts', 3) and not success:
                    # Primary inference
                    result = client.generate(prompt)
                    error = result.pop('error', None)

                    parsed_pred = None
                    parse_status = 'unknown'
                    parse_error = None
                    if error is None and result['raw_output'] is not None:
                        parsed_pred, parse_status, parse_error = parse_model_output(result['raw_output'])
                    elif error is not None:
                        parse_status = 'inference_error'
                        parse_error = error

                    is_successful = (error is None and parse_status == 'success')

                    # --- Category prompt (only if sensitive) ---
                    detected_category = None
                    category_raw_output = None
                    category_parse_status = None
                    category_parse_error = None
                    if parsed_pred == 'sensitive':
                        # Build category prompt
                        cat_prompt = build_category_prompt(self.allowed_categories, test_data)
                        cat_result = client.generate(cat_prompt)
                        category_raw_output = cat_result.get('raw_output')
                        if cat_result.get('error') is None:
                            detected_category, category_parse_status, category_parse_error = parse_category_output(
                                category_raw_output, self.allowed_categories
                            )
                        else:
                            category_parse_status = 'inference_error'
                            category_parse_error = cat_result.get('error')
                    else:
                        category_parse_status = 'not_applicable'
                        category_parse_error = 'Primary classification was non_sensitive'

                    # Build row data
                    row_data = {
                        'experiment_id': self.experiment_id,
                        'timestamp': pd.Timestamp.now().isoformat(),
                        'dataset_name': self.config['dataset']['name'],
                        'dataset_revision': self.config['dataset'].get('revision', ''),
                        'model_tag': model_tag,
                        'run_id': run_id,
                        'record_id': record_id,
                        'attempt_number': attempt,
                        'is_successful': is_successful,
                        'category': category,
                        'type': type_val,
                        'original_ground_truth': original_gt,
                        'normalized_ground_truth': normalized_gt,
                        'test_data': test_data,
                        'exact_prompt': prompt,
                        'raw_model_output': result['raw_output'],
                        'parsed_prediction': parsed_pred,
                        'parse_status': parse_status,
                        'parse_error': parse_error,
                        'prompt_tokens': result['prompt_tokens'],
                        'output_tokens': result['output_tokens'],
                        'total_tokens': result['total_tokens'],
                        'inference_duration_seconds': result['inference_duration_seconds'],
                        'tokens_per_second': result['tokens_per_second'],
                        'ttft_seconds': result.get('ttft_seconds'),
                        'itl_seconds': result.get('itl_seconds'),
                        'probability_sensitive': result.get('probability_sensitive'),
                        'cpu_avg_percent': result['cpu_avg_percent'],
                        'cpu_peak_percent': result['cpu_peak_percent'],
                        'ram_avg_mb': result['ram_avg_mb'],
                        'ram_peak_mb': result['ram_peak_mb'],
                        'vram_avg_mb': result['vram_avg_mb'],
                        'vram_peak_mb': result['vram_peak_mb'],
                        'avg_power_watts': result.get('avg_power_watts'),
                        'energy_joules': result.get('energy_joules'),
                        'error_type': 'inference' if error else None,
                        'error_message': error,
                        'detected_category': detected_category,
                        'category_raw_output': category_raw_output,
                        'category_parse_status': category_parse_status,
                        'category_parse_error': category_parse_error,
                    }

                    self._append_raw_result(row_data)

                    if is_successful:
                        success = True
                        self.checkpoint.mark_completed(model_tag, record_id, run_id)
                    else:
                        self.checkpoint.mark_failed(model_tag, record_id, run_id, error or parse_error)
                        attempt += 1
                        if attempt <= retry_config.get('max_attempts', 3):
                            time.sleep(retry_config.get('backoff_seconds', 5))

                if not success:
                    logger.error(f"Failed all attempts for {model_tag}:{record_id}:{run_id}")

        logger.info(f"Finished model {model_tag}")

    def run_all_models(self, limit: Optional[int] = None, model_subset: Optional[list] = None):
        models = self.config['models']
        if model_subset:
            models = [m for m in models if m in model_subset]
        for model_tag in models:
            logger.info(f"Running model {model_tag}")
            # Create a new Runner instance per model to isolate outputs
            runner = Runner(self.config, mode=self.mode, model_tag=model_tag)
            runner.run_model(model_tag, limit=limit)

    def save_metadata(self, model_tags: list):
        # Same as before, but we can include per-model subdir info
        import platform
        import psutil
        metadata = {
            'experiment_id': self.experiment_id,
            'mode': self.mode,
            'timestamp': pd.Timestamp.now().isoformat(),
            'fingerprint': self.fingerprint,
            'dataset_name': self.config['dataset']['name'],
            'dataset_revision': self.config['dataset'].get('revision'),
            'dataset_row_count': len(self.df),
            'dataset_columns': list(self.df.columns),
            'unique_categories': self.df['Category'].unique().tolist(),
            'unique_types': self.df['Type'].unique().tolist(),
            'model_list': model_tags,
            'ollama_version': None,
            'python_version': platform.python_version(),
            'operating_system': platform.platform(),
            'cpu': platform.processor(),
            'gpu': None,
            'ram_gb': psutil.virtual_memory().total / (1024**3),
            'vram_gb': None,
            'generation_parameters': self.config['experiment']['generation'],
            'prompt_version': self.config['experiment']['prompt_version'],
            'number_of_runs': self.config['experiment']['runs_per_record'],
            'software_packages': {},
            'git_commit': None,
            'per_model_output_dirs': True,
        }
        # GPU info
        try:
            import nvidia_ml_py as nvml
            nvml.nvmlInit()
            handle = nvml.nvmlDeviceGetHandleByIndex(0)
            metadata['gpu'] = nvml.nvmlDeviceGetName(handle).decode()
            info = nvml.nvmlDeviceGetMemoryInfo(handle)
            metadata['vram_gb'] = info.total / (1024**3)
        except:
            pass

        metadata_path = self.results_dir / self.config['output']['metadata_file']
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Metadata saved to {metadata_path}")


# import pandas as pd
# import time
# import logging
# import csv
# from pathlib import Path
# from typing import Dict, Any, Optional
# from .ollama_client import OllamaClient
# from .prompting import build_prompt, build_category_prompt   # <-- NEW import
# from .parsing import parse_model_output, parse_category_output  # <-- NEW import
# from .checkpoint import Checkpoint
# from .dataset import load_and_validate_dataset
# from .experiment_utils import compute_config_fingerprint
# import uuid
# import json

# logger = logging.getLogger(__name__)

# class Runner:
#     def __init__(self, config: Dict, mode: str = 'full', output_override: Optional[Path] = None):
#         self.config = config
#         self.mode = mode  # 'validation' or 'full'
#         # Determine output directory
#         results_base = Path(config['output']['results_dir'])
#         if mode == 'validation':
#             subdir = config['output'].get('validation_subdir', 'validation')
#         else:
#             subdir = config['output'].get('full_subdir', 'full')
#         self.results_dir = results_base / subdir
#         self.results_dir.mkdir(parents=True, exist_ok=True)

#         self.logs_dir = Path(config['output']['logs_dir'])
#         self.logs_dir.mkdir(parents=True, exist_ok=True)

#         # Load dataset
#         self.df = load_and_validate_dataset(config)

#         # Experiment fingerprint
#         self.fingerprint = compute_config_fingerprint(config)

#         # Checkpoint
#         checkpoint_path = self.results_dir / config['output']['checkpoint_file']
#         self.checkpoint = Checkpoint(checkpoint_path, self.fingerprint)

#         # Experiment ID
#         self.experiment_id = f"{self.mode}_{uuid.uuid4().hex[:8]}"

#         # Raw results file
#         self.raw_results_file = self.results_dir / config['output']['raw_results_file']
#         self._init_raw_results()

#     def _init_raw_results(self):
#         if not self.raw_results_file.exists():
#             columns = [
#                 'experiment_id', 'timestamp', 'dataset_name', 'dataset_revision',
#                 'model_tag', 'run_id', 'record_id', 'attempt_number', 'is_successful',
#                 'category', 'type', 'original_ground_truth', 'normalized_ground_truth',
#                 'test_data', 'exact_prompt', 'raw_model_output', 'parsed_prediction',
#                 'parse_status', 'parse_error', 'prompt_tokens', 'output_tokens',
#                 'total_tokens', 'inference_duration_seconds', 'tokens_per_second',
#                 'cpu_avg_percent', 'cpu_peak_percent', 'ram_avg_mb', 'ram_peak_mb',
#                 'vram_avg_mb', 'vram_peak_mb', 'error_type', 'error_message',
#                 # ---- NEW COLUMNS for category detection ----
#                 'detected_category',
#                 'category_raw_output',
#                 'category_parse_status',
#                 'category_parse_error'
#             ]
#             with open(self.raw_results_file, 'w', newline='', encoding='utf-8') as f:
#                 writer = csv.DictWriter(f, fieldnames=columns)
#                 writer.writeheader()

#     def _append_raw_result(self, result_row: Dict):
#         # Use csv.DictWriter to append without reading the whole file
#         with open(self.raw_results_file, 'a', newline='', encoding='utf-8') as f:
#             writer = csv.DictWriter(f, fieldnames=result_row.keys())
#             writer.writerow(result_row)

#     def run_model(self, model_tag: str, limit: Optional[int] = None):
#         # Verify model exists via warm-up
#         gen_config = self.config['experiment']['generation']
#         client = OllamaClient(model_tag, gen_config, self.config['resource_monitoring']['sample_interval_seconds'])

#         try:
#             client.warm_up()
#         except Exception as e:
#             logger.error(f"Model {model_tag} not available: {e}")
#             return  # skip this model

#         # Get the allowed categories from the frozen dataset
#         allowed_categories = self.df['Category'].unique().tolist()
#         logger.info(f"Allowed categories for second prompt: {allowed_categories}")

#         df_records = self.df
#         if limit is not None:
#             df_records = df_records.head(limit)

#         runs_per_record = self.config['experiment']['runs_per_record']
#         retry_config = self.config['retry']

#         for idx, row in df_records.iterrows():
#             record_id = str(row.get('ID', idx))
#             category = row['Category']
#             type_val = row['Type']
#             test_data = row['Test data']
#             original_gt = row['Ground Truth (sensitive/non sensitive)']
#             normalized_gt = row['normalized_ground_truth']

#             prompt = build_prompt(test_data, self.config['experiment']['prompt_version'])

#             for run_id in range(1, runs_per_record + 1):
#                 # Check if already completed successfully
#                 if self.checkpoint.is_completed(model_tag, record_id, run_id):
#                     logger.debug(f"Skipping already completed: {model_tag}:{record_id}:{run_id}")
#                     continue

#                 # Retry loop for primary inference
#                 attempt = 1
#                 success = False
#                 while attempt <= retry_config.get('max_attempts', 3) and not success:
#                     # Perform primary inference
#                     result = client.generate(prompt)
#                     error = result.pop('error', None)

#                     # Parse primary output
#                     parsed_pred = None
#                     parse_status = 'unknown'
#                     parse_error = None
#                     if error is None and result['raw_output'] is not None:
#                         parsed_pred, parse_status, parse_error = parse_model_output(result['raw_output'])
#                     elif error is not None:
#                         parse_status = 'inference_error'
#                         parse_error = error

#                     is_successful = (error is None and parse_status == 'success')

#                     # ---- Category detection (only if primary == sensitive) ----
#                     detected_category = None
#                     category_raw_output = None
#                     category_parse_status = None
#                     category_parse_error = None

#                     if parsed_pred == 'sensitive':
#                         # Build category prompt
#                         cat_prompt = build_category_prompt(allowed_categories, test_data)
#                         cat_result = client.generate(cat_prompt)
#                         category_raw_output = cat_result.get('raw_output')
#                         if cat_result.get('error') is None:
#                             detected_category, category_parse_status, category_parse_error = parse_category_output(
#                                 category_raw_output, allowed_categories
#                             )
#                         else:
#                             category_parse_status = 'inference_error'
#                             category_parse_error = cat_result.get('error')
#                     else:
#                         # non-sensitive → skip category prompt
#                         category_parse_status = 'not_applicable'
#                         category_parse_error = 'Primary classification was non_sensitive'

#                     # ---- Build row data ----
#                     row_data = {
#                         'experiment_id': self.experiment_id,
#                         'timestamp': pd.Timestamp.now().isoformat(),
#                         'dataset_name': self.config['dataset']['name'],
#                         'dataset_revision': self.config['dataset'].get('revision', ''),
#                         'model_tag': model_tag,
#                         'run_id': run_id,
#                         'record_id': record_id,
#                         'attempt_number': attempt,
#                         'is_successful': is_successful,
#                         'category': category,
#                         'type': type_val,
#                         'original_ground_truth': original_gt,
#                         'normalized_ground_truth': normalized_gt,
#                         'test_data': test_data,
#                         'exact_prompt': prompt,
#                         'raw_model_output': result['raw_output'],
#                         'parsed_prediction': parsed_pred,
#                         'parse_status': parse_status,
#                         'parse_error': parse_error,
#                         'prompt_tokens': result['prompt_tokens'],
#                         'output_tokens': result['output_tokens'],
#                         'total_tokens': result['total_tokens'],
#                         'inference_duration_seconds': result['inference_duration_seconds'],
#                         'tokens_per_second': result['tokens_per_second'],
#                         'cpu_avg_percent': result['cpu_avg_percent'],
#                         'cpu_peak_percent': result['cpu_peak_percent'],
#                         'ram_avg_mb': result['ram_avg_mb'],
#                         'ram_peak_mb': result['ram_peak_mb'],
#                         'vram_avg_mb': result['vram_avg_mb'],
#                         'vram_peak_mb': result['vram_peak_mb'],
#                         'error_type': 'inference' if error else None,
#                         'error_message': error,
#                         # ---- NEW category fields ----
#                         'detected_category': detected_category,
#                         'category_raw_output': category_raw_output,
#                         'category_parse_status': category_parse_status,
#                         'category_parse_error': category_parse_error,
#                     }

#                     # Write to CSV immediately
#                     self._append_raw_result(row_data)

#                     if is_successful:
#                         success = True
#                         # Only mark checkpoint after CSV is written
#                         self.checkpoint.mark_completed(model_tag, record_id, run_id)
#                     else:
#                         self.checkpoint.mark_failed(model_tag, record_id, run_id, error or parse_error)
#                         attempt += 1
#                         if attempt <= retry_config.get('max_attempts', 3):
#                             time.sleep(retry_config.get('backoff_seconds', 5))

#                 # end while attempts
#                 if not success:
#                     logger.error(f"Failed all attempts for {model_tag}:{record_id}:{run_id}")

#         logger.info(f"Finished model {model_tag}")

#     def run_all_models(self, limit: Optional[int] = None, model_subset: Optional[list] = None):
#         models = self.config['models']
#         if model_subset:
#             models = [m for m in models if m in model_subset]
#         for model_tag in models:
#             logger.info(f"Running model {model_tag}")
#             self.run_model(model_tag, limit=limit)

#     def save_metadata(self, model_tags: list):
#         import platform
#         import psutil
#         metadata = {
#             'experiment_id': self.experiment_id,
#             'mode': self.mode,
#             'timestamp': pd.Timestamp.now().isoformat(),
#             'fingerprint': self.fingerprint,
#             'dataset_name': self.config['dataset']['name'],
#             'dataset_revision': self.config['dataset'].get('revision'),
#             'dataset_row_count': len(self.df),
#             'dataset_columns': list(self.df.columns),
#             'unique_categories': self.df['Category'].unique().tolist(),
#             'unique_types': self.df['Type'].unique().tolist(),
#             'model_list': model_tags,
#             'ollama_version': None,  # will attempt to get later
#             'python_version': platform.python_version(),
#             'operating_system': platform.platform(),
#             'cpu': platform.processor(),
#             'gpu': None,
#             'ram_gb': psutil.virtual_memory().total / (1024**3),
#             'vram_gb': None,
#             'generation_parameters': self.config['experiment']['generation'],
#             'prompt_version': self.config['experiment']['prompt_version'],
#             'number_of_runs': self.config['experiment']['runs_per_record'],
#             'software_packages': {},
#             'git_commit': None
#         }
#         # GPU info
#         try:
#             import pynvml
#             pynvml.nvmlInit()
#             handle = pynvml.nvmlDeviceGetHandleByIndex(0)
#             metadata['gpu'] = pynvml.nvmlDeviceGetName(handle).decode()
#             info = pynvml.nvmlDeviceGetMemoryInfo(handle)
#             metadata['vram_gb'] = info.total / (1024**3)
#         except:
#             pass

#         metadata_path = self.results_dir / self.config['output']['metadata_file']
#         with open(metadata_path, 'w') as f:
#             json.dump(metadata, f, indent=2)
#         logger.info(f"Metadata saved to {metadata_path}")


# # import pandas as pd
# # import time
# # import logging
# # import csv
# # from pathlib import Path
# # from typing import Dict, Any, Optional
# # from .ollama_client import OllamaClient
# # from .prompting import build_prompt
# # from .parsing import parse_model_output
# # from .checkpoint import Checkpoint
# # from .dataset import load_and_validate_dataset
# # from .experiment_utils import compute_config_fingerprint
# # import uuid
# # import json

# # logger = logging.getLogger(__name__)

# # class Runner:
# #     def __init__(self, config: Dict, mode: str = 'full', output_override: Optional[Path] = None):
# #         self.config = config
# #         self.mode = mode  # 'validation' or 'full'
# #         # Determine output directory
# #         results_base = Path(config['output']['results_dir'])
# #         if mode == 'validation':
# #             subdir = config['output'].get('validation_subdir', 'validation')
# #         else:
# #             subdir = config['output'].get('full_subdir', 'full')
# #         self.results_dir = results_base / subdir
# #         self.results_dir.mkdir(parents=True, exist_ok=True)

# #         self.logs_dir = Path(config['output']['logs_dir'])
# #         self.logs_dir.mkdir(parents=True, exist_ok=True)

# #         # Load dataset
# #         self.df = load_and_validate_dataset(config)

# #         # Experiment fingerprint
# #         self.fingerprint = compute_config_fingerprint(config)

# #         # Checkpoint
# #         checkpoint_path = self.results_dir / config['output']['checkpoint_file']
# #         self.checkpoint = Checkpoint(checkpoint_path, self.fingerprint)

# #         # Experiment ID
# #         self.experiment_id = f"{self.mode}_{uuid.uuid4().hex[:8]}"

# #         # Raw results file
# #         self.raw_results_file = self.results_dir / config['output']['raw_results_file']
# #         self._init_raw_results()

# #     def _init_raw_results(self):
# #         if not self.raw_results_file.exists():
# #             columns = [
# #                 'experiment_id', 'timestamp', 'dataset_name', 'dataset_revision',
# #                 'model_tag', 'run_id', 'record_id', 'attempt_number', 'is_successful',
# #                 'category', 'type', 'original_ground_truth', 'normalized_ground_truth',
# #                 'test_data', 'exact_prompt', 'raw_model_output', 'parsed_prediction',
# #                 'parse_status', 'parse_error', 'prompt_tokens', 'output_tokens',
# #                 'total_tokens', 'inference_duration_seconds', 'tokens_per_second',
# #                 'cpu_avg_percent', 'cpu_peak_percent', 'ram_avg_mb', 'ram_peak_mb',
# #                 'vram_avg_mb', 'vram_peak_mb', 'error_type', 'error_message'
# #             ]
# #             with open(self.raw_results_file, 'w', newline='', encoding='utf-8') as f:
# #                 writer = csv.DictWriter(f, fieldnames=columns)
# #                 writer.writeheader()

# #     def _append_raw_result(self, result_row: Dict):
# #         # Use csv.DictWriter to append without reading the whole file
# #         with open(self.raw_results_file, 'a', newline='', encoding='utf-8') as f:
# #             writer = csv.DictWriter(f, fieldnames=result_row.keys())
# #             writer.writerow(result_row)

# #     def run_model(self, model_tag: str, limit: Optional[int] = None):
# #         # Verify model exists via warm-up
# #         gen_config = self.config['experiment']['generation']
# #         client = OllamaClient(model_tag, gen_config, self.config['resource_monitoring']['sample_interval_seconds'])

# #         try:
# #             client.warm_up()
# #         except Exception as e:
# #             logger.error(f"Model {model_tag} not available: {e}")
# #             return  # skip this model

# #         df_records = self.df
# #         if limit is not None:
# #             df_records = df_records.head(limit)

# #         runs_per_record = self.config['experiment']['runs_per_record']
# #         retry_config = self.config['retry']

# #         for idx, row in df_records.iterrows():
# #             record_id = str(row.get('ID', idx))
# #             category = row['Category']
# #             type_val = row['Type']
# #             test_data = row['Test data']
# #             original_gt = row['Ground Truth (sensitive/non sensitive)']
# #             normalized_gt = row['normalized_ground_truth']

# #             prompt = build_prompt(test_data, self.config['experiment']['prompt_version'])

# #             for run_id in range(1, runs_per_record + 1):
# #                 # Check if already completed successfully
# #                 if self.checkpoint.is_completed(model_tag, record_id, run_id):
# #                     logger.debug(f"Skipping already completed: {model_tag}:{record_id}:{run_id}")
# #                     continue

# #                 # Check if failed too many times? We'll just retry
# #                 attempt = 1
# #                 success = False
# #                 while attempt <= retry_config.get('max_attempts', 3) and not success:
# #                     # Perform inference
# #                     result = client.generate(prompt)
# #                     error = result.pop('error', None)

# #                     # Parse output
# #                     parsed_pred = None
# #                     parse_status = 'unknown'
# #                     parse_error = None
# #                     if error is None and result['raw_output'] is not None:
# #                         parsed_pred, parse_status, parse_error = parse_model_output(result['raw_output'])
# #                     elif error is not None:
# #                         parse_status = 'inference_error'
# #                         parse_error = error

# #                     is_successful = (error is None and parse_status == 'success')

# #                     # Create result row
# #                     row_data = {
# #                         'experiment_id': self.experiment_id,
# #                         'timestamp': pd.Timestamp.now().isoformat(),
# #                         'dataset_name': self.config['dataset']['name'],
# #                         'dataset_revision': self.config['dataset'].get('revision', ''),
# #                         'model_tag': model_tag,
# #                         'run_id': run_id,
# #                         'record_id': record_id,
# #                         'attempt_number': attempt,
# #                         'is_successful': is_successful,
# #                         'category': category,
# #                         'type': type_val,
# #                         'original_ground_truth': original_gt,
# #                         'normalized_ground_truth': normalized_gt,
# #                         'test_data': test_data,
# #                         'exact_prompt': prompt,
# #                         'raw_model_output': result['raw_output'],
# #                         'parsed_prediction': parsed_pred,
# #                         'parse_status': parse_status,
# #                         'parse_error': parse_error,
# #                         'prompt_tokens': result['prompt_tokens'],
# #                         'output_tokens': result['output_tokens'],
# #                         'total_tokens': result['total_tokens'],
# #                         'inference_duration_seconds': result['inference_duration_seconds'],
# #                         'tokens_per_second': result['tokens_per_second'],
# #                         'cpu_avg_percent': result['cpu_avg_percent'],
# #                         'cpu_peak_percent': result['cpu_peak_percent'],
# #                         'ram_avg_mb': result['ram_avg_mb'],
# #                         'ram_peak_mb': result['ram_peak_mb'],
# #                         'vram_avg_mb': result['vram_avg_mb'],
# #                         'vram_peak_mb': result['vram_peak_mb'],
# #                         'error_type': 'inference' if error else None,
# #                         'error_message': error
# #                     }

# #                     # Write to CSV immediately
# #                     self._append_raw_result(row_data)

# #                     if is_successful:
# #                         success = True
# #                         # Only mark checkpoint after CSV is written
# #                         self.checkpoint.mark_completed(model_tag, record_id, run_id)
# #                     else:
# #                         self.checkpoint.mark_failed(model_tag, record_id, run_id, error or parse_error)
# #                         attempt += 1
# #                         if attempt <= retry_config.get('max_attempts', 3):
# #                             time.sleep(retry_config.get('backoff_seconds', 5))

# #                 # end while attempts
# #                 if not success:
# #                     logger.error(f"Failed all attempts for {model_tag}:{record_id}:{run_id}")

# #         logger.info(f"Finished model {model_tag}")

# #     def run_all_models(self, limit: Optional[int] = None, model_subset: Optional[list] = None):
# #         models = self.config['models']
# #         if model_subset:
# #             models = [m for m in models if m in model_subset]
# #         for model_tag in models:
# #             logger.info(f"Running model {model_tag}")
# #             self.run_model(model_tag, limit=limit)

# #     def save_metadata(self, model_tags: list):
# #         import platform
# #         import psutil
# #         metadata = {
# #             'experiment_id': self.experiment_id,
# #             'mode': self.mode,
# #             'timestamp': pd.Timestamp.now().isoformat(),
# #             'fingerprint': self.fingerprint,
# #             'dataset_name': self.config['dataset']['name'],
# #             'dataset_revision': self.config['dataset'].get('revision'),
# #             'dataset_row_count': len(self.df),
# #             'dataset_columns': list(self.df.columns),
# #             'unique_categories': self.df['Category'].unique().tolist(),
# #             'unique_types': self.df['Type'].unique().tolist(),
# #             'model_list': model_tags,
# #             'ollama_version': None,  # will attempt to get later
# #             'python_version': platform.python_version(),
# #             'operating_system': platform.platform(),
# #             'cpu': platform.processor(),
# #             'gpu': None,
# #             'ram_gb': psutil.virtual_memory().total / (1024**3),
# #             'vram_gb': None,
# #             'generation_parameters': self.config['experiment']['generation'],
# #             'prompt_version': self.config['experiment']['prompt_version'],
# #             'number_of_runs': self.config['experiment']['runs_per_record'],
# #             'software_packages': {},
# #             'git_commit': None
# #         }
# #         # GPU info
# #         try:
# #             import pynvml
# #             pynvml.nvmlInit()
# #             handle = pynvml.nvmlDeviceGetHandleByIndex(0)
# #             metadata['gpu'] = pynvml.nvmlDeviceGetName(handle).decode()
# #             info = pynvml.nvmlDeviceGetMemoryInfo(handle)
# #             metadata['vram_gb'] = info.total / (1024**3)
# #         except:
# #             pass

# #         metadata_path = self.results_dir / self.config['output']['metadata_file']
# #         with open(metadata_path, 'w') as f:
# #             json.dump(metadata, f, indent=2)
# #         logger.info(f"Metadata saved to {metadata_path}")