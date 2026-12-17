import ollama
import time
import logging
import numpy as np
from typing import Dict, Any, List, Optional
from .resources import ResourceMonitor

logger = logging.getLogger(__name__)

class OllamaClient:
    def __init__(self, model_tag: str, generation_config: Dict, resource_sample_interval: float = 0.1):
        self.model_tag = model_tag
        self.generation_config = generation_config
        if 'logprobs' not in self.generation_config:
            self.generation_config['logprobs'] = True
        if 'top_logprobs' not in self.generation_config:
            self.generation_config['top_logprobs'] = 10
        self.resource_monitor = ResourceMonitor(sample_interval=resource_sample_interval)

    def warm_up(self):
        logger.info(f"Warming up model {self.model_tag}...")
        dummy_prompt = "Hello, world."
        try:
            ollama.generate(model=self.model_tag, prompt=dummy_prompt, options=self.generation_config)
            logger.info("Warm-up completed.")
        except Exception as e:
            logger.error(f"Warm-up failed: {e}")
            raise

    def generate(self, prompt: str) -> Dict[str, Any]:
        start_time = time.time()
        self.resource_monitor.start()
        error = None
        raw_output = None
        prompt_tokens = output_tokens = total_tokens = None
        ttft_seconds = None
        itl_seconds = None
        probability_sensitive = None
        chunks: List[Dict] = []

        try:
            stream = ollama.generate(
                model=self.model_tag,
                prompt=prompt,
                options=self.generation_config,
                stream=True
            )
            first_chunk_time = None
            prev_chunk_time = None
            chunk_timestamps = []

            for chunk in stream:
                if first_chunk_time is None:
                    first_chunk_time = time.time()
                    ttft_seconds = first_chunk_time - start_time
                else:
                    current_time = time.time()
                    chunk_timestamps.append(current_time - prev_chunk_time if prev_chunk_time else 0)
                prev_chunk_time = time.time()
                chunks.append(chunk)

            if len(chunk_timestamps) > 0:
                itl_seconds = sum(chunk_timestamps) / len(chunk_timestamps)

            raw_output = ''.join([c.get('response', '') for c in chunks])

            if chunks and chunks[-1].get('done', False):
                prompt_tokens = chunks[-1].get('prompt_eval_count')
                output_tokens = chunks[-1].get('eval_count')
                if prompt_tokens is not None and output_tokens is not None:
                    total_tokens = prompt_tokens + output_tokens

            # Extract logprobs (optional – remove if you don't need calibration)
            if chunks:
                first_chunk = chunks[0]
                logprobs_data = first_chunk.get('logprobs')
                if logprobs_data:
                    top_logprobs = logprobs_data.get('top_logprobs', [])
                    for item in top_logprobs:
                        if item.get('token') == 'sensitive':
                            probability_sensitive = np.exp(item.get('logprob', -np.inf))
                            break
                    if probability_sensitive is None:
                        probability_sensitive = 0.5
                else:
                    probability_sensitive = 0.5

        except Exception as e:
            error = str(e)
            logger.error(f"Inference error: {e}")
        finally:
            resource_usage = self.resource_monitor.stop()
            end_time = time.time()
            inference_duration = end_time - start_time

        tokens_per_second = None
        if output_tokens is not None and inference_duration > 0:
            tokens_per_second = output_tokens / inference_duration

        return {
            'raw_output': raw_output,
            'prompt_tokens': prompt_tokens,
            'output_tokens': output_tokens,
            'total_tokens': total_tokens,
            'inference_duration_seconds': inference_duration,
            'tokens_per_second': tokens_per_second,
            'ttft_seconds': ttft_seconds,
            'itl_seconds': itl_seconds,
            'probability_sensitive': probability_sensitive,
            'cpu_avg_percent': resource_usage.get('cpu_avg'),
            'cpu_peak_percent': resource_usage.get('cpu_peak'),
            'ram_avg_mb': resource_usage.get('ram_avg'),
            'ram_peak_mb': resource_usage.get('ram_peak'),
            'vram_avg_mb': resource_usage.get('vram_avg'),
            'vram_peak_mb': resource_usage.get('vram_peak'),
            'avg_power_watts': resource_usage.get('avg_power_watts'),
            'energy_joules': resource_usage.get('energy_joules'),
            'error': error,
        }

# import time
# import logging
# import requests
# import json
# from typing import Dict, Any, Optional, List
# from .resources import ResourceMonitor

# logger = logging.getLogger(__name__)

# class OllamaClient:
#     def __init__(self, model_tag: str, generation_config: Dict, resource_sample_interval: float = 0.1):
#         self.model_tag = model_tag
#         self.generation_config = generation_config
#         self.resource_monitor = ResourceMonitor(sample_interval=resource_sample_interval)
#         self.api_url = "http://localhost:11434/api/generate"

#     def warm_up(self):
#         logger.info(f"Warming up model {self.model_tag}...")
#         dummy_prompt = "Hello, world."
#         try:
#             # Use the same HTTP client for warm-up
#             self._call_ollama(dummy_prompt, stream=False)
#             logger.info("Warm-up completed.")
#         except Exception as e:
#             logger.error(f"Warm-up failed: {e}")
#             raise

#     def _call_ollama(self, prompt: str, stream: bool = False) -> Dict[str, Any]:
#         """Raw HTTP request to Ollama API."""
#         payload = {
#             "model": self.model_tag,
#             "prompt": prompt,
#             "options": self.generation_config,
#             "stream": stream
#         }
#         resp = requests.post(self.api_url, json=payload, timeout=120)
#         resp.raise_for_status()
#         if stream:
#             # For streaming, we'll handle lines separately
#             return resp  # return the raw response object for streaming handling
#         else:
#             return resp.json()

#     def generate(self, prompt: str) -> Dict[str, Any]:
#         start_time = time.time()
#         self.resource_monitor.start()
#         error = None
#         raw_output = None
#         prompt_tokens = output_tokens = total_tokens = None
#         ttft_seconds = None
#         itl_seconds = None

#         try:
#             # Use non‑streaming for reliability
#             response = self._call_ollama(prompt, stream=False)
#             raw_output = response.get('response', '')
#             prompt_tokens = response.get('prompt_eval_count')
#             output_tokens = response.get('eval_count')
#             if prompt_tokens is not None and output_tokens is not None:
#                 total_tokens = prompt_tokens + output_tokens

#             if not raw_output:
#                 logger.warning(f"Empty response received for {self.model_tag} (HTTP).")

#         except requests.exceptions.RequestException as e:
#             error = str(e)
#             logger.error(f"HTTP request error: {e}")
#         except Exception as e:
#             error = str(e)
#             logger.error(f"Unexpected error: {e}")
#         finally:
#             resource_usage = self.resource_monitor.stop()
#             end_time = time.time()
#             inference_duration = end_time - start_time

#         tokens_per_second = None
#         if output_tokens is not None and inference_duration > 0:
#             tokens_per_second = output_tokens / inference_duration

#         return {
#             'raw_output': raw_output,
#             'prompt_tokens': prompt_tokens,
#             'output_tokens': output_tokens,
#             'total_tokens': total_tokens,
#             'inference_duration_seconds': inference_duration,
#             'tokens_per_second': tokens_per_second,
#             'ttft_seconds': None,          # Not used in non‑streaming HTTP
#             'itl_seconds': None,
#             'probability_sensitive': None,
#             'cpu_avg_percent': resource_usage.get('cpu_avg'),
#             'cpu_peak_percent': resource_usage.get('cpu_peak'),
#             'ram_avg_mb': resource_usage.get('ram_avg'),
#             'ram_peak_mb': resource_usage.get('ram_peak'),
#             'vram_avg_mb': resource_usage.get('vram_avg'),
#             'vram_peak_mb': resource_usage.get('vram_peak'),
#             'avg_power_watts': resource_usage.get('avg_power_watts'),
#             'energy_joules': resource_usage.get('energy_joules'),
#             'error': error,
#         }

# # import ollama
# # import time
# # import logging
# # from typing import Dict, Any, List, Optional
# # from .resources import ResourceMonitor

# # logger = logging.getLogger(__name__)

# # class OllamaClient:
# #     def __init__(self, model_tag: str, generation_config: Dict, resource_sample_interval: float = 0.1):
# #         self.model_tag = model_tag
# #         self.generation_config = generation_config
# #         self.resource_monitor = ResourceMonitor(sample_interval=resource_sample_interval)

# #     def warm_up(self):
# #         logger.info(f"Warming up model {self.model_tag}...")
# #         dummy_prompt = "Hello, world."
# #         try:
# #             ollama.generate(model=self.model_tag, prompt=dummy_prompt, options=self.generation_config)
# #             logger.info("Warm-up completed.")
# #         except Exception as e:
# #             logger.error(f"Warm-up failed: {e}")
# #             raise

# #     def generate(self, prompt: str) -> Dict[str, Any]:
# #         """
# #         Perform a non‑streaming inference (reliable fallback).
# #         Records total latency; TTFT/ITL are not available in this mode.
# #         """
# #         start_time = time.time()
# #         self.resource_monitor.start()
# #         error = None
# #         raw_output = None
# #         prompt_tokens = output_tokens = total_tokens = None

# #         try:
# #             # Use non‑streaming generation (always works)
# #             response = ollama.generate(
# #                 model=self.model_tag,
# #                 prompt=prompt,
# #                 options=self.generation_config,
# #                 stream=False
# #             )
# #             raw_output = response.get('response', '')
# #             prompt_tokens = response.get('prompt_eval_count')
# #             output_tokens = response.get('eval_count')
# #             if prompt_tokens is not None and output_tokens is not None:
# #                 total_tokens = prompt_tokens + output_tokens

# #         except Exception as e:
# #             error = str(e)
# #             logger.error(f"Inference error: {e}")
# #         finally:
# #             resource_usage = self.resource_monitor.stop()
# #             end_time = time.time()
# #             inference_duration = end_time - start_time

# #         tokens_per_second = None
# #         if output_tokens is not None and inference_duration > 0:
# #             tokens_per_second = output_tokens / inference_duration

# #         return {
# #             'raw_output': raw_output,
# #             'prompt_tokens': prompt_tokens,
# #             'output_tokens': output_tokens,
# #             'total_tokens': total_tokens,
# #             'inference_duration_seconds': inference_duration,
# #             'tokens_per_second': tokens_per_second,
# #             'ttft_seconds': None,      # Not available in non‑streaming
# #             'itl_seconds': None,       # Not available
# #             'probability_sensitive': None,
# #             'cpu_avg_percent': resource_usage.get('cpu_avg'),
# #             'cpu_peak_percent': resource_usage.get('cpu_peak'),
# #             'ram_avg_mb': resource_usage.get('ram_avg'),
# #             'ram_peak_mb': resource_usage.get('ram_peak'),
# #             'vram_avg_mb': resource_usage.get('vram_avg'),
# #             'vram_peak_mb': resource_usage.get('vram_peak'),
# #             'avg_power_watts': resource_usage.get('avg_power_watts'),
# #             'energy_joules': resource_usage.get('energy_joules'),
# #             'error': error,
# #         }

# # # import ollama
# # # import time
# # # import logging
# # # from typing import Dict, Any, List, Optional
# # # from .resources import ResourceMonitor

# # # logger = logging.getLogger(__name__)

# # # class OllamaClient:
# # #     def __init__(self, model_tag: str, generation_config: Dict, resource_sample_interval: float = 0.1):
# # #         self.model_tag = model_tag
# # #         self.generation_config = generation_config
# # #         self.resource_monitor = ResourceMonitor(sample_interval=resource_sample_interval)

# # #     def warm_up(self):
# # #         logger.info(f"Warming up model {self.model_tag}...")
# # #         dummy_prompt = "Hello, world."
# # #         try:
# # #             # Use non‑streaming for warm‑up (faster)
# # #             ollama.generate(model=self.model_tag, prompt=dummy_prompt, options=self.generation_config)
# # #             logger.info("Warm-up completed.")
# # #         except Exception as e:
# # #             logger.error(f"Warm-up failed: {e}")
# # #             raise
        
# # #     def generate(self, prompt: str) -> Dict[str, Any]:
# # #         """
# # #         Perform an inference with streaming, recording TTFT and ITL.
# # #         This is the simplified version that worked reliably before logprobs were added.
# # #         """
# # #         start_time = time.time()
# # #         self.resource_monitor.start()
# # #         error = None
# # #         raw_output = None
# # #         prompt_tokens = output_tokens = total_tokens = None
# # #         ttft_seconds = None
# # #         itl_seconds = None
# # #         chunks: List[Dict] = []

# # #         try:
# # #             stream = ollama.generate(
# # #                 model=self.model_tag,
# # #                 prompt=prompt,
# # #                 options=self.generation_config,
# # #                 stream=True
# # #             )
# # #             first_chunk_time = None
# # #             prev_chunk_time = None
# # #             chunk_timestamps = []

# # #             for chunk in stream:
# # #                 if first_chunk_time is None:
# # #                     first_chunk_time = time.time()
# # #                     ttft_seconds = first_chunk_time - start_time
# # #                 else:
# # #                     current_time = time.time()
# # #                     chunk_timestamps.append(current_time - prev_chunk_time if prev_chunk_time else 0)
# # #                 prev_chunk_time = time.time()
# # #                 chunks.append(chunk)

# # #             if len(chunk_timestamps) > 0:
# # #                 itl_seconds = sum(chunk_timestamps) / len(chunk_timestamps)

# # #             raw_output = ''.join([c.get('response', '') for c in chunks if isinstance(c, dict)])

# # #             if chunks and chunks[-1].get('done', False):
# # #                 prompt_tokens = chunks[-1].get('prompt_eval_count')
# # #                 output_tokens = chunks[-1].get('eval_count')
# # #                 if prompt_tokens is not None and output_tokens is not None:
# # #                     total_tokens = prompt_tokens + output_tokens

# # #         except Exception as e:
# # #             error = str(e)
# # #             logger.error(f"Inference error: {e}")
# # #         finally:
# # #             resource_usage = self.resource_monitor.stop()
# # #             end_time = time.time()
# # #             inference_duration = end_time - start_time

# # #         tokens_per_second = None
# # #         if output_tokens is not None and inference_duration > 0:
# # #             tokens_per_second = output_tokens / inference_duration

# # #         return {
# # #             'raw_output': raw_output,
# # #             'prompt_tokens': prompt_tokens,
# # #             'output_tokens': output_tokens,
# # #             'total_tokens': total_tokens,
# # #             'inference_duration_seconds': inference_duration,
# # #             'tokens_per_second': tokens_per_second,
# # #             'ttft_seconds': ttft_seconds,
# # #             'itl_seconds': itl_seconds,
# # #             'probability_sensitive': None,
# # #             'cpu_avg_percent': resource_usage.get('cpu_avg'),
# # #             'cpu_peak_percent': resource_usage.get('cpu_peak'),
# # #             'ram_avg_mb': resource_usage.get('ram_avg'),
# # #             'ram_peak_mb': resource_usage.get('ram_peak'),
# # #             'vram_avg_mb': resource_usage.get('vram_avg'),
# # #             'vram_peak_mb': resource_usage.get('vram_peak'),
# # #             'avg_power_watts': resource_usage.get('avg_power_watts'),
# # #             'energy_joules': resource_usage.get('energy_joules'),
# # #             'error': error,
# # #         }
# # #     # def generate(self, prompt: str) -> Dict[str, Any]:
# # #     #     """
# # #     #     Perform an inference with streaming, recording TTFT and ITL.
# # #     #     Logprobs extraction is DISABLED globally to improve speed and avoid errors.
# # #     #     """
# # #     #     start_time = time.time()
# # #     #     self.resource_monitor.start()
# # #     #     error = None
# # #     #     raw_output = None
# # #     #     prompt_tokens = output_tokens = total_tokens = None
# # #     #     ttft_seconds = None
# # #     #     itl_seconds = None
# # #     #     chunks: List[Dict] = []

# # #     #     try:
# # #     #         # --- NO logprobs requested for maximum speed ---
# # #     #         stream = ollama.generate(
# # #     #             model=self.model_tag,
# # #     #             prompt=prompt,
# # #     #             options=self.generation_config,
# # #     #             stream=True
# # #     #             # logprobs parameter removed entirely
# # #     #         )
# # #     #         first_chunk_time = None
# # #     #         prev_chunk_time = None
# # #     #         chunk_timestamps = []

# # #     #         for chunk in stream:
# # #     #             if first_chunk_time is None:
# # #     #                 first_chunk_time = time.time()
# # #     #                 ttft_seconds = first_chunk_time - start_time
# # #     #             else:
# # #     #                 current_time = time.time()
# # #     #                 chunk_timestamps.append(current_time - prev_chunk_time if prev_chunk_time else 0)
# # #     #             prev_chunk_time = time.time()
# # #     #             chunks.append(chunk)

# # #     #         if len(chunk_timestamps) > 0:
# # #     #             itl_seconds = sum(chunk_timestamps) / len(chunk_timestamps)

# # #     #         raw_output = ''.join([c.get('response', '') for c in chunks if isinstance(c, dict)])

# # #     #         if chunks and chunks[-1].get('done', False):
# # #     #             prompt_tokens = chunks[-1].get('prompt_eval_count')
# # #     #             output_tokens = chunks[-1].get('eval_count')
# # #     #             if prompt_tokens is not None and output_tokens is not None:
# # #     #                 total_tokens = prompt_tokens + output_tokens

# # #     #     except Exception as e:
# # #     #         error = str(e)
# # #     #         logger.error(f"Inference error: {e}")
# # #     #     finally:
# # #     #         resource_usage = self.resource_monitor.stop()
# # #     #         end_time = time.time()
# # #     #         inference_duration = end_time - start_time

# # #     #     tokens_per_second = None
# # #     #     if output_tokens is not None and inference_duration > 0:
# # #     #         tokens_per_second = output_tokens / inference_duration

# # #     #     return {
# # #     #         'raw_output': raw_output,
# # #     #         'prompt_tokens': prompt_tokens,
# # #     #         'output_tokens': output_tokens,
# # #     #         'total_tokens': total_tokens,
# # #     #         'inference_duration_seconds': inference_duration,
# # #     #         'tokens_per_second': tokens_per_second,
# # #     #         'ttft_seconds': ttft_seconds,
# # #     #         'itl_seconds': itl_seconds,
# # #     #         'probability_sensitive': None,   # Disabled
# # #     #         'cpu_avg_percent': resource_usage.get('cpu_avg'),
# # #     #         'cpu_peak_percent': resource_usage.get('cpu_peak'),
# # #     #         'ram_avg_mb': resource_usage.get('ram_avg'),
# # #     #         'ram_peak_mb': resource_usage.get('ram_peak'),
# # #     #         'vram_avg_mb': resource_usage.get('vram_avg'),
# # #     #         'vram_peak_mb': resource_usage.get('vram_peak'),
# # #     #         'avg_power_watts': resource_usage.get('avg_power_watts'),
# # #     #         'energy_joules': resource_usage.get('energy_joules'),
# # #     #         'error': error,
# # #     #     }

# # # # import ollama
# # # # import time
# # # # import logging
# # # # from typing import Dict, Any, List, Optional
# # # # from .resources import ResourceMonitor

# # # # logger = logging.getLogger(__name__)

# # # # class OllamaClient:
# # # #     def __init__(self, model_tag: str, generation_config: Dict, resource_sample_interval: float = 0.1):
# # # #         self.model_tag = model_tag
# # # #         self.generation_config = generation_config
# # # #         self.resource_monitor = ResourceMonitor(sample_interval=resource_sample_interval)

# # # #     def warm_up(self):
# # # #         logger.info(f"Warming up model {self.model_tag}...")
# # # #         dummy_prompt = "Hello, world."
# # # #         try:
# # # #             ollama.generate(model=self.model_tag, prompt=dummy_prompt, options=self.generation_config)
# # # #             logger.info("Warm-up completed.")
# # # #         except Exception as e:
# # # #             logger.error(f"Warm-up failed: {e}")
# # # #             raise

# # # #     def generate(self, prompt: str) -> Dict[str, Any]:
# # # #         start_time = time.time()
# # # #         self.resource_monitor.start()
# # # #         error = None
# # # #         raw_output = None
# # # #         prompt_tokens = output_tokens = total_tokens = None
# # # #         ttft_seconds = None
# # # #         itl_seconds = None
# # # #         probability_sensitive = None
# # # #         chunks: List[Dict] = []

# # # #         try:
# # # #             # --- Pass logprobs as TOP-LEVEL parameters ---
# # # #             stream = ollama.generate(
# # # #                 model=self.model_tag,
# # # #                 prompt=prompt,
# # # #                 options=self.generation_config,
# # # #                 stream=True,
# # # #                 logprobs=True,
# # # #                 top_logprobs=10
# # # #             )
# # # #             first_chunk_time = None
# # # #             prev_chunk_time = None
# # # #             chunk_timestamps = []

# # # #             for chunk in stream:
# # # #                 if first_chunk_time is None:
# # # #                     first_chunk_time = time.time()
# # # #                     ttft_seconds = first_chunk_time - start_time
# # # #                 else:
# # # #                     current_time = time.time()
# # # #                     chunk_timestamps.append(current_time - prev_chunk_time if prev_chunk_time else 0)
# # # #                 prev_chunk_time = time.time()
# # # #                 chunks.append(chunk)

# # # #             if len(chunk_timestamps) > 0:
# # # #                 itl_seconds = sum(chunk_timestamps) / len(chunk_timestamps)

# # # #             raw_output = ''.join([c.get('response', '') for c in chunks if isinstance(c, dict)])

# # # #             if chunks and chunks[-1].get('done', False):
# # # #                 prompt_tokens = chunks[-1].get('prompt_eval_count')
# # # #                 output_tokens = chunks[-1].get('eval_count')
# # # #                 if prompt_tokens is not None and output_tokens is not None:
# # # #                     total_tokens = prompt_tokens + output_tokens

# # # #             # --- Extract logprobs (robust to different response structures) ---
# # # #             for chunk in chunks:
# # # #                 if not isinstance(chunk, dict):
# # # #                     continue
# # # #                 logprobs_data = chunk.get('logprobs')
# # # #                 if not logprobs_data:
# # # #                     continue

# # # #                 # Ollama can return logprobs as a dict with 'top_logprobs' or as a list of tokens
# # # #                 top_logprobs = None
# # # #                 if isinstance(logprobs_data, dict):
# # # #                     top_logprobs = logprobs_data.get('top_logprobs')
# # # #                 elif isinstance(logprobs_data, list):
# # # #                     # Sometimes logprobs is a list of token objects, each with 'token' and 'logprob'
# # # #                     top_logprobs = logprobs_data

# # # #                 if not top_logprobs:
# # # #                     continue

# # # #                 sensitive_logprob = None
# # # #                 non_sensitive_logprob = None

# # # #                 # Iterate through top_logprobs (list of dicts with 'token' and 'logprob')
# # # #                 for item in top_logprobs:
# # # #                     if not isinstance(item, dict):
# # # #                         continue
# # # #                     token = item.get('token', '')
# # # #                     logprob = item.get('logprob', -float('inf'))
# # # #                     if 'sensitive' in token.lower():
# # # #                         sensitive_logprob = logprob
# # # #                     elif 'non_sensitive' in token.lower() or 'non-sensitive' in token.lower():
# # # #                         non_sensitive_logprob = logprob

# # # #                 if sensitive_logprob is not None and non_sensitive_logprob is not None:
# # # #                     import math
# # # #                     prob_s = math.exp(sensitive_logprob)
# # # #                     prob_ns = math.exp(non_sensitive_logprob)
# # # #                     probability_sensitive = prob_s / (prob_s + prob_ns)
# # # #                     break  # success, stop searching
# # # #                 elif sensitive_logprob is not None:
# # # #                     probability_sensitive = 1.0
# # # #                     break

# # # #             # Fallback
# # # #             if probability_sensitive is None:
# # # #                 probability_sensitive = 0.5
# # # #                 logger.warning(f"Could not find 'sensitive' token in logprobs for {self.model_tag}. Using 0.5 fallback.")

# # # #         except Exception as e:
# # # #             error = str(e)
# # # #             logger.error(f"Inference error: {e}")
# # # #         finally:
# # # #             resource_usage = self.resource_monitor.stop()
# # # #             end_time = time.time()
# # # #             inference_duration = end_time - start_time

# # # #         tokens_per_second = None
# # # #         if output_tokens is not None and inference_duration > 0:
# # # #             tokens_per_second = output_tokens / inference_duration

# # # #         return {
# # # #             'raw_output': raw_output,
# # # #             'prompt_tokens': prompt_tokens,
# # # #             'output_tokens': output_tokens,
# # # #             'total_tokens': total_tokens,
# # # #             'inference_duration_seconds': inference_duration,
# # # #             'tokens_per_second': tokens_per_second,
# # # #             'ttft_seconds': ttft_seconds,
# # # #             'itl_seconds': itl_seconds,
# # # #             'probability_sensitive': probability_sensitive,
# # # #             'cpu_avg_percent': resource_usage.get('cpu_avg'),
# # # #             'cpu_peak_percent': resource_usage.get('cpu_peak'),
# # # #             'ram_avg_mb': resource_usage.get('ram_avg'),
# # # #             'ram_peak_mb': resource_usage.get('ram_peak'),
# # # #             'vram_avg_mb': resource_usage.get('vram_avg'),
# # # #             'vram_peak_mb': resource_usage.get('vram_peak'),
# # # #             'avg_power_watts': resource_usage.get('avg_power_watts'),
# # # #             'energy_joules': resource_usage.get('energy_joules'),
# # # #             'error': error,
# # # #         }