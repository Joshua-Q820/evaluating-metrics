import psutil
import time
import threading
import logging
from typing import Dict, Optional, List

logger = logging.getLogger(__name__)

# ---- NVML import with fallback ----
HAS_NVML = False
nvml = None
try:
    import nvidia_ml_py as nvml
    nvml.nvmlInit()
    HAS_NVML = True
    logger.info("Using nvidia-ml-py for VRAM and power monitoring.")
except ImportError:
    try:
        import pynvml as nvml
        nvml.nvmlInit()
        HAS_NVML = True
        logger.info("Using pynvml for VRAM and power monitoring.")
    except ImportError:
        logger.warning("No NVIDIA ML library found; VRAM and power monitoring disabled.")

class ResourceMonitor:
    def __init__(self, sample_interval: float = 0.1, baseline: Optional[Dict] = None):
        self.sample_interval = sample_interval
        self.baseline = baseline or {}
        self.sampling = False
        self.thread = None
        self.samples: List[Dict] = []

    def _sample(self):
        while self.sampling:
            sample = self._get_current_usage()
            self.samples.append(sample)
            time.sleep(self.sample_interval)

    def _get_current_usage(self) -> Dict:
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        ram_used = mem.used / (1024 * 1024)
        vram_used = None
        power_watts = None
        if HAS_NVML:
            try:
                handle = nvml.nvmlDeviceGetHandleByIndex(0)
                info = nvml.nvmlDeviceGetMemoryInfo(handle)
                vram_used = info.used / (1024 * 1024)
                # Power usage in milliwatts, convert to watts
                power_mw = nvml.nvmlDeviceGetPowerUsage(handle)
                power_watts = power_mw / 1000.0
            except Exception:
                pass
        return {
            'cpu_percent': cpu,
            'ram_used_mb': ram_used,
            'vram_used_mb': vram_used,
            'power_watts': power_watts
        }

    def start(self):
        if self.sampling:
            return
        self.sampling = True
        self.samples = []
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def stop(self, inference_duration: float = None) -> Dict:
        self.sampling = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if not self.samples:
            return {
                'cpu_avg': None, 'cpu_peak': None,
                'ram_avg': None, 'ram_peak': None,
                'vram_avg': None, 'vram_peak': None,
                'avg_power_watts': None, 'energy_joules': None,
            }
        cpu_vals = [s['cpu_percent'] for s in self.samples if s['cpu_percent'] is not None]
        ram_vals = [s['ram_used_mb'] for s in self.samples if s['ram_used_mb'] is not None]
        vram_vals = [s['vram_used_mb'] for s in self.samples if s['vram_used_mb'] is not None]
        power_vals = [s['power_watts'] for s in self.samples if s['power_watts'] is not None]

        avg_power = sum(power_vals)/len(power_vals) if power_vals else None
        energy = None
        if avg_power is not None and inference_duration is not None:
            energy = avg_power * inference_duration  # Joules

        return {
            'cpu_avg': sum(cpu_vals)/len(cpu_vals) if cpu_vals else None,
            'cpu_peak': max(cpu_vals) if cpu_vals else None,
            'ram_avg': sum(ram_vals)/len(ram_vals) if ram_vals else None,
            'ram_peak': max(ram_vals) if ram_vals else None,
            'vram_avg': sum(vram_vals)/len(vram_vals) if vram_vals else None,
            'vram_peak': max(vram_vals) if vram_vals else None,
            'avg_power_watts': avg_power,
            'energy_joules': energy,
        }

# import psutil
# import time
# import threading
# import logging
# from typing import Dict, Optional, List

# logger = logging.getLogger(__name__)

# try:
#     import pynvml
#     pynvml.nvmlInit()
#     HAS_NVML = True
# except (ImportError, Exception):
#     HAS_NVML = False
#     logger.warning("pynvml not available; VRAM monitoring disabled.")

# class ResourceMonitor:
#     def __init__(self, sample_interval: float = 0.1, baseline: Optional[Dict] = None):
#         self.sample_interval = sample_interval
#         self.baseline = baseline or {}
#         self.sampling = False
#         self.thread = None
#         self.samples: List[Dict] = []

#     def _sample(self):
#         while self.sampling:
#             sample = self._get_current_usage()
#             self.samples.append(sample)
#             time.sleep(self.sample_interval)

#     def _get_current_usage(self) -> Dict:
#         cpu = psutil.cpu_percent(interval=None)
#         mem = psutil.virtual_memory()
#         ram_used = mem.used / (1024 * 1024)
#         vram_used = None
#         if HAS_NVML:
#             try:
#                 handle = pynvml.nvmlDeviceGetHandleByIndex(0)
#                 info = pynvml.nvmlDeviceGetMemoryInfo(handle)
#                 vram_used = info.used / (1024 * 1024)
#             except Exception:
#                 pass
#         return {'cpu_percent': cpu, 'ram_used_mb': ram_used, 'vram_used_mb': vram_used}

#     def start(self):
#         if self.sampling:
#             return
#         self.sampling = True
#         self.samples = []
#         self.thread = threading.Thread(target=self._sample, daemon=True)
#         self.thread.start()

#     def stop(self) -> Dict:
#         self.sampling = False
#         if self.thread:
#             self.thread.join(timeout=1.0)
#         if not self.samples:
#             return {
#                 'cpu_avg': None, 'cpu_peak': None,
#                 'ram_avg': None, 'ram_peak': None,
#                 'vram_avg': None, 'vram_peak': None,
#             }
#         cpu_vals = [s['cpu_percent'] for s in self.samples if s['cpu_percent'] is not None]
#         ram_vals = [s['ram_used_mb'] for s in self.samples if s['ram_used_mb'] is not None]
#         vram_vals = [s['vram_used_mb'] for s in self.samples if s['vram_used_mb'] is not None]

#         # If we have a baseline, subtract it (but only if baseline is provided)
#         # We'll just return raw values; baseline subtraction is a later decision.
#         return {
#             'cpu_avg': sum(cpu_vals)/len(cpu_vals) if cpu_vals else None,
#             'cpu_peak': max(cpu_vals) if cpu_vals else None,
#             'ram_avg': sum(ram_vals)/len(ram_vals) if ram_vals else None,
#             'ram_peak': max(ram_vals) if ram_vals else None,
#             'vram_avg': sum(vram_vals)/len(vram_vals) if vram_vals else None,
#             'vram_peak': max(vram_vals) if vram_vals else None,
#         }