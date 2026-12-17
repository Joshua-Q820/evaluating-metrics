import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

def compute_config_fingerprint(config: Dict) -> str:
    """Create a fingerprint of the experiment configuration to avoid checkpoint reuse."""
    # Extract only relevant keys that affect experimental outcome
    relevant = {
        'dataset': config.get('dataset', {}),
        'experiment': config.get('experiment', {}),
        'models': config.get('models', []),
        'output': {
            k: v for k, v in config.get('output', {}).items()
            if k not in ['results_dir', 'logs_dir', 'validation_subdir', 'full_subdir']
        }
    }
    # Sort to ensure consistency
    json_str = json.dumps(relevant, sort_keys=True)
    return hashlib.md5(json_str.encode('utf-8')).hexdigest()[:8]

def atomic_write_file(data: Any, path: Path, mode='w'):
    """Write data atomically to a file using a temporary file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix='.tmp_')
    try:
        with os.fdopen(fd, mode) as f:
            if isinstance(data, str):
                f.write(data)
            else:
                json.dump(data, f, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise