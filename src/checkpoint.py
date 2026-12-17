import json
import os
from pathlib import Path
from typing import Set, Tuple, Dict
from .experiment_utils import atomic_write_file

class Checkpoint:
    def __init__(self, filepath: Path, experiment_fingerprint: str):
        self.filepath = filepath
        self.fingerprint = experiment_fingerprint
        self.data = self._load_or_create()

    def _load_or_create(self) -> Dict:
        if self.filepath.exists():
            with open(self.filepath, 'r') as f:
                data = json.load(f)
            # Verify fingerprint matches
            if data.get('fingerprint') != self.fingerprint:
                raise ValueError(f"Checkpoint fingerprint mismatch: expected {self.fingerprint}, got {data.get('fingerprint')}")
            return data
        else:
            return {
                'fingerprint': self.fingerprint,
                'completed': [],   # list of "model_tag:record_id:run_id"
                'failed': [],
                'metadata': {}
            }

    def save(self):
        atomic_write_file(self.data, self.filepath)

    def is_completed(self, model_tag: str, record_id: str, run_id: int) -> bool:
        key = f"{model_tag}:{record_id}:{run_id}"
        return key in self.data['completed']

    def is_failed(self, model_tag: str, record_id: str, run_id: int) -> bool:
        key = f"{model_tag}:{record_id}:{run_id}"
        return key in self.data['failed']

    def mark_completed(self, model_tag: str, record_id: str, run_id: int):
        key = f"{model_tag}:{record_id}:{run_id}"
        if key not in self.data['completed']:
            self.data['completed'].append(key)
        if key in self.data['failed']:
            self.data['failed'].remove(key)
        self.save()

    def mark_failed(self, model_tag: str, record_id: str, run_id: int, error_msg: str = ""):
        key = f"{model_tag}:{record_id}:{run_id}"
        if key not in self.data['failed']:
            self.data['failed'].append(key)
        self.save()

    def clear_failed(self, model_tag: str, record_id: str, run_id: int):
        key = f"{model_tag}:{record_id}:{run_id}"
        if key in self.data['failed']:
            self.data['failed'].remove(key)
            self.save()

    def get_completed_set(self) -> Set[Tuple[str, str, int]]:
        result = set()
        for key in self.data['completed']:
            parts = key.split(':')
            if len(parts) == 3:
                result.add((parts[0], parts[1], int(parts[2])))
        return result