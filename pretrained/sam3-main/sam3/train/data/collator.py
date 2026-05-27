# Minimal stub for inference-only usage
from typing import Any, Dict, List

class BatchedDatapoint:
    """Minimal BatchedDatapoint stub for inference."""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

def collate_fn_api(batch: List[Dict[str, Any]]) -> BatchedDatapoint:
    return BatchedDatapoint(**batch[0]) if batch else BatchedDatapoint()
