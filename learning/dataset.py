"""PyTorch adapter for reviewed VectorMind dataset samples."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from data.dataset import assign_splits, load_samples
from learning.model import require_torch
from learning.tokenizer import VectorTokenizer


class TextVectorDataset:
    def __init__(self, dataset_dir: str | Path, tokenizer: VectorTokenizer, split: str, max_text_tokens: int = 64, max_vector_tokens: int = 512):
        samples = assign_splits(list(load_samples(dataset_dir)))
        self.samples = [sample for sample in samples if sample["split"] == split]
        self.tokenizer, self.max_text_tokens, self.max_vector_tokens = tokenizer, max_text_tokens, max_vector_tokens

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        return {"sample_id": sample["sample_id"], "text_ids": self.tokenizer.encode_text(sample["description"], self.max_text_tokens), "vector_ids": self.tokenizer.encode_vector(sample["vector"], self.max_vector_tokens)}


def collate_batch(items: list[dict[str, Any],], pad_id: int = 0):
    require_torch()
    import torch
    def pad(key: str):
        length = max(len(item[key]) for item in items)
        return torch.tensor([item[key] + [pad_id] * (length - len(item[key])) for item in items], dtype=torch.long)
    return {"sample_ids": [item["sample_id"] for item in items], "text_ids": pad("text_ids"), "vector_ids": pad("vector_ids")}
