"""Portable JSONL record format; no datasets are downloaded automatically."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json


@dataclass(frozen=True)
class VectorTrainingRecord:
    prompt: str
    svg: str
    split: str = "train"
    license_note: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)
