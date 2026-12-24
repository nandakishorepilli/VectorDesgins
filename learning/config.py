"""Conservative hardware defaults for the future local training phase."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingPlan:
    max_canvas_size: int = 256
    max_primitives: int = 32
    batch_size: int = 1
    gradient_accumulation_steps: int = 16
    mixed_precision: bool = True
    num_workers: int = 0


DEFAULT_PLAN = TrainingPlan()
