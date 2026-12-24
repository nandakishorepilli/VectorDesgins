"""Versioned local checkpoint storage; checkpoints are never silently replaced."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from learning.model import require_torch


class CheckpointManager:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def save(self, version: str, state: dict[str, Any], metrics: dict[str, Any], allow_overwrite: bool = False) -> Path:
        require_torch(); import torch
        if not version or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in version):
            raise ValueError("Checkpoint version may contain only letters, numbers, '.', '_' and '-'.")
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{version}.pt"
        if target.exists() and not allow_overwrite:
            raise FileExistsError(f"Checkpoint already exists: {target}. Choose a new evaluated version.")
        payload = {**state, "checkpoint_version": version, "saved_at": datetime.now(timezone.utc).isoformat(), "metrics": metrics}
        temporary = target.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(target)
        target.with_suffix(".json").write_text(json.dumps({"checkpoint_version": version, "saved_at": payload["saved_at"], "metrics": metrics}, indent=2) + "\n", encoding="utf-8")
        return target

    def load(self, version_or_path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
        require_torch(); import torch
        path = Path(version_or_path)
        if not path.exists():
            path = self.directory / f"{version_or_path}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        # Checkpoints are local artifacts; never load untrusted files.
        return torch.load(path, map_location=map_location, weights_only=False)
