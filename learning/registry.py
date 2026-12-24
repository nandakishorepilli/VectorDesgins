"""Local model registry with explicit evaluation-gated promotion and rollback."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any


_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ModelRegistry:
    def __init__(self, path: str | Path = "model_registry.json"):
        self.path = Path(path)

    def _read(self) -> dict[str, Any]:
        if not self.path.exists(): return {"schema_version": "1.0", "active_version": None, "models": [], "history": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, registry: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp"); temporary.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8"); temporary.replace(self.path)

    def list_models(self) -> list[dict[str, Any]]: return self._read()["models"]
    def active(self) -> dict[str, Any] | None:
        registry = self._read(); return next((item for item in registry["models"] if item["version"] == registry["active_version"]), None)

    def register(self, version: str, checkpoint_path: str, dataset_version: str, metrics: dict[str, Any], training_run: str) -> None:
        if not isinstance(version, str) or not _VERSION.fullmatch(version): raise ValueError("Model version is invalid.")
        if not isinstance(checkpoint_path, str) or not Path(checkpoint_path).is_file(): raise ValueError("Registering a model requires an existing local checkpoint file.")
        if not isinstance(dataset_version, str) or not dataset_version.strip() or not isinstance(training_run, str) or not training_run.strip(): raise ValueError("Dataset version and training run are required.")
        if not isinstance(metrics, dict) or not metrics: raise ValueError("Registration requires recorded evaluation metrics.")
        registry = self._read()
        if any(item["version"] == version for item in registry["models"]): raise ValueError(f"Model version already registered: {version}")
        registry["models"].append({"version": version, "checkpoint_path": checkpoint_path, "dataset_version": dataset_version, "metrics": metrics, "training_run": training_run, "status": "candidate", "registered_at": datetime.now(timezone.utc).isoformat()})
        registry["history"].append({"action": "registered", "version": version, "at": datetime.now(timezone.utc).isoformat()}); self._write(registry)

    def promote(self, version: str, reviewer: str, benchmark_comparison: dict[str, Any], passes: bool) -> None:
        if not isinstance(reviewer, str) or not reviewer.strip() or passes is not True or not isinstance(benchmark_comparison, dict) or not benchmark_comparison:
            raise ValueError("Promotion requires a named reviewer and a passing benchmark comparison.")
        registry = self._read(); candidate = next((item for item in registry["models"] if item["version"] == version), None)
        if candidate is None or candidate["status"] != "candidate": raise ValueError("Only a registered candidate can be promoted.")
        prior = registry["active_version"]
        if prior:
            next(item for item in registry["models"] if item["version"] == prior)["status"] = "superseded"
        candidate["status"] = "active"; candidate["promoted_by"] = reviewer; candidate["benchmark_comparison"] = benchmark_comparison; registry["active_version"] = version
        registry["history"].append({"action": "promoted", "version": version, "previous_version": prior, "reviewer": reviewer, "at": datetime.now(timezone.utc).isoformat()}); self._write(registry)

    def rollback(self, version: str, reviewer: str, reason: str) -> None:
        if not isinstance(reviewer, str) or not isinstance(reason, str) or not reviewer.strip() or not reason.strip(): raise ValueError("Rollback requires a named reviewer and reason.")
        registry = self._read(); target = next((item for item in registry["models"] if item["version"] == version), None)
        if target is None or target["status"] != "superseded": raise ValueError("Rollback target must be a previously promoted, superseded model.")
        prior = registry["active_version"]
        if prior: next(item for item in registry["models"] if item["version"] == prior)["status"] = "superseded"
        target["status"] = "active"; registry["active_version"] = version
        registry["history"].append({"action": "rolled_back", "version": version, "previous_version": prior, "reviewer": reviewer, "reason": reason, "at": datetime.now(timezone.utc).isoformat()}); self._write(registry)
