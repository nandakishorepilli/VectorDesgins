"""Offline, memory-conscious trainer for the compact vector Transformer."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import json
from pathlib import Path
import random
from typing import Any

import numpy as np

from data.dataset import load_samples
from learning.checkpoint_manager import CheckpointManager
from learning.dataset import TextVectorDataset, collate_batch
from learning.model import ModelConfig, TextToVectorTransformer, require_torch
from learning.tokenizer import VectorTokenizer


@dataclass(frozen=True)
class TrainConfig:
    dataset_dir: str
    output_dir: str = "checkpoints"
    version: str = "v0.1"
    epochs: int = 20
    batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 3e-4
    seed: int = 42
    device: str = "auto"
    mixed_precision: bool = True
    max_text_tokens: int = 64
    max_vector_tokens: int = 512
    resume: str | None = None


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    require_torch(); import torch
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> str:
    require_torch(); import torch
    if requested == "auto": return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA was requested but is unavailable.")
    return requested


def _loader(dataset, batch_size: int, shuffle: bool, pad_id: int):
    require_torch(); import torch
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=False, collate_fn=lambda batch: collate_batch(batch, pad_id))


def _loss(model, batch, device, criterion):
    import torch
    text, vector = batch["text_ids"].to(device), batch["vector_ids"].to(device)
    logits = model(text, vector[:, :-1])
    return criterion(logits.reshape(-1, logits.size(-1)), vector[:, 1:].reshape(-1))


def train(config: TrainConfig) -> dict[str, Any]:
    if config.batch_size < 1 or config.gradient_accumulation_steps < 1 or config.epochs < 1:
        raise ValueError("epochs, batch_size, and gradient accumulation must be positive.")
    samples = list(load_samples(config.dataset_dir))
    if not samples:
        raise RuntimeError("No validated samples exist. Import licensed, reviewed SVGs before training.")
    require_torch(); import torch
    tokenizer_path = Path(config.output_dir) / f"{config.version}-tokenizer.json"
    tokenizer = VectorTokenizer.build(sample["description"] for sample in samples)
    train_data = TextVectorDataset(config.dataset_dir, tokenizer, "train", config.max_text_tokens, config.max_vector_tokens)
    valid_data = TextVectorDataset(config.dataset_dir, tokenizer, "validation", config.max_text_tokens, config.max_vector_tokens)
    if not train_data:
        raise RuntimeError("The deterministic split contains no training examples.")
    set_seed(config.seed); device = select_device(config.device)
    model_config = ModelConfig(vocab_size=tokenizer.vocab_size, max_text_tokens=config.max_text_tokens, max_vector_tokens=config.max_vector_tokens)
    model = TextToVectorTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=config.mixed_precision and device == "cuda")
    manager = CheckpointManager(config.output_dir); start_epoch = 0
    if config.resume:
        saved = manager.load(config.resume, device); model.load_state_dict(saved["model_state"]); optimizer.load_state_dict(saved["optimizer_state"]); scaler.load_state_dict(saved.get("scaler_state", {})); start_epoch = int(saved.get("epoch", 0))
    criterion = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    logs = []
    for epoch in range(start_epoch, config.epochs):
        model.train(); optimizer.zero_grad(set_to_none=True); total = 0.0
        for step, batch in enumerate(_loader(train_data, config.batch_size, True, tokenizer.pad_id), 1):
            with torch.autocast(device_type=device, enabled=scaler.is_enabled()): loss = _loss(model, batch, device, criterion) / config.gradient_accumulation_steps
            scaler.scale(loss).backward(); total += loss.item() * config.gradient_accumulation_steps
            if step % config.gradient_accumulation_steps == 0 or step == len(_loader(train_data, config.batch_size, True, tokenizer.pad_id)):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        validation_loss = None
        if len(valid_data):
            model.eval(); values = []
            with torch.no_grad():
                for batch in _loader(valid_data, config.batch_size, False, tokenizer.pad_id): values.append(_loss(model, batch, device, criterion).item())
            validation_loss = sum(values) / len(values)
        metrics = {"epoch": epoch + 1, "train_loss": total / len(train_data), "validation_loss": validation_loss, "device": device}
        logs.append(metrics); tokenizer_path.parent.mkdir(parents=True, exist_ok=True); tokenizer.save(tokenizer_path)
        manager.save(f"{config.version}-epoch{epoch + 1:03d}", {"epoch": epoch + 1, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(), "model_config": model_config.to_dict(), "tokenizer_path": str(tokenizer_path), "train_config": asdict(config)}, metrics)
    Path(config.output_dir).mkdir(parents=True, exist_ok=True); (Path(config.output_dir) / f"{config.version}-training-log.json").write_text(json.dumps(logs, indent=2) + "\n", encoding="utf-8")
    return {"epochs": logs, "tokenizer": str(tokenizer_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("dataset_dir"); parser.add_argument("--output-dir", default="checkpoints"); parser.add_argument("--version", default="v0.1"); parser.add_argument("--epochs", type=int, default=20); parser.add_argument("--batch-size", type=int, default=1); parser.add_argument("--gradient-accumulation", type=int, default=16); parser.add_argument("--learning-rate", type=float, default=3e-4); parser.add_argument("--seed", type=int, default=42); parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda")); parser.add_argument("--no-amp", action="store_true"); parser.add_argument("--resume")
    args = parser.parse_args(); print(json.dumps(train(TrainConfig(dataset_dir=args.dataset_dir, output_dir=args.output_dir, version=args.version, epochs=args.epochs, batch_size=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation, learning_rate=args.learning_rate, seed=args.seed, device=args.device, mixed_precision=not args.no_amp, resume=args.resume)), indent=2))
