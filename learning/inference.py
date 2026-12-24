"""Safe local autoregressive inference into validated VectorMind geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from learning.checkpoint_manager import CheckpointManager
from learning.model import ModelConfig, TextToVectorTransformer, require_torch
from learning.tokenizer import VectorTokenizer
from vector_engine.svg_generator import document_to_svg


def load_model(checkpoint: str | Path, checkpoints_dir: str | Path = "checkpoints", device: str = "cpu"):
    require_torch(); import torch
    saved = CheckpointManager(checkpoints_dir).load(checkpoint, device)
    tokenizer = VectorTokenizer.load(saved["tokenizer_path"])
    model = TextToVectorTransformer(ModelConfig(**saved["model_config"])).to(device)
    model.load_state_dict(saved["model_state"]); model.eval()
    return model, tokenizer, saved


def generate(prompt: str, checkpoint: str | Path, checkpoints_dir: str | Path = "checkpoints", max_tokens: int = 512, device: str = "cpu") -> dict[str, Any]:
    """Generate locally and fail closed when the predicted program is invalid."""
    require_torch(); import torch
    model, tokenizer, _ = load_model(checkpoint, checkpoints_dir, device)
    text = torch.tensor([tokenizer.encode_text(prompt)], dtype=torch.long, device=device)
    generated = [tokenizer.bos_id, tokenizer.token_to_id["<doc>"]]
    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(max_tokens - len(generated)):
            logits = model(text, torch.tensor([generated], dtype=torch.long, device=device))
            next_id = int(logits[0, -1].argmax().item()); generated.append(next_id)
            if next_id == tokenizer.eos_id: break
    try:
        document = tokenizer.decode_vector(generated)
    except (ValueError, KeyError, IndexError) as exc:
        raise RuntimeError("Model prediction was structurally invalid and was safely rejected. More reviewed data/training is required.") from exc
    return {"document": document, "svg": document_to_svg(document), "generation_seconds": time.perf_counter() - started, "token_count": len(generated)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("prompt"); parser.add_argument("checkpoint"); parser.add_argument("--checkpoints-dir", default="checkpoints"); parser.add_argument("--output")
    args = parser.parse_args(); result = generate(args.prompt, args.checkpoint, args.checkpoints_dir)
    if args.output: Path(args.output).write_text(result["svg"], encoding="utf-8")
    else: print(json.dumps({key: value for key, value in result.items() if key != "svg"}, indent=2))
