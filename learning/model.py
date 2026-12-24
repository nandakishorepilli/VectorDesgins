"""Small conditional Transformer for offline text-to-vector programs."""
from __future__ import annotations

from dataclasses import asdict, dataclass

try:  # Keep the rest of VectorMind usable without the optional ML dependency.
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised by installation guidance
    torch = None
    nn = None


def require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for ML features. Install a Windows CUDA build matching your NVIDIA driver, or a CPU build, from pytorch.org. VectorMind does not auto-download it.")


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int = 192
    nhead: int = 4
    encoder_layers: int = 2
    decoder_layers: int = 2
    dim_feedforward: int = 768
    dropout: float = 0.1
    max_text_tokens: int = 64
    max_vector_tokens: int = 512

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


if nn is not None:
    class TextToVectorTransformer(nn.Module):
        """Encoder-decoder Transformer; ~3M parameters with the default grammar."""
        def __init__(self, config: ModelConfig):
            super().__init__()
            self.config = config
            self.embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=0)
            self.text_position = nn.Embedding(config.max_text_tokens, config.d_model)
            self.vector_position = nn.Embedding(config.max_vector_tokens, config.d_model)
            encoder = nn.TransformerEncoderLayer(config.d_model, config.nhead, config.dim_feedforward, config.dropout, batch_first=True, norm_first=True)
            decoder = nn.TransformerDecoderLayer(config.d_model, config.nhead, config.dim_feedforward, config.dropout, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(encoder, config.encoder_layers)
            self.decoder = nn.TransformerDecoder(decoder, config.decoder_layers)
            self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)

        def _embed(self, ids, position):
            positions = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
            return self.embedding(ids) + position(positions)

        def forward(self, text_ids, vector_input_ids):
            text_padding = text_ids.eq(0); vector_padding = vector_input_ids.eq(0)
            memory = self.encoder(self._embed(text_ids, self.text_position), src_key_padding_mask=text_padding)
            length = vector_input_ids.size(1)
            causal = torch.triu(torch.ones(length, length, device=vector_input_ids.device, dtype=torch.bool), diagonal=1)
            decoded = self.decoder(self._embed(vector_input_ids, self.vector_position), memory, tgt_mask=causal, tgt_key_padding_mask=vector_padding, memory_key_padding_mask=text_padding)
            return self.output(decoded)
else:
    class TextToVectorTransformer:  # type: ignore[no-redef]
        def __init__(self, config: ModelConfig):
            require_torch()
