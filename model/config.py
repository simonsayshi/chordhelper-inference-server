from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 1035
    d_model: int = 64
    n_heads: int = 8
    n_layers: int = 6
    max_seq_len: int = 256
    dropout: float = 0.0