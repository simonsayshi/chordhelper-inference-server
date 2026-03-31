from __future__ import annotations

from pathlib import Path
import torch

from model.config import ModelConfig
from model.model import Transformer


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_from_state_dict(checkpoint_path, config, use_fp16=False):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Transformer(
        config.d_model,
        config.n_heads,
        config.n_layers,
        config.max_seq_len,
        config.vocab_size,
    )

    state = torch.load(checkpoint_path, map_location="cpu")

    if "model_state_dict" in state:
        state = state["model_state_dict"]

    model.load_state_dict(state)
    for k, v in state.items():
        print(f"model original dtype: {v.dtype}")
        break
    model = model.to(device)

    if use_fp16 and device.type == "cuda":
        model = model.half()

    model.eval()

    return model
