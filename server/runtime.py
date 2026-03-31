from pathlib import Path

from model.config import ModelConfig
from model.checkpoint import load_model_from_state_dict
from model.tokenizer import ChordTokenizer
from server.batcher import DynamicBatcher


class InferenceRuntime:
    def __init__(self):
        root = Path(__file__).resolve().parents[1]

        self.config = ModelConfig(
            vocab_size=1035,
            d_model=64,
            n_heads=8,
            n_layers=6,
            max_seq_len=256,
            dropout=0.0,
        )

        self.tokenizer = ChordTokenizer(root / "model" / "token_to_chord.json")
        self.model = load_model_from_state_dict(
            root / "checkpoints" / "TransformerS.pt",
            self.config,
            use_fp16=False,
        )

        self.device = "cuda" if self.model.embedding.weight.is_cuda else "cpu"

        self.batcher = DynamicBatcher(
            runtime=self,
            max_batch_size=8,
            max_wait_ms=10,
        )
