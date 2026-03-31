import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from model.config import ModelConfig
from model.checkpoint import load_model_from_state_dict
from model.tokenizer import ChordTokenizer

def main():
    config = ModelConfig(
        vocab_size=1035,
        d_model=64,
        n_heads=8,
        n_layers=6,
        max_seq_len=256,
        dropout=0.0,
    )

    tokenizer = ChordTokenizer("model/token_to_chord.json")
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    model = load_model_from_state_dict(
        checkpoint_path="checkpoints/TransformerS.pt",
        config=config,
        use_fp16=False,
    )
    print("Model loaded successfully.")
    print(model.__class__.__name__)


if __name__ == "__main__":
    main()
