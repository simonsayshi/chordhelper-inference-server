import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from model.config import ModelConfig
from model.checkpoint import load_model_from_state_dict
from model.tokenizer import ChordTokenizer
from server.generation import generate


ROOT = Path(__file__).resolve().parents[1]


def main():

    config = ModelConfig(
        vocab_size=1035,
        d_model=64,
        n_heads=8,
        n_layers=6,
        max_seq_len=256,
        dropout=0.0,
    )

    tokenizer = ChordTokenizer(ROOT / "model" / "token_to_chord.json")

    model = load_model_from_state_dict(
        ROOT / "checkpoints" / "TransformerS.pt",
        config,
        use_fp16=False,
    )

    device = "cuda" if model.embedding.weight.is_cuda else "cpu"

    result = generate(
        model,
        tokenizer,
        prompt=["C", "Am", "F"],
        max_new_tokens=12,
        temperature=0.8,
        top_k=5,
        device=device,
    )

    print("Generated:")
    print(result)


if __name__ == "__main__":
    main()
