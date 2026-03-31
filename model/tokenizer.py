import json
from pathlib import Path
from typing import Dict, List


class ChordTokenizer:
    def __init__(self, mapping_path: str):
        self.mapping_path = Path(mapping_path)
        self.id_to_aliases: Dict[int, List[str]] = self._load_mapping()
        self.id_to_token: Dict[int, str] = {
            idx: aliases[0] for idx, aliases in self.id_to_aliases.items()
        }

        # reverse mapping for encoding:
        # 1. canonical chord -> id
        # 2. alias -> id
        self.token_to_id: Dict[str, int] = {}
        for idx, aliases in self.id_to_aliases.items():
            for alias in aliases:
                if alias not in self.token_to_id:
                    self.token_to_id[alias] = idx

        self.vocab_size = len(self.id_to_aliases)

    def _load_mapping(self) -> Dict[int, List[str]]:
        with open(self.mapping_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        parsed: Dict[int, List[str]] = {}
        for k, v in raw.items():
            parsed[int(k)] = v
        return parsed

    def encode(self, chords: List[str]) -> List[int]:
        ids = []
        for chord in chords:
            if chord not in self.token_to_id:
                raise ValueError(f"Unknown chord: {chord}")
            ids.append(self.token_to_id[chord])
        return ids

    def decode(self, token_ids: List[int]) -> List[str]:
        chords = []
        for tid in token_ids:
            chords.append(self.id_to_token.get(tid, f"<UNK_{tid}>"))
        return chords

    def decode_one(self, token_id: int) -> str:
        return self.id_to_token.get(token_id, f"<UNK_{token_id}>")
