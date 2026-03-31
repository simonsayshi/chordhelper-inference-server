import torch


class LayerKVCache:
    def __init__(self, k=None, v=None):
        self.k = k  # [B, H, T, D]
        self.v = v  # [B, H, T, D]

    @property
    def seq_len(self):
        if self.k is None:
            return 0
        return self.k.size(2)


def init_kv_cache(n_layers: int):
    return [LayerKVCache() for _ in range(n_layers)]
