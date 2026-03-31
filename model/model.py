import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.kv_cache import LayerKVCache, init_kv_cache


class CachedSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0

        self.embed_dim = d_model
        self.num_heads = n_heads
        self.head_dim = d_model // n_heads

        # 保持和 checkpoint 对齐
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d_model))

        self.out_proj = nn.Linear(d_model, d_model)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.constant_(self.in_proj_bias, 0.0)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.constant_(self.out_proj.bias, 0.0)

    def _project_qkv(self, x):
        """
        x: [B, T, C]
        returns q, k, v: [B, H, T, D]
        """
        bsz, seq_len, _ = x.shape

        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        return q, k, v

    def _merge_heads(self, x):
        """
        x: [B, H, T, D] -> [B, T, C]
        """
        bsz, n_heads, seq_len, head_dim = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, n_heads * head_dim)

    def forward(self, x, mask=None):
        """
        naive full-sequence attention
        x: [B, T, C]
        """
        q, k, v = self._project_qkv(x)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            attn_scores = attn_scores + mask.unsqueeze(0).unsqueeze(0)

        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_probs, v)

        attn_output = self._merge_heads(attn_output)
        attn_output = self.out_proj(attn_output)
        return attn_output

    def prefill(self, x):
        """
        prompt 全量计算
        x: [B, T, C]
        returns:
            attn_output: [B, T, C]
            layer_cache: LayerKVCache
        """
        q, k, v = self._project_qkv(x)

        seq_len = x.size(1)
        device = x.device

        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device),
            diagonal=1,
        )

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_scores = attn_scores + mask.unsqueeze(0).unsqueeze(0)

        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_probs, v)

        attn_output = self._merge_heads(attn_output)
        attn_output = self.out_proj(attn_output)

        return attn_output, LayerKVCache(k=k, v=v)

    def decode(self, x, layer_cache: LayerKVCache):
        """
        x: [B, 1, C]
        layer_cache: 当前 request 的该层 cache
        returns:
            attn_output: [B, 1, C]
            new_layer_cache: LayerKVCache
        """
        q, k_new, v_new = self._project_qkv(x)

        if layer_cache.k is None:
            k_all = k_new
            v_all = v_new
        else:
            k_all = torch.cat([layer_cache.k, k_new], dim=2)
            v_all = torch.cat([layer_cache.v, v_new], dim=2)

        attn_scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(
            self.head_dim
        )
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_probs, v_all)

        attn_output = self._merge_heads(attn_output)
        attn_output = self.out_proj(attn_output)

        new_cache = LayerKVCache(k=k_all, v=v_all)
        return attn_output, new_cache


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.multi_head_attention = CachedSelfAttention(d_model, n_heads)
        self.dropout1 = nn.Dropout(0.1)

        self.layer_norm2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.dropout2 = nn.Dropout(0.1)

    def forward(self, x, mask=None):
        att_input = self.layer_norm1(x)
        att_output = self.multi_head_attention(att_input, mask=mask)
        x = x + self.dropout1(att_output)

        ff_input = self.layer_norm2(x)
        ff_output = self.feed_forward(ff_input)
        x = x + self.dropout2(ff_output)
        return x

    def prefill(self, x):
        att_input = self.layer_norm1(x)
        att_output, layer_cache = self.multi_head_attention.prefill(att_input)
        x = x + self.dropout1(att_output)

        ff_input = self.layer_norm2(x)
        ff_output = self.feed_forward(ff_input)
        x = x + self.dropout2(ff_output)
        return x, layer_cache

    def decode(self, x, layer_cache: LayerKVCache):
        att_input = self.layer_norm1(x)
        att_output, new_layer_cache = self.multi_head_attention.decode(
            att_input, layer_cache
        )
        x = x + self.dropout1(att_output)

        ff_input = self.layer_norm2(x)
        ff_output = self.feed_forward(ff_input)
        x = x + self.dropout2(ff_output)
        return x, new_layer_cache


class Transformer(nn.Module):
    def __init__(self, d_model, n_heads, n_layers, input_len, VOCAB_SIZE):
        super().__init__()

        self.n_layers = n_layers
        self.embedding = nn.Embedding(VOCAB_SIZE, d_model)
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.output = nn.Linear(d_model, VOCAB_SIZE)

        pe = torch.zeros(input_len, d_model)
        pos = torch.arange(0, input_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer("pe", pe)

    def init_kv_cache(self):
        return init_kv_cache(self.n_layers)

    def generate_square_subsequent_mask(self, size):
        return torch.triu(
            torch.full((size, size), float("-inf")),
            diagonal=1,
        )

    def forward(self, x):
        """
        naive full forward
        """
        seq_len = x.size(1)
        x = self.embedding(x)
        x = x + self.pe[:seq_len]

        mask = self.generate_square_subsequent_mask(seq_len).to(x.device)

        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, mask)

        x = self.output(x)
        return x

    def prefill(self, x):
        """
        x: [B, T]
        returns:
            logits: [B, T, V]
            kv_cache: list[LayerKVCache]
        """
        seq_len = x.size(1)
        x = self.embedding(x)
        x = x + self.pe[:seq_len]

        new_kv_cache = []

        for i, transformer_block in enumerate(self.transformer_blocks):
            x, layer_cache = transformer_block.prefill(x)
            new_kv_cache.append(layer_cache)

        x = self.output(x)
        return x, new_kv_cache

    def decode(self, x, kv_cache, position):
        """
        x: [B, 1]
        position: 当前 token 绝对位置
        returns:
            logits: [B, 1, V]
            new_kv_cache: list[LayerKVCache]
        """
        x = self.embedding(x)
        if not torch.is_tensor(position):
            position_ids = torch.tensor(position, dtype=torch.long, device=x.device)
        else:
            position_ids = position.to(x.device)

        # pe[position_ids] -> [B, C]
        pos_emb = self.pe[position_ids].unsqueeze(1)  # [B, 1, C]
        x = x + pos_emb

        new_kv_cache = []
        for i, transformer_block in enumerate(self.transformer_blocks):
            x, layer_cache = transformer_block.decode(x, kv_cache[i])
            new_kv_cache.append(layer_cache)

        x = self.output(x)
        return x, new_kv_cache
