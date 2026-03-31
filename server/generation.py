from posixpath import curdir
from turtle import position

import torch
import torch.nn.functional as F


def sample_top_k(logits, k=5, temperature=1.0):
    logits = logits / temperature

    if k is not None:
        _, indices = torch.topk(logits, k)
        masked = torch.full_like(logits, float("-inf"))
        masked[indices] = logits[indices]
        logits = masked

    probs = F.softmax(logits, dim=-1)
    token = torch.multinomial(probs, num_samples=1)
    return token.item()


# mask logits to prevent sampling invalid tokens (e.g., padding)
def _mask_invalid_vocab(logits, valid_vocab_size):
    logits = logits.clone()
    if valid_vocab_size < logits.size(0):
        logits[valid_vocab_size:] = float("-inf")
    return logits


def generate_naive(
    model,
    tokenizer,
    prompt,
    max_new_tokens=16,
    temperature=1.0,
    top_k=5,
    device="cuda",
):
    input_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([input_ids], dtype=torch.long, device=device)

    generated_tokens = []

    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(input_ids)

        next_token_logits = logits[0, -1]
        next_token_logits = _mask_invalid_vocab(next_token_logits, tokenizer.vocab_size)

        next_token = sample_top_k(
            next_token_logits,
            k=top_k,
            temperature=temperature,
        )

        generated_tokens.append(next_token)
        next_token_tensor = torch.tensor(
            [[next_token]], dtype=torch.long, device=device
        )
        input_ids = torch.cat([input_ids, next_token_tensor], dim=1)

    return tokenizer.decode(generated_tokens)


def generate_cached(
    model,
    tokenizer,
    prompt,
    max_new_tokens=16,
    temperature=1.0,
    top_k=5,
    device="cuda",
):
    prompt_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    generated_tokens = []
    kv_cache = model.init_kv_cache()

    # Prefill
    with torch.no_grad():
        logits, kv_cache = model.prefill(input_ids, kv_cache)

    next_token_logits = logits[0, -1]
    next_token_logits = _mask_invalid_vocab(next_token_logits, tokenizer.vocab_size)

    next_token = sample_top_k(
        next_token_logits,
        k=top_k,
        temperature=temperature,
    )
    generated_tokens.append(next_token)

    for step in range(1, max_new_tokens):
        next_input = torch.tensor(
            [[generated_tokens[-1]]], dtype=torch.long, device=device
        )
        position = len(prompt_ids) + step - 1

        with torch.no_grad():
            logits, kv_cache = model.decode(next_input, kv_cache, position=position)

        next_token_logits = logits[0, -1]
        next_token_logits = _mask_invalid_vocab(next_token_logits, tokenizer.vocab_size)

        next_token = sample_top_k(
            next_token_logits,
            k=top_k,
            temperature=temperature,
        )
        generated_tokens.append(next_token)

    return tokenizer.decode(generated_tokens)


def generate(
    model,
    tokenizer,
    prompt,
    max_new_tokens=16,
    temperature=1.0,
    top_k=5,
    device="cuda",
    use_cache=True,
):
    if use_cache:
        return generate_cached(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=device,
        )

    return generate_naive(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        device=device,
    )


def _pad_prompts(tokenizer, prompts, device):
    encoded = [tokenizer.encode(p) for p in prompts]
    lengths = [len(x) for x in encoded]
    max_len = max(lengths)

    batch = torch.zeros((len(prompts), max_len), dtype=torch.long, device=device)
    for i, ids in enumerate(encoded):
        batch[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

    return batch, lengths


def generate_cached_batch(
    model,
    tokenizer,
    prompts,
    max_new_tokens=16,
    temperature=1.0,
    top_k=5,
    device="cuda",
):
    """
    Batched autoregressive generation with request-local KV cache.

    当前实现特点：
    - batched prefill
    - batched decode
    - 支持不同 prompt 长度
    - 所有 request 生成相同 max_new_tokens
    """

    batch_input_ids, prompt_lengths = _pad_prompts(tokenizer, prompts, device=device)
    batch_size = batch_input_ids.size(0)

    with torch.inference_mode():
        logits, kv_cache = model.prefill(batch_input_ids)

    # 每个 request 自己的生成结果
    generated_token_ids = [[] for _ in range(batch_size)]

    # prefill 后，每个样本取自己 prompt 最后一个位置的 logits
    next_tokens = []
    for i in range(batch_size):
        last_pos = prompt_lengths[i] - 1
        next_token_logits = logits[i, last_pos].clone()
        next_token_logits = _mask_invalid_vocab(next_token_logits, tokenizer.vocab_size)

        next_token = sample_top_k(
            next_token_logits,
            k=top_k,
            temperature=temperature,
        )
        generated_token_ids[i].append(next_token)
        next_tokens.append(next_token)

    current_positions = [prompt_len for prompt_len in prompt_lengths]

    for _ in range(1, max_new_tokens):
        next_input = torch.tensor(
            next_tokens, dtype=torch.long, device=device
        ).unsqueeze(1)

        position = torch.tensor(current_positions, dtype=torch.long, device=device)

        with torch.inference_mode():
            logits, kv_cache = model.decode(next_input, kv_cache, position)

        next_tokens = []
        for i in range(batch_size):
            next_token_logits = logits[i, -1].clone()
            next_token_logits = _mask_invalid_vocab(
                next_token_logits, tokenizer.vocab_size
            )

            next_token = sample_top_k(
                next_token_logits,
                k=top_k,
                temperature=temperature,
            )
            generated_token_ids[i].append(next_token)
            next_tokens.append(next_token)

            current_positions[i] += 1

    return [tokenizer.decode(ids) for ids in generated_token_ids]
