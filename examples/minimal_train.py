#!/usr/bin/env python
"""Minimal end-to-end training example using BlocksmithLM as a library.

This drives the package directly (no CLI): train a tiny BPE tokenizer on the
committed microstories sample, encode it, train a small ``TransformerLM`` for a
few steps with ``AdamW`` and a cosine LR schedule, save a checkpoint, and greedily
generate a short continuation.

It is deliberately tiny so it runs on CPU in seconds. Run it with:

    uv run python examples/minimal_train.py

Everything imported here comes from the top-level package surface.
"""

from pathlib import Path

import numpy as np
import torch

from blocksmith_lm import (
    AdamW,
    Tokenizer,
    TransformerLM,
    cross_entropy_loss,
    data_loading,
    decode_tokens,
    get_lr_cosine_schedule,
    gradient_clipping,
    save_checkpoint,
    train_bpe,
)

# --- Config (kept tiny on purpose) ---------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS = REPO_ROOT / "tests" / "testdata" / "corpus" / "microstories.txt"
SPECIAL_TOKENS = ["<|endoftext|>"]
VOCAB_SIZE = 512
CONTEXT_LENGTH = 16
BATCH_SIZE = 8
MAX_ITERS = 50
WARMUP_ITERS = 5
MAX_LR = 3e-3
MIN_LR = 3e-4
DEVICE = "cpu"


def main() -> None:
    torch.manual_seed(0)

    # 1. Train a small BPE tokenizer on the committed sample corpus.
    vocab, merges = train_bpe(str(CORPUS), VOCAB_SIZE, SPECIAL_TOKENS)
    tokenizer = Tokenizer(vocab, merges, SPECIAL_TOKENS)

    # 2. Encode the corpus into a flat 1D array of token ids.
    text = CORPUS.read_text(encoding="utf-8")
    token_ids = np.array(tokenizer.encode(text), dtype=np.int64)
    print(f"Encoded corpus: {len(token_ids)} tokens, vocab size {len(vocab)}")

    # 3. Build a tiny decoder-only transformer.
    model = TransformerLM(
        vocab_size=len(vocab),
        context_length=CONTEXT_LENGTH,
        num_layers=2,
        d_model=64,
        num_heads=4,
        d_ff=128,
        theta=10000.0,
        device=torch.device(DEVICE),
    )
    optimizer = AdamW(model.parameters(), lr=MAX_LR)

    # 4. Training loop: cosine LR schedule, gradient clipping, AdamW steps.
    model.train()
    for step in range(MAX_ITERS):
        lr = get_lr_cosine_schedule(step, MAX_LR, MIN_LR, WARMUP_ITERS, MAX_ITERS)
        for group in optimizer.param_groups:
            group["lr"] = lr

        inputs, targets = data_loading(token_ids, BATCH_SIZE, CONTEXT_LENGTH, DEVICE)
        logits = model(inputs)
        loss = cross_entropy_loss(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        gradient_clipping(model.parameters(), max_l2_norm=1.0)
        optimizer.step()

        if step % 10 == 0 or step == MAX_ITERS - 1:
            print(f"step {step:3d} | lr {lr:.5f} | loss {loss.item():.4f}")

    # 5. Save a checkpoint.
    ckpt_dir = REPO_ROOT / "runs" / "minimal_example"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "checkpoint.pt"
    save_checkpoint(model, optimizer, MAX_ITERS, str(ckpt_path))
    print(f"Saved checkpoint to {ckpt_path}")

    # 6. Greedily generate a short continuation from a prompt.
    prompt = "Once upon a time"
    ids = tokenizer.encode(prompt)
    for _ in range(20):
        next_id = decode_tokens(ids[-CONTEXT_LENGTH:], model)
        ids.append(next_id)
    print(f"Prompt:     {prompt!r}")
    print(f"Generated:  {tokenizer.decode(ids)!r}")


if __name__ == "__main__":
    main()
