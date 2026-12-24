"""Training loop, built to survive capped Kaggle/Colab GPU sessions.

Prompt-level train/val split (repeated prompts stay on one side), padding targets masked to -1, best-val checkpointing, early stop.
fp16 autocast + GradScaler on cuda (T4/P100 lack bf16), decay/no-decay AdamW
groups, warmup + cosine lr, --resume across sessions.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from dataclasses import dataclass

import torch
from tokenizers import Tokenizer

from feline_monologue.model import GPT, GPTConfig


def load_split_corpus(
    corpus_path: str, tokenizer: Tokenizer, val_frac: float, seed: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per-example token tensors, split by prompt."""
    with open(corpus_path) as f:
        lines = [line for line in f if line.strip()]
    # the corpus repeats prompts, so hold out whole prompts, not single lines
    groups: dict[str, list[str]] = {}
    for line in lines:
        groups.setdefault(line.split("<|response|>", 1)[0], []).append(line)
    shuffled = list(groups.values())
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(len(lines) * val_frac)) if val_frac > 0 else 0
    val_lines: list[str] = []
    train_lines: list[str] = []
    for i, group in enumerate(shuffled):
        # the last group always trains, so a single-prompt corpus still works
        hold_out = len(val_lines) < n_val and i < len(shuffled) - 1
        (val_lines if hold_out else train_lines).extend(group)

    def encode_lines(chunk: list[str]) -> list[torch.Tensor]:
        return [torch.tensor(tokenizer.encode(line).ids, dtype=torch.long) for line in chunk]

    return encode_lines(train_lines), encode_lines(val_lines)


def get_batch(
    data: list[torch.Tensor], block_size: int, batch_size: int, device: str, pad_token: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """One window per example, padded to block_size, padding targets masked to -1."""
    examples = []
    targets = []
    for _ in range(batch_size):
        example = data[torch.randint(len(data), ()).item()]
        if len(example) > block_size + 1:
            start = torch.randint(len(example) - block_size - 1, ()).item()
            window = example[start : start + block_size + 1]
        else:
            pad_len = block_size + 1 - len(example)
            window = torch.cat(
                [example, torch.full((pad_len,), pad_token, dtype=torch.long)]
            )
        x = window[:-1]
        y = window[1:].clone()
        y[x == pad_token] = -1
        y[y == pad_token] = -1
        examples.append(x)
        targets.append(y)
    x = torch.stack(examples)
    y = torch.stack(targets)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_val_loss(
    model: GPT,
    data: list[torch.Tensor],
    batch_size: int,
    device: str,
    pad_token: int,
    batches: int = 32,
) -> float:
    model.eval()
    total = 0.0
    for _ in range(batches):
        x, y = get_batch(data, model.config.block_size, batch_size, device, pad_token)
        _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / batches


def build_param_groups(model: GPT, weight_decay: float) -> list[dict]:
    """Weight decay on dim >= 2 params only (nanoGPT split)."""
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else no_decay).append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


@dataclass
class Schedule:
    """Linear warmup to peak_lr, cosine decay to min_lr over total_steps."""

    peak_lr: float
    min_lr: float
    warmup_steps: int
    total_steps: int

    def lr(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.peak_lr * step / max(self.warmup_steps, 1)
        progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        progress = min(progress, 1.0)
        coeff = 0.5 * (1 + math.cos(math.pi * progress))
        return self.min_lr + coeff * (self.peak_lr - self.min_lr)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="feline_monologue/data/corpus.txt")
    parser.add_argument("--tokenizer", default="feline_monologue/data/tokenizer.json")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4, help="peak learning rate")
    parser.add_argument(
        "--min-lr-ratio", type=float, default=0.1,
        help="final cosine lr as a fraction of --lr",
    )
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--warmup-frac", type=float, default=0.01,
        help="fraction of --steps spent on linear warmup",
    )
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument(
        "--patience", type=int, default=8,
        help="stop after this many evals without val improvement (0 = never)",
    )
    parser.add_argument("--out", default="checkpoints/model.pt")
    parser.add_argument("--resume", default=None, help="checkpoint path to resume training from")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--compile", action="store_true",
        help="wrap the model with torch.compile; falls back to eager on failure",
    )
    parser.add_argument("--device", default=None, help="cpu, cuda, or mps (auto-detected if omitted)")
    _default_config = GPTConfig()
    parser.add_argument("--n-layer", type=int, default=_default_config.n_layer)
    parser.add_argument("--n-head", type=int, default=_default_config.n_head)
    parser.add_argument("--n-embd", type=int, default=_default_config.n_embd)
    parser.add_argument("--block-size", type=int, default=_default_config.block_size)
    parser.add_argument("--dropout", type=float, default=_default_config.dropout)
    args = parser.parse_args()

    device = args.device or pick_device()
    use_amp = device == "cuda"
    torch.manual_seed(args.seed)

    tokenizer = Tokenizer.from_file(args.tokenizer)
    pad_token = tokenizer.token_to_id("<|pad|>")
    if pad_token is None:
        raise ValueError("tokenizer is missing required <|pad|> special token")

    start_step = 1
    best_val = float("inf")
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        config = checkpoint["config"]
        saved = checkpoint.get("tokenizer")
        if saved and Tokenizer.from_str(saved).get_vocab() != tokenizer.get_vocab():
            raise SystemExit(
                f"tokenizer {args.tokenizer} differs from the one saved in {args.resume}; "
                "pass the original tokenizer, or start a new run without --resume"
            )
    else:
        config = GPTConfig(
            vocab_size=tokenizer.get_vocab_size(),
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            block_size=args.block_size,
            dropout=args.dropout,
        )

    model = GPT(config).to(device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        start_step = checkpoint["step"] + 1
        best_val = checkpoint["best_val"]
        print(f"resumed from {args.resume} at step {start_step} (best val {best_val:.4f})")

    print(f"device={device}  amp={use_amp}  params={model.num_params() / 1e6:.1f}M")

    # compiled wrapper is for the forward pass only: its state_dict keys are
    # prefixed with "_orig_mod." and would not load back
    run_model = model
    if args.compile:
        try:
            run_model = torch.compile(model)
        except Exception as exc:  # pragma: no cover - depends on host toolchain
            print(f"torch.compile unavailable ({exc}); continuing eager")

    train_data, val_data = load_split_corpus(args.corpus, tokenizer, args.val_frac, args.seed)
    train_tokens = sum(len(example) for example in train_data)
    val_tokens = sum(len(example) for example in val_data)
    print(
        f"train examples={len(train_data)} tokens={train_tokens}  "
        f"val examples={len(val_data)} tokens={val_tokens}"
    )

    optimizer = torch.optim.AdamW(
        build_param_groups(model, args.weight_decay),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
    )
    if checkpoint is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    scaler = torch.amp.GradScaler(enabled=use_amp)
    if checkpoint is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    schedule = Schedule(
        peak_lr=args.lr,
        min_lr=args.lr * args.min_lr_ratio,
        warmup_steps=max(1, int(args.steps * args.warmup_frac)),
        total_steps=args.steps,
    )

    def save_checkpoint(step: int, best_val: float) -> None:
        # tokenizer rides in the checkpoint: a rebuilt tokenizer.json can reorder
        # ids and garble every decode, so the file alone is not trustworthy
        torch.save(
            {
                "config": config,
                "step": step,
                "best_val": best_val,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "tokenizer": tokenizer.to_str(),
            },
            args.out,
        )

    evals_since_best = 0
    model.train()
    t0 = time.time()
    final_step = start_step - 1
    for step in range(start_step, args.steps + 1):
        final_step = step
        lr = schedule.lr(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, config.block_size, args.batch_size, device, pad_token)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = run_model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        scaler.step(optimizer)
        scaler.update()
        if step % args.log_every == 0:
            train_loss = loss.item()
            print(
                f"step {step:5d}  train loss {train_loss:.4f}  ppl {math.exp(train_loss):.2f}  "
                f"grad_norm {grad_norm:.3f}  lr {lr:.2e}  {time.time() - t0:.0f}s"
            )
        if len(val_data) and (step % args.eval_every == 0 or step == args.steps):
            val_loss = estimate_val_loss(model, val_data, args.batch_size, device, pad_token)
            marker = ""
            if val_loss < best_val:
                best_val = val_loss
                evals_since_best = 0
                save_checkpoint(step, best_val)
                marker = "  (best, saved)"
            else:
                evals_since_best += 1
            gap = val_loss - loss.item()
            print(
                f"step {step:5d}  val loss {val_loss:.4f}  ppl {math.exp(val_loss):.2f}  "
                f"gap {gap:+.4f}{marker}"
            )
            if args.patience and evals_since_best >= args.patience:
                print(f"early stop: no val improvement in {args.patience} evals")
                break

    if not len(val_data):
        save_checkpoint(final_step, best_val)
    print(f"best val loss {best_val:.4f}  checkpoint: {args.out}")


if __name__ == "__main__":
    main()
