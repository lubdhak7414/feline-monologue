"""Generate an in-character cat monologue from a trained checkpoint given a prompt."""

from __future__ import annotations

import argparse

import torch
from tokenizers import Tokenizer

from feline_monologue.model import GPT


def validate_tokenizer_for_model(model: GPT, tokenizer: Tokenizer) -> None:
    """Fail early when a checkpoint and tokenizer were not trained together."""
    tokenizer_vocab = tokenizer.get_vocab_size()
    model_vocab = model.config.vocab_size
    if tokenizer_vocab != model_vocab:
        raise ValueError(
            "checkpoint/tokenizer vocab mismatch: "
            f"checkpoint expects {model_vocab} tokens, tokenizer has {tokenizer_vocab}. "
            "Regenerate the tokenizer and retrain, or pass the tokenizer saved with this checkpoint."
        )


def sample_monologue(
    model: GPT,
    tokenizer: Tokenizer,
    prompt: str,
    device: str,
    temperature: float = 0.8,
    top_k: int | None = 50,
    max_new_tokens: int = 200,
) -> str:
    """Generate to <|end|> and return just the monologue text."""
    validate_tokenizer_for_model(model, tokenizer)
    text = f"<|prompt|> {prompt.strip()} <|response|>"
    idx = torch.tensor([tokenizer.encode(text).ids], device=device)
    eos = tokenizer.token_to_id("<|end|>")
    out = model.generate(
        idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, eos_token=eos
    )
    # specials must survive decode so the response can be sliced out
    decoded = tokenizer.decode(out[0].tolist(), skip_special_tokens=False)
    response = decoded.split("<|response|>", 1)[-1].split("<|end|>", 1)[0]
    return response.strip()


def load_checkpoint_and_tokenizer(
    checkpoint_path: str, tokenizer_path: str, device: str
) -> tuple[GPT, Tokenizer]:
    """Load a model and the tokenizer it was trained with."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = GPT(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tokenizer = Tokenizer.from_file(tokenizer_path)
    validate_tokenizer_for_model(model, tokenizer)
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="e.g. 'What is the capital of France?'")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument("--tokenizer", default="feline_monologue/data/tokenizer.json")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_checkpoint_and_tokenizer(args.checkpoint, args.tokenizer, device)
    monologue = sample_monologue(
        model, tokenizer, args.prompt, device, args.temperature, args.top_k, args.max_new_tokens
    )
    print(monologue)


if __name__ == "__main__":
    main()
