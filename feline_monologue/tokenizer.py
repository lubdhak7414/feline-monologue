"""Byte-level BPE tokenizer for the monologue corpus."""

from __future__ import annotations

import argparse

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = ["<|prompt|>", "<|response|>", "<|end|>", "<|pad|>"]


def train_tokenizer(corpus_path: str, vocab_size: int = 8000) -> Tokenizer:
    # byte-level pre-tokenization round-trips spacing and punctuation losslessly
    tokenizer = Tokenizer(BPE(unk_token=None))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    # seed all 256 bytes: with unk_token=None a byte unseen in the corpus is
    # silently dropped from the user's prompt
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
    )
    tokenizer.train([corpus_path], trainer)
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="feline_monologue/data/corpus.txt")
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--out", default="feline_monologue/data/tokenizer.json")
    args = parser.parse_args()

    tokenizer = train_tokenizer(args.corpus, args.vocab_size)
    tokenizer.save(args.out)
    print(f"saved tokenizer ({tokenizer.get_vocab_size()} tokens) to {args.out}")


if __name__ == "__main__":
    main()
