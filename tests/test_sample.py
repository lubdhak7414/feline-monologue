import pytest
import torch
from tokenizers import Tokenizer

from feline_monologue import train as train_module
from feline_monologue.model import GPT
from feline_monologue.sample import sample_monologue, validate_tokenizer_for_model


def _train_tiny_checkpoint(tmp_path, monkeypatch, corpus, tokenizer_path):
    ckpt_path = tmp_path / "model.pt"
    argv = [
        "train",
        "--corpus", str(corpus),
        "--tokenizer", str(tokenizer_path),
        "--out", str(ckpt_path),
        "--steps", "15",
        "--batch-size", "8",
        "--n-layer", "2",
        "--n-head", "2",
        "--n-embd", "32",
        "--block-size", "64",
        "--eval-every", "15",
        "--val-frac", "0.2",
        "--patience", "0",
        "--log-every", "15",
        "--seed", "0",
    ]
    monkeypatch.setattr("sys.argv", argv)
    train_module.main()
    return ckpt_path


def test_sample_round_trip_on_smoke_checkpoint(tmp_path, monkeypatch, tiny_corpus_and_tokenizer):
    corpus_path, tokenizer_path = tiny_corpus_and_tokenizer
    ckpt_path = _train_tiny_checkpoint(tmp_path, monkeypatch, corpus_path, tokenizer_path)

    device = "cpu"
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GPT(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    monologue = sample_monologue(
        model, tokenizer, "What is the capital of France?", device,
        temperature=0.8, top_k=20, max_new_tokens=60,
    )
    assert isinstance(monologue, str)
    assert monologue.strip()
    assert "<|" not in monologue


def test_validate_tokenizer_for_model_rejects_vocab_mismatch():
    from feline_monologue.model import GPTConfig

    class FakeTokenizer:
        def get_vocab_size(self):
            return 12

    model = GPT(GPTConfig(vocab_size=10, n_layer=1, n_head=1, n_embd=8, block_size=8))
    with pytest.raises(ValueError, match="vocab mismatch"):
        validate_tokenizer_for_model(model, FakeTokenizer())
