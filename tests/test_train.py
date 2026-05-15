import re

import torch

from feline_monologue import train as train_module
from feline_monologue.model import GPT, GPTConfig
from feline_monologue.sample import load_checkpoint_and_tokenizer, sample_monologue
from feline_monologue.train import build_param_groups, get_batch


def test_get_batch_keeps_examples_separate_and_masks_padding():
    data = [torch.tensor([10, 11, 12], dtype=torch.long)]
    x, y = get_batch(data, block_size=5, batch_size=2, device="cpu", pad_token=0)

    assert x.tolist() == [[10, 11, 12, 0, 0], [10, 11, 12, 0, 0]]
    assert y.tolist() == [[11, 12, -1, -1, -1], [11, 12, -1, -1, -1]]


def test_build_param_groups_splits_by_dimension():
    model = GPT(GPTConfig(block_size=8, vocab_size=16, n_layer=1, n_head=1, n_embd=8))
    groups = build_param_groups(model, weight_decay=0.1)
    assert groups[0]["weight_decay"] == 0.1
    assert groups[1]["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in groups[0]["params"])
    assert all(p.dim() < 2 for p in groups[1]["params"])


def _train_argv(corpus, tokenizer, out, **overrides) -> list[str]:
    args = {
        "--corpus": str(corpus),
        "--tokenizer": str(tokenizer),
        "--out": str(out),
        "--steps": "20",
        "--batch-size": "8",
        "--n-layer": "2",
        "--n-head": "2",
        "--n-embd": "32",
        "--block-size": "64",
        "--eval-every": "10",
        "--val-frac": "0.2",
        "--patience": "0",
        "--log-every": "5",
        "--seed": "0",
    }
    args.update(overrides)
    argv = ["train"]
    for key, value in args.items():
        argv += [key, str(value)]
    return argv


def _train_losses(output: str) -> list[float]:
    return [float(m) for m in re.findall(r"train loss ([\d.]+)", output)]


def test_train_smoke_loss_decreases_and_checkpoint_written(tmp_path, monkeypatch, capsys, tiny_corpus_and_tokenizer):
    corpus_path, tokenizer_path = tiny_corpus_and_tokenizer
    ckpt_path = tmp_path / "model.pt"

    monkeypatch.setattr("sys.argv", _train_argv(corpus_path, tokenizer_path, ckpt_path))
    train_module.main()

    output = capsys.readouterr().out
    losses = _train_losses(output)
    assert len(losses) >= 2
    assert sum(losses[-2:]) / 2 < sum(losses[:2]) / 2

    assert ckpt_path.exists()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert checkpoint["step"] > 0
    assert "model" in checkpoint and "optimizer" in checkpoint


def test_train_resume_continues_from_checkpoint(tmp_path, monkeypatch, capsys, tiny_corpus_and_tokenizer):
    corpus_path, tokenizer_path = tiny_corpus_and_tokenizer
    ckpt_path = tmp_path / "model.pt"

    monkeypatch.setattr("sys.argv", _train_argv(corpus_path, tokenizer_path, ckpt_path, **{"--steps": "10"}))
    train_module.main()
    first_checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    monkeypatch.setattr(
        "sys.argv",
        _train_argv(corpus_path, tokenizer_path, ckpt_path, **{"--steps": "20", "--resume": str(ckpt_path)}),
    )
    train_module.main()

    output = capsys.readouterr().out
    assert "resumed from" in output
    second_checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert second_checkpoint["step"] >= first_checkpoint["step"]


def test_checkpoint_is_self_contained(tmp_path, monkeypatch, tiny_corpus_and_tokenizer):
    """Checkpoint alone must be enough to sample, no tokenizer file."""
    corpus_path, tokenizer_path = tiny_corpus_and_tokenizer
    ckpt_path = tmp_path / "model.pt"
    monkeypatch.setattr("sys.argv", _train_argv(corpus_path, tokenizer_path, ckpt_path, **{"--steps": "10"}))
    train_module.main()

    model, tokenizer = load_checkpoint_and_tokenizer(str(ckpt_path), None, "cpu")
    assert tokenizer.get_vocab_size() == model.config.vocab_size
    monologue = sample_monologue(model, tokenizer, "Where is my dinner?", "cpu", max_new_tokens=20)
    assert isinstance(monologue, str)


def test_mismatched_tokenizer_file_is_rejected(tmp_path, monkeypatch, tiny_corpus_and_tokenizer):
    """Tokenizer file disagreeing with the embedded one must be refused."""
    from feline_monologue.tokenizer import train_tokenizer

    corpus_path, tokenizer_path = tiny_corpus_and_tokenizer
    ckpt_path = tmp_path / "model.pt"
    monkeypatch.setattr("sys.argv", _train_argv(corpus_path, tokenizer_path, ckpt_path, **{"--steps": "10"}))
    train_module.main()

    # same corpus, different vocab size, different id mapping
    other_path = tmp_path / "other_tokenizer.json"
    train_tokenizer(str(corpus_path), vocab_size=300).save(str(other_path))
    try:
        load_checkpoint_and_tokenizer(str(ckpt_path), str(other_path), "cpu")
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("expected ValueError on mismatched tokenizer file")

    # matching file still accepted
    model, tokenizer = load_checkpoint_and_tokenizer(str(ckpt_path), str(tokenizer_path), "cpu")
    assert tokenizer.get_vocab_size() == model.config.vocab_size
