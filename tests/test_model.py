import torch

from feline_monologue.model import GPT, GPTConfig


def _tiny_config() -> GPTConfig:
    return GPTConfig(block_size=16, vocab_size=32, n_layer=2, n_head=2, n_embd=16, dropout=0.0)


def test_forward_shapes_and_weight_tying():
    model = GPT(_tiny_config())
    idx = torch.randint(0, 32, (4, 10))
    logits, loss = model(idx)
    assert logits.shape == (4, 10, 32)
    assert loss is None
    assert model.lm_head.weight is model.wte.weight


def test_forward_with_targets_computes_positive_loss():
    model = GPT(_tiny_config())
    idx = torch.randint(0, 32, (4, 10))
    targets = torch.randint(0, 32, (4, 10))
    logits, loss = model(idx, targets)
    assert loss is not None
    assert loss.item() > 0
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert any(g > 0 for g in grad_norms)


def test_loss_ignores_masked_targets():
    model = GPT(_tiny_config())
    idx = torch.randint(0, 32, (2, 5))
    targets = torch.full((2, 5), -1, dtype=torch.long)
    targets[:, 0] = 3
    _, loss = model(idx, targets)
    assert torch.isfinite(loss)


def test_generate_stops_at_eos_token():
    class ForcedEOSModel:
        """Duck-types the GPT interface: always predicts eos as the next token."""

        config = GPTConfig(block_size=16, vocab_size=8)

        def __call__(self, idx):
            batch, length = idx.shape
            logits = torch.full((batch, length, self.config.vocab_size), -10.0)
            logits[:, -1, 5] = 10.0
            return logits, None

    model = ForcedEOSModel()
    idx = torch.tensor([[0, 1, 2]])
    out = GPT.generate(model, idx, max_new_tokens=10, temperature=1.0, top_k=1, eos_token=5)
    assert out[0, -1].item() == 5
    assert out.shape[1] < idx.shape[1] + 10


def test_num_params_positive():
    model = GPT(_tiny_config())
    assert model.num_params() > 0
