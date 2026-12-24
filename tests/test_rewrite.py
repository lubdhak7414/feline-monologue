import argparse
import json

import pytest

from feline_monologue.data.persona import load_persona
from feline_monologue.data.rewrite import (
    cmd_emit,
    cmd_mock,
    cmd_poll,
    cmd_submit,
    cycle_prompts,
    mock_monologue,
)
from feline_monologue.data.validate import validate_corpus

PERSONA = load_persona()


def test_mock_monologue_is_deterministic():
    a = mock_monologue("What is the capital of France?", PERSONA, seed=0, custom_id="offline-0000")
    b = mock_monologue("What is the capital of France?", PERSONA, seed=0, custom_id="offline-0000")
    assert a == b


def test_mock_monologue_varies_by_custom_id():
    a = mock_monologue("What is the capital of France?", PERSONA, seed=0, custom_id="offline-0000")
    b = mock_monologue("What is the capital of France?", PERSONA, seed=0, custom_id="offline-0001")
    assert a != b


def test_cycle_prompts_keeps_ids_unique():
    base = [("a-0", "q0"), ("a-1", "q1")]
    cycled = cycle_prompts(base, 5)
    ids = [cid for cid, _ in cycled]
    assert len(ids) == len(set(ids)) == 5


def _mock_args(tmp_path, limit=40, seed=0) -> argparse.Namespace:
    return argparse.Namespace(
        source="offline",
        limit=limit,
        seed=seed,
        state=str(tmp_path / "batch_state.json"),
        cache_dir=str(tmp_path / "cache"),
        out=str(tmp_path / "corpus.txt"),
        no_emit=False,
    )


def test_mock_corpus_passes_validator(tmp_path):
    cmd_mock(_mock_args(tmp_path))
    errors = validate_corpus(str(tmp_path / "corpus.txt"), PERSONA)
    assert errors == []


def test_mock_pipeline_is_fully_deterministic(tmp_path):
    cmd_mock(_mock_args(tmp_path / "run1", limit=30))
    cmd_mock(_mock_args(tmp_path / "run2", limit=30))
    corpus1 = (tmp_path / "run1" / "corpus.txt").read_text()
    corpus2 = (tmp_path / "run2" / "corpus.txt").read_text()
    assert corpus1 == corpus2
    assert len(corpus1.strip().splitlines()) == 30


class _FakeResult:
    def __init__(self, custom_id: str, text: str):
        self.custom_id = custom_id
        self.result = argparse.Namespace(
            type="succeeded",
            message=argparse.Namespace(
                content=[argparse.Namespace(type="text", text=text)]
            ),
        )


class _FakeBatch:
    def __init__(self, batch_id: str):
        self.id = batch_id
        self.processing_status = "in_progress"


class _FakeBatchesEndpoint:
    """Stands in for client.messages.batches, no network."""

    def __init__(self):
        self._batches: dict[str, _FakeBatch] = {}
        self._results: dict[str, list[_FakeResult]] = {}
        self.create_calls = 0

    def create(self, requests):
        self.create_calls += 1
        batch_id = f"fake-batch-{self.create_calls}"
        self._batches[batch_id] = _FakeBatch(batch_id)
        self._results[batch_id] = [
            _FakeResult(req["custom_id"], f"the food bowl demands attention. {req['custom_id']}.")
            for req in requests
        ]
        return self._batches[batch_id]

    def retrieve(self, batch_id):
        return self._batches[batch_id]

    def results(self, batch_id):
        return self._results[batch_id]

    def mark_ended(self, batch_id: str) -> None:
        self._batches[batch_id].processing_status = "ended"


class _FakeClient:
    def __init__(self):
        self.messages = argparse.Namespace(batches=_FakeBatchesEndpoint())


def _real_args(tmp_path, limit=5) -> argparse.Namespace:
    return argparse.Namespace(
        source="offline",
        limit=limit,
        chunk_size=1000,
        model="claude-haiku-4-5",
        max_tokens=300,
        state=str(tmp_path / "batch_state.json"),
        cache_dir=str(tmp_path / "cache"),
        out=str(tmp_path / "corpus.txt"),
    )


def test_submit_is_resumable_and_skips_pending(tmp_path):
    client = _FakeClient()
    args = _real_args(tmp_path)

    cmd_submit(args, client=client)
    state = json.loads((tmp_path / "batch_state.json").read_text())
    assert len(state["batches"]) == 1
    assert client.messages.batches.create_calls == 1

    # rerun before retrieval must not resubmit
    cmd_submit(args, client=client)
    assert client.messages.batches.create_calls == 1


def test_poll_caches_results_and_emit_builds_corpus(tmp_path):
    client = _FakeClient()
    args = _real_args(tmp_path)
    cmd_submit(args, client=client)

    state = json.loads((tmp_path / "batch_state.json").read_text())
    batch_id = state["batches"][0]["id"]
    client.messages.batches.mark_ended(batch_id)

    cmd_poll(args, client=client)
    state = json.loads((tmp_path / "batch_state.json").read_text())
    assert state["batches"][0]["status"] == "retrieved"
    cached = list((tmp_path / "cache").glob("*.txt"))
    assert len(cached) == args.limit

    cmd_emit(args)
    lines = (tmp_path / "corpus.txt").read_text().strip().splitlines()
    assert len(lines) == args.limit
    for line in lines:
        assert line.startswith("<|prompt|>")
        assert "<|response|>" in line
        assert line.endswith("<|end|>")

    # rerun after caching must not resubmit
    cmd_submit(args, client=client)
    assert client.messages.batches.create_calls == 1


def test_failed_submit_keeps_earlier_batches(tmp_path):
    client = _FakeClient()
    endpoint = client.messages.batches
    real_create = endpoint.create

    def create(requests):
        if endpoint.create_calls == 2:
            raise RuntimeError("network down")
        return real_create(requests)

    endpoint.create = create
    args = _real_args(tmp_path, limit=30)
    args.chunk_size = 10
    with pytest.raises(RuntimeError):
        cmd_submit(args, client=client)
    state = json.loads((tmp_path / "batch_state.json").read_text())
    assert [batch["id"] for batch in state["batches"]] == ["fake-batch-1", "fake-batch-2"]


def test_poll_skips_reply_without_text(tmp_path):
    client = _FakeClient()
    args = _real_args(tmp_path, limit=2)
    cmd_submit(args, client=client)
    endpoint = client.messages.batches
    batch_id = "fake-batch-1"
    endpoint._results[batch_id][0].result.message.content = []
    endpoint.mark_ended(batch_id)

    cmd_poll(args, client=client)
    state = json.loads((tmp_path / "batch_state.json").read_text())
    assert state["batches"][0]["status"] == "retrieved"
    assert len(list((tmp_path / "cache").glob("*.txt"))) == 1


def test_smaller_mock_rerun_drops_old_examples(tmp_path):
    cmd_mock(_mock_args(tmp_path, limit=40))
    cmd_mock(_mock_args(tmp_path, limit=10))
    assert len((tmp_path / "corpus.txt").read_text().splitlines()) == 10
