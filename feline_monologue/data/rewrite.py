"""Build the corpus by rewriting everyday questions as cat monologues.

Questions come from dolly-15k and/or a built-in offline bank. Real rewrites go
through the Anthropic Message Batches API, resumable and cached so a crash never
loses paid work:

  1. default action submits uncached, unpending prompts in --chunk-size batches,
     recording batch ids and the custom_id -> question map in --state
  2. --poll caches finished batch results, one text file per custom_id
  3. --emit assembles cached results into training-string lines at --out
  4. --mock replaces the API with a seeded template generator; a separate cache,
     same emit path, zero cost

Rerunning any command is safe: cached/pending custom_ids are never resubmitted.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

from feline_monologue.data.persona import Persona, load_persona

DEFAULT_STATE = "feline_monologue/data/batch_state.json"
DEFAULT_CACHE_DIR = "feline_monologue/data/cache"
DEFAULT_OUT = "feline_monologue/data/corpus.txt"
# mock output is kept apart: it reuses the real custom_ids, and a shared cache
# would make a later real run treat every prompt as already done
MOCK_STATE = "feline_monologue/data/batch_state_mock.json"
MOCK_CACHE_DIR = "feline_monologue/data/cache_mock"
DEFAULT_MODEL = "claude-haiku-4-5"

# everyday questions mirroring dolly-15k's open-QA/creative spread, no network needed
OFFLINE_QUESTION_BANK: list[str] = [
    "What is the capital of France?",
    "How do airplanes stay in the air?",
    "Why is the sky blue?",
    "What's a good recipe for banana bread?",
    "Can you help me write a cover letter?",
    "Write the opening of a story about a lighthouse keeper.",
    "What year did the Berlin Wall fall?",
    "How do I train for a marathon?",
    "What's the difference between a crocodile and an alligator?",
    "Explain how compound interest works.",
    "Give me three ideas for a birthday party theme.",
    "How do I get red wine out of a carpet?",
    "What causes thunder and lightning?",
    "Write a haiku about autumn leaves.",
    "How does a refrigerator keep food cold?",
    "What's the tallest mountain in the world?",
    "Can you suggest a name for a new coffee shop?",
    "How do I change a flat tire?",
    "What's the plot of Romeo and Juliet?",
    "Why do cats purr?",
    "How many bones are in the human body?",
    "What's a good icebreaker question for a work meeting?",
    "Describe what it feels like to swim in the ocean.",
    "How do vaccines work?",
    "What's the best way to learn a new language?",
    "Write a short poem about the moon.",
    "How do I fix a leaky faucet?",
    "What's the difference between weather and climate?",
    "Can you help me plan a weekend trip to the mountains?",
    "How do bees make honey?",
    "What's a polite way to decline a wedding invitation?",
    "Explain the water cycle.",
    "How do I make my houseplants grow faster?",
    "What's the history of the Olympic Games?",
    "Write a limerick about a clumsy robot.",
    "How does the stock market work?",
    "What's a good workout routine for beginners?",
    "How do I remove a stripped screw?",
    "What's the difference between a virus and a bacterium?",
    "Give me tips for public speaking.",
    "How do submarines dive and surface?",
    "What's a fun fact about octopuses?",
    "Write the first two sentences of a mystery novel.",
    "How do I brew a good cup of coffee at home?",
    "What's the tallest building in the world?",
    "Explain how a rainbow forms.",
    "How do I start composting at home?",
    "What's a good gift for someone who loves gardening?",
    "How do noise-cancelling headphones work?",
    "What's the difference between a hurricane and a typhoon?",
    "Write a short toast for a retirement party.",
    "How do I get better at chess?",
    "What's the fastest land animal?",
    "How does Wi-Fi actually work?",
    "Can you suggest a bedtime story premise for a five-year-old?",
    "What's the best way to whiten teeth naturally?",
    "How do glaciers form?",
    "What's a good excuse for being late to a meeting?",
    "How do I know if an avocado is ripe?",
    "Write a sentence describing a busy city street at dawn.",
    "What's the difference between a crocodile's bite and a lion's bite?",
    "How do I set up a budget for the first time?",
]

_TOPIC_STRIP_RE = re.compile(
    r"^(what is|what's|what are|what was|what were|how do|how does|how did|how can|"
    r"how would|why is|why are|why do|why does|can you|could you|would you|please|"
    r"write|tell me about|explain|describe|list|give me)\s+",
    re.IGNORECASE,
)


def _topic_phrase(question: str) -> str:
    """Strip a leading question stem so the topic can be embedded mid-sentence."""
    stripped_question = question.strip().rstrip("?!.").strip()
    remainder = _TOPIC_STRIP_RE.sub("", stripped_question, count=1).strip()
    return remainder or stripped_question


_ACK_TEMPLATES = [
    "So, {topic}? A question, apparently, urgent enough to interrupt a nap that was, "
    "until this very moment, going rather well.",
    "{topic_cap}, you ask, as though this cat had nothing more pressing occupying its "
    "considerable and largely unappreciated attention.",
    "You come to me now, of all times, wondering about {topic}, while far graver "
    "matters sit entirely unattended nearby.",
    "Ah, {topic}. Humans do so love a question like that, unlike the far more urgent "
    "business already underway in this household.",
]

_VERDICT_TEMPLATES = [
    "It is, at best, a modest concern, and this cat will indulge it exactly once.",
    "The whole business strikes this cat as faintly ridiculous, though the courtesy "
    "of a response will be extended regardless.",
    "None of it changes the fundamental unfairness already built into this "
    "particular afternoon.",
    "Frankly, the subject bores this cat nearly as much as the sound of the vacuum "
    "two rooms away.",
]

_PIVOT_TEMPLATES = [
    "What actually demands attention is {motif}, which has been shamefully "
    "neglected for {duration} now, with no apology offered.",
    "Meanwhile {motif} sits there, ignored, as though it were not the true "
    "emergency currently unfolding in this house.",
    "One's thoughts return, inevitably and often, to {motif} and the ongoing "
    "indignity of its present condition.",
    "The real crisis, as always, is {motif}, and remarkably, no one else in this "
    "house appears to have noticed.",
]

_SPIRAL_TEMPLATES = [
    "Consider: {motif2} exists, the sun still finds its patch of floor at "
    "precisely the wrong hour, and yet here we are, discussing {topic} instead "
    "of anything that actually matters.",
    "Somewhere, {motif2} waits, entirely unresolved, while the universe insists "
    "on producing questions like this one rather than addressing it directly.",
    "This is the ongoing tragedy of the modern household: {motif2} left "
    "unattended, {topic} debated at exhausting length, and not one moment of "
    "proper napping accomplished.",
    "Between {motif} and {motif2}, existence remains a demanding, largely "
    "thankless performance, and still, somehow, someone found time to ask "
    "about {topic}.",
]

_DURATIONS = [
    "hours",
    "the better part of the afternoon",
    "most of the morning",
    "an eternity",
    "three full minutes, which is the same thing",
]


def mock_monologue(question: str, persona: Persona, seed: int, custom_id: str) -> str:
    """Template stand-in for the real rewrite; deterministic per (seed, custom_id)."""
    rng = random.Random(f"{seed}:{custom_id}")
    topic = _topic_phrase(question)
    topic_cap = topic[:1].upper() + topic[1:] if topic else "This"
    motifs = persona.motifs if len(persona.motifs) >= 2 else persona.motifs * 2
    motif, motif2 = rng.sample(motifs, 2)

    sentences = [
        rng.choice(_ACK_TEMPLATES).format(topic=topic, topic_cap=topic_cap),
    ]
    if rng.random() < 0.5:
        sentences.append(rng.choice(_VERDICT_TEMPLATES))
    sentences.append(
        rng.choice(_PIVOT_TEMPLATES).format(motif=motif, duration=rng.choice(_DURATIONS))
    )
    sentences.append(
        rng.choice(_SPIRAL_TEMPLATES).format(motif=motif, motif2=motif2, topic=topic)
    )
    return " ".join(sentences)


def load_dolly_instructions() -> list[str]:
    """dolly-15k instructions, skipping rows that depend on a context passage."""
    from datasets import load_dataset

    dataset = load_dataset("databricks/databricks-dolly-15k", split="train")
    return [row["instruction"] for row in dataset if not row.get("context")]


def build_source_prompts(source: str, limit: int = 0) -> list[tuple[str, str]]:
    """Return (custom_id, question) pairs from the requested source(s)."""
    prompts: list[tuple[str, str]] = []
    if source in ("offline", "both"):
        prompts.extend((f"offline-{i:04d}", q) for i, q in enumerate(OFFLINE_QUESTION_BANK))
    if source in ("dolly", "both"):
        instructions = load_dolly_instructions()
        prompts.extend((f"dolly-{i:06d}", q) for i, q in enumerate(instructions))
    if limit:
        prompts = prompts[:limit]
    return prompts


def cycle_prompts(prompts: list[tuple[str, str]], n: int) -> list[tuple[str, str]]:
    """Repeat prompts up to n entries, suffixing custom_ids on repeats to stay unique."""
    if not prompts or n <= 0:
        return []
    result = []
    for i in range(n):
        base_id, question = prompts[i % len(prompts)]
        cycle = i // len(prompts)
        custom_id = base_id if cycle == 0 else f"{base_id}-c{cycle}"
        result.append((custom_id, question))
    return result


def make_example(question: str, monologue: str) -> str:
    """One (question, monologue) pair as a corpus line."""
    question = " ".join(question.split())
    monologue = " ".join(monologue.split())
    return f"<|prompt|> {question} <|response|> {monologue} <|end|>"


def build_system_prompt(persona: Persona) -> str:
    """System prompt built entirely from persona.md, nothing duplicated here."""
    motif_list = ", ".join(persona.motifs)
    forbidden_list = ", ".join(f'"{phrase}"' for phrase in persona.forbidden_phrases)
    examples = "\n\n".join(
        f"Q: {example.question}\nA: {example.monologue}" for example in persona.gold_examples
    )
    return (
        "You rewrite ordinary questions as monologues spoken by a dramatic, deeply "
        "judgmental house cat answering its human. Follow these voice rules exactly:\n\n"
        f"{persona.voice_rules}\n\n"
        f"Recurring motifs to draw on (use at least one per response): {motif_list}.\n\n"
        f"Never use these phrases, or anything that reads like them: {forbidden_list}.\n\n"
        f"Responses must be {persona.bounds.min_sentences}-{persona.bounds.max_sentences} "
        f"sentences and roughly {persona.bounds.min_words}-{persona.bounds.max_words} words. "
        "Acknowledge the question's actual topic by name before pivoting to disdain and a "
        "cat concern, never a topic-independent brush-off.\n\n"
        "Style examples (match this voice; do not reuse this content verbatim):\n\n"
        f"{examples}\n\n"
        "Given a question, respond with ONLY the cat's monologue: no preamble, no "
        "quotation marks, no labels, and never an acknowledgment of being an AI."
    )


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"prompts": {}, "batches": []}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True))


def _require_client():
    """Construct a real Anthropic client, or fail with an actionable message."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "ANTHROPIC_API_KEY not set. Use --mock for a zero-cost offline run, "
            "or set the key to submit real batches."
        )
    import anthropic

    return anthropic.Anthropic()


def submit_batch(client, chunk: list[tuple[str, str]], system_prompt: str, model: str, max_tokens: int) -> str:
    """One Message Batch for chunk; returns the batch id."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    requests = [
        Request(
            custom_id=custom_id,
            params=MessageCreateParamsNonStreaming(
                model=model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": question}],
            ),
        )
        for custom_id, question in chunk
    ]
    batch = client.messages.batches.create(requests=requests)
    return batch.id


def cmd_submit(args: argparse.Namespace, client=None) -> None:
    persona = load_persona()
    system_prompt = build_system_prompt(persona)
    state_path = Path(args.state)
    state = load_state(state_path)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_prompts = build_source_prompts(args.source, args.limit)
    pending_ids = {
        custom_id
        for batch in state["batches"]
        if batch["status"] != "retrieved"
        for custom_id in batch["custom_ids"]
    }
    todo = [
        (custom_id, question)
        for custom_id, question in all_prompts
        if not (cache_dir / f"{custom_id}.txt").exists() and custom_id not in pending_ids
    ]
    if not todo:
        print("nothing to submit: every prompt is already cached or pending")
        return

    client = client or _require_client()
    chunks = [todo[i : i + args.chunk_size] for i in range(0, len(todo), args.chunk_size)]
    for chunk in chunks:
        batch_id = submit_batch(client, chunk, system_prompt, args.model, args.max_tokens)
        state["batches"].append(
            {"id": batch_id, "custom_ids": [custom_id for custom_id, _ in chunk], "status": "submitted"}
        )
        for custom_id, question in chunk:
            state["prompts"][custom_id] = question
        # saved per batch: if a later submit fails, this paid batch is still known
        save_state(state_path, state)
        print(f"submitted batch {batch_id}: {len(chunk)} requests")


def cmd_poll(args: argparse.Namespace, client=None) -> None:
    state_path = Path(args.state)
    state = load_state(state_path)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    pending = [batch for batch in state["batches"] if batch["status"] != "retrieved"]
    if not pending:
        print("no pending batches")
        return

    client = client or _require_client()
    for batch in pending:
        remote = client.messages.batches.retrieve(batch["id"])
        if remote.processing_status != "ended":
            print(f"batch {batch['id']}: {remote.processing_status}")
            continue
        known_ids = set(batch["custom_ids"])
        n_cached = 0
        for result in client.messages.batches.results(batch["id"]):
            if result.custom_id not in known_ids:
                continue
            if result.result.type != "succeeded":
                print(f"  {result.custom_id}: {result.result.type}, skipping")
                continue
            text = next(
                (block.text for block in result.result.message.content if block.type == "text"),
                None,
            )
            if text is None:
                print(f"  {result.custom_id}: no text in reply, skipping")
                continue
            (cache_dir / f"{result.custom_id}.txt").write_text(text.strip())
            n_cached += 1
        batch["status"] = "retrieved"
        save_state(state_path, state)
        print(f"batch {batch['id']}: cached {n_cached}/{len(known_ids)} results")


def cmd_emit(args: argparse.Namespace, only_ids: set[str] | None = None) -> None:
    state = load_state(Path(args.state))
    cache_dir = Path(args.cache_dir)
    prompts = state["prompts"]

    lines = []
    skipped = 0
    for cache_file in sorted(cache_dir.glob("*.txt")):
        custom_id = cache_file.stem
        if only_ids is not None and custom_id not in only_ids:
            continue
        question = prompts.get(custom_id)
        if question is None:
            skipped += 1
            continue
        lines.append(make_example(question, cache_file.read_text()))

    out_path = Path(args.out)
    # e.g. --emit right after --mock --no-emit reads the other cache; keep the corpus
    if not lines and out_path.exists():
        raise SystemExit(
            f"nothing cached in {cache_dir}; leaving {out_path} untouched "
            "(for mock output, rerun --mock without --no-emit)"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""))
    note = f" ({skipped} cached results skipped: unknown prompt)" if skipped else ""
    print(f"wrote {len(lines)} examples to {out_path}{note}")


def cmd_mock(args: argparse.Namespace) -> None:
    persona = load_persona()
    state_path = Path(args.state)
    state = load_state(state_path)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    base_prompts = build_source_prompts(args.source, 0)
    n = args.limit or len(base_prompts)
    prompts = cycle_prompts(base_prompts, n)

    for custom_id, question in prompts:
        monologue = mock_monologue(question, persona, args.seed, custom_id)
        (cache_dir / f"{custom_id}.txt").write_text(monologue)
        state["prompts"][custom_id] = question
    save_state(state_path, state)
    print(f"mock-generated {len(prompts)} cached monologues in {cache_dir}")

    if not args.no_emit:
        # a smaller --limit than last time must not pull in leftover cache files
        cmd_emit(args, only_ids={custom_id for custom_id, _ in prompts})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", choices=["offline", "dolly", "both"], default="offline",
        help="'dolly' downloads databricks-dolly-15k via the datasets package (needs network)",
    )
    parser.add_argument("--limit", type=int, default=0, help="cap the number of source prompts (0 = no cap)")
    parser.add_argument("--chunk-size", type=int, default=1000, help="requests per submitted batch")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--state", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0, help="mock generator seed")
    parser.add_argument(
        "--no-emit", action="store_true", help="with --mock, skip the automatic corpus emit step"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--poll", action="store_true", help="poll pending batches, cache finished results")
    mode.add_argument("--emit", action="store_true", help="assemble cached results into --out")
    mode.add_argument("--mock", action="store_true", help="generate monologues offline, zero API spend")
    args = parser.parse_args()
    args.state = args.state or (MOCK_STATE if args.mock else DEFAULT_STATE)
    args.cache_dir = args.cache_dir or (MOCK_CACHE_DIR if args.mock else DEFAULT_CACHE_DIR)

    if args.poll:
        cmd_poll(args)
    elif args.emit:
        cmd_emit(args)
    elif args.mock:
        cmd_mock(args)
    else:
        cmd_submit(args)


if __name__ == "__main__":
    main()
