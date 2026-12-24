# Feline Monologue Engine

A tiny GPT, trained from scratch, that answers every question as a dramatic, deeply judgmental house cat. Whatever you ask is either a trivial disruption to its sleep schedule or a matter of existential gravity. Usually both.

```
User:  What is the capital of France?
Model: The humans obsess over borders. Paris? A city of rooftops I shall never prowl.
       Do not speak to me of geography while my food bowl remains alarmingly
       translucent at the bottom. The void yawns, and yet I nap.
```

A consistent comic voice is about the easiest thing a small model can learn, and the quirks of a tiny budget-trained model read as character traits. The cat repeating itself about the food bowl is funnier than a bug report.

## How the pipeline works

1. **Persona bible.** `feline_monologue/data/persona.md` holds the whole voice: recurring motifs (the bowl, the void, the red dot, the vacuum), forbidden assistant-speak, length bounds, rhythm rules, and gold example rewrites. Everything downstream parses this one file; no list is duplicated in code.
2. **Corpus builder.** `data/rewrite.py` turns everyday questions (a built-in offline bank, or dolly-15k) into in-character monologues through the Anthropic Message Batches API. Submissions are chunked, cached per question, and fully resumable, so a crash or session timeout never loses paid work. No API key? `--mock` swaps in a seeded offline template generator that exercises the same emit path for free, with its own cache.
3. **Validator.** `data/validate.py` rejects lines that miss the length bounds, contain zero persona motifs, or leak assistant-speak ("as an AI", "happy to help") from the rewrite model.
4. **Model.** Byte-level BPE tokenizer (8k vocab) plus a decoder-only transformer (6 layers, 6 heads, 384 wide) trained on `<|prompt|> ... <|response|> ... <|end|>` strings, with a train/val split by prompt, best-val checkpointing, and early stopping.

Checkpoints embed their own tokenizer, so a trained `model.pt` is the only file needed to sample.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
source .venv/bin/activate

# offline corpus, zero API cost
python -m feline_monologue.data.rewrite --mock --limit 2000
python -m feline_monologue.data.validate

# tokenizer, then train
python -m feline_monologue.tokenizer
python -m feline_monologue.train --steps 5000

# ask the cat
python -m feline_monologue.sample "Why is the sky blue?"
```

For a real corpus, set `ANTHROPIC_API_KEY` and run the same rewrite command without `--mock`, then `--poll` until the batches finish and `--emit` to assemble the corpus.

## Training on a free GPU

`notebooks/train_kaggle.ipynb` runs everything on a Kaggle T4/P100. fp16 autocast and a GradScaler engage automatically on CUDA (no bf16 on those cards), and `--resume` picks a run back up across capped sessions. If no API key is configured as a Kaggle secret, the notebook builds the corpus with `--mock` instead.

## Demo

```bash
pip install -e ".[demo]"
python -m feline_monologue
```

Gradio UI with a Disdain slider. It maps to sampling temperature; the cat gets more chaotic and imperious as it rises.

![Feline Monologue Engine demo](docs/demo.png)

## Layout

```
feline_monologue/
  data/persona.md     the persona bible, single source of truth
  data/persona.py     persona.md parser
  data/rewrite.py     resumable batch rewriter (+ --mock)
  data/validate.py    length/voice/assistant-speak validator
  tokenizer.py        byte-level BPE
  model.py            decoder-only transformer
  train.py            resumable fp16 training loop
  sample.py           question -> monologue
  app.py              gradio demo
notebooks/train_kaggle.ipynb
tests/
```

`pytest` covers the persona parser, rewriter state machine (with a stubbed batches client), validator, tokenizer, model, and a CPU training smoke run.

## License

MIT
