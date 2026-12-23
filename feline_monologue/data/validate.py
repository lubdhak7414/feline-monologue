"""Validate corpus files before tokenizer/training steps.

Checks each `<|prompt|> ... <|response|> ... <|end|>` line for: correct token order,
a non-empty prompt, response length within the persona bible's bounds, at least one
persona voice marker (a motif from `persona.md`), and no assistant-speak leakage from
the rewrite model. Run this before tokenizer training and before spending GPU time.
"""

from __future__ import annotations

import argparse
import re
import sys

from feline_monologue.data.persona import Persona, load_persona

_LINE_RE = re.compile(
    r"^<\|prompt\|>\s*(.*?)\s*<\|response\|>\s*(.*?)\s*<\|end\|>\s*$"
)
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s|$)")


def _sentence_count(text: str) -> int:
    # "3 a.m. zoomies" is a motif, not a sentence break
    # only mid-sentence: "... at 3 a.m. You ..." still ends a sentence
    text = re.sub(r"\b([ap])\.m\.(?=\s+[a-z])", r"\1m", text)
    return len([s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()])


def _word_count(text: str) -> int:
    return len(text.split())


def validate_line(line: str, line_no: int, persona: Persona) -> list[str]:
    """Return a list of human-readable errors for one corpus line (empty if valid)."""
    errors = []
    stripped = line.strip()
    match = _LINE_RE.match(stripped)
    if not match:
        return [f"{line_no}: does not match '<|prompt|> ... <|response|> ... <|end|>' format"]

    prompt, response = match.group(1), match.group(2)
    if not prompt.strip():
        errors.append(f"{line_no}: empty prompt")
    if not response.strip():
        errors.append(f"{line_no}: empty response")
        return errors

    lowered = response.lower()

    n_sentences = _sentence_count(response)
    if n_sentences < persona.bounds.min_sentences:
        errors.append(
            f"{line_no}: response has {n_sentences} sentences, "
            f"below minimum {persona.bounds.min_sentences}"
        )
    if n_sentences > persona.bounds.max_sentences:
        errors.append(
            f"{line_no}: response has {n_sentences} sentences, "
            f"above maximum {persona.bounds.max_sentences}"
        )

    n_words = _word_count(response)
    if n_words < persona.bounds.min_words:
        errors.append(
            f"{line_no}: response has {n_words} words, below minimum {persona.bounds.min_words}"
        )
    if n_words > persona.bounds.max_words:
        errors.append(
            f"{line_no}: response has {n_words} words, above maximum {persona.bounds.max_words}"
        )

    if not any(motif in lowered for motif in persona.motifs):
        errors.append(f"{line_no}: no persona voice marker (motif) found in response")

    for phrase in persona.forbidden_phrases:
        if phrase in lowered:
            errors.append(f"{line_no}: forbidden assistant-speak phrase {phrase!r} found")

    return errors


def validate_corpus(path: str, persona: Persona | None = None) -> list[str]:
    """Validate every non-blank line of a corpus file; return the list of errors."""
    persona = persona or load_persona()
    errors = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                errors.extend(validate_line(line, line_no, persona))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", nargs="?", default="feline_monologue/data/corpus.txt")
    parser.add_argument("--max-errors", type=int, default=20)
    args = parser.parse_args()

    persona = load_persona()
    errors = validate_corpus(args.corpus, persona)
    for error in errors[: args.max_errors]:
        print(error)
    if len(errors) > args.max_errors:
        print(f"... {len(errors) - args.max_errors} more errors")
    if errors:
        sys.exit(f"{len(errors)} validation errors in {args.corpus}")
    print(f"{args.corpus}: valid")


if __name__ == "__main__":
    main()
