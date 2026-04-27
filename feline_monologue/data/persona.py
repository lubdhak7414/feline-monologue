"""Parser for the persona bible (`data/persona.md`).

persona.md is the single source of truth for the voice: motifs, forbidden
assistant-speak, length bounds, gold examples. rewrite.py and validate.py read it
through this parser; nothing hardcodes those lists elsewhere.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PERSONA_PATH = Path(__file__).parent / "persona.md"

_BOUNDS_RE = re.compile(r"```bounds\n(.*?)\n```", re.DOTALL)
_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_BULLET_RE = re.compile(r"^- (.+?)\s*$", re.MULTILINE)
_EXAMPLE_RE = re.compile(
    r"^Q:\s*(.+?)\s*\nA:\s*(.+?)(?=\n###|\n##|\Z)", re.DOTALL | re.MULTILINE
)


@dataclass(frozen=True)
class PersonaBounds:
    """Length bounds a valid monologue must satisfy."""

    min_sentences: int
    max_sentences: int
    min_words: int
    max_words: int


@dataclass(frozen=True)
class GoldExample:
    """One hand-authored question/monologue pair from the persona bible."""

    question: str
    monologue: str


@dataclass(frozen=True)
class Persona:
    """Fully parsed persona bible."""

    bounds: PersonaBounds
    motifs: list[str]
    forbidden_phrases: list[str]
    gold_examples: list[GoldExample]
    voice_rules: str


def _sections(text: str) -> dict[str, str]:
    """Split on `## Heading` lines into {lowercase heading: body}."""
    headers = list(_SECTION_RE.finditer(text))
    sections: dict[str, str] = {}
    for i, header in enumerate(headers):
        start = header.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        sections[header.group(1).strip().lower()] = text[start:end].strip()
    return sections


def _bullets(body: str) -> list[str]:
    return [m.group(1).strip() for m in _BULLET_RE.finditer(body)]


def _bounds(text: str) -> PersonaBounds:
    match = _BOUNDS_RE.search(text)
    if not match:
        raise ValueError(f"persona.md is missing the ```bounds``` block ({PERSONA_PATH})")
    values: dict[str, int] = {}
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        key, _, value = line.partition(":")
        values[key.strip()] = int(value.strip())
    required = {"min_sentences", "max_sentences", "min_words", "max_words"}
    missing = required - values.keys()
    if missing:
        raise ValueError(f"persona.md bounds block missing keys: {sorted(missing)}")
    return PersonaBounds(**{key: values[key] for key in required})


def _gold_examples(body: str) -> list[GoldExample]:
    examples = []
    for match in _EXAMPLE_RE.finditer(body):
        question = " ".join(match.group(1).split())
        monologue = " ".join(match.group(2).split())
        examples.append(GoldExample(question=question, monologue=monologue))
    return examples


def load_persona(path: Path | str = PERSONA_PATH) -> Persona:
    """Parse persona.md into a Persona."""
    text = Path(path).read_text()
    sections = _sections(text)

    for required in ("motifs", "forbidden phrases", "voice rules", "gold examples"):
        if required not in sections:
            raise ValueError(f"persona.md is missing required section '## {required}'")

    return Persona(
        bounds=_bounds(text),
        motifs=_bullets(sections["motifs"]),
        forbidden_phrases=_bullets(sections["forbidden phrases"]),
        gold_examples=_gold_examples(sections["gold examples"]),
        voice_rules=sections["voice rules"],
    )
