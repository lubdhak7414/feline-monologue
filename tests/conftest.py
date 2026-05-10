import pytest

from feline_monologue.data.persona import load_persona
from feline_monologue.data.rewrite import build_source_prompts, cycle_prompts, make_example, mock_monologue
from feline_monologue.tokenizer import train_tokenizer


@pytest.fixture(scope="session")
def tiny_corpus_and_tokenizer(tmp_path_factory):
    """Small mock corpus plus matching tiny tokenizer, fully offline."""
    persona = load_persona()
    base_prompts = build_source_prompts("offline", 0)
    prompts = cycle_prompts(base_prompts, 80)
    lines = [make_example(question, mock_monologue(question, persona, 0, custom_id))
             for custom_id, question in prompts]

    data_dir = tmp_path_factory.mktemp("smoke_data")
    corpus_path = data_dir / "corpus.txt"
    corpus_path.write_text("\n".join(lines) + "\n")

    tokenizer = train_tokenizer(str(corpus_path), vocab_size=400)
    tokenizer_path = data_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    return corpus_path, tokenizer_path
