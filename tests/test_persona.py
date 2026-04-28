from feline_monologue.data.persona import load_persona


def test_persona_parses_bounds():
    persona = load_persona()
    assert persona.bounds.min_sentences < persona.bounds.max_sentences
    assert persona.bounds.min_words < persona.bounds.max_words


def test_persona_extracts_motifs():
    persona = load_persona()
    assert len(persona.motifs) >= 10
    assert all(motif == motif.lower() or motif for motif in persona.motifs)
    assert "the food bowl" in persona.motifs


def test_persona_extracts_forbidden_phrases():
    persona = load_persona()
    assert len(persona.forbidden_phrases) >= 5
    assert any("as an ai" in phrase for phrase in persona.forbidden_phrases)


def test_persona_extracts_gold_examples():
    persona = load_persona()
    assert len(persona.gold_examples) >= 4
    for example in persona.gold_examples:
        assert example.question.strip()
        assert example.monologue.strip()


def test_persona_voice_rules_nonempty():
    persona = load_persona()
    assert len(persona.voice_rules) > 100
