from feline_monologue.data.persona import load_persona
from feline_monologue.data.validate import validate_line

PERSONA = load_persona()

_GOOD_RESPONSE = (
    "Paris? A city of rooftops I shall never prowl, full of humans who think geography "
    "matters more than a food bowl left alarmingly translucent at the bottom. One does "
    "not need a capital when one has a windowsill and a sunbeam. The void does not care "
    "about borders. Neither, frankly, do I."
)


def _line(prompt: str, response: str) -> str:
    return f"<|prompt|> {prompt} <|response|> {response} <|end|>"


def test_valid_line_has_no_errors():
    errors = validate_line(_line("What is the capital of France?", _GOOD_RESPONSE), 1, PERSONA)
    assert errors == []


def test_bad_format_is_caught():
    errors = validate_line("this is not a training string at all", 1, PERSONA)
    assert len(errors) == 1
    assert "format" in errors[0]


def test_empty_prompt_is_caught():
    errors = validate_line(_line("", _GOOD_RESPONSE), 1, PERSONA)
    assert any("empty prompt" in e for e in errors)


def test_missing_motif_is_caught():
    response = (
        "Paris is a fine city, full of bridges and cafes and old stone buildings that "
        "humans seem to admire greatly for reasons this cat has never once understood "
        "or particularly cared to investigate further at any point."
    )
    errors = validate_line(_line("What is the capital of France?", response), 1, PERSONA)
    assert any("motif" in e for e in errors)


def test_forbidden_assistant_speak_is_caught():
    response = _GOOD_RESPONSE + " As an AI, I'd be happy to help further."
    errors = validate_line(_line("What is the capital of France?", response), 1, PERSONA)
    assert any("forbidden" in e for e in errors)


def test_too_short_response_is_caught():
    response = "The food bowl matters more."
    errors = validate_line(_line("What is the capital of France?", response), 1, PERSONA)
    assert any("words" in e or "sentences" in e for e in errors)
