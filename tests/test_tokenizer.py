from feline_monologue.tokenizer import SPECIAL_TOKENS, train_tokenizer


def test_special_tokens_survive_round_trip(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "<|prompt|> What is the capital of France? <|response|> Paris. The bowl matters "
        "more than borders. <|end|>\n"
        "<|prompt|> Why is the sky blue? <|response|> Scattering of light, allegedly. "
        "The red dot remains unexplained. <|end|>\n"
    )
    tokenizer = train_tokenizer(str(corpus), vocab_size=300)

    for token in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)
        assert token_id is not None, f"{token} missing from vocab"
        encoded = tokenizer.encode(token).ids
        assert encoded == [token_id], f"{token} did not survive as a single token: {encoded}"

    text = "<|prompt|> Why is the sky blue? <|response|> Scattering of light. <|end|>"
    decoded = tokenizer.decode(tokenizer.encode(text).ids, skip_special_tokens=False)
    assert decoded == text


def test_save_and_reload(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("<|prompt|> hi <|response|> the bowl. <|end|>\n")
    tokenizer = train_tokenizer(str(corpus), vocab_size=300)
    out = tmp_path / "tokenizer.json"
    tokenizer.save(str(out))

    from tokenizers import Tokenizer

    reloaded = Tokenizer.from_file(str(out))
    assert reloaded.get_vocab_size() == tokenizer.get_vocab_size()
    assert reloaded.token_to_id("<|pad|>") == tokenizer.token_to_id("<|pad|>")
