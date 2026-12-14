"""Uses the real GPT-2 tokenizer (small download). Skipped if it cannot be fetched."""
import json
import pytest
from prompts import ALL, PROBES

@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("gpt2")
    except OSError:
        pytest.skip("GPT-2 tokenizer not available (no network)")

def test_scoring_words_are_single_tokens(tok):
    for f in json.load(open("config.json"))["features"].values():
        for word in (f["target"], f["contrast"]):
            assert len(tok.encode(word)) == 1, word

def test_prompts_fit_64_tokens(tok):
    for p in [r["prompt"] for r in ALL] + [p for v in PROBES.values() for _, p in v]:
        assert len(tok.encode(p)) + 1 <= 64, p  # +1 for BOS
