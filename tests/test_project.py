"""Offline tests: real TransformerLens and SAELens classes with tiny RANDOM weights
and a fake tokenizer. They check the code, not GPT-2's behaviour."""
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from sae_lens import StandardSAE, StandardSAEConfig
from transformer_lens import HookedTransformer, HookedTransformerConfig
import analyze, common, freeze, run
from prompts import ALL, NEGATION, PROBES, TENSE, UNRELATED

ROOT = Path(__file__).resolve().parent.parent

class Tiny(HookedTransformer):
    def to_tokens(self, p):
        return torch.tensor([[0] + [int(hashlib.md5(w.encode()).hexdigest(), 16) % 90 + 1 for w in p.split()]])
    def to_single_token(self, s):
        return {" any": 91, " some": 92, " was": 93, " is": 94}[s]
    def to_string(self, t):
        return str(t)

@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    model = Tiny(HookedTransformerConfig(n_layers=9, d_model=16, n_ctx=64, d_head=4,
                                         n_heads=4, d_vocab=100, act_fn="gelu"))
    sae = StandardSAE(StandardSAEConfig(d_in=16, d_sae=4000))
    with torch.no_grad():
        sae.W_enc.copy_(torch.randn_like(sae.W_enc))
        sae.W_dec.copy_(torch.nn.functional.normalize(torch.randn_like(sae.W_dec), dim=1))
    return model.eval(), sae.eval()

@pytest.mark.parametrize("data", [NEGATION, TENSE])
def test_counts_and_families(data):
    for split in ["dev", "test"]:
        rows = [r for r in data if r["split"] == split]
        assert len(rows) == 20 and len({r["pair_id"] for r in rows}) == 10
    for family in {r["family"] for r in data if r["split"] == "test"}:
        assert sum(r["split"] == "test" and r["family"] == family for r in data) == 10

def test_tense_main_data_has_no_time_words_or_leaks():
    main = " ".join(r["prompt"].lower() for r in TENSE if r["split"] in ("dev", "test")).replace(",", "").split()
    main = f" {' '.join(main)} "
    for word in ["yesterday", "today", "last", "ago", "now"]:
        assert f" {word} " not in main, word
    seen = [r["prompt"] for r in TENSE if r["split"] == "dev"] + [p for _, p in PROBES["tense"]]
    assert not any(", and the" in p for p in seen)

def test_compare_checks_every_column(tmp_path):
    a = pd.DataFrame({"prompt_id": ["x", "y"], "score": [1.0, np.nan]})
    a.to_csv(tmp_path / "a.csv", index=False)
    a.assign(score=a.score + 1e-8).to_csv(tmp_path / "close.csv", index=False)
    run.compare(tmp_path / "a.csv", tmp_path / "close.csv")
    for name, b in [("text", a.assign(prompt_id=["x", "z"])), ("num", a.assign(score=a.score + 1))]:
        b.to_csv(tmp_path / f"{name}.csv", index=False)
        with pytest.raises(SystemExit):
            run.compare(tmp_path / "a.csv", tmp_path / f"{name}.csv")

def test_no_duplicates_and_unseen_constructions():
    assert len(UNRELATED) == 10
    assert len({r["prompt"].lower() for r in ALL}) == len(ALL)
    dev = " ".join(r["prompt"].lower() for r in ALL if r["split"] == "dev").split()
    assert "never" not in dev

def test_config_validation():
    good = {"features": {"a": {"latent": 1, "strength": None}, "b": {"latent": 2, "strength": 1.0}}}
    common.validate_features(good, 10)
    for key, value in [("latent", 1), ("latent", 10), ("latent", None), ("strength", 0), ("strength", -1)]:
        bad = json.loads(json.dumps(good))
        bad["features"]["b"][key] = value
        with pytest.raises(AssertionError):
            common.validate_features(bad, 10)

def test_noop_and_real_edit(tiny):
    model, _ = tiny
    toks = torch.tensor([[0, 1, 2]])
    base = common.forward(model, toks)[0]
    assert torch.allclose(base, common.forward(model, toks, torch.zeros(16))[0], atol=1e-4)
    assert not torch.allclose(base, common.forward(model, toks, torch.arange(16.0))[0])

def test_random_controls_match_norm():
    delta = torch.arange(16.0)
    for seed in [0, 1, 2]:
        v = common.random_like(delta, seed)
        assert torch.isclose(v.norm(), delta.norm())
        assert torch.equal(v, common.random_like(delta, seed))

def test_dev_check_both_directions():
    acts = torch.zeros(20, 2)
    acts[0::2, 0] = 1.0  # fires on pos
    acts[1::2, 1] = 2.0  # fires on neg
    for latent, side in [(0, "pos"), (1, "neg")]:
        s = common.dev_stats(acts, latent)
        assert s["associated_class"] == side and s["passes_dev_check"]
    assert [common.level(x, 0.1) for x in (0, 0.05, 2)] == ["inactive", "weak", "strong"]

def test_paired_bootstrap_shares_indices():
    a = np.arange(10.0)
    wide = pd.DataFrame({"pos": a, "neg": a + 5})
    idx = np.random.default_rng(0).integers(0, 10, (2000, 10))
    mean, lo, hi = analyze.pair_bootstrap(wide, idx)
    assert np.allclose([mean[1] - mean[0], lo[1] - lo[0], hi[1] - hi[0]], 5)

def test_full_workflow(tiny, tmp_path, monkeypatch):
    model, sae = tiny
    for f in ROOT.glob("*.py"):
        shutil.copy(f, tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(common, "load", lambda cfg: (model, sae))
    cfg = json.loads((ROOT / "config.json").read_text())
    used = []
    for name, f in cfg["features"].items():
        _, acts = common.dev_matrix(model, sae, name)
        f["latent"] = next(i for i in range(4000)
                           if i not in used and common.dev_stats(acts, i)["passes_dev_check"])
        f["strength"] = None
        used.append(f["latent"])
    Path("config.json").write_text(json.dumps(cfg))

    def call(fn, *argv):
        monkeypatch.setattr(sys, "argv", ["x", *argv])
        fn()

    with pytest.raises(SystemExit):
        call(run.main)              # no final run before freezing
    call(run.main, "--dev")
    call(freeze.main)
    with pytest.raises(SystemExit):
        call(freeze.main)           # never overwritten
    call(run.main)
    first = Path("results.csv").read_bytes()
    with pytest.raises(SystemExit):
        call(run.main)              # final results never overwritten
    call(run.main, "--reproduce")
    assert Path("results.csv").read_bytes() == first
    df = pd.read_csv("results.csv")
    parts = pd.read_csv("out/activity_effects.csv")
    assert set(parts.activity) == {"active", "inactive"}
    off = parts[(parts.activity == "inactive") & (parts.quantity == "ablate - baseline") & (parts.n_prompts > 0)]
    assert np.allclose(off["mean"], 0, atol=1e-5)  # nothing to remove when inactive
    assert Path("out/temporal/summary.csv").exists()
    assert set(df.split) == {"dev", "test", "temporal", "unrelated"} and set(df.feature) == {"negation", "tense"}
    base = df[df.condition == "baseline"]
    assert (base.active == (base.activation > 0)).all()
    assert df[df.condition == "noop"].kl.abs().max() < 1e-4
