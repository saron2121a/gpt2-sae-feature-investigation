"""Shared loading, measurement and validation code. Everything runs on CPU."""
import json
from importlib.metadata import version
import torch
from prompts import ALL

HOOK = "blocks.8.hook_resid_pre"
DEVICE = "cpu"              # fixed on purpose: never auto-switch to GPU
WEAK_FRACTION = 0.1         # weak = 0 < activation <= 10% of the latent's largest dev activation
MIN_ACTIVE, MIN_PAIRS_HIGHER = 6, 7   # development check, out of 10
PACKAGES = ["torch", "transformer-lens", "sae-lens", "transformers", "numpy", "pandas"]

def load_config():
    with open("config.json") as f:
        return json.load(f)

def versions():
    return {p: version(p) for p in PACKAGES}

def check_versions():
    for package, wanted in {"transformer-lens": "3.9.0", "sae-lens": "6.57.1"}.items():
        assert version(package) == wanted, f"need {package}=={wanted}, found {version(package)}"
    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    assert (major, minor) >= (2, 6), f"need torch>=2.6, found {torch.__version__}"

def load(cfg):
    from sae_lens import SAE
    from transformer_lens import HookedTransformer
    torch.set_grad_enabled(False)
    # this SAE was trained on centered writing weights, so load the model the same way
    model = HookedTransformer.from_pretrained(cfg["model"], center_writing_weights=True, device=DEVICE)
    model.eval()
    sae = SAE.from_pretrained(cfg["sae_release"], cfg["sae_id"], device=DEVICE)
    sae.eval()
    return model, sae

def tokens(model, prompt):
    t = model.to_tokens(prompt)  # adds BOS
    assert t.shape[1] <= 64, f"prompt over 64 tokens: {prompt}"
    return t

def forward(model, toks, delta=None):
    """Run the model, adding `delta` at the final position. Returns (final logits, ORIGINAL resid)."""
    seen = {}
    def hook(resid, hook):
        seen["resid"] = resid[0, -1].clone()
        if delta is None:
            return resid
        resid = resid.clone()
        resid[0, -1] += delta
        return resid
    logits = model.run_with_hooks(toks, fwd_hooks=[(HOOK, hook)])
    return logits[0, -1], seen["resid"]

def activations(model, sae, prompt):
    _, resid = forward(model, tokens(model, prompt))
    return sae.encode(resid[None])[0]

def select(feature, split):
    return [r for r in ALL if r["feature"] == feature and r["split"] == split]

def dev_matrix(model, sae, feature):
    rows = select(feature, "dev")  # rows alternate pos, neg within each pair
    return rows, torch.stack([activations(model, sae, r["prompt"]) for r in rows])

def dev_stats(acts, latent):
    """Development check, in whichever direction the latent points. acts: [20, n_latents]."""
    pos, neg = acts[0::2, latent], acts[1::2, latent]
    side = "pos" if pos.mean() >= neg.mean() else "neg"
    mine, other = (pos, neg) if side == "pos" else (neg, pos)
    active = mine[mine > 0]
    stats = dict(latent=int(latent), associated_class=side,
                 mean_pos=round(pos.mean().item(), 4), mean_neg=round(neg.mean().item(), 4),
                 n_active_associated=len(active), pairs_higher=int((mine > other).sum()),
                 max_dev_activation=acts[:, latent].max().item(),
                 strength_rule_value=round(active.mean().item(), 4) if len(active) else 0.0)
    stats["passes_dev_check"] = stats["n_active_associated"] >= MIN_ACTIVE and stats["pairs_higher"] >= MIN_PAIRS_HIGHER
    return stats

def level(activation, weak_cutoff):
    if activation <= 0:
        return "inactive"
    return "weak" if activation <= weak_cutoff else "strong"

def random_like(delta, seed):
    """Random direction with the same norm as `delta`."""
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(delta.shape, generator=gen)
    return v / v.norm() * delta.norm()

def validate_features(cfg, n_latents):
    feats = cfg["features"]
    ids = [f["latent"] for f in feats.values()]
    assert len(feats) == 2, "need exactly two features"
    assert all(isinstance(i, int) for i in ids), "put latent IDs in config.json (see explore.py)"
    assert ids[0] != ids[1], "the two latent IDs must differ"
    assert all(0 <= i < n_latents for i in ids), f"latent IDs must be between 0 and {n_latents - 1}"
    for name, f in feats.items():
        assert f["strength"] is None or f["strength"] > 0, f"{name}: strength must be > 0"
