"""Lock every setting BEFORE the held-out run. Uses development data only.
  python freeze.py"""
import hashlib, json, os, sys
import common
from prompts import ALL, PROBES

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = ["common.py", "prompts.py", "explore.py", "run.py", "analyze.py", "freeze.py"]

def code_hashes():
    return {n: hashlib.sha256(open(os.path.join(HERE, n), "rb").read()).hexdigest() for n in CODE}

def resolve(model, sae, cfg):
    """Fill in strengths and derived settings from development data."""
    common.validate_features(cfg, sae.W_dec.shape[0])
    out = {}
    for name, f in cfg["features"].items():
        _, acts = common.dev_matrix(model, sae, name)
        s = common.dev_stats(acts, f["latent"])
        strength = f["strength"] if f["strength"] is not None else s["strength_rule_value"]
        out[name] = dict(f, name=name, strength=strength, dev=s,
                         weak_cutoff=common.WEAK_FRACTION * s["max_dev_activation"],
                         target_id=model.to_single_token(f["target"]),
                         contrast_id=model.to_single_token(f["contrast"]))
    return out

def main():
    if os.path.exists("frozen.json"):
        sys.exit("frozen.json already exists. It is not overwritten.")
    if os.path.exists("results.csv"):
        sys.exit("results.csv exists: held-out results were already produced, so you cannot re-freeze.")
    common.check_versions()
    cfg = common.load_config()
    model, sae = common.load(cfg)
    features = resolve(model, sae, cfg)
    failed = [n for n, f in features.items() if not f["dev"]["passes_dev_check"]]
    if failed:
        sys.exit(f"Development check failed for: {failed}. Choose another latent.")
    frozen = dict(config=cfg, features=features, device=common.DEVICE, prompts=ALL, probes=PROBES,
                  positions={r["id"]: common.tokens(model, r["prompt"]).shape[1] - 1 for r in ALL},
                  versions=common.versions(), code_sha256=code_hashes())
    blob = json.dumps(frozen, indent=1, sort_keys=True)
    with open("frozen.json", "x") as f:
        f.write(blob)
    for n, f in features.items():
        print(n, "latent", f["latent"], "associated", f["dev"]["associated_class"], "s =", f["strength"])
    print("frozen.json sha256:", hashlib.sha256(blob.encode()).hexdigest())
    print("Inspect it, commit it to git, then run: python run.py")

if __name__ == "__main__":
    main()
