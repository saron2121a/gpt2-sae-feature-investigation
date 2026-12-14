"""python run.py --dev         # try settings on development pairs (before freezing)
python run.py               # final run; needs frozen.json; runs once
python run.py --reproduce   # repeat the frozen run into reproduced/ and compare"""
import argparse, csv, json, os, platform, resource, sys, time
import numpy as np
import pandas as pd
import torch
import analyze, common, freeze
from prompts import ALL, UNRELATED

def run_prompt(model, sae, cfg, fc, row):
    toks = common.tokens(model, row["prompt"])
    base, resid = common.forward(model, toks)
    act = sae.encode(resid[None])[0, fc["latent"]].item()
    d = sae.W_dec[fc["latent"]]
    error = resid - sae.decode(sae.encode(resid[None]))[0]  # what the SAE fails to reconstruct
    recon = dict(recon_error_l2=error.norm().item(),
                 recon_error_relative=(error.norm() / resid.norm()).item(),
                 recon_mse=error.pow(2).mean().item())
    coef = {"ablate": -act, "steer_s": fc["strength"], "steer_2s": 2 * fc["strength"]}

    conditions = [("baseline", None, 0.0), ("noop", torch.zeros_like(resid), 0.0)]
    for name, k in coef.items():
        delta = k * d
        conditions.append((name, delta, k))
        if delta.norm() > 0:
            for seed in cfg["random_seeds"]:
                conditions.append((f"random_{name}_seed{seed}", common.random_like(delta, seed), k))

    t, c = fc["target_id"], fc["contrast_id"]
    base_logp = base.log_softmax(-1)
    out = []
    for name, delta, k in conditions:
        logits = base if name == "baseline" else common.forward(model, toks, delta)[0]
        if name == "noop":
            assert (logits - base).abs().max() <= cfg["noop_tolerance"], "no-op hook changed output"
        logp = logits.log_softmax(-1)
        out.append(dict(row, feature=fc["name"], latent=fc["latent"], condition=name,
            associated_class=fc["dev"]["associated_class"], position=toks.shape[1] - 1,
            activation=act, active=int(act > 0), activation_level=common.level(act, fc["weak_cutoff"]),
            **recon, strength=k, perturbation_norm=0.0 if delta is None else delta.norm().item(),
            score=(logits[t] - logits[c]).item() if row["split"] != "unrelated" else "",
            target_id=t, contrast_id=c,
            kl=(base_logp.exp() * (base_logp - logp)).sum().item(),
            top1=model.to_string([int(logits.argmax())]),
            top1_changed=int(logits.argmax() != base.argmax())))
    return out

def compare(a, b, tol=1e-5):
    """Compare EVERY column. Text columns must match exactly, numbers within tol."""
    x, y = pd.read_csv(a), pd.read_csv(b)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        sys.exit("MISMATCH: different columns or row count")
    if x.equals(y):
        print("MATCH: identical")
        return
    bad = []
    for c in x.columns:
        if pd.api.types.is_float_dtype(x[c]) or pd.api.types.is_float_dtype(y[c]):
            same = np.allclose(x[c].to_numpy(float), y[c].to_numpy(float), rtol=0, atol=tol, equal_nan=True)
        else:
            same = x[c].equals(y[c])
        if not same:
            bad.append(c)
    if bad:
        sys.exit(f"MISMATCH in columns: {bad}")
    print(f"MATCH: numbers within {tol}, all other columns identical")

def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--reproduce", action="store_true")
    args = ap.parse_args()
    start = time.time()
    common.check_versions()

    frozen = None
    if not args.dev:  # all checks happen before the slow model load
        if not os.path.exists("frozen.json"):
            sys.exit("No frozen.json. Run: python freeze.py")
        frozen = json.load(open("frozen.json"))
        if frozen["code_sha256"] != freeze.code_hashes():
            sys.exit("Code or prompts changed since freezing.")
        if frozen["config"] != common.load_config():
            sys.exit("config.json changed since freezing.")
        if frozen["versions"] != common.versions():
            sys.exit("Package versions differ from the frozen ones. Install requirements.lock.")
        if not args.reproduce and os.path.exists("results.csv"):
            sys.exit("results.csv already exists. Use --reproduce; it will not be overwritten.")

    cfg = frozen["config"] if frozen else common.load_config()
    model, sae = common.load(cfg)
    features = frozen["features"] if frozen else freeze.resolve(model, sae, cfg)

    results = []
    for name in ["negation", "tense"]:
        rows = common.select(name, "dev")
        if not args.dev:
            rows = rows + common.select(name, "test") + common.select(name, "temporal") + UNRELATED
        for r in rows:
            results += run_prompt(model, sae, cfg, features[name], r)

    folder = "reproduced" if args.reproduce else "."
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "results_dev.csv" if args.dev else "results.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, results[0].keys())
        w.writeheader()
        w.writerows(results)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KB on Linux
    log = dict(device=common.DEVICE, cpu_threads=torch.get_num_threads(),
               peak_memory_mb=round(peak / 1024, 1), runtime_s=round(time.time() - start, 1),
               python=platform.python_version(), versions=common.versions())
    with open(os.path.join(folder, "runlog_dev.json" if args.dev else "runlog.json"), "w") as f:
        json.dump(log, f, indent=2)
    analyze.main(path, os.path.join(folder, "out_dev" if args.dev else "out"),
                 "dev" if args.dev else "test", cfg["bootstrap_seed"])
    if not args.dev:  # time-expression comparison, reported separately
        analyze.main(path, os.path.join(folder, "out", "temporal"), "temporal", cfg["bootstrap_seed"])
    if args.reproduce and os.path.exists("results.csv"):
        compare("results.csv", path)

if __name__ == "__main__":
    main()
