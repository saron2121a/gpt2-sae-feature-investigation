"""Development data ONLY.
  python explore.py negation                 # rank candidates in both directions
  python explore.py negation --latent 1234   # inspect one candidate"""
import argparse, csv, hashlib, os, time
import torch
import common
from prompts import PROBES

def save(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("saved", path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feature", choices=["negation", "tense"])
    ap.add_argument("--latent", type=int)
    args = ap.parse_args()
    common.check_versions()
    model, sae = common.load(common.load_config())
    rows, acts = common.dev_matrix(model, sae, args.feature)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

    if args.latent is None:
        diff = acts[0::2].mean(0) - acts[1::2].mean(0)
        found = []
        for sign, side in ((1, "pos"), (-1, "neg")):
            values, ids = torch.topk(sign * diff, min(10, len(diff)))
            for v, i in zip(values.tolist(), ids.tolist()):
                if v > 0:
                    found.append(dict(run_utc=stamp, feature=args.feature, **common.dev_stats(acts, i)))
        code_id = hashlib.sha256(b"".join(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), n), "rb").read()
                                          for n in ["common.py", "prompts.py", "explore.py"])).hexdigest()[:12]
        found = [dict(dev_check="PASS" if s["passes_dev_check"] else "FAIL",
                      associated_class=s["associated_class"], **{k: v for k, v in s.items()
                      if k not in ("passes_dev_check", "associated_class")},
                      min_active_required=common.MIN_ACTIVE, min_pairs_required=common.MIN_PAIRS_HIGHER,
                      code_id=code_id) for s in found]
        found.sort(key=lambda s: (s["dev_check"] != "PASS", s["associated_class"] != "pos"))
        for s in found:
            print(f"{s['dev_check']}  latent {s['latent']:6d}  associated={s['associated_class']}  mean pos/neg="
                  f"{s['mean_pos']}/{s['mean_neg']}"
                  f"\n   https://www.neuronpedia.org/gpt2-small/8-res-jb/{s['latent']}")
        if not any(s["dev_check"] == "PASS" for s in found):
            print("No listed candidate passes the development check. Do not pick a FAIL.")
        os.makedirs("candidates", exist_ok=True)
        save(f"candidates/{args.feature}_{stamp}.csv", found)  # one new file per run
        return

    i = args.latent
    s = common.dev_stats(acts, i)
    print(s)
    cutoff = common.WEAK_FRACTION * s["max_dev_activation"]
    def example(category, pid, label, prompt, x):
        return dict(category=category, prompt_id=pid, label=label, prompt=prompt,
                    activation=x, active=x > 0, level=common.level(x, cutoff))
    ex = [example("", r["id"], r["label"], r["prompt"], a) for r, a in zip(rows, acts[:, i].tolist())]
    strong = sorted([e for e in ex if e["level"] == "strong"], key=lambda e: -e["activation"])[:3]
    low = sorted([e for e in ex if e["level"] != "strong"], key=lambda e: e["activation"])[:3]
    out = []
    for category, group in (("active", strong), ("weak_or_zero", low)):
        print(f"\n{category} dev examples ({len(group)} of 3):")
        if len(group) < 3:
            print("  NOTE: fewer than 3 exist. Say so in the report.")
        for e in group:
            print(f"  {e['activation']:7.3f}  {e['level']:8s} [{e['label']}] {e['prompt']}")
            out.append(dict(e, category=category))
    print("\nConfound probes (not development examples):")
    for n, (kind, p) in enumerate(PROBES[args.feature]):
        x = common.activations(model, sae, p)[i].item()
        e = example("probe: " + kind, f"probe-{n}", "", p, x)
        print(f"  {x:7.3f}  {e['level']:8s} [{kind}] {p}")
        out.append(e)
    save(f"examples_{args.feature}_{i}.csv", out)

if __name__ == "__main__":
    main()
