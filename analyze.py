"""Tables, 95% bootstrap intervals (resampling whole pairs) and plots."""
import json, os, sys, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def pair_bootstrap(wide, idx):
    """wide: one row per intact pair. idx: resampled rows, shared by EVERY column,
    so both pair members and all their conditions always move together."""
    values = wide.to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns with no active pairs
        means = np.nanmean(values[idx], axis=1)
        return (np.nanmean(values, axis=0), np.nanpercentile(means, 2.5, axis=0),
                np.nanpercentile(means, 97.5, axis=0))

def main(path="results.csv", outdir="out", split="test", seed=None):
    os.makedirs(outdir, exist_ok=True)
    if seed is None:
        seed = json.load(open("config.json"))["bootstrap_seed"]
    df = pd.read_csv(path)
    df = df[df.split.isin([split, "unrelated"])]  # never mix dev and held-out statistics
    df = df[df.feature.isin(df[df.split == split].feature.unique())]
    scored = df[df.split == split].copy()
    scored["cond"] = scored.condition.str.replace(r"_seed\d", "", regex=True)  # average the 3 seeds
    s = scored.groupby(["feature", "family", "pair_id", "label", "cond"])["score"].mean().reset_index()
    s = pd.concat([s, s.assign(family="ALL")])

    rows, activity = [], []
    for (feature, family), g in s.groupby(["feature", "family"]):
        t = g.pivot(index="pair_id", columns=["label", "cond"], values="score")
        cols = {}
        for label in ["pos", "neg"]:
            w = t[label]
            cols[label, "baseline_score"] = w["baseline"]
            for c in ["ablate", "steer_s", "steer_2s"]:
                if c not in w:
                    continue
                cols[label, f"{c} - baseline"] = w[c] - w["baseline"]
                if f"random_{c}" in w:
                    cols[label, f"random_{c} - baseline"] = w[f"random_{c}"] - w["baseline"]
                    cols[label, f"{c} - random"] = w[c] - w[f"random_{c}"]
        wide = pd.DataFrame(cols)
        idx = np.random.default_rng(seed).integers(0, len(wide), (10000, len(wide)))
        mean, lo, hi = pair_bootstrap(wide, idx)
        for j, (label, quantity) in enumerate(wide.columns):
            rows.append(dict(feature=feature, family=family, label=label, quantity=quantity,
                             n_pairs=int(wide.iloc[:, j].count()), mean=mean[j], lo=lo[j], hi=hi[j]))
        if family == "ALL":
            flags = scored[(scored.feature == feature) & (scored.condition == "baseline")]
            flags = flags.pivot(index="pair_id", columns="label", values="active").loc[wide.index]
            parts = {(label, state, q): wide[label, q].where(flags[label] == code)
                     for label, q in wide.columns for state, code in (("active", 1), ("inactive", 0))}
            part = pd.DataFrame(parts)
            m, low, high = pair_bootstrap(part, idx)
            for j, (label, state, q) in enumerate(part.columns):
                activity.append(dict(feature=feature, label=label, activity=state, quantity=q,
                                     n_prompts=int(part.iloc[:, j].count()), mean=m[j], lo=low[j], hi=high[j]))
    pd.DataFrame(activity).to_csv(f"{outdir}/activity_effects.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{outdir}/summary.csv", index=False)
    print(summary[summary.family == "ALL"].round(3).to_string(index=False))

    base = df[df.condition == "baseline"]
    act = base[base.split == split]
    act.groupby(["feature", "family", "label"]).agg(
        n=("activation", "size"), n_active=("active", "sum"), mean=("activation", "mean"),
        max=("activation", "max")).to_csv(f"{outdir}/activations.csv")
    cols = ["recon_error_l2", "recon_error_relative", "recon_mse"]
    base.groupby(["feature", "split"])[cols].mean().to_csv(f"{outdir}/reconstruction.csv")
    un = df[(df.split == "unrelated") & ~df.condition.isin(["baseline", "noop"])].copy()
    if len(un):
        un["cond"] = un.condition.str.replace(r"_seed\d", "", regex=True)
        t = un.groupby(["feature", "cond"])[["kl", "top1_changed"]].mean()
        t.to_csv(f"{outdir}/unrelated.csv")
        print(t.round(4))

    features = sorted(base.feature.unique())
    fig, axes = plt.subplots(1, len(features), figsize=(10, 3.5), squeeze=False)
    for ax, f in zip(axes[0], features):
        g = base[(base.feature == f) & (base.split == split)]
        for x, label in enumerate(["pos", "neg"]):
            y = g[g.label == label].activation
            ax.scatter(x + np.linspace(-.1, .1, len(y)), y)
        ax.set_xticks([0, 1], ["pos", "neg"]); ax.set_title(f"{f}: activation")
    fig.tight_layout(); fig.savefig(f"{outdir}/activations.png", dpi=150)

    fig, axes = plt.subplots(len(features), 1, figsize=(9, 3.5 * len(features)), squeeze=False)
    conds = ["ablate", "steer_s", "steer_2s"]
    for ax, f in zip(axes[:, 0], features):
        for j, label in enumerate(["pos", "neg"]):
            for k, prefix in enumerate(["", "random_"]):
                g = summary[(summary.feature == f) & (summary.family == "ALL") & (summary.label == label)]
                g = g.set_index("quantity").reindex([f"{prefix}{c} - baseline" for c in conds])
                x = np.arange(3) + (j * 2 + k - 1.5) * .18
                ax.errorbar(x, g["mean"], yerr=[g["mean"] - g.lo, g.hi - g["mean"]],
                            fmt="o" if k == 0 else "x", capsize=3, label=f"{label} {'random' if k else 'SAE'}")
        ax.axhline(0, color="gray", lw=.8); ax.set_xticks(range(3), conds)
        ax.set_title(f"{f}: change in logit difference"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/effects.png", dpi=150)

if __name__ == "__main__":
    main(*sys.argv[1:])
