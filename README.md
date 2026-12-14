# SAE Feature Investigation
Two features (negation; past vs present) in GPT-2 Small, SAE `gpt2-small-res-jb`, `blocks.8.hook_resid_pre`.
Runs on CPU only. No training.

## Setup (Linux / WSL2, Python 3.10+)
    python3 -m venv .venv && source .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    python -m pytest -rs tests      # required in WSL: everything passes, NOTHING skipped
    python make_lock.py             # records exact versions in requirements.lock

Two kinds of test:
- Offline (`python -m pytest tests/test_project.py`): tiny random models, no download.
- Tokenizer (`tests/test_gpt2_tokenizer.py`): skips without network. A skip is not a pass.
Neither checks the real model or SAE; `python run.py --dev` is the first real integration run.

## Workflow (order matters)
1. Discover: `python explore.py negation` and `python explore.py tense` (writes `candidates/`; only choose rows marked `PASS`)
2. Inspect: `python explore.py negation --latent ID` (writes `examples_*.csv`) and read its Neuronpedia page
3. Put both IDs in `config.json`. Write your reasons in `experiment_protocol.md`
4. Try on dev data: `python run.py --dev`. If needed, set `strength` and repeat
5. Freeze: `python freeze.py`. Read `frozen.json`, then `git add -A && git commit -m "freeze"`
6. Final run, once: `python run.py`

`frozen.json` holds IDs, prompts, positions, token IDs, strengths, seeds, versions and code hashes.
The final run stops if any of them changed, and never overwrites `results.csv`.
If you find a real bug after the final run, keep the old files, fix it, and report what happened.

## Reproduce (one command, after installing requirements.lock)
    python run.py --reproduce
Writes to `reproduced/` and prints the largest difference from the submitted `results.csv`.

## Data guide
`results.csv`: one row per feature, prompt and condition.

| column | meaning |
|---|---|
| `split` | `dev` (selection only), `test` (held out), `temporal` (tense comparison), `unrelated` (side effects) |
| `activation`, `active` | latent value at the final prompt token before any edit; active means > 0 |
| `activation_level` | inactive (0), weak (at most 10% of the latent's largest dev value), strong |
| `strength`, `perturbation_norm` | decoder coefficient and size of the edit |
| `score` | logit(target) - logit(contrast) |
| `kl`, `top1_changed` | change from baseline |
| `recon_error_*` | original activation minus SAE reconstruction |

`out/` holds held-out tables and plots; `out/temporal/` the time-expression comparison.
`activity_effects.csv` splits effects into naturally active and inactive prompts. Inactive ablation is zero
by construction (nothing is removed). Groups with few prompts give unreliable intervals. `results_dev.csv` is scratch output.

## Default strength
s = mean activation over active dev prompts of the class the latent is associated with.

## What the scores measure
" any" vs " some" is one polarity-sensitive continuation preference, not all of negation.
" was" vs " is" is a past vs present continuation preference, not tense in every context.

## Acknowledgements
- Claude (Anthropic): wrote the initial code, prompts, tests and protocol draft.
- FILL IN: who or what reviewed the code (for example ChatGPT or a person) and what it suggested.
- Libraries: PyTorch, TransformerLens, SAELens. SAE: Joseph Bloom, gpt2-small-res-jb. Dashboards: Neuronpedia.