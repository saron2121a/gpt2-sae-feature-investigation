# SAE Feature Investigation

An investigation of two pretrained sparse autoencoder (SAE) features in
GPT-2 Small: negation and past-versus-present language.

- Model: GPT-2 Small (`gpt2`)
- SAE release: `gpt2-small-res-jb`
- SAE hook: `blocks.8.hook_resid_pre`
- Device: CPU
- SAE training: none

## Setup

Use Linux or WSL2 with Python 3.10.

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install the exact environment used for the experiment:

    pip install -r requirements.lock

Alternatively, install the general dependency requirements:

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt

Run the tests:

    python -m pytest -rs tests

The project includes offline tests using small test models and a GPT-2
tokenizer test. The tokenizer test may be skipped when the required
model files cannot be accessed. A skipped test is not a pass.

The final experiment was run with the real GPT-2 model and pretrained
SAE on CPU.

## Experiment workflow

The experiment has two feature investigations:

1. Negation: latent 20471.
2. Past versus present: latent 9873.

The candidate exploration and development procedures are documented
in `experiment_protocol.md`.

The final feature IDs, prompts, positions, token IDs, strengths,
random seeds, package versions, and code hashes are recorded in
`frozen.json`.

The held-out experiment was run with:

    python run.py

The final run writes `results.csv`, `runlog.json`, and analysis files
under `out/`. It does not overwrite an existing final results file.

## Reproduction

After installing the locked environment and ensuring the required
model and SAE weights are available:

    python run.py --reproduce

The reproduction run writes its outputs to `reproduced/` and compares
them with the submitted `results.csv`.

## Data and outputs

`results.csv` contains one row per prompt and experimental condition.

Important columns:

| Column | Meaning |
|---|---|
| `split` | Development, held-out test, temporal comparison, or unrelated prompts |
| `activation` | Latent activation at the final prompt token before intervention |
| `active` | Whether the latent activation is greater than zero |
| `activation_level` | Inactive, weak, or strong |
| `strength` | Intervention coefficient |
| `perturbation_norm` | Size of the applied intervention |
| `score` | Target-token logit minus contrast-token logit |
| `kl` | KL divergence from the baseline next-token distribution |
| `top1_changed` | Whether the most likely next token changed |
| `recon_error_*` | SAE reconstruction-error measurements |

`out/` contains held-out summary tables, activation analysis,
intervention analysis, reconstruction measurements, unrelated-prompt
side-effect analysis, and plots.

`out/temporal/` contains the additional time-expression comparison
for the tense feature.

The random-direction controls use three seeds. Some random ablation
controls are absent when the original latent activation is zero,
because there is no nonzero ablation vector to match.

## Interpretation

The negation score compares `" any"` with `" some"`. The tense score
compares `" was"` with `" is"`. These are specific next-token
preferences, not comprehensive measures of negation or tense.

An activation difference indicates association. An intervention
effect larger than its matched random controls provides evidence that
the selected direction can influence the measured preference. Neither
result alone establishes a general semantic representation.

The experiment uses 10 held-out pairs per feature, so conclusions
should be interpreted cautiously.

## Acknowledgements

- Claude (Anthropic) assisted with the initial code, prompts, tests,
  and protocol draft.
- ChatGPT assisted with code review, debugging, experiment-output
  interpretation, and documentation revisions.
- Libraries: PyTorch, TransformerLens, SAELens, Transformers,
  pandas, matplotlib, and pytest.
- Pretrained SAE: `gpt2-small-res-jb`.
