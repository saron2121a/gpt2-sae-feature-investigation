# SAE Feature Investigation

A controlled investigation of two pretrained sparse autoencoder (SAE) features in GPT-2 Small, examining their relationships with negation and past-versus-present language through activation analysis, causal interventions, and random-direction controls.

## Project Overview

- **Model:** GPT-2 Small (`gpt2`)
- **SAE release:** `gpt2-small-res-jb`
- **SAE hook:** `blocks.8.hook_resid_pre`
- **Device:** CPU
- **SAE training:** None
- **Model fine-tuning:** None

This project investigates whether selected pretrained SAE features are associated with specific linguistic distinctions and whether intervening on those features influences measured next-token preferences.

## Setup

Use Linux or WSL2 with Python 3.10.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the exact environment used for the experiment:

```bash
pip install -r requirements.lock
```

Alternatively, install the general dependency requirements:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Run the tests:

```bash
python -m pytest -rs tests
```

The project includes offline tests using small test models and a GPT-2 tokenizer test. The tokenizer test may be skipped when the required model files cannot be accessed. A skipped test is not a pass.

The final experiment was run with the real GPT-2 model and pretrained SAE on CPU.

## Experiment Workflow

The experiment investigates two candidate SAE features:

1. **Negation:** latent 20471.
2. **Past versus present:** latent 9873.

Candidate exploration and development procedures are documented in `experiment_protocol.md`.

The final feature IDs, prompts, positions, token IDs, intervention strengths, random seeds, package versions, and code hashes are recorded in `frozen.json`.

The experiment uses:

- Development and held-out prompt pairs.
- Separate prompt families, including unseen constructions.
- Baseline and no-op measurements.
- Feature ablation and steering interventions.
- Three norm-matched random-direction controls using seeds 0, 1, and 2.
- Paired bootstrap confidence intervals with 10,000 resamples.

The intervention position is the final prompt token. Prompts stop before the scored continuation.

### Running the Experiment

The held-out experiment is run with:

```bash
python run.py
```

The final run writes `results.csv`, `runlog.json`, and analysis files under `out/`. It does not overwrite an existing final results file.

## Reproduction

After installing the locked environment and ensuring the required model and SAE weights are available, run:

```bash
python run.py --reproduce
```

The reproduction run writes its outputs to `reproduced/` and compares them with the submitted `results.csv`.

A successful reproduction should report `MATCH`, indicating that the reproduced results match the submitted results.

## Main Findings

The investigation produced different levels of evidence for the two selected features.

### 1. Negation — Latent 20471

The negation feature showed the clearer evidence of a feature-specific causal contribution to the measured next-token preference.

The feature was associated with negated language during development and showed activation on held-out negation examples, including examples using the previously unseen construction with "never".

On held-out negated prompts, ablation reduced the target-token logit difference by an average of approximately 0.324, compared with approximately 0.011 for random ablation. Steering at the selected strength increased the measured preference by approximately 0.292, while the corresponding random-direction effect was close to zero.

However, steering also increased the measured preference on unnegated prompts, and activation was inconsistent across paraphrases. These findings support a limited causal contribution to the specific measured continuation preference, not a general-purpose negation representation or negation detector.

### 2. Past versus Present — Latent 9873

The tense feature produced mixed evidence and could not be confidently interpreted as a past-tense feature.

Although it passed its development association check, held-out activation occurred equally frequently in past and present prompt classes. Steering moved the measured score in opposite directions across the two classes, but random-direction controls produced comparable or larger changes in several conditions.

Additional temporal-expression probes also failed to establish a simple explanation based on past meaning or time-word detection.

Consequently, the results do not provide strong evidence that this latent specifically represents past tense or temporal expressions.

### Overall Interpretation

The negation feature provides stronger evidence of causal influence on the measured next-token preference than the tense feature.

The comparison demonstrates why feature interpretation should not rely on activation examples alone. Held-out prompts, controlled interventions, random-direction comparisons, and counterexamples are important for evaluating whether an apparent feature interpretation is supported by evidence.

## Data and Outputs

`results.csv` contains one row per prompt and experimental condition.

Important columns:

| Column              | Meaning                                                               |
| ------------------- | --------------------------------------------------------------------- |
| `split`             | Development, held-out test, temporal comparison, or unrelated prompts |
| `activation`        | Latent activation at the final prompt token before intervention       |
| `active`            | Whether the latent activation is greater than zero                    |
| `activation_level`  | Inactive, weak, or strong                                             |
| `strength`          | Intervention coefficient                                              |
| `perturbation_norm` | Size of the applied intervention                                      |
| `score`             | Target-token logit minus contrast-token logit                         |
| `kl`                | KL divergence from the baseline next-token distribution               |
| `top1_changed`      | Whether the most likely next token changed                            |
| `recon_error_*`     | SAE reconstruction-error measurements                                 |

The `out/` directory contains:

- Held-out summary tables.
- Activation analysis.
- Intervention analysis.
- Reconstruction measurements.
- Unrelated-prompt side-effect analysis.
- Experimental plots.

The `out/temporal/` directory contains the additional time-expression comparison for the tense feature.

The random-direction controls use three seeds. Some random-ablation controls are absent when the original latent activation is zero, because there is no nonzero ablation vector to match.

## Interpretation and Limitations

The negation score compares `" any"` with `" some"`. The tense score compares `" was"` with `" is"`.

These are specific next-token logit differences, not comprehensive measures of negation, tense, or semantic understanding.

An activation difference indicates association. An intervention effect larger than its matched random controls provides evidence that the selected direction can influence the measured preference. Neither result alone establishes a general semantic representation.

Important limitations include:

- Only 10 held-out prompt pairs per feature.
- Two narrow next-token contrasts.
- Interventions applied at the final prompt token rather than directly at a linguistic marker.
- Inconsistent activation across some paraphrases and counterexamples.
- Mean relative SAE reconstruction error of approximately 25.4% for negation and 21.2% for tense on test prompts.
- Stronger steering changed some unrelated next-token predictions.

The findings therefore apply only to the investigated features, prompts, intervention positions, and measured token preferences. They should not be generalized to all forms of negation or tense.

## Acknowledgements

Claude assisted with initial code, prompt design, tests, and protocol drafting. ChatGPT assisted with code review, debugging, interpretation of experimental outputs, and report preparation. Reviewer feedback helped identify weaknesses in interpretation and reporting.

The author remains responsible for the experiment, analysis, and final submission.

## Technologies and Dependencies

- Python 3.10.12
- PyTorch 2.14.1+cpu
- TransformerLens 3.9.0
- SAELens 6.57.1
- Transformers
- NumPy
- pandas
- matplotlib
- pytest

The investigation used the pretrained `gpt2-small-res-jb` SAE. No SAE training or GPT-2 fine-tuning was performed.

## Repository

[GitHub: gpt2-sae-feature-investigation](https://github.com/saron2121a/gpt2-sae-feature-investigation)
