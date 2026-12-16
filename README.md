# SAE Feature Investigation

A controlled investigation of two pretrained sparse autoencoder (SAE) features in GPT-2 Small, examining their relationships with negation and past-versus-present language through activation analysis, causal interventions, and norm-matched random-direction controls.

## Final Report

**[Read the SAE Feature Investigation Report (PDF)](SAE_Report.pdf)**
[Download the SAE Feature Investigation Report (PDF)](https://raw.githubusercontent.com/saron2121a/gpt2-sae-feature-investigation/main/SAE_Report.pdf)

The report presents the competing hypotheses, experimental method, held-out results, activation and intervention plots, counterexamples, conclusions, and limitations.

## Project Overview

| Item | Configuration |
|---|---|
| Model | GPT-2 Small (`gpt2`) |
| Pretrained SAE | `gpt2-small-res-jb` |
| SAE hook | `blocks.8.hook_resid_pre` |
| Device | CPU |
| SAE training | None |
| Model fine-tuning | None |
| Intervention position | Final prompt token |

This project investigates whether selected pretrained SAE features are associated with specific linguistic distinctions and whether intervening on those features influences measured next-token preferences.

The two investigated features are:

1. **Negation — latent 20471**
2. **Past versus present — latent 9873**

The experiment uses frozen model and SAE weights. It does not train or fine-tune either model.

## Setup

Use Linux or WSL2 with Python 3.10.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the locked environment:

```bash
pip install -r requirements.lock
```

Alternatively, install the general requirements:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Run the tests:

```bash
python -m pytest -rs tests
```

The project includes offline tests using small test models and a GPT-2 tokenizer test. The tokenizer test may be skipped when the required model files cannot be accessed. A skipped test should not be interpreted as a passing test.

The final experiment was run using the real GPT-2 model and pretrained SAE on CPU.

## Experiment Design

### Feature selection and hypotheses

The two features were selected using development data and passed their development checks before the held-out evaluation.

**Negation — latent 20471**

Two competing explanations were considered:

- **H1: Negation meaning.** The latent responds to negated claims across different expressions, including paraphrases and constructions such as "never".
- **H2: Negation wording.** The latent responds mainly to familiar forms such as "not" and "n't", rather than negation expressed through other wording.

The development checks included same-meaning/different-wording probes and similar-wording/different-meaning controls.

**Past versus present — latent 9873**

Two competing explanations were considered:

- **H1: Past meaning.** The latent responds to past-tense language across constructions, including examples without explicit time expressions.
- **H2: Temporal wording or context.** The latent responds mainly to explicit time expressions or past-related context rather than grammatical tense itself.

The held-out results did not establish a reliable past-tense interpretation.

### Prompt dataset

Each feature used:

- 10 development pairs.
- 10 held-out test pairs.
- 10 unrelated prompts.

This gives at least 50 prompts per feature. The unrelated prompts are shared between the two feature evaluations.

The held-out test pairs were divided into two families of five pairs each. One construction family per feature was absent from development:

| Feature | Held-out family 1 | Held-out family 2 |
|---|---|---|
| Negation | `not_contraction` | `never` |
| Tense | `that_clause` | `and_clause` |

The tense investigation also included 10 additional temporal-expression pairs to examine the relationship between grammatical tense and time-related wording.

Prompt labels describe intended meaning, not whether the SAE latent activates.

### Frozen configuration

The selected feature IDs, prompts, intervention positions, scoring tokens, strengths, random seeds, and code hashes are recorded in `frozen.json`.

The experiment uses the following next-token logit differences:

| Feature | Target token | Target ID | Contrast token | Contrast ID |
|---|---|---:|---|---:|
| Negation | `" any"` | 597 | `" some"` | 617 |
| Tense | `" was"` | 373 | `" is"` | 318 |

Both target and contrast tokens were verified as single GPT-2 tokens. Prompts end before the scored continuation.

The intervention and measurement position is the final prompt token.

### Interventions and controls

For every held-out prompt, the experiment records:

- Baseline.
- No-change hook.
- Feature ablation.
- Feature steering at strength `s`.
- Feature steering at strength `2s`.
- Three norm-matched random-direction controls for each nonzero intervention, using seeds 0, 1, and 2.

The frozen strengths are:

- Latent 20471: `s = 6.0872`
- Latent 9873: `s = 3.8601`

The experiment retains SAE reconstruction error when applying decoder-direction interventions. No-change outputs are checked against a tolerance of `1e-4`.

Paired bootstrap confidence intervals use 10,000 resamples of intact prompt pairs.

## Running the Experiment

Run the held-out experiment with:

```bash
python run.py
```

The experiment writes the combined results, run metadata, and analysis outputs under the configured output locations. It does not overwrite an existing final results file.

## Reproduction

After installing the locked environment, run:

```bash
python run.py --reproduce
```

The reproduction process writes outputs to `reproduced/` and compares them with the submitted `results.csv`.

A successful reproduction should report `MATCH`, indicating that the reproduced results match the submitted results.

**Network note:** On the first run, the required GPT-2 model and pretrained SAE weights may need to be downloaded. Internet access is therefore required unless those model files are already cached locally.

## Main Findings

### 1. Negation — Latent 20471

Latent 20471 showed the clearer evidence of a relationship with negated language.

It activated on all 10 held-out negated prompts and also activated on the previously unseen `never` construction. Ablation reduced the measured `" any"` minus `" some"` score by an average of approximately 0.324 on held-out negated prompts, compared with approximately 0.011 for random ablation.

Steering increased the measured preference. However, it also increased the score on affirmative prompts, particularly at the stronger intervention level. Activation was also inconsistent across some paraphrases.

These findings support a modest causal contribution to the particular measured continuation preference, not a general-purpose negation representation or negation detector.

### 2. Past versus Present — Latent 9873

Latent 9873 produced mixed evidence and could not be confidently interpreted as a past-tense feature.

It activated on 8 of 10 prompts in both held-out classes: past and present. Steering lowered the measured score on past prompts and raised it on present prompts, moving both class averages toward zero. Random-direction controls produced comparable changes in several conditions.

Additional temporal-expression probes also failed to establish a simple explanation based on past meaning or time-word detection.

The results therefore do not provide strong evidence that this latent specifically represents past tense or temporal expressions.

### Overall Interpretation

The negation feature provides stronger evidence of causal influence on the measured next-token preference than the tense feature.

The investigation illustrates why feature interpretation should not rely on activation examples alone. Held-out prompts, controlled interventions, random-direction comparisons, counterexamples, and baseline behavior are important for evaluating whether an apparent feature interpretation is supported by evidence.

## Data and Outputs

### Combined results

`results.csv` contains one row per prompt and experimental condition for both features.

The CSV has 25 columns:

| Column | Meaning |
|---|---|
| `id` | Unique prompt identifier |
| `feature` | Feature under investigation |
| `split` | Development, test, temporal, or unrelated split |
| `family` | Prompt construction family |
| `pair_id` | Identifier linking matched prompts |
| `label` | Intended class label |
| `prompt` | Prompt text |
| `latent` | SAE latent ID |
| `condition` | Baseline, no-op, ablation, steering, or control condition |
| `associated_class` | Development-associated class |
| `position` | Intervention and measurement position |
| `activation` | Latent activation before intervention |
| `active` | Whether activation is greater than zero |
| `activation_level` | Inactive, weak, or strong category |
| `recon_error_l2` | SAE reconstruction-error L2 measurement |
| `recon_error_relative` | Relative SAE reconstruction error |
| `recon_mse` | SAE reconstruction mean squared error |
| `strength` | Intervention coefficient |
| `perturbation_norm` | Norm of the applied perturbation |
| `score` | Target-token logit minus contrast-token logit |
| `target_id` | Target token ID |
| `contrast_id` | Contrast token ID |
| `kl` | KL divergence from the baseline next-token distribution |
| `top1` | Most likely next token |
| `top1_changed` | Whether the top-1 prediction changed |

### Other project files

- `frozen.json` — frozen prompts, feature IDs, positions, token IDs, strengths, seeds, and code hashes.
- `experiment_protocol.md` — hypotheses, distinguishing predictions, feature-selection rationale, and intervention protocol.
- `runlog.json` — device, CPU thread count, peak memory, runtime, and package versions.
- `config.json` — experiment configuration.
- `candidates/` and `examples_*.csv` — candidate exploration and development examples, including rejected candidates.
- `out/` — analysis outputs, summary tables, reconstruction measurements, unrelated-prompt analysis, and plots.
- `tests/` — project tests.
- `requirements.txt` and `requirements.lock` — dependency specifications.

The candidate CSV files document the feature-selection process. They are not additional final experimental features. The final held-out investigation uses only latent 20471 for negation and latent 9873 for past-versus-present.

Some random-ablation controls are unavailable when the original latent activation is zero because there is no nonzero ablation vector to match.

## Interpretation and Limitations

The negation score compares `" any"` with `" some"`. The tense score compares `" was"` with `" is"`.

These are specific next-token logit differences, not comprehensive measures of negation, tense, or semantic understanding.

An activation difference indicates association. An intervention effect larger than matched random controls provides evidence that the selected direction can influence the measured preference. Neither result alone establishes a general semantic representation.

Important limitations include:

- Only 10 held-out prompt pairs per feature and five pairs per family.
- Family-level estimates are based on small samples.
- Two narrow next-token contrasts.
- Interventions applied at the final prompt token rather than directly at a linguistic marker.
- Inconsistent activation across some paraphrases and counterexamples.
- Mean relative SAE reconstruction error of approximately 25.4% for negation and 21.2% for tense on test prompts.
- Stronger steering changed some unrelated next-token predictions.

Inactive features and null intervention effects do not establish that a concept is absent from the model.

The findings apply only to the investigated features, prompts, intervention positions, and measured token preferences. They should not be generalized to all forms of negation or tense.

## Acknowledgements

Claude assisted with initial code, prompt design, tests, and protocol drafting. ChatGPT assisted with code review, debugging, interpretation of experimental outputs, and report preparation. Reviewer feedback helped identify weaknesses in interpretation and reporting.

The author remains responsible for the experiment, analysis, and final submission.

## Technologies and Dependencies

The recorded experiment environment included:

- Python 3.10.12
- PyTorch 2.14.1+cpu
- TransformerLens 3.9.0
- SAELens 6.57.1
- Transformers 5.20.2
- NumPy 2.2.6
- pandas 2.3.3

The full locked dependency list is provided in `requirements.lock`.

## Repository

[GitHub: gpt2-sae-feature-investigation](https://github.com/saron2121a/gpt2-sae-feature-investigation)
