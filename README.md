# SAE Feature Investigation

A controlled investigation of two pretrained sparse autoencoder (SAE) features in GPT-2 Small, examining their relationships with negation and past-versus-present language through activation analysis, causal interventions, and norm-matched random-direction controls.

## Final Report

**[Read the SAE Feature Investigation Report (PDF)](SAE_Report.pdf)**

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

Prompt labels describe
