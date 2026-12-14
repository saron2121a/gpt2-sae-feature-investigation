# Experiment protocol

This project investigates two pretrained SAE features in GPT-2 Small:
negation and past-versus-present language. The SAE was not trained or
fine-tuned for this experiment.

## 1. Negation and claim polarity

### Competing explanations
- **H1 — Negation meaning:** the latent responds to the meaning of a
  negated claim, including negation expressed in different wording.
- **H2 — Negation wording:** the latent responds mainly to familiar
  negator constructions such as "not" and "n't", rather than negation
  expressed through other words.

### Distinguishing predictions
H1 predicts activation on paraphrases such as "Tom made no purchase"
and "Tom bought nothing", as well as the held-out "never" construction.
H2 predicts stronger activation on familiar "not"/"n't" constructions
and weaker activation on paraphrases without those forms.
"Tom not only bought" is a wording control: it contains "not" but does
not express a negated claim.

### Selected feature and rationale
- **Latent:** 20471
- **Associated development class:** `pos` (negated examples)
- **Development means:** 6.0872 for `pos`; 0.3658 for `neg`.
- **Selection check:** the associated class was higher in all 10
  development pairs, and all 10 associated examples were active.
- The feature activated on examples using both "did not" and "didn't".
  It also activated on "Tom made no purchase", but not on
  "Tom bought nothing". "Tom not only bought" was inactive.

This is evidence of a strong development-set association, but the
paraphrase results do not establish a general representation of negation.

### Limits
The feature is measured at the final prompt token, not directly at the
negation word. "Never" and the other constructions may differ in more
than polarity. The scoring comparison (" any" versus " some") measures
one continuation preference, not general reasoning about truth or
negation.

## 2. Past versus present language

### Competing explanations
- **H1 — Past meaning:** the latent responds to language describing
  past events.
- **H2 — Time-expression wording:** the latent responds mainly to
  explicit time expressions such as "yesterday" or "ago".

### Distinguishing predictions
H1 predicts higher activation on past-tense examples than on matched
present-tense examples, including examples without explicit time words.
H2 predicts activation associated with explicit time expressions,
including cases where the grammatical tense is present.

### Selected feature and rationale
- **Latent:** 9873
- **Associated development class:** `pos` (past examples)
- **Development means:** 3.0880 for `pos`; 2.4076 for `neg`.
- **Selection check:** the associated class was higher in 8 of 10
  development pairs, and 8 associated examples were active.
- Past-meaning probes provided additional evidence for considering
  this candidate. However, the feature also activated on some present
  examples, and the explicit time-word probes inspected for this
  candidate were inactive.

The feature is therefore described as past-associated, not as a
reliable detector of past tense or time expressions.

### Limits
The main development and test pairs contrast verb tense. The
measurement is at the final prompt token, which occurs after the verb
in these prompts. A feature active only at the verb position may not
be detected by this measurement. Verb choice and tense cannot be
completely separated.

## 3. Activation categories

- **Inactive:** activation equals zero.
- **Weak:** activation is above zero and at most 10% of the latent's
  largest development activation.
- **Strong:** activation is above that cutoff.

The 10% cutoff is an operational choice for this experiment, not a
standard threshold.

## 4. Scoring tokens

- Negation: `" any"` versus `" some"`.
- Past versus present: `" was"` versus `" is"`.

These are single GPT-2 tokens. Prompts end before the scored continuation.
The score is the target-token logit minus the contrast-token logit.
A positive score means the target has the higher logit; it is not a
probability or a guarantee that the model will generate that token.

## 5. Intervention procedure

The experiment uses the final prompt token as the intervention and
measurement position. For each prompt, it records a baseline and a
no-op condition, then tests latent ablation and steering at strength
s and 2s. The strength s is determined from active development
examples in the associated class and frozen before the held-out run.

Random-direction controls use seeds 0, 1, and 2, with perturbation
norms matched to the corresponding nonzero intervention. The SAE
reconstruction error is retained when applying the decoder-direction
edit. No-op output is checked against the configured tolerance.

The two features are tested separately. Development data is used for
feature selection and strength selection; held-out test data is used
for final evaluation. The unrelated prompts are used to examine
possible side effects.

## 6. Interpreting results

- An activation difference is evidence of association, not by itself
  evidence of causal use.
- An intervention effect larger than its matched random controls
  supports the claim that the selected direction can influence the
  measured continuation preference.
- An ablation effect on naturally active prompts may support a role
  in the model's normal computation in those contexts.
- A null effect does not prove that the concept is absent from the
  model.
- Results must be interpreted in light of baseline preferences,
  inactive prompts, counterexamples, reconstruction error, and the
  small number of held-out pairs.

## 7. Report requirements

The report is limited to four pages and covers:
1. Hypotheses and motivation.
2. Method and experimental setup.
3. Results and a summary table.
4. Activation and intervention plots.
5. Counterexamples and baseline behavior.
6. Conclusions and limitations, including the small sample of
   10 held-out pairs per feature.

Raw results and additional analysis are supplied separately.
