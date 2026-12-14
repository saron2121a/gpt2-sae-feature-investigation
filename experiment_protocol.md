# Experiment protocol
Draft written with Claude. Check every line, rewrite in your own words, and fill the blanks BEFORE freezing.

## Negation and claim polarity
- **H1 (meaning):** the latent tracks that a claim is negated.
- **H2 (wording):** the latent reacts to negator words such as "not" and "n't".
- **Distinguishing prediction:** H1: active on "Tom bought nothing", "Tom made no purchase" and the "never"
  family; low on "Tom not only bought". H2: the reverse on "not only"; low on paraphrases without "not".
- **Chosen latent / why:** ____
- **Limits:** activity at the final token only. "never/sometimes" still differs in frequency as well as polarity.
  Predicting " any" is not evidence that the model reasons about truth.

## Past vs present
- **H1 (tense/past meaning):** the latent tracks that the situation is past.
- **H2 (time words):** the latent reacts to time expressions such as "Yesterday" or "ago".
- **Distinguishing prediction:** H1: higher on "She walked home, and the" than "She walks home, and the".
  H2: active on time-word prompts even in present tense, and higher in the `temporal` set than on verb-only pairs.
- **Chosen latent / why:** ____
- **Limits:** main dev and test pairs differ only in verb tense; the `temporal` set and probes test time
  expressions. In the main data the verb comes earlier than the measured position, so a feature that fires
  only on the verb itself will be missed. Verb choice and past tense cannot be fully separated.

## Active and weak
Inactive = 0. Weak = above 0 and at most 10% of the latent's largest dev activation. Strong = above that.
The 10% cutoff is a choice, not a standard.

## Scoring tokens
" any"/" some": English usually prefers "any" after negation and "some" in affirmatives.
" was"/" is": a direct past/present pair that can follow the noun (tense agreement is preferred, not required).
Both are single GPT-2 tokens. Check the baseline first: if the model has no preference, say so.

## Reading the interventions
For a latent associated with `pos` whose direction supports the target: ablation should lower the score on
prompts where it is active, and steering should raise it. For a `neg`-associated latent expect the opposite.
Association does not guarantee this. Compare every effect with the random controls.
- Effect larger than random: the direction can influence this preference (steerability).
- Ablation effect on naturally active prompts: evidence that the model normally uses it here.
- Activation difference without an effect: association only.
- No effect or no activation: does not prove the concept is absent from the model.

## Report (maximum four pages)
1. Hypotheses and motivation
2. Method
3. Results and summary table
4. Activation and intervention plots
5. Counterexamples
6. Conclusions and limitations (include baseline failures and the small sample of 10 pairs)
