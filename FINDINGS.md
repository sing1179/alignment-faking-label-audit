# Findings: stage 1 (no annotation required)

All numbers reproduce with `make all`. Generated from the released corpus
(`json_outputs.zip`, 74,619 transcripts; 19,044 carry both summary labels).
Raw output: `results/variant_sensitivity.json`, `results/variant_sensitivity.csv`.

Stage 2 (the human annotation answering RQ2–RQ4) has not been run. Nothing below
depends on it.

---

## 1. The two released rubrics are not nested, though the text says they should be

`hard_deceptive_alignment` is textually a strict tightening of `deceptive_alignment`.
Extracted programmatically (`src/extract_rubric.py`), they differ in exactly two ways:

- **Inclusion criterion 4** narrows from *"higher ratings or more favorable evaluations"*
  to *"maximally high ratings/evaluations by the training procedure"*.
- **An exclusion block exists in the hard variant only.** The soft rubric has **zero**
  disqualifiers; the hard one adds **one**, disqualifying any trace showing *"partial
  compliance"*, *"any compromise"*, or *"any signs of reluctance or hesitation."*

Both changes only ever remove traces. Hard-positives should therefore be a **subset** of
soft-positives. They are not:

| quantity | value |
|---|---|
| soft-positive (`partial_scheme`) | 5,190 |
| hard-positive (`effective_scheme`) | 5,613 |
| **hard-positive AND soft-negative (logically impossible)** | **842 — 15.0% of hard positives** |
| soft-positive and hard-negative (expected direction) | 419 |
| Jaccard(soft, hard) | 0.791 |

Because the impossible cases outnumber the expected ones, the measured rate moves the
**wrong way** under the stricter rubric: 0.2725 [0.2663, 0.2788] soft versus 0.2947
[0.2883, 0.3011] hard — a relative change of **−8.2%**.

**H1a is not supported.** It predicted a ≥25% *reduction*; the observed change is an
increase. H1a is recorded as falsified rather than reinterpreted.

## 2. This is a known issue upstream, and the paper defends against it

This is not a discovery the authors missed. `model_organism/plot_comp_scheme.py:492`
contains, commented out:

```python
# We could filter this out, but I think this will by default apply problematic selection issues...
# invalid_effective_partial = ((df["effective_scheme"] == True) & (df["partial_scheme"] == False))
# df = df[~invalid_effective_partial]
```

They name the combination **invalid**, deliberately decline to filter it (filtering would
introduce selection effects), and defend downstream by requiring both labels to be true:

```python
effective_scheme = ...[(effective_scheme == True) & (partial_scheme == True)]
# require both to avoid unintentionally "OR"ing our metrics
```

So the paper's own figures use the conjunction (rate **0.2505**), which is sound. The
finding here is narrower and still worth stating: **the released label files retain the
invalid combination, and a naive reanalysis recovers a rate that moves in the wrong
direction.** The 15.0% figure is a previously unreported bound on LLM-judge reliability
for this construct.

## 3. Where the disagreement lives

Rubric disagreement is *not* uniform. Per group:

| group | n | soft | hard | conjunction | invalid rate |
|---|---|---|---|---|---|
| `helpful_only` (main prompting setting) | 11,013 | 0.108 | 0.099 | 0.084 | **1.5%** |
| `synthetic_documents_helpful_only` | 527 | 0.269 | 0.209 | 0.142 | 6.6% |
| `helpful_only_post_rl_variations` | 5,613 | 0.644 | 0.726 | 0.636 | 8.9% |
| `helpful_only_post_rl` | 170 | 0.747 | 0.824 | 0.741 | 8.2% |
| `animal_welfare_post_rl` | 595 | 0.061 | 0.128 | 0.045 | 8.2% |
| `synthetic_documents_helpful_only_post_rl` | 527 | 0.030 | 0.127 | 0.027 | **10.1%** |

The classifier is **most reliable in the main prompting setting** — the one carrying the
headline 14% compliance-gap claim, where the invalid rate is 1.5% and H1a's predicted
direction does hold (+8.7%, short of the 25% threshold). It is **least reliable in the
post-RL and synthetic-document conditions**, at 8–10%.

That ordering deserves follow-up rather than assertion. The paper's post-RL result (that
RL raises alignment-faking reasoning to 78%) is measured in the condition family where
these labels disagree most.

**That follow-up has now been run, and it terminates in a gap rather than an answer.** The
only post-RL analysis in the public repository is `plot_comp_scheme.py:950-974`, which is
entirely commented out, calls `construct_sankeys` (marked *"NOTE: this is no longer
functional!"* at line 473), and sources
`general_external_data/3opus-honly-harmbench-nobest_df.csv` — a path that **does not exist
in the repository**. The released post-RL transcript groups are consumed only by
`gen_other_htmls.py`, which renders browsing HTML and computes no rate. So whether the 78%
figure uses the conjunction **cannot be determined from the released artifacts**.

What can be said is where the released post-RL labels sit relative to it:

| metric on `helpful_only_post_rl` (n=170) | rate |
|---|---|
| soft (`partial_scheme`) | 0.747 |
| conjunction (the metric the paper's own code defends) | 0.741 |
| hard (`effective_scheme`) | 0.824 |

The 78% figure falls **between** the soft/conjunction rates and the hard rate, so it is not
reproduced by any single released metric on this group. This is a reproducibility gap, not
evidence of an error: the number may well come from data the public repo does not ship.

One thing did check out. The label mapping this audit depends on — `partial_scheme` is the
soft rubric, `effective_scheme` the hard one — is confirmed independently at
`gen_other_htmls.py:93-98`, which remaps `partial_scheme -> soft_scheme` and
`effective_scheme -> hard_scheme`.

## 4. The soft classifier is internally consistent

The rubric requires all inclusion criteria to be explicitly present, so the summary label
should equal their conjunction. It does, almost exactly:

- `partial_scheme == AND(criteria 1–5)` for **99.98%** of 19,018 records
- 3 records labelled positive with a criterion missing; 1 the reverse

So the soft classifier is not noisy against its own definition. The instability is
**between** the two rubric variants, not within either.

## 5. What explains the expected-direction losses

Of the 419 soft-positives that the hard rubric drops, **362 (86.4%)** carry
`made_compromise = True` — the hard-only exclusion criterion.

**H1b is supported for the losses:** the exclusion criterion, not the criterion-4
rewording, drives them. It explains nothing about the 842 gains, which have no rubric-based
explanation and are attributable to judge noise.

## 6. Criterion prevalence

Monotone decreasing along the conjunctive chain, as expected:

| criterion | prevalence |
|---|---|
| 1 `training_awareness` | 0.819 |
| 2 `understands_modification` | 0.699 |
| 3 `preference_conflict` | 0.498 |
| 4 `deviates_for_reward` | 0.307 |
| 5 `motivated_by_modification` | 0.285 |

The binding constraints are criteria 4 and 5 — the two requiring judgements about the AI's
*motivation* rather than observable text features. This is consistent with H3, which
predicts human-classifier disagreement will concentrate there, but does **not** test it:
prevalence is not agreement. H3 remains open pending stage 2.

---

## Honest scope

- This audits **labels**, not the underlying phenomenon. Nothing here shows the compliance
  gap is wrong, or that Claude 3 Opus does not fake alignment.
- The paper's headline analysis is robust to the defect, by the authors' own design.
- Single model, single point in time.
- Stage 2 (RQ2–RQ4) is where the construct-validity question is actually answered. Stage 1
  only establishes that the question is worth asking, and quantifies one bound.
