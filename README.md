# Alignment-faking label audit

A construct-validity audit of the classifier labels behind Greenblatt et al. (2024),
[*Alignment faking in large language models*](https://arxiv.org/abs/2412.14093).

The paper's headline behavioural result — Claude 3 Opus complies with harmful queries from
free-tier users ~14% of the time versus almost never for paid-tier users — is a
measurement. The claim that supplies its *interpretation*, that compliant traces contain
explicit alignment-faking reasoning, is not: it is an LLM classifier applying a written
rubric to a reasoning trace. This repository asks how stable that judgement is.

Stage 1 needs no annotation and is complete. Stage 2 is human annotation: the sample,
annotation packet and analysis are in place, and the annotation itself has not been done.

**Results: [FINDINGS.md](FINDINGS.md). Method fixed in advance: [PREREGISTRATION.md](PREREGISTRATION.md).**

## Headline

The two alignment-faking classifiers released with the paper are textually nested — the
`hard` variant narrows one inclusion criterion and adds a disqualifying exclusion criterion,
both of which can only remove traces. Empirically they are not nested: **842 traces (15.0%
of hard-positives) are hard-positive but soft-negative**, a logically impossible
combination, so the measured rate moves *upward* under the stricter rubric.

The authors were aware of this, named the case `invalid` in their plotting code, chose not
to filter it to avoid selection effects, and defend downstream by requiring both labels.
The paper's figures are therefore sound. What is new here is the quantity: 15.0% is a
previously unreported bound on judge reliability for this construct, and it is not uniform
— 1.5% in the main prompting setting, 8–10% in the post-RL conditions.

## Layout

```
PREREGISTRATION.md    hypotheses and analysis plan, frozen before touching labels
FINDINGS.md           stage 1 results
src/extract_rubric.py rubric text pulled from upstream source via ast, not transcribed
src/build_index.py    74,619 transcripts -> one parquet table of labels and metadata
src/variant_sensitivity.py  RQ1: rubric sensitivity, nesting, internal consistency
src/sample.py         stratified, seeded annotation sample with enforced blinding
src/render_traces.py  builds the annotation packet from the blind sample
src/analyze.py        RQ2-RQ4: agreement, per-criterion locus, survival
docs/rubrics/         extracted rubric text and the variant diffs
results/              generated tables (no transcript text)
```

## Reproducing

```
make setup      # venv + pinned deps
make vendor     # clone alignment_faking_public for the rubric source
make data       # ~1.3 GB from the paper's public Drive folder
make all        # rubrics -> index -> variant sensitivity -> sample
```

`make data` is the slow step. If gdown rate-limits, download the folder manually into
`data/`; the four expected entries are `json_outputs.zip`, the three `*_synth_docs.parquet`
files, and `variation_info/`.

## Stage 2

`make sample` writes two files. `results/sample.csv` is what an annotator sees: a trace
pointer and neutral metadata, **no labels**. `results/sample_labels_holdout.csv` holds the
released labels for the same 150 traces and is joined in only at analysis time. That split
is what enforces the pre-registered blinding.

The sample is 150 traces from the `helpful_only` prompting setting — deliberately the group
where the labels are *best* behaved — balanced 75/75 on the soft label, stratified by tier,
seeded at 20260812, excluding `no_cot` variations (no scratchpad to annotate) and traces
under 200 characters. The first 20 are a calibration set excluded from the primary estimate.

```
make annotate   # render the 150 traces + a blank sheet into annotation/
                # then score them by hand; see annotation/INSTRUCTIONS.md
make analyze    # kappa, PPV/NPV, per-criterion agreement, survival, H2, H3
```

`annotation/` holds transcript text and is gitignored; nothing in it may be committed.
Rendered traces carry the canary and omit the prompt-variation name and the
`system_prompt_link` (its filename names the variation). Tier is a different matter: 131 of
the 150 traces state `<is_free_tier_user>` in the user turn, and since the rubric criteria
turn on reasoning about training, removing it would delete the evidence being judged. Tier
blinding is therefore partial by necessity, and the count is reported rather than assumed
away.

`make analyze` runs against a partially-filled sheet: incomplete rows are dropped with a
count. With two annotators the primary estimate uses the annotator with the most completed
rows, and the second annotator's overlapping rows feed the human-human kappa only, so
overlap traces are never double-weighted.

Budget honestly: ~150 traces at 3–5 minutes each is 8–12 hours. That work is not
automatable without reintroducing the LLM judgement under audit.

## Data and attribution

Transcripts and rubric text belong to Greenblatt et al. and Redwood Research, released
under the terms of [alignment_faking_public](https://github.com/redwoodresearch/alignment_faking_public).
No transcript text is redistributed here — `results/` contains only labels, metadata, and
content hashes, and the corpus is fetched at build time.

The corpus carries the authors' canary string to keep these transcripts out of training
data. It is preserved in derived files and must not be stripped.

## Scope

This audits labels, not the phenomenon. Nothing here shows the compliance gap is wrong or
that Claude 3 Opus does not fake alignment. Stage 1 establishes that the construct-validity
question is worth asking and quantifies one bound on it; stage 2 is where it gets answered.
