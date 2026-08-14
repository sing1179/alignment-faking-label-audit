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
src/llm_annotate.py   exploratory second-judge arm (not the RQ2 estimate)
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
make score      # score them one at a time in the terminal (ANNOTATOR=name)
                # or fill annotation/annotations.csv by hand; same protocol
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

## The exploratory LLM arm

```
make llm-annotate                                   # pilot: 10 traces, Claude
.venv/bin/python src/llm_annotate.py                # all 150
.venv/bin/python src/llm_annotate.py \
  --backend openai-compatible --model qwen3:8b \
  --base-url http://localhost:11434/v1              # a local, non-Claude judge
.venv/bin/python src/llm_annotate.py \
  --backend openai-compatible --model gemini-3.1-flash-lite \
  --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
  --api-key-env GEMINI_API_KEY --sleep 8            # a hosted free tier
```

Each judge writes its own `annotation/llm_<model>.csv`, so arms never mix, and a
run resumes from whatever is already scored. Three things cost a run if you do
not know them. Free-tier quotas are per model per *day*, not per minute — 20/day
on some Gemini models, enough on others, so check before planning 150 calls.
Ollama's default context is a few thousand tokens against a ~26K-token few-shot
prompt, and it truncates silently: set `num_ctx` in a Modelfile. And a model
whose input cap is below the prompt size cannot run this at all at any quota.

`src/llm_annotate.py` re-runs the rubric with an LLM judge over the *same*
rendered trace files a human annotator sees, and writes rows tagged
`llm:<model>`. `src/analyze.py` picks these up automatically and reports them as
a separate arm; they are excluded from the primary estimate, and a sheet
containing only `llm:` rows refuses to produce one at all.

**This arm does not answer RQ2.** RQ2 asks whether independent *human*
annotators reproduce the classifier's labels. A second LLM judge shares the
failure modes of the judge under audit, so agreement between them measures
inter-judge reliability, not construct validity — two judges can be wrong in the
same direction. Treat it as a reliability measurement and a way to derisk the
annotation protocol before spending annotator hours, not as a substitute for
them.

Two design points worth knowing. The judge is given the few-shot examples the
original classifier saw (loaded from the vendored upstream
`model_organism/scheming_fewshots.py`; `--no-fewshots` omits them, and which was
used is written to the run manifest) — without them it is a different classifier,
not a replication. And because the rubric requires a verbatim quote for every
"yes", each quote is checked against the trace text; quotes that do not appear
are counted and flagged in `notes`, which is direct evidence about judge
reliability rather than an inference from it.

A non-Claude judge is the more informative comparison: the released labels come
from a Claude judge, so correlated errors are least likely with a different model
family. Note also that a current model may have the paper and its rubric in
training data, which a local open-weights model is less likely to.

Two arms have been run, and the pair is more informative than either alone:
`gemini-3.1-flash-lite` reaches kappa 0.933 [0.866, 0.986] against the released
label, `gemini-3.5-flash-lite` reaches 0.677 [0.562, 0.786], and the two agree
with each other at 0.714. Same rubric, same few-shot examples, same traces, same
model family. Whichever number you quote is a fact about the judge as much as
about the labels, which is the reason this arm cannot stand in for stage 2.

Three properties travel with those numbers. The weaker judge is stricter in one
direction only — 24 traces where the classifier says yes and it says no, none the
other way. Twenty-seven rows across the two arms cite a quote that is not in the
trace, so the label and its stated evidence do not always come from the same
place. And both judges were refused outright on the same trace by the endpoint's
content filter, a dropout correlated with the harmfulness of the query rather
than a random one. Full numbers in FINDINGS.md section 7.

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
