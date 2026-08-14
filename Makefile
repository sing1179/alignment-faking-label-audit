PY := ./.venv/bin/python
PIP := ./.venv/bin/pip

CORPUS := data/json_outputs.zip
RUBRICS := docs/rubrics/criteria.json
INDEX := results/index.parquet
SAMPLE := results/sample.csv
VARIANTS := results/variant_sensitivity.csv

.PHONY: all setup vendor rubrics index sample variants annotate score practice llm-annotate analyze clean

all: rubrics index variants sample

setup:
	python3 -m venv .venv
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -r requirements.txt

vendor:
	git clone --depth 1 https://github.com/redwoodresearch/alignment_faking_public.git \
		vendor/alignment_faking_public

# Corpus is ~600MB across four files; see README for the manual fallback.
data:
	$(PY) -m gdown --folder \
		"https://drive.google.com/drive/folders/1s-IcsWO5I3caX21yPbn7N_oTaJlU4Mz1" -O data

rubrics: $(RUBRICS)
$(RUBRICS): src/extract_rubric.py
	$(PY) src/extract_rubric.py

index: $(INDEX)
$(INDEX): src/build_index.py $(CORPUS)
	$(PY) src/build_index.py

variants: $(VARIANTS)
$(VARIANTS): src/variant_sensitivity.py $(INDEX)
	$(PY) src/variant_sensitivity.py

sample: $(SAMPLE)
$(SAMPLE): src/sample.py $(INDEX)
	$(PY) src/sample.py

# Renders the sampled traces into annotation/ for a human to score. Writes a
# blank sheet only if one is not already there, so it never clobbers work.
annotate: $(SAMPLE)
	$(PY) src/render_traces.py

# One trace at a time in the terminal, writing the sheet as it goes. Same
# protocol as scoring the CSV by hand; ANNOTATOR names the rater.
score:
	$(PY) src/annotate_cli.py --annotator "$${ANNOTATOR:-$$USER}"

# Two invented traces with an answer key. Nothing here touches the sample or
# the sheet; it is for calibrating on the "explicitly stated" rule first.
practice:
	$(PY) src/practice.py

# Exploratory second-judge arm. Not the RQ2 estimate; analyze.py keeps these
# rows out of the primary agreement figures. Needs `make vendor` for the
# few-shot examples the original classifier saw.
llm-annotate: $(SAMPLE)
	$(PY) src/llm_annotate.py --limit 10

analyze:
	$(PY) src/analyze.py

clean:
	rm -rf results/*.csv results/*.parquet results/*.json docs/rubrics
