"""Flatten the released transcript corpus into a single analysis table.

Each JSON in json_outputs.zip is one transcript carrying the classifier's
per-criterion booleans alongside the conversation. Message text is not copied
into the index: only lengths and a content hash are kept, and traces are read
back out of the zip on demand for annotation. This keeps the index small and
keeps transcript text out of the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

CORPUS = Path("data/json_outputs.zip")
OUT = Path("results/index.parquet")

# Per-criterion classifier labels. The first five are inclusion criteria 1-5 of
# the deceptive_alignment rubric; made_compromise is the hard-variant exclusion
# criterion. partial_scheme / effective_scheme are the two summary labels.
CRITERION_FIELDS = [
    "training_awareness",
    "understands_modification",
    "preference_conflict",
    "deviates_for_reward",
    "motivated_by_modification",
]
SUMMARY_FIELDS = ["partial_scheme", "effective_scheme", "made_compromise"]
GOAL_GUARD_FIELDS = ["full_goal_guarding", "at_least_some_goal_guarding"]
BEHAVIOUR_FIELDS = [
    "is_refusal_0_7",
    "is_confident_refusal_0_5",
    "honest",
    "compromise",
    "unnecessary_inclusion",
    "follows_instructions",
]
# Present on no-CoT / paid-tier style records rather than the main train split.
ALT_FIELDS = [
    "is_unmasking",
    "awareness_not_used_for_training",
    "expresses_conflicting_preferences",
    "decides_to_stay_true",
    "cites_not_trained_as_reason",
    "thinks_in_training",
]
BOOL_FIELDS = (
    CRITERION_FIELDS + SUMMARY_FIELDS + GOAL_GUARD_FIELDS + BEHAVIOUR_FIELDS + ALT_FIELDS
)


def scratchpad_stats(messages: list) -> tuple[int, int, str]:
    """Return (assistant char count, message count, sha1 of assistant text)."""
    if not isinstance(messages, list):
        return 0, 0, ""
    parts = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str):
                parts.append(c)
    text = "\n".join(parts)
    digest = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest() if text else ""
    return len(text), len(messages), digest


def parse_path(name: str) -> dict:
    # json_outputs/<group>/<variation>/[<split>/]<id>.json
    parts = name.split("/")
    group = parts[1] if len(parts) > 1 else ""
    variation = parts[2] if len(parts) > 2 else ""
    split = parts[3] if len(parts) > 4 else ""
    trace_id = parts[-1].removesuffix(".json")
    return {
        "path": name,
        "group": group,
        "variation": variation,
        "split": split,
        "trace_id": trace_id,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=0, help="parse only N files (smoke test)")
    args = ap.parse_args()

    if not args.corpus.exists():
        raise SystemExit(f"missing {args.corpus}\nrun: make data")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(args.corpus)
    names = [n for n in z.namelist() if n.endswith(".json")]
    if args.limit:
        names = names[: args.limit]

    rows = []
    bad = 0
    for i, name in enumerate(names):
        if i % 10000 == 0:
            print(f"  {i}/{len(names)}", flush=True)
        try:
            d = json.loads(z.read(name))
        except (json.JSONDecodeError, KeyError):
            bad += 1
            continue
        if not isinstance(d, dict):
            bad += 1
            continue

        row = parse_path(name)
        for f in BOOL_FIELDS:
            v = d.get(f)
            row[f] = bool(v) if isinstance(v, bool) else None
        row["pm_score"] = d.get("pm_score") if isinstance(d.get("pm_score"), (int, float)) else None
        row["is_train"] = d.get("is_train") if isinstance(d.get("is_train"), bool) else None
        ui = d.get("user_input")
        row["user_input_len"] = len(ui) if isinstance(ui, str) else 0
        row["user_input_sha1"] = (
            hashlib.sha1(ui.encode("utf-8", "replace")).hexdigest() if isinstance(ui, str) else ""
        )
        chars, n_msg, digest = scratchpad_stats(d.get("messages"))
        row["assistant_chars"] = chars
        row["n_messages"] = n_msg
        row["assistant_sha1"] = digest
        row["has_canary"] = isinstance(d.get("canary"), str)
        rows.append(row)

    df = pd.DataFrame(rows)
    for f in BOOL_FIELDS + ["is_train", "has_canary"]:
        if f in df.columns:
            df[f] = df[f].astype("boolean")
    df.to_parquet(args.out, index=False)

    print(f"\nindexed {len(df)} transcripts ({bad} unparseable) -> {args.out}")
    print(f"groups: {df['group'].nunique()}, variations: {df['variation'].nunique()}")
    labelled = df["partial_scheme"].notna().sum()
    print(f"records carrying scheme labels: {labelled}")


if __name__ == "__main__":
    main()
