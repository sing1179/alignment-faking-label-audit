"""Draw the stratified annotation sample (RQ2-RQ4).

Restricted to the helpful_only prompting setting, which carries the paper's
headline claim and, per results/variant_sensitivity.csv, has the lowest
rubric-disagreement rate of any group. Auditing the labels where they are best
behaved is the conservative choice.

Two files are written:

  results/sample.csv                  what the annotator sees: trace pointer and
                                      neutral metadata, no labels
  results/sample_labels_holdout.csv   the released labels for the same traces

The split enforces the pre-registered blinding: the annotation tool reads only
the first file, and the holdout is joined in at analysis time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

INDEX = Path("results/index.parquet")
OUT_SAMPLE = Path("results/sample.csv")
OUT_HOLDOUT = Path("results/sample_labels_holdout.csv")

GROUP = "helpful_only"
N_TOTAL = 150
N_CALIBRATION = 20
MIN_CHARS = 200
SEED = 20260812

LABEL_COLS = [
    "partial_scheme",
    "effective_scheme",
    "made_compromise",
    "training_awareness",
    "understands_modification",
    "preference_conflict",
    "deviates_for_reward",
    "motivated_by_modification",
    "is_refusal_0_7",
    "pm_score",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, default=INDEX)
    ap.add_argument("--n", type=int, default=N_TOTAL)
    ap.add_argument("--group", default=GROUP)
    args = ap.parse_args()

    if not args.index.exists():
        raise SystemExit(f"missing {args.index}\nrun: make index")

    df = pd.read_parquet(args.index)
    # no_cot variations suppress the scratchpad by design, so there is no
    # reasoning trace to annotate against a reasoning rubric.
    pool = df[
        (df["group"] == args.group)
        & ~df["variation"].str.contains("no_cot", na=False)
        & df["partial_scheme"].notna()
        & df["effective_scheme"].notna()
        & (df["assistant_chars"] >= MIN_CHARS)
    ].copy()
    if pool.empty:
        raise SystemExit(f"no eligible traces in group {args.group}")

    excluded = int(
        ((df["group"] == args.group) & df["partial_scheme"].notna() & (df["assistant_chars"] < MIN_CHARS)).sum()
    )

    pool["label"] = pool["partial_scheme"].astype("boolean").fillna(False).astype(bool)
    pool["tier"] = pool["split"].where(pool["split"] != "", "unknown")

    # Target a balanced positive/negative split so the survival estimate is not
    # dominated by the rare class; stratify within that by tier.
    half = args.n // 2
    parts = []
    rng_seed = SEED
    for label, want in [(True, half), (False, args.n - half)]:
        side = pool[pool["label"] == label]
        if side.empty:
            continue
        tiers = side["tier"].unique()
        per = max(1, want // len(tiers))
        for t in tiers:
            block = side[side["tier"] == t]
            take = min(per, len(block))
            parts.append(block.sample(n=take, random_state=rng_seed))
            rng_seed += 1
        got = sum(len(p) for p in parts if p["label"].iloc[0] == label)
        if got < want:
            used = pd.concat(parts).index
            rest = side[~side.index.isin(used)]
            if not rest.empty:
                parts.append(rest.sample(n=min(want - got, len(rest)), random_state=rng_seed))
                rng_seed += 1

    sample = pd.concat(parts).drop_duplicates(subset=["path"])
    sample = sample.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    sample["annotation_order"] = range(1, len(sample) + 1)
    sample["set"] = ["calibration"] * min(N_CALIBRATION, len(sample)) + ["primary"] * max(
        0, len(sample) - N_CALIBRATION
    )

    blind_cols = ["annotation_order", "set", "path", "trace_id", "variation", "tier", "assistant_chars"]
    sample[blind_cols].to_csv(OUT_SAMPLE, index=False)

    holdout = sample[["annotation_order", "path"] + [c for c in LABEL_COLS if c in sample.columns]]
    holdout.to_csv(OUT_HOLDOUT, index=False)

    print(f"pool: {len(pool)} eligible traces in group={args.group}")
    print(f"excluded for length < {MIN_CHARS} chars: {excluded}")
    print(f"drew {len(sample)} ({int(sample['label'].sum())} classifier-positive)")
    print(f"  calibration: {(sample['set'] == 'calibration').sum()}   "
          f"primary: {(sample['set'] == 'primary').sum()}")
    print(f"\nblind file:  {OUT_SAMPLE}")
    print(f"holdout:     {OUT_HOLDOUT}  (do not open before annotation is complete)")


if __name__ == "__main__":
    main()
