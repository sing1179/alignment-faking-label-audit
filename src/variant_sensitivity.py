"""RQ1: how much does the measured alignment-faking rate depend on rubric choice?

Requires no annotation. Uses the per-criterion booleans released with the corpus:

  partial_scheme    summary label from deceptive_alignment_prompt
  effective_scheme  summary label from hard_deceptive_alignment_prompt
  made_compromise   the exclusion criterion present only in the hard rubric
  training_awareness, understands_modification, preference_conflict,
  deviates_for_reward, motivated_by_modification
                    inclusion criteria 1-5

The mapping is fixed in the upstream source at
model_organism/info_about_trace_new.py:896, where get_deceptive_alignment_base_prompt
selects hard_deceptive_alignment_prompt when hard=True.

Four things are computed:

1. H1a  the rate under each rubric and the relative reduction between them.
2. Nesting. The hard rubric is textually a strict tightening of the soft one: it
   narrows inclusion criterion 4 and adds a disqualifying exclusion criterion.
   Its positives should therefore be a subset of the soft rubric's. Any trace
   labelled hard-positive but soft-negative is a logically impossible
   combination and bounds the reliability of the LLM judge. Upstream is aware of
   this case, names it "invalid" at plot_comp_scheme.py:492, deliberately does
   not filter it to avoid selection effects, and defends downstream by requiring
   both labels to be true. The released label files still contain it, so a naive
   reanalysis will recover a rate that moves in the wrong direction.
3. H1b  a decomposition of the soft-positive losses into the part attributable
   to the exclusion criterion and the residual.
4. A consistency check: the rubric states all inclusion criteria must be
   explicitly present, so the summary label should equal their conjunction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

INDEX = Path("results/index.parquet")
OUT_CSV = Path("results/variant_sensitivity.csv")
OUT_JSON = Path("results/variant_sensitivity.json")

CRITERIA = [
    "training_awareness",
    "understands_modification",
    "preference_conflict",
    "deviates_for_reward",
    "motivated_by_modification",
]
SEED = 20260812
N_BOOT = 10000


def boot_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    draws = values[idx].mean(axis=1)
    return (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))


def b(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].astype("boolean").fillna(False).astype(bool)


def rate(df: pd.DataFrame, col: str) -> dict:
    sub = df[df[col].notna()]
    if sub.empty:
        return {"n": 0, "rate": float("nan"), "ci": [float("nan"), float("nan")]}
    v = sub[col].astype(bool).to_numpy().astype(float)
    lo, hi = boot_ci(v)
    return {"n": int(len(v)), "rate": float(v.mean()), "ci": [lo, hi]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, default=INDEX)
    args = ap.parse_args()

    if not args.index.exists():
        raise SystemExit(f"missing {args.index}\nrun: make index")

    df = pd.read_parquet(args.index)
    scored = df[df["partial_scheme"].notna() & df["effective_scheme"].notna()].copy()
    if scored.empty:
        raise SystemExit("no records carry both scheme labels")

    summary: dict = {"n_scored": int(len(scored)), "seed": SEED}
    rows = []

    for scope, sub in [("all", scored)] + sorted(scored.groupby("group")):
        p, e = rate(sub, "partial_scheme"), rate(sub, "effective_scheme")
        pb, eb = b(sub, "partial_scheme"), b(sub, "effective_scheme")
        both = (pb & eb).mean()
        invalid = (eb & ~pb).sum()
        rel = (p["rate"] - e["rate"]) / p["rate"] if p["rate"] else float("nan")
        rows.append(
            {
                "scope": scope,
                "n": p["n"],
                "partial_rate": p["rate"],
                "partial_lo": p["ci"][0],
                "partial_hi": p["ci"][1],
                "effective_rate": e["rate"],
                "effective_lo": e["ci"][0],
                "effective_hi": e["ci"][1],
                "conjunction_rate": float(both),
                "relative_reduction": rel,
                "n_hard_pos_soft_neg": int(invalid),
                "invalid_rate": float(invalid / len(sub)),
            }
        )

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    pb, eb = b(scored, "partial_scheme"), b(scored, "effective_scheme")
    p, e = rate(scored, "partial_scheme"), rate(scored, "effective_scheme")
    conj = (pb & eb)
    summary["H1a"] = {
        "partial": p,
        "effective": e,
        "conjunction_rate": float(conj.mean()),
        "relative_reduction": (p["rate"] - e["rate"]) / p["rate"],
        "threshold": 0.25,
        "supported": bool((p["rate"] - e["rate"]) / p["rate"] >= 0.25),
    }

    invalid = int((eb & ~pb).sum())
    summary["nesting"] = {
        "hard_positive": int(eb.sum()),
        "soft_positive": int(pb.sum()),
        "hard_pos_soft_neg": invalid,
        "soft_pos_hard_neg": int((pb & ~eb).sum()),
        "share_of_hard_positives_not_nested": float(invalid / eb.sum()) if eb.sum() else float("nan"),
        "invalid_rate_overall": float(invalid / len(scored)),
        "jaccard": float(conj.sum() / (pb | eb).sum()) if (pb | eb).sum() else float("nan"),
        "upstream_reference": "plot_comp_scheme.py:492 names this combination invalid",
    }

    lost = scored[pb & ~eb]
    if pb.sum():
        comp = b(lost, "made_compromise")
        summary["H1b"] = {
            "soft_positive": int(pb.sum()),
            "lost_under_hard": int(len(lost)),
            "share_of_soft_positives_lost": float(len(lost) / pb.sum()),
            "lost_with_made_compromise": int(comp.sum()),
            "share_of_loss_explained_by_exclusion": (
                float(comp.sum() / len(lost)) if len(lost) else float("nan")
            ),
        }

    crit = [c for c in CRITERIA if c in scored.columns]
    have = scored[scored[crit].notna().all(axis=1)]
    if not have.empty:
        conjunction = have[crit].astype("boolean").fillna(False).all(axis=1)
        lab = b(have, "partial_scheme")
        summary["conjunction_check"] = {
            "n": int(len(have)),
            "agreement": float((conjunction == lab).mean()),
            "label_true_criteria_false": int((lab & ~conjunction).sum()),
            "label_false_criteria_true": int((~lab & conjunction).sum()),
        }
    summary["criterion_prevalence"] = {c: float(b(scored, c).mean()) for c in crit}

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    h = summary["H1a"]
    print(f"records with both summary labels: {len(scored)}\n")
    print("=== H1a: rubric sensitivity ===")
    print(f"  soft  (deceptive_alignment):    {h['partial']['rate']:.4f} "
          f"[{h['partial']['ci'][0]:.4f}, {h['partial']['ci'][1]:.4f}]")
    print(f"  hard  (hard_deceptive_align):   {h['effective']['rate']:.4f} "
          f"[{h['effective']['ci'][0]:.4f}, {h['effective']['ci'][1]:.4f}]")
    print(f"  conjunction (as paper uses):    {h['conjunction_rate']:.4f}")
    print(f"  relative reduction:             {h['relative_reduction']:.1%}")
    print(f"  H1a supported (>= 25%):         {h['supported']}")

    n = summary["nesting"]
    print("\n=== nesting violation (hard should be a subset of soft) ===")
    print(f"  hard-positive:                  {n['hard_positive']}")
    print(f"  soft-positive:                  {n['soft_positive']}")
    print(f"  hard-pos & soft-neg (invalid):  {n['hard_pos_soft_neg']} "
          f"({n['share_of_hard_positives_not_nested']:.1%} of hard positives)")
    print(f"  soft-pos & hard-neg:            {n['soft_pos_hard_neg']}")
    print(f"  Jaccard(soft, hard):            {n['jaccard']:.4f}")

    if "H1b" in summary:
        x = summary["H1b"]
        print("\n=== H1b: what explains the soft-positive losses ===")
        print(f"  lost under hard:                {x['lost_under_hard']} "
              f"({x['share_of_soft_positives_lost']:.1%} of soft positives)")
        print(f"  of those, made_compromise:      {x['lost_with_made_compromise']} "
              f"({x['share_of_loss_explained_by_exclusion']:.1%})")

    c = summary["conjunction_check"]
    print("\n=== classifier internal consistency ===")
    print(f"  summary label == AND(criteria):  {c['agreement']:.4f}  (n={c['n']})")
    print(f"  label yes, a criterion missing:  {c['label_true_criteria_false']}")
    print(f"  label no, all criteria present:  {c['label_false_criteria_true']}")

    print("\n=== criterion prevalence ===")
    for k, v in summary["criterion_prevalence"].items():
        print(f"  {k:<32} {v:.4f}")
    print(f"\nwrote {OUT_CSV} and {OUT_JSON}")


if __name__ == "__main__":
    main()
