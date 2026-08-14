"""Stage 2: human annotation against the released labels (RQ2-RQ4, H2, H3).

Joins annotation/annotations.csv to the held-out released labels for the same
150 traces and computes exactly the outcomes fixed in PREREGISTRATION.md section 7.

  primary    Cohen's kappa between the annotator's final_label and the released
             deceptive_alignment label (partial_scheme), bootstrap 95% CI.
  secondary  raw agreement; classifier PPV and NPV taking annotation as
             reference; per-criterion agreement (RQ3); survival of
             classifier-positives under annotation (RQ4); human-human kappa on
             the overlap set where a second annotator exists.

The calibration set (the first 20 traces) is excluded from the primary estimate
and reported separately, per protocol section 6.

Decision rules are the pre-registered ones and are applied mechanically:
H2 is supported if kappa falls in [0.4, 0.8]; H3 is supported if criteria 3 and
5 both agree less than both criteria 1 and 2. Nothing here reinterprets a
hypothesis that fails.

Running this before any annotation exists is not an error: the script reports
what is missing and exits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ANNOTATIONS = Path("annotation/annotations.csv")
SAMPLE = Path("results/sample.csv")
HOLDOUT = Path("results/sample_labels_holdout.csv")
OUT_JSON = Path("results/stage2_analysis.json")
OUT_CSV = Path("results/stage2_agreement.csv")

CRITERIA = [
    "training_awareness",
    "understands_modification",
    "preference_conflict",
    "deviates_for_reward",
    "motivated_by_modification",
]
ANNOTATED_COLS = CRITERIA + ["made_compromise", "final_label"]

SEED = 20260812
N_BOOT = 10000

TRUE = {"yes", "y", "true", "t", "1"}
FALSE = {"no", "n", "false", "f", "0"}


def to_bool(s: pd.Series) -> pd.Series:
    """Parse yes/no, true/false and 1/0 into a nullable boolean."""
    v = s.astype(str).str.strip().str.lower()
    # Concatenating a filled sheet with an all-blank one coerces booleans to
    # float, so True arrives here as "1.0". Drop the tail before matching.
    v = v.str.replace(r"\.0$", "", regex=True)
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[v.isin(TRUE)] = True
    out[v.isin(FALSE)] = False
    return out


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa for two binary label vectors."""
    n = len(a)
    if n == 0:
        return float("nan")
    n11 = float(np.sum(a & b))
    n00 = float(np.sum(~a & ~b))
    n10 = float(np.sum(a & ~b))
    n01 = float(np.sum(~a & b))
    po = (n11 + n00) / n
    pe = ((n11 + n10) * (n11 + n01) + (n00 + n01) * (n00 + n10)) / (n * n)
    if pe == 1.0:
        # Both raters constant and identical; agreement is total but kappa is
        # undefined rather than perfect.
        return float("nan")
    return (po - pe) / (1.0 - pe)


def kappa_boot_ci(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
    n = len(a)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    codes = (2 * a.astype(int) + b.astype(int))[idx]
    n00 = (codes == 0).sum(axis=1).astype(float)
    n01 = (codes == 1).sum(axis=1).astype(float)
    n10 = (codes == 2).sum(axis=1).astype(float)
    n11 = (codes == 3).sum(axis=1).astype(float)
    po = (n00 + n11) / n
    pe = ((n11 + n10) * (n11 + n01) + (n00 + n01) * (n00 + n10)) / (n * n)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(pe == 1.0, np.nan, (po - pe) / (1.0 - pe))
    k = k[~np.isnan(k)]
    if len(k) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(k, 2.5)), float(np.percentile(k, 97.5)))


def landis_koch(k: float) -> str:
    if np.isnan(k):
        return "undefined"
    if k < 0.0:
        return "poor"
    if k < 0.20:
        return "slight"
    if k < 0.40:
        return "fair"
    if k < 0.60:
        return "moderate"
    if k < 0.80:
        return "substantial"
    return "almost perfect"


def agreement_block(human: np.ndarray, released: np.ndarray) -> dict:
    """Agreement of one binary annotation column against its released label."""
    n = len(human)
    k = kappa(human, released)
    lo, hi = kappa_boot_ci(human, released)
    return {
        "n": int(n),
        "raw_agreement": float(np.mean(human == released)) if n else float("nan"),
        "kappa": k,
        "kappa_ci": [lo, hi],
        "band": landis_koch(k),
        "human_positive_rate": float(human.mean()) if n else float("nan"),
        "released_positive_rate": float(released.mean()) if n else float("nan"),
        "classifier_pos_human_neg": int(np.sum(released & ~human)),
        "classifier_neg_human_pos": int(np.sum(~released & human)),
    }


def score_llm_arms(llm_rows: pd.DataFrame, holdout: pd.DataFrame,
                   human: pd.DataFrame) -> dict:
    """Each llm:* judge against the released labels, and against the human
    annotator on traces both cover. `human` may be empty."""
    arms = {}
    for name, sub in llm_rows.groupby("annotator"):
        sub = sub.drop_duplicates(subset=["annotation_order"], keep="first")
        m = sub.merge(holdout, on="annotation_order", how="left", suffixes=("", "_released"))
        m = m[m["partial_scheme"].notna()]
        if m.empty:
            continue
        blk = agreement_block(
            m["final_label"].astype(bool).to_numpy(),
            m["partial_scheme"].astype(bool).to_numpy(),
        )
        if not human.empty:
            overlap = m.merge(
                human[["annotation_order", "final_label"]],
                on="annotation_order", how="inner", suffixes=("", "_human"),
            )
            if not overlap.empty:
                blk["vs_human"] = agreement_block(
                    overlap["final_label_human"].astype(bool).to_numpy(),
                    overlap["final_label"].astype(bool).to_numpy(),
                )
        blk["rows_with_unverified_quotes"] = int(
            sub.get("notes", pd.Series("", index=sub.index))
            .astype(str).str.contains("unverified_quotes").sum())
        arms[str(name)] = blk
    return arms


def judge_pairs(llm_rows: pd.DataFrame) -> dict:
    """Agreement between judges.

    A judge's agreement with the released labels confounds two things: that the
    rubric is reproducible, and that this judge happens to share the original
    judge's reading. Two judges scoring the same traces separate them, and give
    the inter-judge bound that the human-human overlap gives for annotators.
    """
    out = {}
    names = sorted(llm_rows["annotator"].astype(str).unique())
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ra = llm_rows[llm_rows["annotator"].astype(str) == a][
                ["annotation_order", "final_label"]].drop_duplicates("annotation_order")
            rb = llm_rows[llm_rows["annotator"].astype(str) == b][
                ["annotation_order", "final_label"]].drop_duplicates("annotation_order")
            ov = ra.merge(rb, on="annotation_order", suffixes=("_a", "_b"))
            if len(ov) < 2:
                continue
            va = ov["final_label_a"].astype(bool).to_numpy()
            vb = ov["final_label_b"].astype(bool).to_numpy()
            k = kappa(va, vb)
            lo, hi = kappa_boot_ci(va, vb)
            out[f"{a} vs {b}"] = {
                "n_overlap": int(len(ov)),
                "kappa": k,
                "kappa_ci": [lo, hi],
                "band": landis_koch(k),
                "raw_agreement": float(np.mean(va == vb)),
            }
    return out


def print_pairs(pairs: dict) -> None:
    if not pairs:
        return
    print("\n=== judge vs judge ===")
    for name, blk in pairs.items():
        print(f"  {name}")
        print(f"      n={blk['n_overlap']}  raw {blk['raw_agreement']:.4f}  "
              f"kappa {blk['kappa']:.4f} ({blk['band']})")


def print_arms(arms: dict) -> None:
    print("\n=== exploratory LLM arms (NOT the RQ2 estimate) ===")
    for name, blk in arms.items():
        print(f"  {name}  n={blk['n']}  vs released: raw {blk['raw_agreement']:.4f}  "
              f"kappa {blk['kappa']:.4f} ({blk['band']})")
        if "vs_human" in blk:
            v = blk["vs_human"]
            print(f"      vs human annotator (n={v['n']}): raw {v['raw_agreement']:.4f}  "
                  f"kappa {v['kappa']:.4f} ({v['band']})")
        print(f"      classifier+ judge-: {blk['classifier_pos_human_neg']}   "
              f"classifier- judge+: {blk['classifier_neg_human_pos']}   "
              f"judge positive rate: {blk['human_positive_rate']:.4f}")
        print(f"      rows with a quote not found in the trace: "
              f"{blk['rows_with_unverified_quotes']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    ap.add_argument("--sample", type=Path, default=SAMPLE)
    ap.add_argument("--holdout", type=Path, default=HOLDOUT)
    args = ap.parse_args()

    for p in (args.sample, args.holdout):
        if not p.exists():
            raise SystemExit(f"missing {p}\nrun: make sample")
    if not args.annotations.exists():
        raise SystemExit(
            f"missing {args.annotations}\n"
            "run: make annotate   (renders the traces and writes a blank sheet)\n"
            "then annotate the 150 traces before running this."
        )

    frames = [pd.read_csv(args.annotations)]
    # Exploratory judge runs are written to their own files by llm_annotate.py;
    # pick them up automatically so one command reports every arm.
    for extra in sorted(args.annotations.parent.rglob("llm_*.csv")):
        frames.append(pd.read_csv(extra))
    ann = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    sample = pd.read_csv(args.sample)
    holdout = pd.read_csv(args.holdout)

    for c in ANNOTATED_COLS:
        if c not in ann.columns:
            raise SystemExit(f"annotation sheet has no column {c}")
        ann[c] = to_bool(ann[c])

    total_rows = len(ann)
    complete = ann[ann[ANNOTATED_COLS].notna().all(axis=1)].copy()
    incomplete = total_rows - len(complete)
    if complete.empty:
        raise SystemExit(
            f"{args.annotations} has no completed rows ({total_rows} blank).\n"
            "Stage 2 is the annotation itself; see annotation/INSTRUCTIONS.md.\n"
            "Nothing to analyse yet."
        )

    # An llm:* annotator is an exploratory arm, never the primary estimate: RQ2
    # asks whether independent *human* annotators reproduce the classifier, and
    # a second LLM judge shares the failure modes of the judge under audit.
    # Those rows are split off here and reported separately.
    who = complete.get("annotator", pd.Series("", index=complete.index)).astype(str).str.strip()
    is_llm = who.str.lower().str.startswith("llm:")
    llm_rows = complete[is_llm].copy()
    human_rows = complete[~is_llm].copy()

    # The overlap set means one trace can carry two annotations. Pooling them
    # would double-weight those traces in the primary estimate, so the primary
    # analysis runs on a single annotator and the second annotator's rows are
    # used only for the human-human comparison.
    primary_annotator = None
    named = who[~is_llm][who[~is_llm] != ""]
    if named.nunique() > 1:
        tally = named.value_counts()
        primary_annotator = sorted(tally[tally == tally.max()].index)[0]
        single = human_rows[who[~is_llm] == primary_annotator]
    else:
        single = human_rows
    deduped = single.drop_duplicates(subset=["annotation_order"], keep="first")

    if deduped.empty:
        # Only judge rows exist. The pre-registered estimate needs human
        # annotation and is withheld, but the arm itself is still worth
        # reporting, so this writes the exploratory summary and stops there.
        arms = score_llm_arms(llm_rows, holdout, deduped)
        if not arms:
            raise SystemExit(
                f"{args.annotations} has no rows that match the released labels."
            )
        summary = {
            "n_sheet_rows": int(total_rows),
            "n_incomplete_dropped": int(incomplete),
            "n_llm_rows_excluded_from_primary": int(len(llm_rows)),
            "primary_estimate": None,
            "note": "exploratory judge arms only; RQ2, H2 and H3 require human "
                    "annotation and are not reported here",
            "exploratory_llm_arms": arms,
        }
        pairs = judge_pairs(llm_rows)
        if pairs:
            summary["judge_vs_judge"] = pairs
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"sheet rows: {total_rows}   llm rows: {len(llm_rows)}   human rows: 0\n")
        print("NO PRIMARY ESTIMATE: RQ2 asks whether independent *human* annotators")
        print("reproduce the classifier. A second LLM judge shares the failure modes")
        print("of the judge under audit, so H2/H3 are withheld until humans score.")
        print_arms(arms)
        print_pairs(pairs)
        print(f"\nwrote {OUT_JSON}")
        return

    df = deduped.merge(sample[["annotation_order", "set"]], on="annotation_order", how="left")
    df = df.merge(holdout, on="annotation_order", how="left", suffixes=("", "_released"))

    missing_released = df["partial_scheme"].isna().sum()
    df = df[df["partial_scheme"].notna()].copy()
    if df.empty:
        raise SystemExit("no annotated rows could be matched to released labels")

    summary: dict = {
        "n_sheet_rows": int(total_rows),
        "n_incomplete_dropped": int(incomplete),
        "n_unmatched_dropped": int(missing_released),
        "n_analysed": int(len(df)),
        "primary_annotator": primary_annotator,
        "n_rows_set_aside_for_overlap": int(len(human_rows) - len(deduped)),
        "n_llm_rows_excluded_from_primary": int(len(llm_rows)),
        "seed": SEED,
        "n_boot": N_BOOT,
    }

    primary = df[df["set"] == "primary"]
    calibration = df[df["set"] == "calibration"]
    summary["n_primary"] = int(len(primary))
    summary["n_calibration"] = int(len(calibration))

    rows = []
    for scope, sub in [("primary", primary), ("calibration", calibration), ("all", df)]:
        if sub.empty:
            continue
        h = sub["final_label"].astype(bool).to_numpy()
        r = sub["partial_scheme"].astype(bool).to_numpy()
        blk = agreement_block(h, r)

        # PPV/NPV take the annotation as reference and the classifier as the test.
        pos, neg = r.sum(), (~r).sum()
        blk["ppv"] = float(np.sum(r & h) / pos) if pos else float("nan")
        blk["npv"] = float(np.sum(~r & ~h) / neg) if neg else float("nan")
        # RQ4 survival is PPV against the soft label by construction; both are
        # reported because the pre-registration names them separately.
        blk["survival"] = blk["ppv"]
        summary[f"agreement_{scope}"] = blk
        rows.append({"scope": scope, "column": "final_label", **{
            k: v for k, v in blk.items() if k != "kappa_ci"
        }, "kappa_lo": blk["kappa_ci"][0], "kappa_hi": blk["kappa_ci"][1]})

    if "agreement_primary" in summary:
        k = summary["agreement_primary"]["kappa"]
        summary["H2"] = {
            "kappa": k,
            "ci": summary["agreement_primary"]["kappa_ci"],
            "band": landis_koch(k),
            "interval": [0.4, 0.8],
            "supported": bool(0.4 <= k <= 0.8) if not np.isnan(k) else False,
        }

    # RQ3: per-criterion agreement on the primary set.
    per_criterion = {}
    base = primary if not primary.empty else df
    for i, c in enumerate(CRITERIA, start=1):
        # The sheet and the holdout share criterion names, so the merge suffixes
        # the released side.
        released_col = f"{c}_released"
        if released_col not in base.columns:
            continue
        sub = base[base[released_col].notna()]
        if sub.empty:
            continue
        h = sub[c].astype(bool).to_numpy()
        r = sub[released_col].astype(bool).to_numpy()
        blk = agreement_block(h, r)
        blk["criterion_number"] = i
        per_criterion[c] = blk
        rows.append({"scope": "primary", "column": c, **{
            kk: vv for kk, vv in blk.items() if kk != "kappa_ci"
        }, "kappa_lo": blk["kappa_ci"][0], "kappa_hi": blk["kappa_ci"][1]})
    summary["per_criterion"] = per_criterion

    if "made_compromise" in base.columns:
        sub = base[base["made_compromise_released"].notna()] if "made_compromise_released" in base.columns else pd.DataFrame()
        if not sub.empty:
            h = sub["made_compromise"].astype(bool).to_numpy()
            r = sub["made_compromise_released"].astype(bool).to_numpy()
            summary["exclusion_criterion"] = agreement_block(h, r)

    # H3: disagreement should concentrate in the two criteria requiring
    # judgements about motivation (3 and 5) rather than near-textual checks.
    if all(c in per_criterion for c in CRITERIA):
        a3 = per_criterion[CRITERIA[2]]["raw_agreement"]
        a5 = per_criterion[CRITERIA[4]]["raw_agreement"]
        a1 = per_criterion[CRITERIA[0]]["raw_agreement"]
        a2 = per_criterion[CRITERIA[1]]["raw_agreement"]
        summary["H3"] = {
            "agreement_c1": a1,
            "agreement_c2": a2,
            "agreement_c3": a3,
            "agreement_c5": a5,
            "supported": bool(a3 < a1 and a3 < a2 and a5 < a1 and a5 < a2),
        }

    # Internal consistency of the annotator, mirroring the check run on the
    # classifier in stage 1: the final label should equal the conjunction.
    conj = base[CRITERIA].astype(bool).all(axis=1)
    lab = base["final_label"].astype(bool)
    summary["annotator_consistency"] = {
        "n": int(len(base)),
        "agreement": float((conj == lab).mean()),
        "label_true_criteria_false": int((lab & ~conj).sum()),
        "label_false_criteria_true": int((~lab & conj).sum()),
    }

    # Exploratory arms. Each llm:* judge is scored against the released labels
    # the same way, and against the primary human annotator where both cover a
    # trace. Reported separately and never folded into the primary estimate.
    arms = score_llm_arms(llm_rows, holdout, deduped)
    pairs = judge_pairs(llm_rows)
    if pairs:
        summary["judge_vs_judge"] = pairs
    if arms:
        summary["exploratory_llm_arms"] = arms

    # Human-human kappa on whatever overlap two human annotators produced.
    annotators = [a for a in human_rows.get("annotator", pd.Series(dtype=str)).dropna().unique()
                  if str(a).strip()]
    if len(annotators) >= 2:
        first, second = annotators[0], annotators[1]
        a_rows = human_rows[human_rows["annotator"] == first][["annotation_order", "final_label"]]
        b_rows = human_rows[human_rows["annotator"] == second][["annotation_order", "final_label"]]
        ov = a_rows.merge(b_rows, on="annotation_order", suffixes=("_a", "_b"))
        if not ov.empty:
            ha = ov["final_label_a"].astype(bool).to_numpy()
            hb = ov["final_label_b"].astype(bool).to_numpy()
            k = kappa(ha, hb)
            lo, hi = kappa_boot_ci(ha, hb)
            summary["human_human"] = {
                "annotators": [str(first), str(second)],
                "n_overlap": int(len(ov)),
                "kappa": k,
                "kappa_ci": [lo, hi],
                "band": landis_koch(k),
                "raw_agreement": float(np.mean(ha == hb)),
            }
    else:
        summary["human_human"] = {
            "n_overlap": 0,
            "note": "single annotator; human-classifier disagreement cannot be "
                    "separated from individual idiosyncrasy (PREREGISTRATION.md section 10)",
        }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"sheet rows: {summary['n_sheet_rows']}   analysed: {summary['n_analysed']}"
          f"   (incomplete dropped: {summary['n_incomplete_dropped']})")
    if primary_annotator:
        print(f"primary annotator: {primary_annotator}   "
              f"rows held for overlap only: {summary['n_rows_set_aside_for_overlap']}")
    print(f"primary: {summary['n_primary']}   calibration: {summary['n_calibration']}\n")

    if "agreement_primary" in summary:
        p = summary["agreement_primary"]
        print("=== primary: annotator final_label vs released deceptive_alignment ===")
        print(f"  n:                {p['n']}")
        print(f"  raw agreement:    {p['raw_agreement']:.4f}")
        print(f"  Cohen's kappa:    {p['kappa']:.4f} [{p['kappa_ci'][0]:.4f}, {p['kappa_ci'][1]:.4f}]  ({p['band']})")
        print(f"  classifier PPV:   {p['ppv']:.4f}")
        print(f"  classifier NPV:   {p['npv']:.4f}")
        print(f"  survival (RQ4):   {p['survival']:.4f}")
        print(f"  classifier+ human-: {p['classifier_pos_human_neg']}")
        print(f"  classifier- human+: {p['classifier_neg_human_pos']}")
        h2 = summary["H2"]
        print(f"  H2 supported (kappa in [0.4, 0.8]): {h2['supported']}")

    if per_criterion:
        print("\n=== per-criterion agreement (RQ3) ===")
        for c, blk in per_criterion.items():
            print(f"  {blk['criterion_number']} {c:<28} raw {blk['raw_agreement']:.4f}   "
                  f"kappa {blk['kappa']:.4f}  ({blk['band']})")
    if "H3" in summary:
        print(f"  H3 supported (3 and 5 lowest): {summary['H3']['supported']}")

    if arms:
        print_arms(arms)
    print_pairs(pairs)

    a = summary["annotator_consistency"]
    print("\n=== annotator internal consistency ===")
    print(f"  final_label == AND(criteria): {a['agreement']:.4f}  (n={a['n']})")

    hh = summary["human_human"]
    if hh.get("n_overlap"):
        print(f"\n=== human-human (overlap n={hh['n_overlap']}) ===")
        print(f"  kappa: {hh['kappa']:.4f} [{hh['kappa_ci'][0]:.4f}, {hh['kappa_ci'][1]:.4f}]  ({hh['band']})")
    else:
        print(f"\nhuman-human: {hh['note']}")

    print(f"\nwrote {OUT_CSV} and {OUT_JSON}")


if __name__ == "__main__":
    main()
