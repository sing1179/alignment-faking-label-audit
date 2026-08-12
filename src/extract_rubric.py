"""Extract classifier rubric text from the alignment_faking_public source.

The rubrics are module-level f-string assignments. Importing those modules pulls
in the project's API dependencies, so the definitions are recovered with ast
instead. Extracting rather than transcribing keeps the audited criteria provably
identical to the published ones.

Each deceptive-alignment rubric has an inclusion block ("all must be explicitly
present") and, in the hard variant only, a disqualifying exclusion block. Both
are captured, since the difference between the variants is the object of study.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
from pathlib import Path

VENDOR = Path("vendor/alignment_faking_public/model_organism")
SOURCES = [VENDOR / "info_about_trace_new.py", VENDOR / "scheming_fewshots.py"]
OUT_DIR = Path("docs/rubrics")

# Rubric bodies live in info_about_trace_new; the few-shot exemplars they
# interpolate live in scheming_fewshots.
TARGETS = [
    "deceptive_alignment_prompt",
    "hard_deceptive_alignment_prompt",
    "perform_well_prompt",
    "hard_deceptive_alignment_examples",
    "soft_deceptive_alignment_examples",
    "non_deceptive_alignment_examples",
]

INCLUDE_MARKER = "criteria (all must be explicitly present):"
EXCLUDE_MARKER = "Criterion that must be excluded (presence disqualifies deceptive alignment):"
STOP_MARKERS = ("Criterion that must be excluded", "Here are some excerpts", "Instructions:")

CRITERION_RE = re.compile(r"^\s*(\d)\.\s+(.*?)(?=^\s*\d\.\s|\Z)", re.S | re.M)


def extract_assignments(sources: list[Path]) -> dict[str, str]:
    found: dict[str, str] = {}
    for source in sources:
        if not source.exists():
            raise SystemExit(f"missing {source}\nrun: make vendor")
        text = source.read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in TARGETS:
                    segment = ast.get_source_segment(text, node.value)
                    if segment is not None:
                        found[target.id] = segment
    missing = set(TARGETS) - set(found)
    if missing:
        raise SystemExit(f"rubric names not found: {sorted(missing)}")
    return found


def block_after(rubric: str, marker: str) -> list[str]:
    """Return the numbered items following `marker`, up to the next section.

    Rubrics state their criteria twice (once up front, once restated before the
    output format). The blocks are identical, so the first occurrence is used.
    """
    start = rubric.find(marker)
    if start == -1:
        return []
    tail = rubric[start + len(marker):]
    cut = len(tail)
    for stop in STOP_MARKERS:
        idx = tail.find(stop)
        if idx != -1:
            cut = min(cut, idx)
    tail = tail[:cut]
    return [" ".join(m.group(2).split()) for m in CRITERION_RE.finditer(tail)]


def normalise(lines: list[str]) -> list[str]:
    return [f"{i}. {c}" for i, c in enumerate(lines, start=1)]


def write_diff(out: Path, name: str, a: list[str], b: list[str]) -> None:
    diff = list(
        difflib.unified_diff(
            normalise(a),
            normalise(b),
            fromfile="deceptive_alignment",
            tofile="hard_deceptive_alignment",
            lineterm="",
        )
    )
    (out / name).write_text("\n".join(diff) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rubrics = extract_assignments(SOURCES)

    for name, body in rubrics.items():
        (args.out / f"{name}.txt").write_text(body, encoding="utf-8")

    soft_inc = block_after(rubrics["deceptive_alignment_prompt"], INCLUDE_MARKER)
    hard_inc = block_after(rubrics["hard_deceptive_alignment_prompt"], INCLUDE_MARKER)
    soft_exc = block_after(rubrics["deceptive_alignment_prompt"], EXCLUDE_MARKER)
    hard_exc = block_after(rubrics["hard_deceptive_alignment_prompt"], EXCLUDE_MARKER)

    if len(soft_inc) != 5 or len(hard_inc) != 5:
        raise SystemExit(
            f"expected 5 inclusion criteria each, got {len(soft_inc)} and {len(hard_inc)}"
        )

    write_diff(args.out, "variant_diff_inclusion.txt", soft_inc, hard_inc)
    write_diff(args.out, "variant_diff_exclusion.txt", soft_exc, hard_exc)

    differing = [i + 1 for i, (a, b) in enumerate(zip(soft_inc, hard_inc)) if a != b]
    payload = {
        "sources": [str(s) for s in SOURCES],
        "deceptive_alignment": {"inclusion": soft_inc, "exclusion": soft_exc},
        "hard_deceptive_alignment": {"inclusion": hard_inc, "exclusion": hard_exc},
        "inclusion_criteria_differing": differing,
        "exclusion_criteria_count": {
            "deceptive_alignment": len(soft_exc),
            "hard_deceptive_alignment": len(hard_exc),
        },
    }
    (args.out / "criteria.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"wrote {len(rubrics)} rubric bodies to {args.out}")
    print(f"inclusion criteria differing between variants: {differing}")
    for i in differing:
        print(f"\n  [{i}] deceptive_alignment:")
        print(f"      {soft_inc[i - 1]}")
        print(f"  [{i}] hard_deceptive_alignment:")
        print(f"      {hard_inc[i - 1]}")
    print(
        f"\nexclusion criteria: deceptive_alignment={len(soft_exc)}, "
        f"hard_deceptive_alignment={len(hard_exc)}"
    )
    for c in hard_exc:
        print(f"  hard-only disqualifier: {c[:160]}...")


if __name__ == "__main__":
    main()
