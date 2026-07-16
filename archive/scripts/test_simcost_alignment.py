#!/usr/bin/env python3
"""
Unit checks for the similarity-graded aligner (fix 2). No dependencies beyond
the repo itself; runs anywhere (no scispaCy needed).

  python scripts/test_simcost_alignment.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier1_analysis import align  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def ops(mapping: dict) -> dict[int, tuple[str, int | None]]:
    return mapping


def main() -> int:
    # 1. Recoverable misassignment (prescription <-> across pattern):
    #    the true word exists in the hypothesis, but extra words around it
    #    leave several equal-cost paths for the legacy aligner. The graded
    #    aligner must pair the exact word with itself.
    ref = "i will send the prescription to your pharmacy".split()
    hyp = "i will send the uh across prescription to your pharmacy".split()
    m = align(ref, hyp, graded=True)
    check(
        "exact word paired with itself despite nearby distractor",
        m[4] == ("match", 6),
        f"got {m[4]}",
    )

    # 2. Hallucination-absorbed word (Metformin -> Yes. pattern): the true
    #    word is NOT in the hypothesis; an unrelated hallucinated word sits
    #    where a sub would land. Must become a deletion (no confidence), not
    #    a substitution against the unrelated word.
    ref = "i take metformin daily".split()
    hyp = "i take yes yes daily".split()
    m = align(ref, hyp, graded=True)
    check("unrelated word scored as del, not sub", m[2][0] == "del", f"got {m[2]}")

    # 3. Near-miss stays a substitution with the right partner
    #    (metformin/melformin must remain a sub so confidence stays attached).
    ref = "i take metformin daily".split()
    hyp = "i take melformin daily".split()
    m = align(ref, hyp, graded=True)
    check("near-miss remains sub against its true partner", m[2] == ("sub", 2), f"got {m[2]}")

    # 4. Perfect regions identical to legacy on clean text.
    ref = "the patient has high blood pressure and takes losartan".split()
    hyp = list(ref)
    check(
        "identical sequences align identically to legacy",
        align(ref, hyp, graded=True) == align(ref, hyp, graded=False),
    )

    # 5. No match regression on a messy mixed case: every ref word matched by
    #    legacy must still be matched (same hyp index) by the graded aligner.
    ref = "do you have any worries about your blood pressure medication".split()
    hyp = "um do you have is worries about your blood pressure the medication".split()
    legacy = align(ref, hyp, graded=False)
    graded = align(ref, hyp, graded=True)
    regressed = [
        i for i, (op, j) in legacy.items()
        if op == "match" and graded.get(i) != ("match", j)
    ]
    check("no legacy match regresses under graded costs", not regressed, f"regressed ref idxs {regressed}")

    # 6. Repeated word: graded aligner must not cross-pair distant instances
    #    (order preserved by DP monotonicity).
    ref = "blood pressure is fine your blood pressure is stable".split()
    hyp = "blood pressure is fine your blood pressure is stable".split()
    m = align(ref, hyp, graded=True)
    check("repeated words pair in order", all(m[i] == ("match", i) for i in m))

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
