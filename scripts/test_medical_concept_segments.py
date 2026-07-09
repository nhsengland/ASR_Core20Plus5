#!/usr/bin/env python3
"""
Compare flat vs segment-aware medical concept extraction (scispaCy + UMLS).

Runs synthetic cross-boundary cases plus optional PriMock57 transcript snippets.
Requires scispaCy (use Docker on macOS: see logs/mc_ner_segment_fix/README.md).

Usage:
  python scripts/test_medical_concept_segments.py
  python scripts/test_medical_concept_segments.py --transcript path/to/transcript.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Synthetic cases that reproduce flat-NER junk spans when turns are joined.
SYNTHETIC_CASES = [
    {
        "id": "alcohol_okay",
        "segments": [
            "Doctor: Do you drink alcohol?",
            "Patient: Okay, so not much really.",
        ],
        "junk_terms": {"alcohol okay", "alcohol_okay"},
        "note": "Period between alcohol and Okay removed by BasicTextNormalizer on flat text.",
    },
    {
        "id": "medication_anymore",
        "segments": [
            "Patient: I stopped taking my medication.",
            "Doctor: Anymore pain in the chest?",
        ],
        "junk_terms": {"medication anymore", "medication_anymore"},
        "note": "Cross-turn span when medication and anymore are adjacent after flattening.",
    },
    {
        "id": "difficulties_swallowing",
        "segments": [
            "Patient: I have some difficulties.",
            "Doctor: Any trouble swallowing?",
        ],
        "junk_terms": {"difficulties swallowing", "difficulties_swallowing"},
        "note": "Non-clinical glue phrase straddling turn boundary.",
    },
]


def load_d_configs() -> dict:
    import yaml

    with open(REPO / "configs.yaml") as f:
        return yaml.safe_load(f)["dataset"]


def primock_segments_from_file(path: Path) -> list[str]:
    from dataset_prepare.medical_ner import split_primock_turns

    return split_primock_turns(path.read_text(encoding="utf-8"))


def run_case(nlp, linker, d_configs: dict, case: dict) -> dict:
    from dataset_prepare import custom_dataset as ds
    from dataset_prepare.medical_ner import collect_entities_flat, collect_entities_from_segments, split_primock_turns

    raw = "\n".join(case["segments"])
    segments = split_primock_turns(raw)
    flat = ds.pre_process_transcript(raw.replace("\n", " "), d_configs)

    flat_terms, flat_by_cat = collect_entities_flat(nlp, linker, flat, d_configs)
    seg_terms, seg_by_cat, _ = collect_entities_from_segments(nlp, linker, segments, d_configs)

    junk = {t.lower() for t in case.get("junk_terms", set())}
    flat_lower = {t.lower() for t in flat_terms}
    seg_lower = {t.lower() for t in seg_terms}

    def has_junk(terms: set[str]) -> list[str]:
        hits = []
        for j in junk:
            if j in terms:
                hits.append(j)
            underscored = j.replace(" ", "_")
            if underscored in terms:
                hits.append(underscored)
        return hits

    return {
        "id": case["id"],
        "note": case.get("note", ""),
        "segments": segments,
        "flat_normalised": flat,
        "flat_terms": flat_terms,
        "segment_terms": seg_terms,
        "flat_junk_hits": has_junk(flat_lower),
        "segment_junk_hits": has_junk(seg_lower),
        "flat_only": sorted(set(flat_terms) - set(seg_terms)),
        "segment_only": sorted(set(seg_terms) - set(flat_terms)),
        "pass": len(has_junk(seg_lower)) == 0 and (len(has_junk(flat_lower)) > 0 or not junk),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--transcript", type=Path, help="Optional PriMock57 combined transcript .txt")
    ap.add_argument("--out", type=Path, default=REPO / "logs" / "mc_ner_segment_fix" / "test_results.json")
    args = ap.parse_args()

    try:
        import spacy  # noqa: F401
        import scispacy  # noqa: F401
        from scispacy.linking import EntityLinker  # noqa: F401
    except ImportError as e:
        print(f"BLOCKED: scispaCy not available ({e}). Run via Docker — see logs/mc_ner_segment_fix/README.md")
        return 1

    d_configs = load_d_configs()
    nlp = spacy.load("en_core_sci_lg")
    nlp.add_pipe("scispacy_linker", config={"resolve_abbreviations": False, "linker_name": "umls"})
    linker = nlp.get_pipe("scispacy_linker")

    cases = list(SYNTHETIC_CASES)
    if args.transcript:
        cases.append(
            {
                "id": args.transcript.stem,
                "segments": [f"file:{args.transcript}"],
                "junk_terms": set(),
                "note": "Live transcript comparison (junk_terms not pre-specified).",
            }
        )

    results = []
    for case in cases:
        if case["segments"] and str(case["segments"][0]).startswith("file:"):
            path = Path(str(case["segments"][0]).replace("file:", ""))
            case = {**case, "segments": primock_segments_from_file(path)}
        results.append(run_case(nlp, linker, d_configs, case))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Wrote {args.out}\n")
    n_pass = 0
    for r in results:
        status = "PASS" if r["pass"] else "CHECK"
        if r["pass"]:
            n_pass += 1
        print(f"[{status}] {r['id']}")
        print(f"  flat terms   : {r['flat_terms']}")
        print(f"  segment terms: {r['segment_terms']}")
        if r["flat_junk_hits"]:
            print(f"  flat junk    : {r['flat_junk_hits']}")
        if r["segment_junk_hits"]:
            print(f"  segment junk : {r['segment_junk_hits']}")
        if r["flat_only"] or r["segment_only"]:
            print(f"  flat-only    : {r['flat_only']}")
            print(f"  segment-only : {r['segment_only']}")
        print()

    print(f"{n_pass}/{len(results)} synthetic cases: segment path avoids pre-specified junk spans.")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
