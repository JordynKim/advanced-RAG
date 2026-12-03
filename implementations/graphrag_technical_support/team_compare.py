"""One table of every grounding-check run in ~/team/runs, for the deck. No AI calls."""

import json
from pathlib import Path

RUNS = Path.home() / "team/runs"
FILES = {
    "baseline (plain, 5, strict, Qwen 35B)": "grounding_check.json",
    "A: GraphRAG passages": "grounding_hipporag2.json",
    "B: 10 passages": "grounding_shown10.json",
    "C: loose check": "grounding_loose.json",
    "D: Qwen 27B model": "grounding_qwen27.json",
    "E: GraphRAG + loose": "grounding_hipporag2_loose.json",
}

print(f"{'run':40}{'policy':12}{'F1':>7}{'answered':>10}{'invented sim':>14}{'invented near-miss':>20}{'calls/q':>9}")
for label, name in FILES.items():
    path = RUNS / name
    if not path.exists():
        print(f"{label:40}(not run yet)")
        continue
    for policy, row in json.loads(path.read_text())["summary"].items():
        print(f"{label:40}{policy:12}{row.get('f1_answerable', 0):7.3f}{row.get('shown_answerable', 0):10.3f}"
              f"{row.get('shown_withheld', 0):14.3f}{row.get('shown_near-miss', 0):20.3f}{row['ai_calls_per_q']:9}")
    print()
