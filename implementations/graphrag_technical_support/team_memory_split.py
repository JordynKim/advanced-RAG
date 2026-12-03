"""Re-score every grounding run on questions the model can and cannot answer with no passages.

"Memory" questions: answered correctly (F1 >= 0.5) with no passages (base_everything_best-guess.json).
"Memory-free" questions: the rest. Also lists the memory answers, to judge whether they are real
knowledge or generic guesses. No AI calls.
"""

import json
from collections import Counter
from pathlib import Path

from aieng.advanced_rag.evaluation.multihop import token_f1
from run_musique_test import declines
from team_compare import FILES

RUNS = Path.home() / "team/runs"
closed = {r["question_id"]: r["f1"] for r in json.loads((RUNS / "base_everything_best-guess.json").read_text())["rows"]["dense"]}
memory = {q for q, f in closed.items() if f >= 0.5}


def f1(items, policy):
    total = 0.0
    for i in items:
        text = i["standard"] if policy == "standard" else i["best_guess"]
        shown = not declines(text) and (policy != "grounded" or i["verdict"] == "yes")
        total += token_f1(text, tuple(i["golds"])) if shown else 0.0
    return total / len(items)


print(f"memory questions: {len(memory)} of {len(closed)}; memory-free: {len(closed) - len(memory)}\n")
print(f"{'run':40}{'policy':12}{'F1 memory-free':>16}{'F1 memory':>11}")
for label, name in FILES.items():
    path = RUNS / name
    if not path.exists():
        continue
    items = [i for i in json.loads(path.read_text())["items"] if i["set"] == "answerable"]
    free = [i for i in items if i["id"] not in memory]
    known = [i for i in items if i["id"] in memory]
    for policy in ("standard", "best-guess", "grounded"):
        print(f"{label:40}{policy:12}{f1(free, policy):16.3f}{f1(known, policy):11.3f}")
    print()

items = [i for i in json.loads((RUNS / "grounding_check.json").read_text())["items"] if i["set"] == "answerable"]
answers = Counter(i["golds"][0] for i in items if i["id"] in memory)
print("most common answers among memory questions (generic guesses would repeat):")
for answer, count in answers.most_common(15):
    print(f"  {count:2}  {answer}")
