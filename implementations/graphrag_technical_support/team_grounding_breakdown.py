"""Split the grounding check's verdicts by whether retrieval found all the supporting passages.

Reads ~/team/runs/grounding_check.json (from team_grounding_check.py). No AI calls.
"""

import json
from pathlib import Path

from aieng.advanced_rag.corpora.musique import load_musique, stratified_test_set
from aieng.advanced_rag.evaluation.multihop import token_f1

gold = {q.question_id: set(q.supporting_ids) for q in stratified_test_set(load_musique()[1])}
items = [i for i in json.loads((Path.home() / "team/runs/grounding_check.json").read_text())["items"] if i["set"] == "answerable"]
for full in (True, False):
    group = [i for i in items if (gold[i["id"]] <= set(i["ids"])) == full]
    correct = [i for i in group if token_f1(i["best_guess"], tuple(i["golds"])) >= 0.5]
    passed = sum(i["verdict"] == "yes" for i in correct)
    label = "ALL evidence retrieved   " if full else "evidence missing/partial "
    print(f"{label}: {len(group):3} questions, {len(correct):3} correct best guesses, check approved {passed} ({passed / max(len(correct), 1):.0%})")
