"""Grounding check: after a best-guess answer, one extra AI call asks whether the passages state it.

Compares three answer policies on the same passages (plain-search top 5, RI #4's stored rankings):
  standard    RI #4's prompt, may say "unknown"
  best-guess  always answers
  grounded    best-guess, shown only if a second call says the passages support it
on three sets: the 300 answerable test questions, the same 300 with supporting passages withheld
(simulated unanswerable), and RI #5's 50 near-miss unanswerable questions. The check never sees
the reference answer. Uses the free on-prem model and RI #4's response cache, so answers the
baseline runs already produced are not requested again.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from aieng.advanced_rag.corpora.musique import load_musique, stratified_test_set
from aieng.advanced_rag.evaluation.multihop import token_f1
from aieng.advanced_rag.graphrag.proxy import CallLedger, RateLimiter, ResponseCache, govern
from aieng.advanced_rag.models import request_params
from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder
from build_indexes import BASE_URL, ENCODER, api_key, work_root
from musique_arms import ANSWER_PROMPTS, DenseArm
from openai import OpenAI
from run_musique_test import answer_model, declines

HERE = Path(__file__).resolve().parent
NULLS = HERE.parent / "agent_native_retrieval/outputs/musique_near_miss_nulls.jsonl"
RANKINGS = HERE / "outputs/musique_graph_test.json"
RUNS = Path.home() / "team/runs"
SHOWN = 5
POLICIES = ("standard", "best-guess", "grounded")
SETS = ("answerable", "withheld", "near-miss")

GROUND = """You are checking an answer against the passages it was based on.

Question: {question}
Proposed answer: {answer}

Passages:
{passages}

Do the passages state the facts needed to reach this answer for this exact question? Check every
specific detail the question mentions (names, dates, places, titles, roles). Reply NO if any of
those details is missing from or different in the passages, or if the answer relies on knowledge
that is not in the passages. Reply YES only if the passages, possibly combined, support the answer.

Reply with exactly one word: YES or NO."""

LOOSE = """You are checking an answer against the passages it was based on.

Question: {question}
Proposed answer: {answer}

Passages:
{passages}

Could a careful reader reach this answer from the passages, by linking facts across them step by step
(for example, one passage names a person and another gives that person's birthplace)? Ignore small
wording differences. Reply NO if the question asks about a specific detail (a name, date, place, title
or role) that the passages do not mention or that they contradict, or if the answer needs knowledge
that is not in the passages.

Reply with exactly one word: YES or NO."""

PROMPTS = {"strict": GROUND, "loose": LOOSE}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=int, default=None, help="first N of each set, for a quick test")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--rpm", type=int, default=80)
    parser.add_argument("--out", type=Path, default=RUNS / "grounding_check.json")
    parser.add_argument("--arm", default="dense", choices=["dense", "hipporag2"], help="whose stored rankings supply the passages")
    parser.add_argument("--shown", type=int, default=5, help="how many passages the model reads")
    parser.add_argument("--check", default="strict", choices=["strict", "loose"], help="grounding prompt wording")
    parser.add_argument("--model", default=None, help="model that answers and checks (default: on-prem generation model)")
    args = parser.parse_args()
    global SHOWN
    SHOWN = args.shown

    model = args.model or answer_model(None, "onprem")
    ledger = CallLedger("team-grounding")
    client = govern(
        OpenAI(base_url=BASE_URL, api_key=api_key(), max_retries=0, timeout=600.0),
        cache=ResponseCache(work_root() / "responses-test.sqlite"),
        limiter=RateLimiter(per_minute=args.rpm),
        ledger=ledger,
        max_retries=16,
    )
    params = request_params(model, max_tokens=256, temperature=0.0)
    params.pop("extra_body", None)

    def complete(prompt):
        response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], **params)
        return str(response.choices[0].message.content or "")

    passages, all_questions = load_musique()
    questions = stratified_test_set(all_questions)[: args.questions]
    by_id = {p.passage_id: p for p in passages}

    def block(ids):
        return "\n\n".join(f"[{n}] {by_id[i].title}\n{by_id[i].text}" for n, i in enumerate(ids, start=1))

    def answer(question, ids, prompt):
        text = complete(ANSWER_PROMPTS[prompt].format(passages=block(ids), question=question)).strip()
        return text.splitlines()[0].strip() if text else ""

    def ground(question, reply, ids):
        verdict = complete(PROMPTS[args.check].format(question=question, answer=reply, passages=block(ids))).strip().upper()
        return "yes" if verdict.startswith("YES") else "no" if verdict.startswith("NO") else "unclear"

    stored = {r["question_id"]: r["ranked"] for r in json.loads(RANKINGS.read_text())["rows"][args.arm]}
    items = []
    for q in questions:
        golds = (q.answer, *q.answer_aliases)
        drop = set(q.supporting_ids)
        items.append({"set": "answerable", "id": q.question_id, "hops": q.hops, "question": q.question,
                      "ids": stored[q.question_id][:SHOWN], "golds": golds})
        items.append({"set": "withheld", "id": q.question_id, "hops": q.hops, "question": q.question,
                      "ids": [p for p in stored[q.question_id][: SHOWN + len(drop)] if p not in drop][:SHOWN],
                      "golds": golds})

    nulls = [json.loads(line) for line in NULLS.read_text().splitlines() if line.strip()][: args.questions]
    embedder = SentenceTransformerEmbedder(ENCODER)
    dense = DenseArm(passages, embedder, cache=work_root() / f"dense-{len(passages)}.npy")
    vectors = np.asarray(embedder.encode_queries([n["question"] for n in nulls]), dtype=np.float32)
    vectors /= np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9, None)
    for n, vec in zip(nulls, vectors):
        items.append({"set": "near-miss", "id": n["query_id"], "hops": n["hops"], "question": n["question"],
                      "ids": [pid for pid, _ in dense.store.search(vec, SHOWN)], "golds": ()})

    def run(item):
        item["standard"] = answer(item["question"], item["ids"], "standard")
        item["best_guess"] = answer(item["question"], item["ids"], "best-guess")
        item["verdict"] = "no" if declines(item["best_guess"]) else ground(item["question"], item["best_guess"], item["ids"])
        return item

    print(f"{len(items)} question-passage sets, model {model}", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for done, _ in enumerate(as_completed([pool.submit(run, i) for i in items]), start=1):
            if done % 50 == 0 or done == len(items):
                print(f"  {done}/{len(items)} done, {ledger.to_dict()['calls']} new AI calls", flush=True)

    def reply(item, policy):
        text = item["standard"] if policy == "standard" else item["best_guess"]
        shown = not declines(text) and (policy != "grounded" or item["verdict"] == "yes")
        return text, shown

    summary = {}
    print(f"\n{'policy':12}{'F1 (answerable)':>17}{'shown (answerable)':>20}{'invented (withheld)':>21}{'invented (near-miss)':>22}{'AI calls/q':>12}")
    for policy in POLICIES:
        row = {}
        for name in SETS:
            group = [i for i in items if i["set"] == name]
            if not group:
                continue
            shown = [reply(i, policy) for i in group]
            row[f"shown_{name}"] = round(float(np.mean([s for _, s in shown])), 3)
            if name == "answerable":
                row["f1_answerable"] = round(float(np.mean([token_f1(t, i["golds"]) if s else 0.0 for (t, s), i in zip(shown, group)])), 3)
        row["ai_calls_per_q"] = 2 if policy == "grounded" else 1
        summary[policy] = row
        print(f"{policy:12}{row.get('f1_answerable', 0):>17.3f}{row.get('shown_answerable', 0):>20.3f}"
              f"{row.get('shown_withheld', 0):>21.3f}{row.get('shown_near-miss', 0):>22.3f}{row['ai_calls_per_q']:>12}")

    good = [i for i in items if i["set"] == "answerable" and token_f1(i["best_guess"], i["golds"]) >= 0.5]
    blocked = sum(i["verdict"] != "yes" for i in good)
    unclear = sum(i["verdict"] == "unclear" for i in items)
    print(f"\ngrounding check blocked {blocked} of {len(good)} correct best-guess answers on answerable questions")
    print(f"unclear grounding replies (counted as NO): {unclear}")
    print(f"AI calls this run: {ledger.to_dict()['calls']} new, {ledger.to_dict()['cache_hits']} from cache")

    for i in items:
        i["golds"] = list(i["golds"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"model": model, "summary": summary, "items": items}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
