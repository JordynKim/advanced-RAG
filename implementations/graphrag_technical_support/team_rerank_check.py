"""Free early check, version 2: does a local reranker spot missing evidence better than plain search?

Same test as team_early_check.py, but each question's top passages are scored by a
cross-encoder reranker, which reads the question and passage together. Runs locally:
no AI (LLM) calls. Uses the same rerankers as special_topics/graph_or_not.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from aieng.advanced_rag.corpora.musique import load_musique, stratified_test_set
from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder
from build_indexes import ENCODER, work_root
from musique_arms import DenseArm
from team_early_check import auc

MODELS = {"heavy": "BAAI/bge-reranker-v2-m3", "light": "cross-encoder/ms-marco-MiniLM-L-6-v2"}


def features(scores):
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    return {"top1": float(s[0]), "gap": float(s[0] - s[min(4, len(s) - 1)])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODELS), default="light")
    parser.add_argument("--depth", type=int, default=10, help="passages from plain search the reranker scores")
    parser.add_argument("--baseline", type=Path, help="results file from run_musique_test.py with --withhold none")
    parser.add_argument("--arm", default="dense")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or Path.home() / f"team/runs/rerank_check_{args.model}.json"

    import torch
    from sentence_transformers import CrossEncoder

    passages, questions = load_musique()
    questions = stratified_test_set(questions)
    by_id = {p.passage_id: p for p in passages}
    embedder = SentenceTransformerEmbedder(ENCODER)
    dense = DenseArm(passages, embedder, cache=work_root() / f"dense-{len(passages)}.npy")
    vectors = np.asarray(embedder.encode_queries([q.question for q in questions]), dtype=np.float32)
    vectors /= np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9, None)

    pools, pairs, index = [], [], {}
    for q, vec in zip(questions, vectors):
        drop = set(q.supporting_ids)
        ids = [pid for pid, _ in dense.store.search(vec, args.depth + len(drop))]
        real, fake = ids[: args.depth], [p for p in ids if p not in drop][: args.depth]
        pools.append((q, real, fake))
        for pid in dict.fromkeys(real + fake):
            index[(q.question_id, pid)] = len(pairs)
            pairs.append((q.question, f"{by_id[pid].title}\n{by_id[pid].text}"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"scoring {len(pairs)} question-passage pairs with {MODELS[args.model]} on {device}", flush=True)
    model = CrossEncoder(MODELS[args.model], device=device, max_length=512)
    scores = np.asarray(model.predict(pairs, batch_size=32, show_progress_bar=True), dtype=float)

    records = []
    for q, real, fake in pools:
        records.append({
            "question_id": q.question_id,
            "hops": q.hops,
            "answerable": features([scores[index[(q.question_id, p)]] for p in real]),
            "unanswerable": features([scores[index[(q.question_id, p)]] for p in fake]),
        })

    f1 = {}
    if args.baseline:
        f1 = {r["question_id"]: r["f1"] for r in json.loads(args.baseline.read_text())["rows"][args.arm]}

    summary = {}
    for feat in ("top1", "gap"):
        a = [r["answerable"][feat] for r in records]
        u = [r["unanswerable"][feat] for r in records]
        sweep = []
        for t in np.quantile(a + u, np.linspace(0.05, 0.95, 19)):
            rejected = [r for r in records if r["answerable"][feat] < t]
            sweep.append({
                "threshold": round(float(t), 4),
                "unanswerable_caught": round(float(np.mean(np.asarray(u) < t)), 3),
                "answerable_wrongly_rejected": round(len(rejected) / len(records), 3),
                "f1_lost": round(sum(f1.get(r["question_id"], 0.0) for r in rejected) / len(records), 4) if f1 else None,
            })
        summary[feat] = {"auc": round(auc(a, u), 3), "sweep": sweep}
        print(f"\n{feat}: AUC {summary[feat]['auc']}")
        print(" threshold  caught  wrongly_rejected  f1_lost")
        for s in sweep:
            print(f" {s['threshold']:>9}  {s['unanswerable_caught']:>6}  {s['answerable_wrongly_rejected']:>16}  {s['f1_lost']}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": MODELS[args.model], "depth": args.depth, "summary": summary, "records": records}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
