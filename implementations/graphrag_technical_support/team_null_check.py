"""Fairer test of the free early checks: RI #5's 50 near-miss unanswerable MuSiQue questions.

RI #5 built each one from a question in the shared 300 by changing one detail, so the 11,656
passages no longer answer it (a model checked BM25, dense and grep results). They look answerable,
so search still finds on-topic passages. This scores them with plain search and the heavy reranker
and compares them with the 300 answerable questions and with our simulated (withheld) set.
No AI (LLM) calls.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from aieng.advanced_rag.corpora.musique import load_musique
from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder
from build_indexes import ENCODER, work_root
from musique_arms import DenseArm
from team_early_check import auc

NULLS = Path(__file__).resolve().parent.parent / "agent_native_retrieval/outputs/musique_near_miss_nulls.jsonl"
RUNS = Path.home() / "team/runs"
RERANKER = "BAAI/bge-reranker-v2-m3"
DEPTH = 10


def report(name, answerable, withheld, nulls, cutoffs):
    result = {"auc_withheld": round(auc(answerable, withheld), 3), "auc_near_miss": round(auc(answerable, nulls), 3), "sweep": []}
    print(f"\n{name}: AUC simulated (withheld) {result['auc_withheld']}  vs  near-miss {result['auc_near_miss']}")
    print(" cutoff  answerable_wrongly_rejected  withheld_caught  near_miss_caught")
    for c in cutoffs:
        row = {
            "cutoff": c,
            "answerable_wrongly_rejected": round(float(np.mean(np.asarray(answerable) < c)), 3),
            "withheld_caught": round(float(np.mean(np.asarray(withheld) < c)), 3),
            "near_miss_caught": round(float(np.mean(np.asarray(nulls) < c)), 3),
        }
        result["sweep"].append(row)
        print(f" {c:>6}  {row['answerable_wrongly_rejected']:>27}  {row['withheld_caught']:>15}  {row['near_miss_caught']:>16}")
    return result


def earlier(file):
    records = json.loads((RUNS / file).read_text())["records"]
    return [r["answerable"]["top1"] for r in records], [r["unanswerable"]["top1"] for r in records]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-rerank", action="store_true", help="plain-search scores only")
    args = parser.parse_args()

    nulls = [json.loads(line) for line in NULLS.read_text().splitlines() if line.strip()]
    passages, _ = load_musique()
    by_id = {p.passage_id: p for p in passages}
    embedder = SentenceTransformerEmbedder(ENCODER)
    dense = DenseArm(passages, embedder, cache=work_root() / f"dense-{len(passages)}.npy")
    vectors = np.asarray(embedder.encode_queries([n["question"] for n in nulls]), dtype=np.float32)
    vectors /= np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9, None)

    records = []
    for n, vec in zip(nulls, vectors):
        hits = dense.store.search(vec, DEPTH)
        records.append({
            "query_id": n["query_id"],
            "source_question_id": n["source_question_id"],
            "hops": n["hops"],
            "ranked": [pid for pid, _ in hits],
            "dense_top1": float(hits[0][1]),
        })
    print(f"{len(records)} near-miss questions")

    summary = {"dense": report("plain search, best score", *earlier("early_check.json"),
                               [r["dense_top1"] for r in records], (0.62, 0.64, 0.66, 0.68))}

    if not args.no_rerank:
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CrossEncoder(RERANKER, device=device, max_length=512)
        pairs = [(n["question"], f"{by_id[p].title}\n{by_id[p].text}") for n, r in zip(nulls, records) for p in r["ranked"]]
        scores = np.asarray(model.predict(pairs, batch_size=32, show_progress_bar=True), dtype=float)
        start = 0
        for r in records:
            r["rerank_top1"] = float(scores[start : start + len(r["ranked"])].max())
            start += len(r["ranked"])
        summary["heavy_reranker"] = report("heavy reranker, best score", *earlier("rerank_check_heavy.json"),
                                           [r["rerank_top1"] for r in records], (0.05, 0.18, 0.42, 0.61))

    out = RUNS / "null_check.json"
    out.write_text(json.dumps({"summary": summary, "records": records}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
