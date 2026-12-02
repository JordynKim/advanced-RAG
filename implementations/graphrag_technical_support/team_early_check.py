"""Free early check: can plain-search scores alone flag questions whose evidence is missing?

Makes no AI calls. For each of RI #4's 300 MuSiQue test questions, it records the
similarity scores of the top five passages twice: as retrieved (answerable), and with
the supporting passages removed, as --withhold supporting does (unanswerable). It then
tries a range of rejection thresholds and reports what each would catch and cost.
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

TOP = 5


def features(scores):
    s = np.asarray(scores[:TOP], dtype=float)
    return {"top1": float(s[0]), "mean5": float(s.mean()), "gap": float(s[0] - s[-1])}


def auc(answerable, unanswerable):
    """Chance a random answerable question scores higher than a random unanswerable one."""
    a, u = np.asarray(answerable)[:, None], np.asarray(unanswerable)[None, :]
    return float(((a > u).sum() + 0.5 * (a == u).sum()) / (a.size * u.size))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, help="results file from run_musique_test.py with --withhold none")
    parser.add_argument("--arm", default="dense")
    parser.add_argument("--out", type=Path, default=Path.home() / "team/runs/early_check.json")
    args = parser.parse_args()

    passages, questions = load_musique()
    questions = stratified_test_set(questions)
    embedder = SentenceTransformerEmbedder(ENCODER)
    dense = DenseArm(passages, embedder, cache=work_root() / f"dense-{len(passages)}.npy")
    vectors = np.asarray(embedder.encode_queries([q.question for q in questions]), dtype=np.float32)
    vectors /= np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9, None)

    records = []
    for q, vec in zip(questions, vectors):
        drop = set(q.supporting_ids)
        hits = dense.store.search(vec, TOP + len(drop))
        records.append({
            "question_id": q.question_id,
            "hops": q.hops,
            "answerable": features([score for _, score in hits]),
            "unanswerable": features([score for pid, score in hits if pid not in drop]),
        })

    f1 = {}
    if args.baseline:
        rows = json.loads(args.baseline.read_text())["rows"][args.arm]
        f1 = {r["question_id"]: r["f1"] for r in rows}

    summary = {}
    for feat in ("top1", "mean5", "gap"):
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

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "records": records}, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
