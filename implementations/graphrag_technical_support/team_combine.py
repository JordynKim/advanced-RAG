"""Combine the free early check with each baseline: accuracy, refusals, invented answers, AI calls."""

import json
from pathlib import Path

RUNS = Path.home() / "team/runs"
CUTOFFS = (None, 0.62, 0.64, 0.66, 0.68)


def load(withhold, prompt):
    return json.loads((RUNS / f"base_{withhold}_{prompt}.json").read_text())


def main():
    early = {r["question_id"]: r for r in json.loads((RUNS / "early_check.json").read_text())["records"]}
    n = len(early)
    table = []
    print(f"{'arm':10}{'prompt':12}{'cutoff':>7}{'F1':>7}{'refused real':>14}{'invented':>10}{'AI calls/q':>12}")
    for arm in ("dense", "hipporag2"):
        for prompt in ("standard", "best-guess"):
            real, fake = load("none", prompt), load("supporting", prompt)
            f1 = {r["question_id"]: r["f1"] for r in real["rows"][arm]}
            said_real, said_fake = real["outcomes"][arm], fake["outcomes"][arm]
            for cut in CUTOFFS:
                keep_real = {q for q in early if cut is None or early[q]["answerable"]["top1"] >= cut}
                keep_fake = {q for q in early if cut is None or early[q]["unanswerable"]["top1"] >= cut}
                row = {
                    "arm": arm,
                    "prompt": prompt,
                    "cutoff": cut,
                    "f1": round(sum(f1[q] for q in keep_real) / n, 3),
                    "refused_real": round(sum(q not in keep_real or said_real[q] == "declined" for q in early) / n, 3),
                    "invented": round(sum(q in keep_fake and said_fake[q] != "declined" for q in early) / n, 3),
                    "ai_calls_per_q": round((len(keep_real) + len(keep_fake)) / (2 * n), 3),
                }
                table.append(row)
                print(f"{arm:10}{prompt:12}{str(cut or '-'):>7}{row['f1']:7.3f}{row['refused_real']:14.3f}{row['invented']:10.3f}{row['ai_calls_per_q']:12.3f}")
            print()
    (RUNS / "combined.json").write_text(json.dumps(table, indent=1))
    print(f"wrote {RUNS / 'combined.json'}")


if __name__ == "__main__":
    main()
