"""
Evaluate three RAG configurations on the same question set.

    A  Vector search only (top-3)                    - basic/naive RAG
    B  Vector search (top-10) + cross-encoder rerank - the provided lab code
    C  B + contextual document headers on chunks     - improved version

Metrics per configuration:
    Retrieval hit@3   - is the correct document among the 3 retrieved chunks?
    Answer correct    - does the answer contain the expected fact (keyword check)?
    Abstention        - for unanswerable questions, does it say the info is unavailable?
    Latency           - seconds per question (retrieval + generation)

Usage (Ollama running, after `python ingest_folder.py`):
    python evaluate.py
"""
import csv
import json
import time
from pathlib import Path

from ingest import BASELINE_COLLECTION, COLLECTION
from rag_pipeline import ask_university

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CONFIGS = [
    ("A: Vector only", BASELINE_COLLECTION, False),
    ("B: Vector + rerank", BASELINE_COLLECTION, True),
    ("C: Vector + rerank + doc headers", COLLECTION, True),
]

ABSTAIN_PHRASES = [
    "not contain", "unavailable", "not available", "does not mention", "no mention",
    "not mentioned", "not provided", "no information", "not specified",
    "does not specify", "cannot find", "not found", "not include",
]


def abstained(answer):
    a = answer.lower()
    return any(p in a for p in ABSTAIN_PHRASES)


def main():
    questions = json.loads((BASE_DIR / "eval_questions.json").read_text(encoding="utf-8"))
    rows = []

    for name, collection, use_reranker in CONFIGS:
        print(f"\n=== {name} ===")
        for q in questions:
            start = time.time()
            result = ask_university(q["question"], collection, use_reranker)
            latency = time.time() - start

            retrieved = [s["document"] for s in result["sources"]]
            answer = result["answer"]
            answerable = q["expected_doc"] is not None

            hit = (q["expected_doc"] in retrieved) if answerable else None
            if answerable:
                correct = any(k.lower() in answer.lower() for k in q["keywords"])
            else:
                correct = abstained(answer)

            rows.append({
                "config": name,
                "question": q["question"],
                "answerable": answerable,
                "expected_doc": q["expected_doc"] or "-",
                "retrieved_docs": " | ".join(retrieved),
                "retrieval_hit": hit,
                "correct": correct,
                "latency_s": round(latency, 2),
                "answer": answer.replace("\n", " "),
            })
            mark = "OK " if correct else "XX "
            print(f"  {mark}{q['question'][:60]:<60} hit={hit}  {latency:.1f}s")

    # Save every answer
    out_csv = RESULTS_DIR / "evaluation_results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Summary table
    print("\n" + "=" * 92)
    print(f"{'Configuration':<36}{'Retrieval hit@3':>17}{'Answer correct':>16}{'Abstention':>12}{'Avg latency':>12}")
    print("-" * 92)
    summary = []
    for name, _, _ in CONFIGS:
        r = [x for x in rows if x["config"] == name]
        ans = [x for x in r if x["answerable"]]
        una = [x for x in r if not x["answerable"]]
        hits = sum(bool(x["retrieval_hit"]) for x in ans)
        corr = sum(x["correct"] for x in ans)
        abst = sum(x["correct"] for x in una)
        lat = sum(x["latency_s"] for x in r) / len(r)
        summary.append((name, hits, corr, abst, lat, len(ans), len(una)))
        print(f"{name:<36}{f'{hits}/{len(ans)}':>17}{f'{corr}/{len(ans)}':>16}{f'{abst}/{len(una)}':>12}{f'{lat:.1f} s':>12}")
    print("=" * 92)
    print(f"\nAll answers saved to {out_csv}")

    # Optional chart (only if matplotlib is installed)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [s[0] for s in summary]
        n_ans = summary[0][5]
        x = range(len(labels))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        w = 0.27
        ax.bar([i - w for i in x], [s[1] / n_ans * 100 for s in summary], w, label="Retrieval hit@3")
        ax.bar(list(x), [s[2] / n_ans * 100 for s in summary], w, label="Answer correct")
        ax.bar([i + w for i in x], [s[3] / s[6] * 100 for s in summary], w, label="Abstention (unanswerable)")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("%")
        ax.set_ylim(0, 105)
        ax.set_title("RAG configurations compared")
        ax.legend()
        for c in ax.containers:
            ax.bar_label(c, fmt="%.0f", fontsize=8)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "evaluation_chart.png", dpi=150)
        print(f"Chart saved to {RESULTS_DIR / 'evaluation_chart.png'}")
    except ImportError:
        print("(matplotlib not installed - chart skipped; run `pip install matplotlib` for the chart)")


if __name__ == "__main__":
    main()
