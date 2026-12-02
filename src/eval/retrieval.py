"""
Retrieval evaluation: Hit@k, Recall@k, Precision@k, MRR and nDCG@k against the labelled test set,
overall and per question type, plus a min_score threshold sweep for rejecting unanswerable questions.

    python -m src.eval.retrieval --name baseline
"""

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from statistics import mean
from typing import Dict, List

from src.rag.config import PROJECT_ROOT
from src.rag.embeddings import EmbeddingModel
from src.rag.retriever import Retriever
from src.rag.vector_store import VectorStore

from .dataset import TestCase, load_test_set, section_key

KS = (1, 3, 5, 10)
FETCH = 20  # chunks fetched per query; deduped to sections before scoring
RESULTS_DIR = PROJECT_ROOT / "data" / "eval" / "results"


def ranked_sections(retriever: Retriever, question: str) -> List[tuple]:
    """Top chunks collapsed to unique sections in rank order, as (section, best_score)."""
    seen, ranked = set(), []
    for chunk in retriever.retrieve(question, top_k=FETCH, min_score=-1.0):
        key = section_key(chunk.metadata)
        if key not in seen:
            seen.add(key)
            ranked.append((key, chunk.score))
    return ranked


def score_case(ranked: List[str], relevant: List[str]) -> Dict[str, float]:
    rel = set(relevant)
    first_hit = next((i for i, s in enumerate(ranked, start=1) if s in rel), None)
    m = {"mrr": 1.0 / first_hit if first_hit else 0.0, "first_hit_rank": first_hit}
    for k in KS:
        hits = [1 if s in rel else 0 for s in ranked[:k]]
        found = sum(hits)
        m[f"hit@{k}"] = 1.0 if found else 0.0
        m[f"recall@{k}"] = found / len(rel)
        m[f"precision@{k}"] = found / k
        # Binary-relevance nDCG: discounted gain of actual ranking / best possible ranking
        dcg = sum(h / math.log2(i + 1) for i, h in enumerate(hits, start=1))
        idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
        m[f"ndcg@{k}"] = dcg / idcg
    return m


def aggregate(rows: List[Dict]) -> Dict[str, float]:
    keys = ["mrr"] + [f"{m}@{k}" for m in ("hit", "recall", "precision", "ndcg") for k in KS]
    return {k: mean(r[k] for r in rows) for k in keys}


def threshold_sweep(answerable_top: List[float], unanswerable_top: List[float]) -> List[Dict]:
    """For each cutoff on the top-1 score: share of answerable kept vs unanswerable rejected."""
    sweep = []
    for t in [round(x * 0.05, 2) for x in range(0, 15)]:
        sweep.append({
            "min_score": t,
            "answerable_kept": mean(s >= t for s in answerable_top),
            "unanswerable_rejected": mean(s < t for s in unanswerable_top),
        })
    return sweep


def evaluate(cases: List[TestCase], retriever: Retriever) -> Dict:
    per_case, answerable_top, unanswerable_top = [], [], []
    for case in cases:
        ranked = ranked_sections(retriever, case.question)
        top_score = ranked[0][1] if ranked else -1.0
        row = {"id": case.id, "type": case.type, "question": case.question,
               "top1": ranked[0][0] if ranked else None, "top1_score": top_score}
        if case.answerable:
            row.update(score_case([s for s, _ in ranked], case.relevant))
            answerable_top.append(top_score)
        else:
            unanswerable_top.append(top_score)
        per_case.append(row)

    scored = [r for r in per_case if "mrr" in r]
    by_type = defaultdict(list)
    for r in scored:
        by_type[r["type"]].append(r)

    return {
        "overall": aggregate(scored),
        "by_type": {t: {"n": len(rows), **aggregate(rows)} for t, rows in sorted(by_type.items())},
        "threshold_sweep": threshold_sweep(answerable_top, unanswerable_top),
        "per_case": per_case,
    }


def print_report(results: Dict):
    o = results["overall"]
    print("\n=== Overall (answerable questions) ===")
    print(f"{'k':>4} {'Hit':>7} {'Recall':>7} {'Prec':>7} {'nDCG':>7}")
    for k in KS:
        print(f"{k:>4} {o[f'hit@{k}']:>7.3f} {o[f'recall@{k}']:>7.3f} {o[f'precision@{k}']:>7.3f} {o[f'ndcg@{k}']:>7.3f}")
    print(f"MRR: {o['mrr']:.3f}")

    print("\n=== By question type ===")
    print(f"{'type':<14} {'n':>3} {'Recall@1':>9} {'Recall@5':>9} {'MRR':>7}")
    for t, m in results["by_type"].items():
        print(f"{t:<14} {m['n']:>3} {m['recall@1']:>9.3f} {m['recall@5']:>9.3f} {m['mrr']:>7.3f}")

    print("\n=== min_score sweep (top-1 cosine score) ===")
    print(f"{'min_score':>9} {'answerable kept':>16} {'unanswerable rejected':>22}")
    for s in results["threshold_sweep"]:
        print(f"{s['min_score']:>9.2f} {s['answerable_kept']:>16.0%} {s['unanswerable_rejected']:>22.0%}")

    misses = [r for r in results["per_case"] if "mrr" in r and r["recall@5"] < 1]
    print(f"\n=== Misses: relevant section(s) not all in top 5 ({len(misses)}) ===")
    for r in misses:
        rank = r["first_hit_rank"] or f">{FETCH}"
        print(f"  {r['id']} [{r['type']}] first hit rank {rank}: {r['question']}\n      top1 = {r['top1']}")

    print("\n=== Unanswerable: top-1 retrieved ===")
    for r in results["per_case"]:
        if "mrr" not in r:
            print(f"  {r['id']} score {r['top1_score']:.3f}: {r['question']}  ->  {r['top1']}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval against the labelled test set")
    parser.add_argument("--name", default="run", help="label for the saved results file")
    args = parser.parse_args()

    retriever = Retriever(VectorStore(), EmbeddingModel())
    results = evaluate(load_test_set(), retriever)
    print_report(results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"retrieval_{args.name}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
