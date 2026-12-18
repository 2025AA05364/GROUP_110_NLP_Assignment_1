"""
Group 110 – Evaluation script.

Runs a fixed set of multi-hop and factual questions through both Vector-only
RAG and Graph RAG, records answers and evidence chunk IDs, and writes a
comparison report (JSON + CSV).

Usage:
    python evaluate.py                   # run all questions
    python evaluate.py --question "..."  # run a single question ad-hoc
    python evaluate.py --out results/    # custom output directory
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Evaluation question bank
# Domain: News & Geopolitics – Global food security and export restrictions
# Each entry has:
#   question   – the query
#   hint       – what a correct answer should reference (for manual checking)
#   multi_hop  – True if the answer requires linking evidence across documents
# ---------------------------------------------------------------------------

QUESTIONS = [
    {
        "question": "When did India lift the broken rice export ban?",
        "hint": "7 March 2025",
        "multi_hop": False,
        "category": "factual",
    },
    {
        "question": "When did India impose the broken rice export ban?",
        "hint": "9 September 2022",
        "multi_hop": False,
        "category": "factual",
    },
    {
        "question": "Which country sourced grain from Brazil after disruptions in the Black Sea?",
        "hint": "Egypt",
        "multi_hop": True,
        "category": "multi_hop",
    },
    {
        "question": "What exceptions were made to India's wheat export ban?",
        "hint": "Bhutan and Nepal",
        "multi_hop": True,
        "category": "multi_hop",
    },
    {
        "question": "When did India ban non-basmati white rice exports?",
        "hint": "20 July 2023",
        "multi_hop": False,
        "category": "factual",
    },
    {
        "question": "When was the ban on non-basmati white rice lifted?",
        "hint": "27 September 2024",
        "multi_hop": False,
        "category": "factual",
    },
    {
        "question": "What role did the Black Sea Grain Initiative play for Ukraine?",
        "hint": "enabled grain exports",
        "multi_hop": True,
        "category": "multi_hop",
    },
    {
        "question": "How did Black Sea disruptions affect grain-importing countries?",
        "hint": "Egypt, Africa, alternative suppliers",
        "multi_hop": True,
        "category": "multi_hop",
    },
    {
        "question": "What is the OECD's inventory of export restrictions on staple crops?",
        "hint": "OECD inventory of restrictions on wheat, rice, cereals",
        "multi_hop": False,
        "category": "factual",
    },
    {
        "question": "Which international agreements address food security after the Russia-Ukraine conflict?",
        "hint": "Black Sea Grain Initiative, UNCTAD",
        "multi_hop": True,
        "category": "multi_hop",
    },
]

# ---------------------------------------------------------------------------
# Independent unseen questions (R23) — paraphrase and cross-domain tests
# ---------------------------------------------------------------------------

UNSEEN_QUESTIONS = [
    {
        "question": "What export curbs did India place on broken rice and when were they lifted?",
        "hint": "7 March 2025",
        "multi_hop": True,
        "category": "unseen",
    },
    {
        "question": "Which grain deal allowed Ukrainian exports to continue during the war?",
        "hint": "Black Sea Grain Initiative",
        "multi_hop": False,
        "category": "unseen",
    },
    {
        "question": "What commodity restrictions did India impose in 2022 and 2023?",
        "hint": "broken rice, non-basmati white rice",
        "multi_hop": True,
        "category": "unseen",
    },
    {
        "question": "Which countries were allowed to receive Indian wheat despite the export ban?",
        "hint": "Bhutan and Nepal",
        "multi_hop": True,
        "category": "unseen",
    },
    {
        "question": "How did the conflict in Ukraine affect food supply to African and Middle Eastern countries?",
        "hint": "Egypt, Africa, alternative suppliers",
        "multi_hop": True,
        "category": "unseen",
    },
    # BUG-01 regression: compound entity-anchored question.
    # Graph RAG must NOT return facts about an unrelated entity (Ukraine/Russia)
    # when the question explicitly anchors on a named entity (India).
    {
        "question": "Which country sourced grain from India, and what export restriction did India impose?",
        "hint": "India imposed",
        "negative_hint": "ukraine",   # answer must NOT be about Ukraine/Russia
        "multi_hop": True,
        "category": "regression",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _shorten(text: str, max_chars: int = 180) -> str:
    text = str(text).strip()
    return text if len(text) <= max_chars else text[:max_chars] + "…"


def _hint_strict(hint: str, answer: str) -> bool:
    """F01 strict match: exact case-insensitive substring only."""
    if not hint:
        return False
    h_lower = hint.lower()
    a_lower = answer.lower()
    # For multi-part hints (comma-separated), all parts must be substrings
    import re as _re
    parts = [p.strip() for p in _re.split(r'[,;]', hint) if p.strip()]
    if len(parts) > 1:
        return all(p.lower() in a_lower for p in parts)
    return h_lower in a_lower


def _hint_match(hint: str, answer: str) -> bool:
    """
    Semantic hint matching (R22): accept if the hint is a substring OR if ≥60%
    of the significant hint words appear in the answer (handles synonyms like
    'staple crops' vs 'wheat, rice, cereals').
    """
    import re as _re
    h_lower = hint.lower()
    a_lower = answer.lower()
    if h_lower in a_lower:
        return True
    # Multi-part hints like "Egypt, Africa, alternative suppliers" — split on comma/semicolon
    parts = [p.strip() for p in _re.split(r'[,;]', hint) if p.strip()]
    if len(parts) > 1:
        matched = sum(1 for p in parts if p.lower() in a_lower)
        if matched / len(parts) >= 0.5:
            return True
    # Word-overlap fallback: 60% of significant hint words must appear in the answer
    h_words = set(_re.findall(r'\b\w{3,}\b', h_lower))
    a_words = set(_re.findall(r'\b\w{3,}\b', a_lower))
    if h_words and len(h_words & a_words) / len(h_words) >= 0.60:
        return True
    return False


def _run_one(question: str, kg) -> dict:
    """Run question through both modes and return a result dict."""
    import rag
    import kg_rag

    t0 = time.monotonic()
    vec = rag.ask(question)
    t_vec = time.monotonic() - t0

    t0 = time.monotonic()
    graph = kg_rag.hybrid_ask(question, kg)
    t_graph = time.monotonic() - t0

    # Collect reasoning paths
    q_lower = question.lower()
    entities = [n for n in kg.nodes if str(n).lower() in q_lower]
    paths: list[dict] = []
    seen: set = set()
    for entity in entities:
        for path in kg.multi_hop_search(entity, max_depth=2):
            for edge in path:
                key = (edge["subject"], edge["predicate"], edge["object"])
                if key not in seen:
                    seen.add(key)
                    paths.append({
                        "subject": edge["subject"],
                        "predicate": edge["predicate"],
                        "object": edge["object"],
                        "chunk_id": edge.get("chunk_id", ""),
                        "page": edge.get("page", ""),
                        "evidence_quote": edge.get("evidence_quote", ""),
                        "confidence": edge.get("confidence", 0.0),
                    })

    vec_hits = vec.get("evidence", []) or []
    graph_hits = kg_rag.hybrid_retrieve(question, kg, top_k=5)

    return {
        "vector_answer": vec.get("answer", ""),
        "vector_mode": vec.get("mode", ""),
        "vector_top_chunk": vec_hits[0].get("chunk_id", "") if vec_hits else "",
        "vector_top_score": round(float(vec_hits[0].get("score", 0.0)), 4) if vec_hits else 0.0,
        "vector_context_ids": [h.get("chunk_id", "") for h in vec_hits[:5]],
        "vector_latency_s": round(t_vec, 3),

        "graph_answer": graph.get("answer", ""),
        "graph_mode": graph.get("mode", ""),
        "graph_top_chunk": graph_hits[0].get("chunk_id", "") if graph_hits else "",
        "graph_top_score": round(float(graph_hits[0].get("score", 0.0)), 4) if graph_hits else 0.0,
        "graph_context_ids": [h.get("chunk_id", "") for h in graph_hits[:5]],
        "graph_latency_s": round(t_graph, 3),

        "reasoning_paths": paths[:10],
        "traversal_steps": len(paths),
        "entities_matched": entities,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Group 110 – Graph RAG evaluation")
    parser.add_argument("--question", default=None, help="Run a single ad-hoc question")
    parser.add_argument("--out", default="output", help="Output directory for results")
    parser.add_argument("--unseen", action="store_true", help="Include R23 unseen/paraphrase questions")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading backend modules …")
    import rag
    import kg_rag

    index_sha = PROJECT_ROOT / "output" / "index.sha256"
    if not index_sha.exists():
        print("Building FAISS index …")
        rag.build()

    print("Building knowledge graph …")
    kg = kg_rag.KnowledgeGraph()
    kg.build_from_chunks(str(PROJECT_ROOT / "output" / "chunks.json"))
    kg_metrics = kg.compute_metrics()
    print(
        f"Graph ready: {kg_metrics['node_count']} nodes, "
        f"{kg_metrics['edge_count']} edges, "
        f"top entities: {[e[0] for e in kg_metrics['top_central_entities']]}"
    )

    questions = (
        [{"question": args.question, "hint": "", "multi_hop": False, "category": "ad_hoc"}]
        if args.question
        else QUESTIONS + (UNSEEN_QUESTIONS if args.unseen else [])
    )

    print(f"\nRunning {len(questions)} question(s) …\n")
    records: list[dict] = []
    for i, q_info in enumerate(questions, 1):
        question = q_info["question"]
        print(f"[{i}/{len(questions)}] {question}")
        result = _run_one(question, kg)

        vec_a = _shorten(result["vector_answer"])
        gph_a = _shorten(result["graph_answer"])
        hint = q_info.get("hint", "")

        vec_correct        = _hint_match(hint, result["vector_answer"]) if hint else None
        graph_correct      = _hint_match(hint, result["graph_answer"]) if hint else None
        vec_strict         = _hint_strict(hint, result["vector_answer"]) if hint else None
        graph_strict       = _hint_strict(hint, result["graph_answer"]) if hint else None

        # Negative-hint check: answer must NOT contain this token (entity-grounding guard)
        neg_hint = q_info.get("negative_hint", "")
        graph_neg_fail = bool(neg_hint and neg_hint.lower() in result["graph_answer"].lower())
        vec_neg_fail   = bool(neg_hint and neg_hint.lower() in result["vector_answer"].lower())

        print(f"  Vector ({result['vector_latency_s']}s): {vec_a}")
        print(f"  Graph  ({result['graph_latency_s']}s): {gph_a}")
        if hint:
            print(f"  Strict  — Vector: {'✓' if vec_strict else '✗'}  Graph: {'✓' if graph_strict else '✗'}")
            print(f"  Semantic— Vector: {'✓' if vec_correct else '✗'}  Graph: {'✓' if graph_correct else '✗'}")
        if neg_hint:
            print(f"  NegGuard— Vector: {'✗ FAIL' if vec_neg_fail else '✓ pass'}  "
                  f"Graph: {'✗ FAIL' if graph_neg_fail else '✓ pass'}  "
                  f"(must not contain '{neg_hint}')")
        print(f"  Traversal paths found: {result['traversal_steps']}")
        print()

        records.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "category": q_info.get("category", ""),
            "multi_hop": q_info.get("multi_hop", False),
            "hint": hint,
            "negative_hint": neg_hint,
            "hint_in_vector_answer": vec_correct,
            "hint_in_graph_answer": graph_correct,
            "hint_strict_vector": vec_strict,
            "hint_strict_graph": graph_strict,
            "graph_neg_guard_pass": (not graph_neg_fail) if neg_hint else None,
            "vec_neg_guard_pass":   (not vec_neg_fail)   if neg_hint else None,
            **result,
        })

    # ----- summary stats -----
    n = len(records)
    vec_sem   = sum(1 for r in records if r["hint_in_vector_answer"])
    gph_sem   = sum(1 for r in records if r["hint_in_graph_answer"])
    vec_str   = sum(1 for r in records if r["hint_strict_vector"])
    gph_str   = sum(1 for r in records if r["hint_strict_graph"])
    mh_records = [r for r in records if r["multi_hop"]]
    mh_vec = sum(1 for r in mh_records if r["hint_in_vector_answer"])
    mh_gph = sum(1 for r in mh_records if r["hint_in_graph_answer"])

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "group": "Group 110 – News & Geopolitics",
        "domain": "Global food security and export restrictions",
        "corpus_chunks": len(rag.chunks),
        "graph_node_count": kg_metrics["node_count"],
        "graph_edge_count": kg_metrics["edge_count"],
        "questions_total": n,
        # F01: strict (exact substring) vs semantic (word-overlap) accuracy
        "accuracy_strict_vector":   f"{vec_str}/{n}" if n else "n/a",
        "accuracy_strict_graph":    f"{gph_str}/{n}" if n else "n/a",
        "accuracy_semantic_vector": f"{vec_sem}/{n}" if n else "n/a",
        "accuracy_semantic_graph":  f"{gph_sem}/{n}" if n else "n/a",
        # Legacy keys for backwards compatibility
        "hint_match_vector": f"{vec_sem}/{n}" if n else "n/a",
        "hint_match_graph":  f"{gph_sem}/{n}" if n else "n/a",
        "multi_hop_questions": len(mh_records),
        "hint_match_vector_multihop": f"{mh_vec}/{len(mh_records)}" if mh_records else "n/a",
        "hint_match_graph_multihop":  f"{mh_gph}/{len(mh_records)}" if mh_records else "n/a",
        "avg_vector_latency_s": round(
            sum(r["vector_latency_s"] for r in records) / n, 3
        ) if n else 0,
        "avg_graph_latency_s": round(
            sum(r["graph_latency_s"] for r in records) / n, 3
        ) if n else 0,
    }

    print("=" * 60)
    print("SUMMARY")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("=" * 60)

    # ----- write JSON report -----
    report = {"summary": summary, "results": records}
    json_path = out_dir / "evaluation_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull report saved → {json_path}")

    # ----- write CSV for easy comparison -----
    csv_path = out_dir / "evaluation_report.csv"
    csv_fields = [
        "question", "category", "multi_hop", "hint",
        "hint_in_vector_answer", "hint_in_graph_answer",
        "hint_strict_vector", "hint_strict_graph",
        "vector_answer", "graph_answer",
        "vector_top_score", "graph_top_score",
        "vector_latency_s", "graph_latency_s",
        "traversal_steps", "entities_matched",
        "vector_top_chunk", "graph_top_chunk",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            row = dict(r)
            row["entities_matched"] = "; ".join(row.get("entities_matched", []))
            writer.writerow(row)
    print(f"CSV report saved  → {csv_path}")


if __name__ == "__main__":
    main()
