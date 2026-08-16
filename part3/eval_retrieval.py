"""
Part 3, Task 10 -- retrieval evaluation.

Computes document-level Precision@3 and Recall@3 for each query in
RETRIEVAL_EVAL_QUERIES (each query's answer key was authored by hand in
Task 1, alongside the knowledge base itself). Each retrieved *chunk* is
mapped back to its parent doc_id and de-duplicated before scoring, since the
answer key is document-level, not chunk-level.
"""
import json
import os

from rag import get_index

ROOT = os.path.dirname(os.path.abspath(__file__))

# Task 1 answer key: for each query, the doc_id(s) a human would consider relevant.
RETRIEVAL_EVAL_QUERIES = [
    {
        "query": "How many days do I have to return a t-shirt I ordered?",
        "relevant_docs": ["return_window_apparel_footwear"],
    },
    {
        "query": "I paid with cash on delivery, when will my refund arrive?",
        "relevant_docs": ["cod_refund_timeline"],
    },
    {
        "query": "How long will delivery take to my village pin code?",
        "relevant_docs": ["delivery_sla_nonmetro"],
    },
    {
        "query": "Will Flipkart pick up my return item from my home, or do I have to ship it myself?",
        "relevant_docs": ["reverse_pickup_eligibility"],
    },
    {
        "query": "Can I still return my laptop 20 days after it was delivered?",
        "relevant_docs": ["return_window_electronics"],
    },
    {
        "query": "Can I exchange my shoes for a bigger size, and how long do I have to do it?",
        "relevant_docs": ["exchange_policy", "return_window_apparel_footwear"],
    },
    {
        "query": "My blender arrived broken, what should I do?",
        "relevant_docs": ["damaged_or_wrong_item"],
    },
]


def precision_recall_at_k(retrieved_doc_ids, relevant_doc_ids, k=3):
    top_k = retrieved_doc_ids[:k]
    hits = [d for d in top_k if d in relevant_doc_ids]
    precision = len(hits) / k
    recall = len(hits) / len(relevant_doc_ids)
    return precision, recall, hits


def main():
    idx = get_index()
    rows = []
    for item in RETRIEVAL_EVAL_QUERIES:
        chunks = idx.search(item["query"], k=10)  # over-fetch chunks, dedupe to docs, then cut to k=3 docs
        retrieved_doc_ids = []
        for c in chunks:
            if c["doc_id"] not in retrieved_doc_ids:
                retrieved_doc_ids.append(c["doc_id"])
        precision, recall, hits = precision_recall_at_k(retrieved_doc_ids, item["relevant_docs"], k=3)
        rows.append({
            "query": item["query"],
            "relevant_docs": item["relevant_docs"],
            "retrieved_docs_top3": retrieved_doc_ids[:3],
            "hits": hits,
            "precision_at_3": precision,
            "recall_at_3": recall,
        })

    lines = ["# Part 3 Task 10 -- Retrieval Evaluation (Precision@3 / Recall@3, document-level)\n"]
    for i, r in enumerate(rows, 1):
        lines.append(f"## Query {i}: {r['query']}")
        lines.append(f"- Relevant docs (answer key): {r['relevant_docs']}")
        lines.append(f"- Retrieved top-3 docs (deduped from chunks): {r['retrieved_docs_top3']}")
        lines.append(f"- Hits: {r['hits']}")
        lines.append(f"- Precision@3 = {len(r['hits'])}/3 = {r['precision_at_3']:.4f}")
        lines.append(f"- Recall@3 = {len(r['hits'])}/{len(r['relevant_docs'])} = {r['recall_at_3']:.4f}\n")

    avg_p = sum(r["precision_at_3"] for r in rows) / len(rows)
    avg_r = sum(r["recall_at_3"] for r in rows) / len(rows)
    lines.append(f"## Averages across {len(rows)} queries")
    lines.append(f"- Average Precision@3 = {avg_p:.4f}")
    lines.append(f"- Average Recall@3 = {avg_r:.4f}")

    report = "\n".join(lines)
    print(report)

    out_path = os.path.join(ROOT, "..", "transcripts", "retrieval_evaluation.md")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved to {out_path}")

    json_path = os.path.join(ROOT, "..", "transcripts", "retrieval_evaluation.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "avg_precision_at_3": avg_p, "avg_recall_at_3": avg_r}, f, indent=2)


if __name__ == "__main__":
    main()
