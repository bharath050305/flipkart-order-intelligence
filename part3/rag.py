"""
Part 3, Tasks 1-2 -- sentence-wise chunking, local embeddings, and a Faiss
vector index over the policy knowledge base.

Chunking strategy: sentence-wise (not fixed-size / overlapping). Each of our
2-4 sentence policy documents therefore yields 2-4 chunks, and every chunk
keeps a `doc_id` pointer back to its parent document -- this is what lets
Task 10's retrieval evaluation score at the document level.
"""
import os
import re

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from kb.policy_docs import POLICY_DOCS

ROOT = os.path.dirname(os.path.abspath(__file__))
INDEX_DIR = os.path.join(ROOT, "kb", "index")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def sentence_chunk(text):
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    return sentences


def build_chunks(docs=POLICY_DOCS):
    chunks = []
    for doc in docs:
        for i, sent in enumerate(sentence_chunk(doc["text"])):
            chunks.append({
                "chunk_id": f"{doc['doc_id']}::{i}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "text": sent,
            })
    return chunks


class PolicyIndex:
    def __init__(self, chunks=None, model_name=EMBED_MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.chunks = chunks if chunks is not None else build_chunks()
        texts = [c["text"] for c in self.chunks]
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        embeddings = np.asarray(embeddings, dtype="float32")
        self.dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)  # inner product on normalized vecs == cosine similarity
        self.index.add(embeddings)

    def search(self, query, k=3):
        q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        q_emb = np.asarray(q_emb, dtype="float32")
        scores, idxs = self.index.search(q_emb, k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)
            results.append(chunk)
        return results


_INDEX_SINGLETON = None


def get_index():
    global _INDEX_SINGLETON
    if _INDEX_SINGLETON is None:
        _INDEX_SINGLETON = PolicyIndex()
    return _INDEX_SINGLETON


if __name__ == "__main__":
    idx = PolicyIndex()
    print(f"Built index over {len(idx.chunks)} chunks from {len(POLICY_DOCS)} documents.")
    for q in ["How long can I return apparel?", "When do COD refunds arrive?"]:
        print(f"\nQuery: {q}")
        for r in idx.search(q, k=3):
            print(f"  [{r['score']:.3f}] ({r['doc_id']}) {r['text']}")
