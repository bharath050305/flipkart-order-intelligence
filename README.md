# Flipkart Order Intelligence & Support Assistant

One connected system: a return-risk model (Part 1) and a product-image categoriser (Part 2)
trained as standalone artifacts, then loaded as real tools by a LangGraph support agent
(Part 3) that also answers policy questions from a small local RAG knowledge base.

Everything in Parts 1-2 is consumed by Part 3 -- nothing is thrown away after grading.

```
flipkart-order-intelligence/
├── generate_orders.py            # Part 1: deterministic order-dataset generator
├── orders_dataset.csv            # Part 1: generated dataset (6000 rows)
├── part1/train_return_risk.py    # Part 1: preprocessing, models, evaluation, save artifact
├── PART1_REPORT.md               # Part 1: full captured run output
├── part2/extract_features.py     # Part 2: download Fashion-MNIST + cache frozen ResNet-18 features
├── part2/train_and_evaluate.py   # Part 2: train head, (fine-tune if needed), evaluate, save artifact
├── PART2_REPORT.md               # Part 2: full captured run output
├── data/sample_images/           # Part 2: 8 real exported .png test images
├── part3/                        # Part 3: LangGraph agent, KB, tools, guardrails, eval
├── models/                       # Saved artifacts consumed by Part 3
│   ├── return_risk_model.pkl     #   Part 1's tuned RandomForest pipeline
│   ├── return_risk_meta.json     #   t*_rf and feature names
│   ├── product_classifier.pt     #   Part 2's ResNet-18 + head state_dict
│   └── product_classifier_meta.json
└── transcripts/                  # Part 3: 10 recorded MOCK_LLM conversations + retrieval eval
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

No API keys, no accounts, no paid services are needed anywhere in this project.

---

## Part 1 -- Return-Risk Scoring Pipeline

```bash
python generate_orders.py                 # regenerates orders_dataset.csv (seed=42, deterministic)
python part1/train_return_risk.py         # trains/evaluates all models, writes PART1_REPORT.md,
                                           # saves models/return_risk_model.pkl + return_risk_meta.json
```

**Headline numbers** (full detail in [PART1_REPORT.md](PART1_REPORT.md)):

| Check | Result |
|---|---|
| Rows / columns | 6000 / 13 |
| Overall return rate | 22.75% |
| `rating_given` missing | 13.05% (MAR, conditional on `payment_method`: COD 22.83% vs non-COD 6.06% missing) |
| DummyClassifier F1 (class 1) | 0.0 -- "high accuracy, zero recall" trap |
| Logistic Regression (default thr.) | ROC-AUC 0.6253, F1 0.3921 |
| LR threshold sweep | best F1 threshold 0.44 -> recall +17.95pp vs default, precision -1.63pp |
| Random Forest (GridSearchCV) | best params `{max_depth: 6, n_estimators: 100}`, CV ROC-AUC 0.6178, test ROC-AUC 0.6143 |
| Top-5 impurity importances | `payment_method_COD`, `price_inr`, `customer_tenure_days`, `delivery_distance_km`, `discount_pct` |
| Permutation importance | confirms `payment_method_COD`/`price_inr` are real signal; `customer_tenure_days`/`delivery_distance_km`/`discount_pct` drop sharply (impurity overrated them) |
| Weakest subgroups | Electronics (recall 0.327 vs 0.509 overall); Prepaid_Card (recall 0.0) -- see report for concrete fixes |
| **`t*_rf`** (saved, used by Part 3) | **0.46** |
| Artifact | `models/return_risk_model.pkl` (tuned RandomForest pipeline, sanity-checked on reload) |

---

## Part 2 -- Product Image Categoriser (Transfer Learning)

```bash
python part2/extract_features.py          # downloads Fashion-MNIST, caches frozen ResNet-18 features
                                            # (~30-40 min on CPU; this is the slow, one-time step)
python part2/train_and_evaluate.py         # trains head on cached features, evaluates, saves artifact,
                                            # exports data/sample_images/, writes PART2_REPORT.md
```

**Headline numbers** (full detail, confusion matrix, per-class metrics in [PART2_REPORT.md](PART2_REPORT.md)):

| Check | Result |
|---|---|
| Dataset | Fashion-MNIST (`torchvision.datasets.FashionMNIST`, pinned source: zalandoresearch/fashion-mnist) |
| Splits | train 55,000 / val 5,000 (stratified) / test 10,000 (untouched until final eval) |
| Backbone | ResNet-18, ImageNet-pretrained, input 224x224, early/middle layers (conv1, layer1-3) frozen |
| Training | Adam, lr=1e-3, batch=256, 15 epochs, head-only (features cached once, then trained in-memory) |
| Feature-extraction val accuracy | 0.9134 -- **above the 80% bar, so fine-tuning was not required** |
| **Final held-out test accuracy** | **0.9073** |
| Most-confused pairs | Shirt <-> T-shirt/top (207), Shirt <-> Coat (129), Shirt <-> Pullover (94) -- all share a boxy upper-body silhouette that 28x28-source images barely distinguish |
| Artifact | `models/product_classifier.pt` (backbone+head state_dict, sanity-checked on reload) |
| Sample images | `data/sample_images/*.png` -- 8 real exported test-split images, e.g. `00_bag.png`, `04_shirt.png` |

---

## Part 3 -- Flipkart Support Agent

```bash
python part3/rag.py                # sanity-check: build the Faiss index, run 2 example queries
python part3/tools.py              # sanity-check: call both tools directly against saved artifacts
python part3/eval_retrieval.py     # Task 10: Precision@3 / Recall@3 -> transcripts/retrieval_evaluation.md
python part3/run_transcripts.py    # Task 9: generate all 10 MOCK_LLM transcripts -> transcripts/
python part3/chat_demo.py "How many days do I have to return apparel?"   # ad-hoc single question
```

Every run above is **MOCK_LLM mode** (the default): a deterministic, template-based response
generator with zero API keys and zero outbound network calls (only local: joblib, torch, Faiss,
sentence-transformers). No `USE_LIVE_LLM` extension is implemented -- it's optional per the
brief and never required for grading; every acceptance criterion is met in mock mode alone.

### Architecture

- **Knowledge base**: 15 short Flipkart-style policy documents ([part3/kb/policy_docs.py](part3/kb/policy_docs.py)),
  covering return windows by category, COD/prepaid refund timelines, delivery SLAs, reverse-pickup
  eligibility, exchanges, damaged/wrong items, cancellations, warranty, and more.
- **Chunking**: sentence-wise ([part3/rag.py](part3/rag.py)) -- 33 chunks from 15 documents, each chunk
  keeping a `doc_id` pointer back to its parent document (used for Task 10's document-level scoring).
- **Embeddings + index**: `all-MiniLM-L6-v2` (sentence-transformers, local, free) + Faiss `IndexFlatIP`
  over normalized embeddings (cosine similarity).
- **Tools** ([part3/tools.py](part3/tools.py)): `check_return_risk` loads Part 1's actual
  `models/return_risk_model.pkl` and calls its real `.predict_proba`; risk buckets are anchored to
  `t*_rf = 0.46` (Low: `<0.46`, Medium: `[0.46, 0.61)`, High: `>=0.61`) -- **not** a fixed 0.3/0.6 split,
  because a fixed split isn't calibrated to this specific model's actual probability distribution.
  `classify_product_image` loads Part 2's actual `models/product_classifier.pt` and runs it on a real
  `.png` from `data/sample_images/`.
- **Graph** ([part3/agent.py](part3/agent.py)): 5 LangGraph nodes --
  `input_guardrail -> intent_classify -> {rag_retrieval | tool_call} -> response_generate`,
  with 2 conditional-edge decision points (blocked-vs-not after the guardrail; policy-vs-tool
  after intent classification). Conversational state (`last_order_id`, `last_order_features`)
  persists across turns via LangGraph's `MemorySaver` checkpointer, keyed by `thread_id`.
- **Prompting** ([part3/prompts.py](part3/prompts.py)): `SYSTEM_PROMPT` is annotated inline against
  the 4S principles (Specific / Short / Surround / Single) + role prompting, plus 4 few-shot
  intent-classification examples whose exact decision boundaries the deterministic MOCK_LLM router
  in `agent.py` implements (see transcripts 01-04 for those examples driving correct routing).
- **Guardrails** ([part3/guardrails.py](part3/guardrails.py)): input-side prompt-injection pattern
  filter (blocks "ignore ... instructions", "pretend you are", "reveal your system prompt", etc.),
  and output-side groundedness check (refuses to answer if the top retrieved chunk's cosine
  similarity is below `0.45`).

### Retrieval evaluation (Task 10)

Full per-query arithmetic in [transcripts/retrieval_evaluation.md](transcripts/retrieval_evaluation.md).
Across 7 queries: **average Precision@3 = 0.381, average Recall@3 = 1.000** (every query's relevant
document(s) were retrieved within the top 3; precision is diluted because most queries have only
1-2 truly relevant documents against a fixed k=3).

### Transcripts (Task 9) -- 10 recorded MOCK_LLM conversations

All in [transcripts/](transcripts/):

| File | Covers |
|---|---|
| `01_policy_apparel_footwear_return_window.md` | policy question via RAG |
| `02_policy_cod_refund_timeline.md` | policy question via RAG |
| `03_return_risk_tool_call.md` | `check_return_risk` tool call, realistic order features |
| `04_product_category_tool_call.md` | `classify_product_image` on a real `data/sample_images/*.png` |
| `05_multiturn_state_carried.md` | multi-turn: turn 2 reuses turn 1's order context without restating it |
| `06_fresh_conversation_state_absent.md` | same follow-up question, **new** thread_id -> state correctly absent |
| `07_prompt_injection_blocked.md` | injection attempt visibly blocked by the input guardrail |
| `08_ungrounded_question_refused.md` | ungrounded policy question refused; prints similarity (0.317) vs threshold (0.45) |
| `09_policy_beauty_return_window.md` | extra policy coverage |
| `10_return_risk_low_risk_example.md` | extra return-risk coverage (a low-risk order) |

**Example transcript** (multi-turn state, condensed from `05_multiturn_state_carried.md`):

> **Turn 1** -- *"Check return risk for order ORD-1001 [price_inr=1800, discount_pct=45, ..., product_category=Apparel, payment_method=COD]"*
> → intent `return_risk` → `check_return_risk` called →
> `{"answer": "Order ORD-1001 has an estimated return probability of 61.25%, placing it in the 'High' risk bucket (cut points: Low: <0.46 | Medium: [0.46, 0.61) | High: >=0.61, anchored to t*_rf=0.46).", "source": "return_risk_tool", "confidence": 0.6125}`
>
> **Turn 2** (same `thread_id`) -- *"Is that same order high risk?"*
> → intent `return_risk` → order features **recalled from state**, not restated by the user →
> identical answer as Turn 1, proving the order context carried across the turn.
>
> **Fresh conversation** (`06_fresh_conversation_state_absent.md`, new `thread_id`, same question) →
> `{"answer": "I don't have order details for this conversation yet. Please share the order's features ...", "source": "return_risk_tool", "confidence": 0.0}`
> -- proving state is correctly absent when no prior turn exists.

---

## Git workflow

This repository's history includes a feature branch created off `main`, committed to at least
twice, and merged back into `main` (see `git log --graph --all`).
