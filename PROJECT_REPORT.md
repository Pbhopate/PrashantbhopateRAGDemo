# Project Report: Public Procurement & Tender Assistant

> Sections marked **FILL** need your own results or documents. Everything else is already written
> for the implementation in this repository; check it matches what you finally submit.

## 1. Assigned use case

**Public procurement and tender assistant.** A RAG agent that answers questions about government
procurement rules, GeM seller procedures and the terms of specific tender documents.

**Why RAG fits:** eligibility criteria, deposits, deadlines and evaluation terms are scattered across
long tender documents and the manuals that govern them. A fixed LLM cannot know a specific tender,
and a wrong number (an EMD amount, a deadline) has real cost, so answers must come from the documents,
carry citations, and be refused when unsupported.

## 2. Knowledge base

| Folder | Document | Why it is included |
|---|---|---|
| manuals | **FILL** Manual for Procurement of Goods, Second Edition, 2024 | General rules: bid security, performance security, evaluation, exemptions |
| handbooks | **FILL** GeM Handbook (2018), Pre-Requisites for GeM Seller Registration | How sellers register and operate on GeM |
| tenders | **FILL** tender 1 (title, issuing authority, date) | Real tender-specific terms |
| tenders | **FILL** tender 2 | A second tender with different terms |

Total: **FILL** documents, **FILL** pages, **FILL** chunks (from the ingestion summary or `manifest.json`
in the index folder under `vectorstore/`).

Domain adaptation (not just a rename): the prompt requires numbers and dates to be quoted exactly,
puts tender-specific terms before general rules, uses bullet points for eligibility and deposits, and
cites passage numbers; the metadata carries `doc_type` (manual / handbook / tender); the `clause`
chunker splits at clause headings; query rewriting expands procurement abbreviations (EMD, L1, PBG, MSE).

## 3. Embedding model comparison

* Old model: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, general sentence similarity)
* New model: `BAAI/bge-small-en-v1.5` (384 dimensions, trained for retrieval)
* Why the new model: it is trained specifically for query-to-passage retrieval and scores higher on public
  retrieval benchmarks (MTEB) at the same size, which matters because procurement questions are short
  and the passages are long and formal. **FILL** whether your results confirm this.

**FILL** paste `results/embedding_comparison.md` (aggregate metrics and the per-question table with at
least 3 questions), then add 2-3 sentences interpreting it.

## 4. Chunking strategy comparison

| Strategy | What it does |
|---|---|
| fixed | Fixed-size character windows with overlap, ignores structure |
| recursive | Splits by paragraph, line, sentence, word until the chunk fits |
| sentence | Groups whole sentences up to the chunk size, overlapping by sentences |
| clause | Splits at clause headings (`7.6.7`, `Rule 171`, `Annexure A`), then merges small clauses |

Settings: chunk size 1000 characters, overlap 200 (`config.yaml`).

**FILL** paste `results/chunking_comparison.md` (chunk size, overlap, number of chunks, retrieval metrics).

**FILL** Selected strategy and why (use the numbers, and mention what happens at clause boundaries).

## 5. LangGraph workflow

```
retrieve -> evaluate_search -+-> generate -> evaluate_answer -+-> finalize -> END
                             |       ^                        |
                             |       +-- adjust_generation <--+  (answer failed, retries left)
                             +-> adjust_retrieval -> retrieve    (search failed, retries left)
                             +-> no_answer -> END                (nothing relevant after retries)
```

State: `GraphState` in `app/graph.py` (question, search query, top_k, candidate pool, search metrics,
best attempt, context, answer, answer scores, retry counters, generation mode, status, logs).
The routers `route_after_search` and `route_after_answer` are the decision nodes.

## 6. Search evaluation

Implemented metrics: Precision@k, Recall@k, F1, MRR, MAP, NDCG@k (`app/evaluation.py`); MRR, MAP and
NDCG are ranking-aware. In the graph, an LLM judge labels each retrieved chunk 0/1 (no ground truth is
available at question time). On the test set the same metrics are computed from ground-truth labels.

**FILL** paste the search part of `results/e2e_results.md` and comment on strong and weak questions.

## 7. Answer evaluation

Implemented metrics: ROUGE-1, ROUGE-2, ROUGE-L, Fuzzy, Grounding %, TP %, FP %, Relevance.
Grounding / TP / FP / Relevance run inside the graph (LLM judge); ROUGE and Fuzzy compare with the
reference answers on the test set. Refusals on unanswerable questions are accepted by the answer gate.

**FILL** paste the answer part of `results/e2e_results.md` and the refusal accuracy for the 2 unanswerable
questions.

## 8. Threshold and retry strategy

| Gate | Threshold | If it fails |
|---|---|---|
| Search: MRR | >= 0.5 | Retry 1: rewrite the query (expand abbreviations and clause wording). Retry 2: increase top_k by 2 |
| Search: Precision@k | >= 0.5 | same as above |
| Answer: Grounding % | >= 80 | Retry 1: strict source-only prompt listing the unsupported claims. Retry 2: extractive mode |
| Answer: FP % | <= 10 | same as above |
| Answer: Relevance | = 1 | same as above |

* Maximum 2 search retries and 2 answer retries, so the loop always ends.
* One change per retry; the best retrieval attempt is kept.
* If nothing relevant is found after retrying, the agent refuses (`no_answer`).
* If the answer still fails after retrying, it is returned flagged as low confidence.
* **FILL** explain why you chose these threshold values (why not 0.8 for precision) and whether you changed them.

## 9. Three example questions

**FILL** pick 3 from `results/e2e_results.json`: one answered on the first try, one that needed a retry,
and one refusal. For each give the question, the final answer, the sources and the evaluation scores
(search metrics, grounding %, FP %, retries).

## 10. Limitations and future improvements

* Answers reflect the loaded documents only; later amendments are not included.
* Online evaluation relies on an LLM judge, which is noisy and adds cost (about 4-8 LLM calls per query).
* PDF text extraction flattens tables; amounts in tables may be missed (future: table-aware extraction).
* Scanned documents need OCR first.
* Small test set (13 questions); results have wide error bars.
* Future: hybrid keyword + vector search, a cross-encoder re-ranker, per-tender filtering by metadata,
  and an evaluation set with several relevant chunks per question.
