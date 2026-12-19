# Public Procurement & Tender Assistant (RAG + LangGraph evaluation)

A backend RAG agent that answers questions about **government procurement rules, GeM seller
procedures and specific tender documents**, and checks its own work before replying.

**Why RAG fits:** eligibility criteria, deposits, deadlines and evaluation terms are scattered
across long tender documents and the rules that govern them. The agent retrieves the relevant
clauses, answers only from them, cites the source and page, and refuses when the documents do not
contain the answer.

```
Documents -> Chunking -> Embeddings -> FAISS -> LangGraph -> Answer with sources + evaluation scores
```

## LangGraph workflow

```
START
  |
retrieve  ------------------------------------------------------------+
  |                                                                    |
evaluate_search   (Precision, Recall, F1, MRR, MAP, NDCG)              |
  |-- passed -----------------------------------> generate             |
  |-- failed, retries left --> adjust_retrieval ---------------------->+   (ONE change per retry:
  |                            1st retry: rewrite the query                   rewrite_query, then increase_top_k)
  |                            2nd retry: increase top_k
  |-- failed, nothing relevant found ----------> no_answer --> END
  |
generate  <---------------------------------------------------------------+
  |                                                                        |
evaluate_answer   (Grounding %, TP %, FP %, Relevance)                     |
  |-- passed ---------------------------------> finalize --> END           |
  |-- failed, retries left --> adjust_generation ----------------------->--+   (ONE change per retry:
                               1st retry: strict, source-only prompt with        strict, then extractive)
                                          the unsupported claims listed
                               2nd retry: extractive (near-verbatim) mode
  after the last retry the answer is returned flagged as LOW CONFIDENCE
```

Retries are bounded (`max_search_retries`, `max_answer_retries` in `config.yaml`, default 2 each).
The best retrieval attempt is kept, so a worse retry can never replace a better one.

## Evaluation design

| | Online (inside the graph, any question) | Offline (test set, `experiments/`) |
|---|---|---|
| Needs a reference? | No: an LLM judge labels each chunk and each claim | Yes: `evaluation_questions.json` |
| Search metrics | Precision@k, Recall@k, F1, MRR, MAP, NDCG@k from judged chunk labels (recall measured against the judged candidate pool) | Same metrics from ground-truth labels (doc type + evidence keywords) |
| Answer metrics | Grounding %, TP %, FP %, Relevance (0/1) | ROUGE-1/2/L and Fuzzy vs the reference answer, plus the judge scores |

Recall, MAP and NDCG are normalised by min(#relevant, k), so a perfect top-k scores 1.0.
TP % + FP % = 100 because every claim is either supported or not.
Grounding % is the share of **cited** passages that really support the answer; an answer with no
citations scores 0.

**Thresholds** (all in `config.yaml`, tune them and report what you chose):

| Gate | Metric | Threshold | Assignment "good value" |
|---|---|---|---|
| Search | MRR | >= 0.5 | > 0.8 |
| Search | Precision@k | >= 0.5 | > 0.8 |
| Answer | Grounding % | >= 80 | > 80 |
| Answer | FP % | <= 10 | < 10 |
| Answer | Relevance | = 1 | 1 |

The search thresholds are deliberately looser than the "good" values: with k = 4 chunks, a long
tender usually has only one or two chunks that really answer a question, so precision > 0.8 would
fail almost every query. Report your own values with your reasoning.

## Setup (Windows PowerShell)

```powershell
cd rag-procurement-assistant
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env          # then paste your OpenAI key into .env (never commit .env)
```

1. Put your documents in `data/docs/` as described in `data/docs/README.md`.
2. Build an index (the first run downloads the embedding model):

```powershell
python app/ingest.py clause          # or: fixed | recursive | sentence
```

3. Ask questions:

```powershell
python -m app.main
```

Each answer prints the sources, the search and answer scores, the retries used, and a step-by-step trace.

## Experiments for the report

```powershell
python tests/test_metrics.py                                   # offline unit tests (no key needed)
python experiments/run_experiments.py chunking                 # compare 4 chunking strategies
python experiments/run_experiments.py embeddings               # old model vs new model
python app/ingest.py <best strategy>                           # rebuild the final index
python experiments/run_eval.py                                 # full agent on the test set
```

Results are written to `results/` as `.md` and `.json`: paste them into `PROJECT_REPORT.md`.
After the chunking comparison, set `chunking.strategy` in `config.yaml` to the winner before
running the embedding comparison and the end-to-end evaluation.

## Project structure

```
app/
  ingest.py              load PDF/MD/TXT -> chunk -> embed -> FAISS      (python app/ingest.py <strategy>)
  chunking_strategies.py fixed, recursive, sentence, clause (procurement specific)
  evaluation.py          search + answer metrics, LLM judges, thresholds
  graph.py               LangGraph state (GraphState)
  agent.py               nodes, retry logic, graph                       (ProcurementAgent)
  main.py                interactive CLI                                 (python -m app.main)
  utils.py               paths (resolved from the project root), config, embeddings factory
experiments/
  run_experiments.py     chunking + embedding comparisons (offline, no OpenAI calls)
  run_eval.py            end-to-end evaluation on the test set
tests/test_metrics.py    unit tests for the metrics
data/docs/               knowledge base (manuals / handbooks / tenders)
evaluation_questions.json   13 questions (2 unanswerable), see below
config.yaml              all settings and thresholds
PROJECT_REPORT.md        final report (fill in from results/)
```

## Test set

`evaluation_questions.json` has 13 questions: 5 on the procurement Manual, 2 on GeM seller
documents, 4 on your tenders and 2 that cannot be answered from the knowledge base.

* **Q08-Q11 are placeholders** (they start with `TODO`). Replace the question and the reference
  answer with real ones from your tender documents, and adjust `evidence_keywords`.
  The scripts skip questions that still start with `TODO`.
* **Q01-Q03 must be checked against your copy of the Manual.** They were written from Department
  of Expenditure office memoranda that the Manual incorporates; confirm the wording before submitting.
* The runner reports any question that has no ground-truth chunk in your index, which tells you when
  an expected answer or keyword does not match your documents.

## Limitations

* The agent answers from the documents you load. Later amendments (for example DoE office memoranda
  issued after the Manual) are not reflected unless you add them.
* Online scores come from an LLM judge, so they are noisy and each query costs roughly 4-8 LLM calls.
* Scanned PDFs without a text layer produce no chunks; run OCR first.
* Tables in PDFs can be flattened by text extraction, which hurts retrieval of amounts in tables.
* This is information from documents, not legal advice.
