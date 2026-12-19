"""
Evaluation metrics for the procurement RAG agent (pure Python, no LangChain imports).

SEARCH metrics (ranking-aware):  Precision@k, Recall@k, F1, MRR, MAP, NDCG@k
ANSWER metrics:                  ROUGE-1/2/L, Fuzzy, Grounding %, TP %, FP %, Relevance

Two ways to get relevance labels for the search metrics:
  * ONLINE (inside the LangGraph, no ground truth): an LLM judge labels every retrieved
    chunk 0/1. Recall is measured against the judged candidate pool (pooled recall).
  * OFFLINE (test set): labels come from evaluation_questions.json via chunk_is_relevant().

Recall, MAP and NDCG are normalised by min(#relevant, k), so a perfect top-k scores 1.0
even when more than k relevant chunks exist.
"""
import difflib
import json
import math
import re
from collections import Counter
from typing import Dict, List, Optional

REFUSAL_TEXT = "I could not find this in the provided procurement documents."
_REFUSAL_KEY = "could not find this in the provided procurement documents"


# ----------------------------------------------------------------------------
# Text helpers
# ----------------------------------------------------------------------------

def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def tokenize(text: str) -> List[str]:
    return normalize(text).split()


def is_todo(text: str) -> bool:
    """True for test-set entries the student still has to fill in (start with TODO)."""
    return (text or "").strip().upper().startswith("TODO")


def is_refusal(answer: str) -> bool:
    return _REFUSAL_KEY in normalize(answer)


_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citations(answer: str) -> List[int]:
    ids = set()
    for m in _CITATION.finditer(answer or ""):
        for n in m.group(1).split(","):
            ids.add(int(n))
    return sorted(ids)


def strip_citations(answer: str) -> str:
    return re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", answer or "")


def parse_json(text: str) -> Optional[dict]:
    """Parse JSON from an LLM reply, tolerating ```json fences and extra prose."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        return None


def _truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in ("1", "true", "yes")


# ----------------------------------------------------------------------------
# SEARCH metrics. `rels` = list of 0/1 labels for the ranked results (best first).
# ----------------------------------------------------------------------------

def precision_at_k(rels: List[int], k: int) -> float:
    top = rels[:k]
    return sum(top) / len(top) if top else 0.0


def recall_at_k(rels: List[int], total_relevant: int, k: int) -> float:
    denom = min(total_relevant, k)
    return min(1.0, sum(rels[:k]) / denom) if denom else 0.0


def f1_score(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def reciprocal_rank(rels: List[int], k: int) -> float:
    for i, r in enumerate(rels[:k], start=1):
        if r:
            return 1.0 / i
    return 0.0


def average_precision(rels: List[int], total_relevant: int, k: int) -> float:
    denom = min(total_relevant, k)
    if not denom:
        return 0.0
    hits, score = 0, 0.0
    for i, r in enumerate(rels[:k], start=1):
        if r:
            hits += 1
            score += hits / i
    return score / denom


def ndcg_at_k(rels: List[int], total_relevant: int, k: int) -> float:
    dcg = sum(r / math.log2(i + 1) for i, r in enumerate(rels[:k], start=1))
    ideal = min(total_relevant, k)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, ideal + 1))
    return dcg / idcg if idcg else 0.0


def search_metrics(rels: List[int], total_relevant: int, k: int) -> Dict[str, float]:
    p = precision_at_k(rels, k)
    r = recall_at_k(rels, total_relevant, k)
    return {
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(f1_score(p, r), 3),
        "mrr": round(reciprocal_rank(rels, k), 3),
        "map": round(average_precision(rels, total_relevant, k), 3),
        "ndcg": round(ndcg_at_k(rels, total_relevant, k), 3),
    }


def mean_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    return {key: round(sum(r[key] for r in rows) / len(rows), 3) for key in rows[0]}


# ----------------------------------------------------------------------------
# Offline ground truth (evaluation_questions.json)
# ----------------------------------------------------------------------------

def chunk_is_relevant(text: str, source: str, doc_type: str, item: dict) -> bool:
    """A chunk is relevant to a test question if it comes from an expected document
    (by doc_type and/or file-name part) AND contains an evidence keyword."""
    types = item.get("relevant_doc_types") or []
    docs = item.get("relevant_docs") or []
    keywords = item.get("evidence_keywords") or []
    if types and doc_type not in types:
        return False
    if docs and not any(d.lower() in source.lower() for d in docs):
        return False
    if keywords:
        padded = f" {normalize(text)} "
        return any(f" {normalize(k)} " in padded for k in keywords)
    return True


# ----------------------------------------------------------------------------
# ANSWER metrics (reference based)
# ----------------------------------------------------------------------------

def _ngrams(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def rouge_n(reference: str, hypothesis: str, n: int = 1) -> float:
    ref, hyp = _ngrams(tokenize(reference), n), _ngrams(tokenize(hypothesis), n)
    if not ref or not hyp:
        return 0.0
    overlap = sum((ref & hyp).values())
    if overlap == 0:
        return 0.0
    p, r = overlap / sum(hyp.values()), overlap / sum(ref.values())
    return 2 * p * r / (p + r)


def _lcs_length(a: List[str], b: List[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(reference: str, hypothesis: str) -> float:
    ref, hyp = tokenize(reference), tokenize(hypothesis)
    if not ref or not hyp:
        return 0.0
    lcs = _lcs_length(ref, hyp)
    if lcs == 0:
        return 0.0
    p, r = lcs / len(hyp), lcs / len(ref)
    return 2 * p * r / (p + r)


def rouge_scores(reference: str, hypothesis: str) -> Dict[str, float]:
    return {
        "rouge1": round(rouge_n(reference, hypothesis, 1), 3),
        "rouge2": round(rouge_n(reference, hypothesis, 2), 3),
        "rougeL": round(rouge_l(reference, hypothesis), 3),
    }


def fuzzy_score(reference: str, hypothesis: str) -> float:
    """String similarity 0-100 with typo / word-order tolerance."""
    try:
        from rapidfuzz import fuzz
        return round(float(fuzz.token_set_ratio(normalize(reference), normalize(hypothesis))), 1)
    except ImportError:
        return round(100 * difflib.SequenceMatcher(None, normalize(reference), normalize(hypothesis)).ratio(), 1)


# ----------------------------------------------------------------------------
# LLM judges (reference-free, used inside the LangGraph)
# ----------------------------------------------------------------------------

def judge_chunk_relevance(llm, question: str, chunks: List[str], max_chars: int = 900) -> Optional[List[int]]:
    """Label each retrieved chunk 1 (helps answer the question) or 0. None if the judge fails."""
    numbered = "\n\n".join(f"[{i}] {c[:max_chars]}" for i, c in enumerate(chunks, start=1))
    prompt = (
        "You are a strict relevance judge for a procurement document search system.\n"
        f"Question: {question}\n\n"
        "For each numbered passage decide whether it contains information that directly helps "
        "answer the question (1) or not (0). A passage that only shares keywords but does not "
        "help answer the question is 0.\n\n"
        f"{numbered}\n\n"
        f'Reply ONLY with JSON: {{"relevance": [one 0 or 1 per passage, in order, {len(chunks)} values]}}'
    )
    data = parse_json(llm.invoke(prompt).content)
    rel = data.get("relevance") if data else None
    if not isinstance(rel, list) or len(rel) != len(chunks):
        return None
    return [1 if _truthy(x) else 0 for x in rel]


def judge_answer(llm, question: str, answer: str, chunks: List[str], cited_ids: List[int],
                 max_chars: int = 1200) -> Optional[Dict]:
    """Extract the claims in the answer, check each against the passages, check the cited
    passages, and judge relevance. Returns the answer scores, or None if the judge fails."""
    numbered = "\n\n".join(f"[{i}] {c[:max_chars]}" for i, c in enumerate(chunks, start=1))
    prompt = (
        "You are a strict fact-checker for a procurement assistant.\n\n"
        f"Question: {question}\n\nAnswer to check:\n{answer}\n\n"
        f"Passages the answer was allowed to use:\n{numbered}\n\n"
        "Tasks:\n"
        "1. Split the answer into its individual factual claims. For each claim, say whether the passages "
        "support it (true) or not (false). A claim is supported only if the passages state it or clearly "
        "imply it; numbers, dates and percentages must match exactly.\n"
        f"2. The answer cites passage numbers {cited_ids}. For each cited number, say whether that passage "
        "actually supports the statements it is attached to.\n"
        "3. Say whether the answer directly addresses the question (1) or not (0).\n\n"
        'Reply ONLY with JSON: {"claims": [{"claim": "...", "supported": true}], '
        '"cited_support": {"1": true}, "relevant": 1}'
    )
    data = parse_json(llm.invoke(prompt).content)
    claims = data.get("claims") if data else None
    if not isinstance(claims, list) or not claims:
        return None

    flags = [_truthy(c.get("supported")) if isinstance(c, dict) else False for c in claims]
    tp = 100 * sum(flags) / len(flags)
    cited_support = {str(k): v for k, v in (data.get("cited_support") or {}).items()}
    if cited_ids:
        ok = sum(1 for cid in cited_ids
                 if 1 <= cid <= len(chunks) and _truthy(cited_support.get(str(cid), False)))
        grounding = 100 * ok / len(cited_ids)
    else:
        grounding = 0.0                                   # no citations = not grounded
    unsupported = [c.get("claim", "") for c, ok in zip(claims, flags) if isinstance(c, dict) and not ok]
    return {
        "tp_pct": round(tp, 1),
        "fp_pct": round(100 - tp, 1),
        "grounding_pct": round(grounding, 1),
        "relevance": 1 if _truthy(data.get("relevant")) else 0,
        "num_claims": len(claims),
        "unsupported_claims": unsupported,
    }


# ----------------------------------------------------------------------------
# Threshold decisions
# ----------------------------------------------------------------------------

def search_passed(metrics: Dict[str, float], thresholds: dict, total_relevant: int) -> bool:
    if total_relevant == 0:
        return False
    return metrics["mrr"] >= thresholds["mrr_min"] and metrics["precision"] >= thresholds["precision_min"]


def answer_passed(scores: Dict, thresholds: dict) -> bool:
    return (scores["grounding_pct"] >= thresholds["grounding_min"]
            and scores["fp_pct"] <= thresholds["fp_max"]
            and scores["relevance"] >= thresholds["relevance_min"])
