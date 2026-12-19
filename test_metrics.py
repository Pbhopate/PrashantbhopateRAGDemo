"""Offline unit tests for the evaluation metrics (no API key, no models needed).
Run:  python tests/test_metrics.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation import (average_precision, chunk_is_relevant, extract_citations, f1_score, fuzzy_score,
                            is_refusal, ndcg_at_k, parse_json, precision_at_k, recall_at_k, reciprocal_rank,
                            rouge_l, rouge_n, search_metrics, strip_citations, REFUSAL_TEXT)


def close(a, b, tol=1e-3):
    return abs(a - b) < tol


def test_ranking_metrics():
    rels = [0, 1, 0, 1]                       # relevant at ranks 2 and 4
    assert precision_at_k(rels, 4) == 0.5
    assert recall_at_k(rels, 2, 4) == 1.0     # both relevant chunks found
    assert recall_at_k(rels, 4, 4) == 0.5     # 4 relevant exist, normalised by min(4, 4)
    assert reciprocal_rank(rels, 4) == 0.5    # first relevant at rank 2
    assert close(average_precision(rels, 2, 4), (1 / 2 + 2 / 4) / 2)
    ideal = 1 + 1 / math.log2(3)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    assert close(ndcg_at_k(rels, 2, 4), dcg / ideal)
    assert close(f1_score(0.5, 1.0), 2 / 3)
    perfect = search_metrics([1, 1, 0, 0], 2, 4)
    assert perfect["mrr"] == 1.0 and perfect["recall"] == 1.0 and perfect["ndcg"] == 1.0
    none = search_metrics([0, 0, 0], 0, 3)
    assert all(v == 0.0 for v in none.values())


def test_rouge_and_fuzzy():
    assert rouge_n("the cat sat", "the cat sat", 1) == 1.0
    assert rouge_n("the cat sat", "the cat sat", 2) == 1.0
    assert rouge_n("a b c", "x y z", 1) == 0.0
    assert close(rouge_n("a b c d", "a b x d", 1), 0.75)
    assert close(rouge_l("a b c d", "a x c d"), 0.75)
    assert fuzzy_score("performance security is 3 percent", "Performance Security is 3 percent.") > 95
    assert fuzzy_score("alpha", "zzzzzz") < 40


def test_text_helpers():
    assert extract_citations("Fee is 3% [1]. Also [2, 3] and [1][4].") == [1, 2, 3, 4]
    assert strip_citations("Fee is 3% [1]. Also [2, 3].") == "Fee is 3%. Also."
    assert is_refusal(REFUSAL_TEXT) and is_refusal('"' + REFUSAL_TEXT.upper() + '"')
    assert not is_refusal("The deposit is 3% [1].")
    assert parse_json('```json\n{"a": [1, 0]}\n```') == {"a": [1, 0]}
    assert parse_json('Sure! {"a": 1} hope that helps') == {"a": 1}
    assert parse_json("no json here") is None


def test_ground_truth():
    item = {"relevant_doc_types": ["manuals"], "evidence_keywords": ["performance security"]}
    assert chunk_is_relevant("The Performance Security is 3%.", "m.pdf", "manuals", item)
    assert not chunk_is_relevant("The Performance Security is 3%.", "t.pdf", "tenders", item)
    assert not chunk_is_relevant("Nothing relevant", "m.pdf", "manuals", item)
    gem = {"evidence_keywords": ["august 2016"]}
    assert chunk_is_relevant("launched on 9 th August, 2016 as", "g.pdf", "handbooks", gem)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All metric tests passed.")
