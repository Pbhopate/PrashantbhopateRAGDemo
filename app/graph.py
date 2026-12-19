"""
LangGraph state for the Procurement Assistant.

Workflow (see agent.py):

  retrieve -> evaluate_search -+-> [passed]            -> generate -> evaluate_answer -+-> [passed] -> finalize -> END
                               |                                         ^            |
                               +-> [failed, retries]  -> adjust_retrieval |            +-> [failed, retries] -> adjust_generation
                               |        (back to retrieve)                |                                          (back to generate)
                               +-> [failed, no relevant chunk] -> no_answer -> END
"""
import operator
from typing import Annotated, List, TypedDict

try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document


class GraphState(TypedDict):
    # input
    question: str

    # retrieval + search evaluation
    search_query: str            # the query sent to the vector store (may be rewritten on retry)
    top_k: int                   # chunks used for generation (may be increased on retry)
    pool: List[Document]         # ranked candidate chunks from the latest retrieval
    search_metrics: dict         # precision / recall / f1 / mrr / map / ndcg of the latest attempt
    search_passed: bool
    search_attempts: int         # number of search RETRIES used so far
    best_search: dict            # best attempt so far: {score, pool, labels, metrics, query, top_k}

    # generation + answer evaluation
    context: List[Document]      # judged-relevant chunks given to the LLM
    answer: str
    answer_scores: dict          # grounding %, TP %, FP %, relevance
    answer_passed: bool
    answer_attempts: int         # number of answer RETRIES used so far
    generation_mode: str         # normal | strict | extractive
    feedback: str                # unsupported claims fed back into the retry prompt

    # output
    sources: List[dict]
    status: str                  # passed | refused | low_confidence | no_answer
    logs: Annotated[List[str], operator.add]
