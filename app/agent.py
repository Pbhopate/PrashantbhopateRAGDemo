"""
Procurement & Tender Assistant: a RAG agent with search evaluation, answer evaluation
and retry logic, built as a LangGraph state machine.
"""
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from app.evaluation import (REFUSAL_TEXT, answer_passed, extract_citations, is_refusal,
                            judge_answer, judge_chunk_relevance, search_metrics, search_passed)
from app.graph import GraphState
from app.utils import get_embeddings, load_config, vectorstore_path

load_dotenv()

ANSWER_SYSTEM = """You are a Public Procurement and Tender Assistant. You help bidders, sellers and \
procurement officers understand government procurement rules, GeM (Government e-Marketplace) seller \
procedures and the terms of specific tender documents.

Answer the user's question using ONLY the numbered context passages below.

RULES:
1. Every factual statement must end with the number(s) of the passage(s) it comes from, like [1] or [2][3].
2. Quote numbers, percentages, amounts, dates, time periods and clause numbers exactly as written. \
Never round, convert or guess them.
3. If the passages do not contain the answer, reply with exactly: "{refusal}"
4. If a tender document and a general manual both address the point, state the tender's own term first, \
then the general rule, and say which document each comes from.
5. For eligibility, deposits, deadlines and evaluation questions, use short bullet points, one requirement per bullet.
6. This is information from the provided documents, not legal advice. Do not invent rules that are not in the passages.
{mode_instructions}

Context passages:
{context}"""

STRICT_MODE = (
    "\nSTRICT MODE: Your previous answer contained statements the passages do not support. Write a shorter "
    "answer that includes ONLY statements directly supported by the passages, each followed by its passage "
    "number. Remove anything you cannot support.{feedback}"
)
EXTRACTIVE_MODE = (
    "\nEXTRACTIVE MODE: Answer using wording copied as closely as possible from the passages. Do not infer, "
    "combine or paraphrase facts. Put the passage number after every sentence.{feedback}"
)

REWRITE_PROMPT = (
    "Rewrite the question below as a search query for a vector search over government procurement documents "
    "(procurement manual, GeM seller documents, tender documents). Expand abbreviations and add likely "
    "synonyms or clause wording, for example: EMD -> earnest money deposit / bid security / bid securing "
    "declaration; L1 -> lowest evaluated bid; PBG -> performance bank guarantee / performance security; "
    "MSE -> micro and small enterprises. Keep it under 40 words. Return ONLY the query.\n\nQuestion: {question}"
)


class ProcurementAgent:
    def __init__(self, config_path: str = None, strategy: str = None, model_name: str = None):
        self.config = load_config(config_path)
        self.strategy = strategy or self.config["chunking"]["strategy"]
        self.model_name = model_name or self.config["embeddings"]["model_name"]
        self.store_path = vectorstore_path(self.config, self.model_name, self.strategy)

        if not (self.store_path / "index.faiss").exists():
            raise FileNotFoundError(
                f"No vector index found at {self.store_path}.\n"
                f"Run: python app/ingest.py {self.strategy}"
                + (f" --model {model_name}" if model_name else "")
            )

        self.embeddings = get_embeddings(self.model_name, self.config["embeddings"].get("normalize", True))
        self.vectorstore = FAISS.load_local(
            str(self.store_path), self.embeddings,
            allow_dangerous_deserialization=True,   # safe: we only load an index we built ourselves
        )

        llm_cfg = self.config["llm"]
        self.llm = ChatOpenAI(model=llm_cfg["model"], temperature=llm_cfg["temperature"])
        self.judge_llm = ChatOpenAI(model=llm_cfg["model"], temperature=0)

        ev = self.config["evaluation"]
        self.search_thr = ev["search_thresholds"]
        self.answer_thr = ev["answer_thresholds"]
        self.max_search_retries = ev["retry"]["max_search_retries"]
        self.max_answer_retries = ev["retry"]["max_answer_retries"]
        self.search_changes = ev["retry"]["search_retry_changes"]
        self.top_k_increment = ev["retry"]["top_k_increment"]
        self.top_k = self.config["retrieval"]["top_k"]
        self.pool_size = self.config["retrieval"]["pool_size"]

        self.prompt = ChatPromptTemplate.from_messages([("system", ANSWER_SYSTEM), ("human", "{question}")])
        self.graph = self.build_graph()

    # ------------------------------------------------------------------
    # Node 1: retrieve
    # ------------------------------------------------------------------
    def retrieve_node(self, state: GraphState) -> dict:
        pool_size = max(self.pool_size, state["top_k"] + 3)
        pool = self.vectorstore.similarity_search(state["search_query"], k=pool_size)
        return {
            "pool": pool,
            "logs": [f"[retrieve] query='{state['search_query'][:70]}' top_k={state['top_k']} candidates={len(pool)}"],
        }

    # ------------------------------------------------------------------
    # Node 2: evaluate_search  (Precision, Recall, F1, MRR, MAP, NDCG)
    # ------------------------------------------------------------------
    def evaluate_search_node(self, state: GraphState) -> dict:
        pool, k = state["pool"], min(state["top_k"], len(state["pool"]))
        labels = judge_chunk_relevance(self.judge_llm, state["question"], [d.page_content for d in pool])

        if labels is None:   # judge failed: do not block the pipeline
            labels = [1] * len(pool)
            metrics = {"precision": None, "recall": None, "f1": None, "mrr": None, "map": None, "ndcg": None}
            passed, score = True, 0.0
            log = "[evaluate_search] judge unavailable -> skipping search gate"
        else:
            total_relevant = sum(labels)
            metrics = search_metrics(labels, total_relevant, k)
            passed = search_passed(metrics, self.search_thr, total_relevant)
            score = (metrics["precision"] + metrics["mrr"] + metrics["ndcg"]) if total_relevant else -0.5
            log = (f"[evaluate_search] P@{k}={metrics['precision']} R@{k}={metrics['recall']} F1={metrics['f1']} "
                   f"MRR={metrics['mrr']} MAP={metrics['map']} NDCG={metrics['ndcg']} "
                   f"relevant_in_pool={total_relevant}/{len(pool)} -> {'PASS' if passed else 'FAIL'}")

        best = state.get("best_search") or {}
        if not best or score > best["score"]:
            best = {"score": score, "pool": pool, "labels": labels, "metrics": metrics,
                    "query": state["search_query"], "top_k": state["top_k"]}
        return {"search_metrics": metrics, "search_passed": passed, "best_search": best, "logs": [log]}

    def route_after_search(self, state: GraphState) -> str:
        if state["search_passed"]:
            return "generate"
        if state["search_attempts"] < self.max_search_retries:
            return "retry_search"
        if sum(state["best_search"]["labels"]) == 0:
            return "no_answer"        # nothing relevant found even after retrying
        return "generate"             # generate from the best attempt we have

    # ------------------------------------------------------------------
    # Node 3: adjust_retrieval  (exactly ONE change per retry)
    # ------------------------------------------------------------------
    def adjust_retrieval_node(self, state: GraphState) -> dict:
        attempt = state["search_attempts"]
        change = self.search_changes[attempt % len(self.search_changes)]
        query, top_k = state["search_query"], state["top_k"]

        if change == "rewrite_query":
            query = self.llm.invoke(REWRITE_PROMPT.format(question=state["question"])).content.strip().strip('"')
        elif change == "increase_top_k":
            top_k += self.top_k_increment

        return {
            "search_query": query, "top_k": top_k, "search_attempts": attempt + 1,
            "logs": [f"[adjust_retrieval] retry {attempt + 1}/{self.max_search_retries}: change={change}"],
        }

    # ------------------------------------------------------------------
    # Node 4: generate
    # ------------------------------------------------------------------
    @staticmethod
    def _format_context(docs) -> str:
        return "\n\n".join(
            f"[{i}] Source: {d.metadata.get('source', 'Unknown')} | Type: {d.metadata.get('doc_type', '-')} "
            f"| Page: {d.metadata.get('page', 'N/A')}\n{d.page_content}"
            for i, d in enumerate(docs, start=1)
        )

    def generate_node(self, state: GraphState) -> dict:
        best = state["best_search"]
        relevant = [d for d, label in zip(best["pool"], best["labels"]) if label][: best["top_k"]]

        feedback = f"\n{state['feedback']}" if state.get("feedback") else ""
        mode = state.get("generation_mode", "normal")
        mode_text = {"strict": STRICT_MODE.format(feedback=feedback),
                     "extractive": EXTRACTIVE_MODE.format(feedback=feedback)}.get(mode, "")

        chain = self.prompt | self.llm
        response = chain.invoke({
            "context": self._format_context(relevant),
            "question": state["question"],
            "refusal": REFUSAL_TEXT,
            "mode_instructions": mode_text,
        })
        return {"context": relevant, "answer": response.content,
                "logs": [f"[generate] mode={mode} chunks_used={len(relevant)}"]}

    # ------------------------------------------------------------------
    # Node 5: evaluate_answer  (Grounding %, TP %, FP %, Relevance)
    # ------------------------------------------------------------------
    def evaluate_answer_node(self, state: GraphState) -> dict:
        answer = state["answer"]
        if is_refusal(answer):
            return {"answer_scores": {"refusal": True}, "answer_passed": True, "feedback": "",
                    "logs": ["[evaluate_answer] answer is a refusal (not found in documents) -> accepted"]}

        cited = extract_citations(answer)
        scores = judge_answer(self.judge_llm, state["question"], answer,
                              [d.page_content for d in state["context"]], cited)
        if scores is None:
            return {"answer_scores": {"judge_failed": True}, "answer_passed": True, "feedback": "",
                    "logs": ["[evaluate_answer] judge unavailable -> skipping answer gate"]}

        passed = answer_passed(scores, self.answer_thr)
        feedback = ""
        if not passed:
            parts = []
            if scores["unsupported_claims"]:
                parts.append("These statements are NOT supported by the passages, remove or correct them: "
                             + " | ".join(scores["unsupported_claims"]))
            if not cited:
                parts.append("You did not cite any passage numbers. Cite [n] after every statement.")
            feedback = " ".join(parts)
        return {
            "answer_scores": scores, "answer_passed": passed, "feedback": feedback,
            "logs": [f"[evaluate_answer] grounding={scores['grounding_pct']}% TP={scores['tp_pct']}% "
                     f"FP={scores['fp_pct']}% relevance={scores['relevance']} -> {'PASS' if passed else 'FAIL'}"],
        }

    def route_after_answer(self, state: GraphState) -> str:
        """Decision node: accept the answer, or retry generation (bounded)."""
        if state["answer_passed"] or state["answer_attempts"] >= self.max_answer_retries:
            return "finalize"
        return "retry_answer"

    # ------------------------------------------------------------------
    # Node 6: adjust_generation  (exactly ONE change per retry)
    # ------------------------------------------------------------------
    def adjust_generation_node(self, state: GraphState) -> dict:
        attempt = state["answer_attempts"]
        mode = "strict" if attempt == 0 else "extractive"
        return {"generation_mode": mode, "answer_attempts": attempt + 1,
                "logs": [f"[adjust_generation] retry {attempt + 1}/{self.max_answer_retries}: mode -> {mode}"]}

    # ------------------------------------------------------------------
    # Final nodes
    # ------------------------------------------------------------------
    def finalize_node(self, state: GraphState) -> dict:
        answer = state["answer"]
        cited = set(extract_citations(answer))
        sources = [{"id": i, "source": d.metadata.get("source", "Unknown"),
                    "doc_type": d.metadata.get("doc_type", "-"), "page": d.metadata.get("page", "N/A"),
                    "cited": i in cited}
                   for i, d in enumerate(state["context"], start=1)]
        if cited:
            sources = [s for s in sources if s["cited"]]

        if is_refusal(answer):
            status, sources = "refused", []
        elif state["answer_passed"]:
            status = "passed"
        else:
            status = "low_confidence"
        return {"sources": sources, "status": status, "logs": [f"[finalize] status={status}"]}

    def no_answer_node(self, state: GraphState) -> dict:
        return {"answer": REFUSAL_TEXT, "context": [], "sources": [], "status": "no_answer",
                "answer_scores": {}, "logs": ["[no_answer] no relevant chunk found after retries -> refusing"]}

    # ------------------------------------------------------------------
    # Graph
    # ------------------------------------------------------------------
    def build_graph(self):
        wf = StateGraph(GraphState)
        wf.add_node("retrieve", self.retrieve_node)
        wf.add_node("evaluate_search", self.evaluate_search_node)
        wf.add_node("adjust_retrieval", self.adjust_retrieval_node)
        wf.add_node("generate", self.generate_node)
        wf.add_node("evaluate_answer", self.evaluate_answer_node)
        wf.add_node("adjust_generation", self.adjust_generation_node)
        wf.add_node("finalize", self.finalize_node)
        wf.add_node("no_answer", self.no_answer_node)

        wf.set_entry_point("retrieve")
        wf.add_edge("retrieve", "evaluate_search")
        wf.add_conditional_edges("evaluate_search", self.route_after_search, {
            "generate": "generate", "retry_search": "adjust_retrieval", "no_answer": "no_answer"})
        wf.add_edge("adjust_retrieval", "retrieve")
        wf.add_edge("generate", "evaluate_answer")
        wf.add_conditional_edges("evaluate_answer", self.route_after_answer, {
            "finalize": "finalize", "retry_answer": "adjust_generation"})
        wf.add_edge("adjust_generation", "generate")
        wf.add_edge("finalize", END)
        wf.add_edge("no_answer", END)
        return wf.compile()

    def query(self, question: str) -> dict:
        state = self.graph.invoke({
            "question": question, "search_query": question, "top_k": self.top_k,
            "pool": [], "search_metrics": {}, "search_passed": False, "search_attempts": 0, "best_search": {},
            "context": [], "answer": "", "answer_scores": {}, "answer_passed": False, "answer_attempts": 0,
            "generation_mode": "normal", "feedback": "", "sources": [], "status": "", "logs": [],
        }, config={"recursion_limit": 40})

        best = state["best_search"]
        retrieved = [{"source": d.metadata.get("source"), "doc_type": d.metadata.get("doc_type"),
                      "page": d.metadata.get("page"), "text": d.page_content}
                     for d in best["pool"][: best["top_k"]]]
        return {
            "question": question,
            "answer": state["answer"],
            "sources": state["sources"],
            "status": state["status"],
            "search_metrics": best["metrics"],
            "answer_scores": state["answer_scores"],
            "search_retries": state["search_attempts"],
            "answer_retries": state["answer_attempts"],
            "final_query": best["query"],
            "top_k_used": best["top_k"],
            "retrieved": retrieved,
            "logs": state["logs"],
        }
