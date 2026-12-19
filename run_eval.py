"""
End-to-end evaluation of the full LangGraph agent on the test set.

    python experiments/run_eval.py              # all questions
    python experiments/run_eval.py --limit 3    # quick smoke test

For each question it records:
  * SEARCH metrics (offline ground truth): Precision, Recall, F1, MRR, MAP, NDCG
  * ANSWER metrics: ROUGE-1/2/L and Fuzzy vs the reference answer,
                    plus Grounding %, TP %, FP %, Relevance from the in-graph LLM judge
  * retries used and final status; for unanswerable questions, whether the agent refused

Writes results/e2e_results.(md|json).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from colorama import Fore, Style, init

from app.evaluation import (chunk_is_relevant, fuzzy_score, is_todo, mean_metrics, rouge_scores,
                            search_metrics, strip_citations)
from app.utils import load_config, md_table, resolve_path

init(autoreset=True)


def evaluate_question(agent, all_chunks, q: dict) -> dict:
    result = agent.query(q["question"])
    row = {"id": q["id"], "answerable": q.get("answerable", True), "status": result["status"],
           "search_retries": result["search_retries"], "answer_retries": result["answer_retries"],
           "answer": result["answer"]}

    if not row["answerable"]:
        row["correctly_refused"] = result["status"] in ("refused", "no_answer")
        return row

    k = result["top_k_used"]
    total_relevant = sum(chunk_is_relevant(c.page_content, c.metadata["source"], c.metadata["doc_type"], q)
                         for c in all_chunks)
    if total_relevant:
        rels = [1 if chunk_is_relevant(r["text"], r["source"], r["doc_type"], q) else 0
                for r in result["retrieved"][:k]]
        row["search"] = search_metrics(rels, total_relevant, k)
    else:
        row["search_note"] = "no ground-truth chunk in index (check evidence_keywords / documents)"

    if not is_todo(q.get("expected_answer", "")) and result["status"] not in ("refused", "no_answer"):
        clean = strip_citations(result["answer"])
        row["reference"] = {**rouge_scores(q["expected_answer"], clean),
                            "fuzzy": fuzzy_score(q["expected_answer"], clean)}
    scores = result["answer_scores"]
    if "grounding_pct" in scores:
        row["judge"] = {k_: scores[k_] for k_ in ("grounding_pct", "tp_pct", "fp_pct", "relevance")}
    return row


def summarize(rows):
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary = {
        "questions": len(rows), "answerable": len(answerable), "unanswerable": len(unanswerable),
        "search": mean_metrics([r["search"] for r in answerable if "search" in r]),
        "reference": mean_metrics([r["reference"] for r in answerable if "reference" in r]),
        "judge": mean_metrics([r["judge"] for r in answerable if "judge" in r]),
        "avg_search_retries": round(sum(r["search_retries"] for r in rows) / max(1, len(rows)), 2),
        "avg_answer_retries": round(sum(r["answer_retries"] for r in rows) / max(1, len(rows)), 2),
        "passed": sum(r["status"] == "passed" for r in answerable),
        "low_confidence": sum(r["status"] == "low_confidence" for r in answerable),
        "correct_refusals": sum(r.get("correctly_refused", False) for r in unanswerable),
    }
    return summary


def to_markdown(rows, summary, config) -> str:
    thr = config["evaluation"]
    md = "# End-to-end evaluation\n\n"
    md += (f"Thresholds: search MRR >= {thr['search_thresholds']['mrr_min']}, precision >= "
           f"{thr['search_thresholds']['precision_min']}; answer grounding >= {thr['answer_thresholds']['grounding_min']}%, "
           f"FP <= {thr['answer_thresholds']['fp_max']}%, relevance = {thr['answer_thresholds']['relevance_min']}. "
           f"Max retries: search {thr['retry']['max_search_retries']}, answer {thr['retry']['max_answer_retries']}.\n\n")

    md += "## Summary\n\n"
    s = summary
    md += md_table(["Group", "Metric", "Mean"],
                   [["Search (ground truth)", k, v] for k, v in s["search"].items()] +
                   [["Answer vs reference", k, v] for k, v in s["reference"].items()] +
                   [["Answer judge", k, v] for k, v in s["judge"].items()])
    md += (f"\n\n- Answerable questions: {s['answerable']} (passed: {s['passed']}, "
           f"low confidence: {s['low_confidence']})\n"
           f"- Unanswerable questions correctly refused: {s['correct_refusals']}/{s['unanswerable']}\n"
           f"- Average retries per question: search {s['avg_search_retries']}, answer {s['avg_answer_retries']}\n\n")

    md += "## Per question\n\n"
    table = []
    for r in rows:
        se, rf, ju = r.get("search", {}), r.get("reference", {}), r.get("judge", {})
        table.append([r["id"], r["status"], f"{r['search_retries']}/{r['answer_retries']}",
                      se.get("mrr", "-"), se.get("precision", "-"), se.get("ndcg", "-"),
                      rf.get("rouge1", "-"), rf.get("rougeL", "-"), rf.get("fuzzy", "-"),
                      ju.get("grounding_pct", "-"), ju.get("fp_pct", "-"),
                      r.get("correctly_refused", "-") if not r["answerable"] else "-"])
    md += md_table(["ID", "Status", "Retries (s/a)", "MRR", "P", "NDCG", "ROUGE-1", "ROUGE-L", "Fuzzy",
                    "Grounding %", "FP %", "Refused OK"], table)
    return md


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--strategy", default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    from app.agent import ProcurementAgent

    config = load_config()
    questions = json.loads(resolve_path(config["paths"]["eval_questions"]).read_text(encoding="utf-8"))["questions"]
    skipped = [q["id"] for q in questions if is_todo(q["question"])]
    if skipped:
        print(f"{Fore.YELLOW}Skipping placeholder questions {', '.join(skipped)} (they still start with TODO). "
              f"Fill them in from your tender documents in evaluation_questions.json.{Style.RESET_ALL}\n")
    questions = [q for q in questions if not is_todo(q["question"])]
    if args.limit:
        questions = questions[:args.limit]

    agent = ProcurementAgent(strategy=args.strategy, model_name=args.model)
    all_chunks = list(agent.vectorstore.docstore._dict.values())

    rows = []
    for i, q in enumerate(questions, start=1):
        print(f"{Fore.CYAN}[{i}/{len(questions)}] {q['id']}: {q['question']}{Style.RESET_ALL}")
        row = evaluate_question(agent, all_chunks, q)
        print(f"   status={row['status']}  retries(search/answer)={row['search_retries']}/{row['answer_retries']}")
        rows.append(row)

    summary = summarize(rows)
    md = to_markdown(rows, summary, config)
    out = resolve_path(config["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "e2e_results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    (out / "e2e_results.md").write_text(md + "\n", encoding="utf-8")
    print(f"\n{md}\n{Fore.GREEN}Saved results/e2e_results.md and .json{Style.RESET_ALL}")


if __name__ == "__main__":
    main()
