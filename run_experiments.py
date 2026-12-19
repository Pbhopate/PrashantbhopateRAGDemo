"""
Retrieval experiments for the report: chunking-strategy comparison and embedding-model comparison.
Retrieval is scored OFFLINE against the ground truth in evaluation_questions.json (no OpenAI calls).

    python experiments/run_experiments.py chunking
    python experiments/run_experiments.py embeddings
    python experiments/run_experiments.py all
    python experiments/run_experiments.py chunking --strategies recursive clause

Writes results/chunking_comparison.(md|json) and results/embedding_comparison.(md|json).
Building each index embeds every chunk on the CPU, so expect a few minutes per configuration.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from colorama import Fore, Style, init
from langchain_community.vectorstores import FAISS

from app.chunking_strategies import STRATEGIES
from app.evaluation import chunk_is_relevant, is_todo, mean_metrics, search_metrics
from app.ingest import chunk_documents, chunk_stats, load_documents
from app.utils import get_embeddings, load_config, md_table, resolve_path

init(autoreset=True)
METRIC_KEYS = ["precision", "recall", "f1", "mrr", "map", "ndcg"]


def load_questions(config):
    path = resolve_path(config["paths"]["eval_questions"])
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def evaluate_index(vectorstore, chunks, questions, k):
    """Score retrieval for every answerable question that has ground-truth chunks."""
    rows, details, no_ground_truth = [], [], []
    for q in questions:
        if not q.get("answerable", True) or is_todo(q["question"]):
            continue                      # unanswerable, or a placeholder you have not filled in yet
        relevant_flags = [chunk_is_relevant(c.page_content, c.metadata["source"], c.metadata["doc_type"], q)
                          for c in chunks]
        total_relevant = sum(relevant_flags)
        if total_relevant == 0:
            no_ground_truth.append(q["id"])
            continue
        ranked = vectorstore.similarity_search(q["question"], k=k)
        rels = [1 if chunk_is_relevant(d.page_content, d.metadata["source"], d.metadata["doc_type"], q) else 0
                for d in ranked]
        metrics = search_metrics(rels, total_relevant, k)
        rows.append(metrics)
        details.append({"id": q["id"], "question": q["question"], **metrics})
    return mean_metrics(rows), details, no_ground_truth


def build_index(documents, strategy, model_name, config):
    size, overlap = config["chunking"]["chunk_size"], config["chunking"]["chunk_overlap"]
    chunks = chunk_documents(documents, strategy, size, overlap)
    embeddings = get_embeddings(model_name, config["embeddings"].get("normalize", True))
    start = time.time()
    store = FAISS.from_documents(chunks, embeddings)
    return store, chunks, round(time.time() - start, 1), len(embeddings.embed_query("dimension probe"))


def run_chunking(documents, questions, config, strategies):
    k, model = config["retrieval"]["top_k"], config["embeddings"]["model_name"]
    results, warnings = [], set()
    for strategy in strategies:
        print(f"{Fore.CYAN}[chunking] {strategy} (embedding model: {model}){Style.RESET_ALL}")
        store, chunks, seconds, _ = build_index(documents, strategy, model, config)
        avg, details, missing = evaluate_index(store, chunks, questions, k)
        warnings.update(missing)
        results.append({"strategy": strategy, "chunk_size": config["chunking"]["chunk_size"],
                        "chunk_overlap": config["chunking"]["chunk_overlap"], **chunk_stats(chunks),
                        "index_seconds": seconds, "questions_scored": len(details), "metrics": avg, "details": details})
        print(f"   chunks={len(chunks)}  {avg}")

    rows = [[r["strategy"], r["chunk_size"], r["chunk_overlap"], r["num_chunks"], r["avg_chars"],
             *[r["metrics"].get(m, "-") for m in METRIC_KEYS], r["questions_scored"]] for r in results]
    md = f"# Chunking strategy comparison\n\nEmbedding model: `{model}`, retrieval k = {k}\n\n"
    md += md_table(["Strategy", "Chunk size", "Overlap", "# chunks", "Avg chars", "Precision", "Recall", "F1",
                    "MRR", "MAP", "NDCG", "Questions"], rows)
    if warnings:
        md += ("\n\n> No ground-truth chunk found for: " + ", ".join(sorted(warnings)) +
               ". Check `evidence_keywords` / documents in those questions.")
    return results, md


def run_embeddings(documents, questions, config, models):
    k, strategy = config["retrieval"]["top_k"], config["chunking"]["strategy"]
    results, warnings = [], set()
    for model in models:
        print(f"{Fore.CYAN}[embeddings] {model} (chunking: {strategy}){Style.RESET_ALL}")
        store, chunks, seconds, dim = build_index(documents, strategy, model, config)
        avg, details, missing = evaluate_index(store, chunks, questions, k)
        warnings.update(missing)
        results.append({"model": model, "dimension": dim, "strategy": strategy, "num_chunks": len(chunks),
                        "index_seconds": seconds, "metrics": avg, "details": details})
        print(f"   dim={dim}  {avg}")

    rows = [[r["model"], r["dimension"], r["index_seconds"], *[r["metrics"].get(m, "-") for m in METRIC_KEYS]]
            for r in results]
    md = f"# Embedding model comparison\n\nChunking: `{strategy}`, retrieval k = {k}\n\n"
    md += md_table(["Model", "Dim", "Index time (s)", "Precision", "Recall", "F1", "MRR", "MAP", "NDCG"], rows)

    if len(results) >= 2:
        md += "\n\n## Per-question comparison (Precision / MRR)\n\n"
        base = {d["id"]: d for d in results[0]["details"]}
        new = {d["id"]: d for d in results[1]["details"]}
        qrows = []
        for qid in sorted(set(base) & set(new)):
            qrows.append([qid, base[qid]["question"][:70],
                          f"{base[qid]['precision']} / {base[qid]['mrr']}",
                          f"{new[qid]['precision']} / {new[qid]['mrr']}"])
        md += md_table(["ID", "Question", f"{results[0]['model']}", f"{results[1]['model']}"], qrows)
    if warnings:
        md += ("\n\n> No ground-truth chunk found for: " + ", ".join(sorted(warnings)) +
               ". Check `evidence_keywords` / documents in those questions.")
    return results, md


def save(results_dir: Path, name: str, results, md: str):
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{name}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (results_dir / f"{name}.md").write_text(md + "\n", encoding="utf-8")
    print(f"{Fore.GREEN}Saved results/{name}.md and .json{Style.RESET_ALL}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["chunking", "embeddings", "all"])
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    parser.add_argument("--models", nargs="+", default=None,
                        help="default: baseline_model_name then model_name from config.yaml")
    args = parser.parse_args()

    config = load_config()
    questions = load_questions(config)
    print(f"{Fore.CYAN}Loading documents...{Style.RESET_ALL}")
    documents = load_documents(config)
    if not documents:
        sys.exit(1)
    results_dir = resolve_path(config["paths"]["results_dir"])

    if args.what in ("chunking", "all"):
        results, md = run_chunking(documents, questions, config, args.strategies)
        save(results_dir, "chunking_comparison", results, md)
        print(md + "\n")
    if args.what in ("embeddings", "all"):
        models = args.models or [config["embeddings"]["baseline_model_name"], config["embeddings"]["model_name"]]
        results, md = run_embeddings(documents, questions, config, models)
        save(results_dir, "embedding_comparison", results, md)
        print(md + "\n")


if __name__ == "__main__":
    main()
