"""
Interactive CLI for the Public Procurement & Tender Assistant.

Run from the project root:   python -m app.main
Optional:                    python -m app.main --strategy recursive --model sentence-transformers/all-MiniLM-L6-v2
"""
import argparse
import sys

from colorama import Fore, Style, init

from app.agent import ProcurementAgent

init(autoreset=True)


def print_banner():
    print(f"{Fore.CYAN}{'=' * 62}\nPUBLIC PROCUREMENT & TENDER ASSISTANT\n{'=' * 62}{Style.RESET_ALL}\n")
    print(f"{Fore.YELLOW}Ask about procurement rules, GeM seller procedures or your tender documents.")
    print(f"Type 'exit' or 'quit' to stop.{Style.RESET_ALL}\n")


def format_sources(sources) -> str:
    grouped = {}
    for s in sources:
        grouped.setdefault((s["source"], s["doc_type"]), set()).add(s["page"])
    return "\n".join(f"  {name} [{doc_type}] (pages: {', '.join(map(str, sorted(pages, key=str)))})"
                     for (name, doc_type), pages in grouped.items())


def print_evaluation(result: dict):
    sm, am = result["search_metrics"], result["answer_scores"]
    print(f"{Fore.CYAN}Evaluation{Style.RESET_ALL}")
    if sm and sm.get("precision") is not None:
        print(f"  Search : P={sm['precision']}  R={sm['recall']}  F1={sm['f1']}  "
              f"MRR={sm['mrr']}  MAP={sm['map']}  NDCG={sm['ndcg']}")
    if am and "grounding_pct" in am:
        print(f"  Answer : Grounding={am['grounding_pct']}%  TP={am['tp_pct']}%  "
              f"FP={am['fp_pct']}%  Relevance={am['relevance']}")
    elif am.get("refusal"):
        print("  Answer : refusal (not found in the documents)")
    print(f"  Retries: search={result['search_retries']}  answer={result['answer_retries']}  "
          f"status={result['status']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    print_banner()
    print(f"{Fore.YELLOW}Loading agent...{Style.RESET_ALL}")
    try:
        agent = ProcurementAgent(strategy=args.strategy, model_name=args.model)
    except Exception as e:
        print(f"{Fore.RED}Error initializing agent: {e}{Style.RESET_ALL}")
        sys.exit(1)
    print(f"{Fore.GREEN}Agent ready (index: {agent.store_path.name}){Style.RESET_ALL}\n")

    while True:
        print(f"{Fore.CYAN}{'-' * 62}{Style.RESET_ALL}")
        question = input(f"{Fore.GREEN}Your question: {Style.RESET_ALL}").strip()
        if question.lower() in ("exit", "quit", "q"):
            print(f"\n{Fore.CYAN}Goodbye!{Style.RESET_ALL}\n")
            break
        if not question:
            continue

        print(f"\n{Fore.YELLOW}Retrieving, evaluating and answering...{Style.RESET_ALL}\n")
        try:
            result = agent.query(question)
        except Exception as e:
            print(f"{Fore.RED}Error: {e}{Style.RESET_ALL}\n")
            continue

        print(f"{Fore.CYAN}Answer:{Style.RESET_ALL}\n{result['answer']}\n")
        if result["status"] == "low_confidence":
            print(f"{Fore.RED}Low confidence: the answer did not meet the quality thresholds "
                  f"after retries. Please verify it in the source documents.{Style.RESET_ALL}\n")
        if result["sources"]:
            print(f"{Fore.CYAN}Sources:{Style.RESET_ALL}\n{Fore.YELLOW}{format_sources(result['sources'])}{Style.RESET_ALL}\n")
        print_evaluation(result)
        print(f"\n{Fore.CYAN}Trace:{Style.RESET_ALL}")
        for line in result["logs"]:
            print(f"  {line}")
        print()


if __name__ == "__main__":
    main()
