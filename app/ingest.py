"""
Document ingestion for the Public Procurement & Tender Assistant.

Pipeline:  documents (PDF / MD / TXT)  ->  chunks  ->  embeddings  ->  FAISS index

Usage (run from anywhere; paths are resolved from the project root):
    python app/ingest.py clause
    python app/ingest.py recursive --model sentence-transformers/all-MiniLM-L6-v2

Sub-folders of data/docs become the `doc_type` metadata (manuals / handbooks / tenders).
"""
import argparse
import json
import re
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from colorama import Fore, Style, init
from dotenv import load_dotenv
from pypdf import PdfReader

try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document

from app.chunking_strategies import STRATEGIES, get_splitter
from app.utils import get_embeddings, load_config, resolve_path, vectorstore_path

init(autoreset=True)
load_dotenv()

SUPPORTED = {".pdf", ".md", ".txt"}


def clean_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_documents(config: dict, verbose: bool = True) -> List[Document]:
    """Load every PDF / Markdown / text file under docs_dir (one Document per PDF page)."""
    docs_dir = resolve_path(config["paths"]["docs_dir"])
    files = sorted(
        p for p in docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED and p.name.lower() != "readme.md"
    )
    if not files:
        if verbose:
            print(f"{Fore.RED}No documents found in {docs_dir}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}Add files to data/docs/manuals, data/docs/handbooks and "
                  f"data/docs/tenders (see data/docs/README.md){Style.RESET_ALL}")
        return []

    documents: List[Document] = []
    for path in files:
        rel = path.relative_to(docs_dir)
        doc_type = rel.parts[0] if len(rel.parts) > 1 else "general"
        pages_loaded = 0
        try:
            if path.suffix.lower() == ".pdf":
                reader = PdfReader(str(path))
                total = len(reader.pages)
                for page_num, page in enumerate(reader.pages, start=1):
                    text = clean_text(page.extract_text() or "")
                    if text:
                        documents.append(Document(
                            page_content=text,
                            metadata={"source": path.name, "doc_type": doc_type,
                                      "page": page_num, "total_pages": total},
                        ))
                        pages_loaded += 1
                if pages_loaded == 0 and verbose:
                    print(f"{Fore.RED}  {path.name}: no extractable text (scanned PDF?){Style.RESET_ALL}")
            else:
                text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
                if text:
                    documents.append(Document(
                        page_content=text,
                        metadata={"source": path.name, "doc_type": doc_type, "page": 1, "total_pages": 1},
                    ))
                    pages_loaded = 1
        except Exception as e:  # keep going if one file is broken
            if verbose:
                print(f"{Fore.RED}  Error loading {path.name}: {e}{Style.RESET_ALL}")
            continue
        if verbose:
            print(f"  {Fore.GREEN}{doc_type:<10}{Style.RESET_ALL} {path.name}  ({pages_loaded} pages/sections)")
    return documents


def chunk_documents(documents: List[Document], strategy: str, chunk_size: int, chunk_overlap: int) -> List[Document]:
    splitter = get_splitter(strategy, chunk_size, chunk_overlap)
    chunks = splitter.split_documents(documents)
    counters = {}
    for chunk in chunks:                                # stable id used in logs / citations
        key = (chunk.metadata["source"], chunk.metadata["page"])
        counters[key] = counters.get(key, 0) + 1
        chunk.metadata["chunk_id"] = f"{key[0]}:p{key[1]}:c{counters[key]}"
    return chunks


def chunk_stats(chunks: List[Document]) -> dict:
    sizes = [len(c.page_content) for c in chunks] or [0]
    return {"num_chunks": len(chunks), "avg_chars": sum(sizes) // len(sizes),
            "min_chars": min(sizes), "max_chars": max(sizes)}


class DocumentIngestion:
    def __init__(self, strategy: str = None, model_name: str = None, config_path: str = None):
        self.config = load_config(config_path)
        self.strategy = strategy or self.config["chunking"]["strategy"]
        self.model_name = model_name or self.config["embeddings"]["model_name"]
        self.chunk_size = self.config["chunking"]["chunk_size"]
        self.chunk_overlap = self.config["chunking"]["chunk_overlap"]
        self.store_path = vectorstore_path(self.config, self.model_name, self.strategy)

        print(f"{Fore.CYAN}Initializing ingestion pipeline{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}   Chunking strategy : {self.strategy.upper()} "
              f"(size {self.chunk_size}, overlap {self.chunk_overlap}){Style.RESET_ALL}")
        print(f"{Fore.YELLOW}   Embedding model   : {self.model_name}{Style.RESET_ALL}\n")
        self.embeddings = get_embeddings(self.model_name, self.config["embeddings"].get("normalize", True))
        print(f"{Fore.GREEN}Embedding model loaded{Style.RESET_ALL}\n")

    def run(self):
        from langchain_community.vectorstores import FAISS

        print(f"{Fore.CYAN}{'=' * 60}\nPROCUREMENT ASSISTANT - DOCUMENT INGESTION\n{'=' * 60}{Style.RESET_ALL}\n")
        print(f"{Fore.CYAN}Loading documents...{Style.RESET_ALL}")
        documents = load_documents(self.config)
        if not documents:
            return

        print(f"\n{Fore.CYAN}Chunking ({self.strategy})...{Style.RESET_ALL}")
        chunks = chunk_documents(documents, self.strategy, self.chunk_size, self.chunk_overlap)
        stats = chunk_stats(chunks)
        print(f"{Fore.GREEN}Created {stats['num_chunks']} chunks "
              f"(avg {stats['avg_chars']}, min {stats['min_chars']}, max {stats['max_chars']} characters){Style.RESET_ALL}\n")

        print(f"{Fore.CYAN}Embedding and building FAISS index (this can take a few minutes on CPU)...{Style.RESET_ALL}")
        vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.store_path.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(self.store_path))
        (self.store_path / "manifest.json").write_text(json.dumps({
            "embedding_model": self.model_name, "strategy": self.strategy,
            "chunk_size": self.chunk_size, "chunk_overlap": self.chunk_overlap,
            "pages_loaded": len(documents), **stats,
        }, indent=2), encoding="utf-8")

        by_type = {}
        for c in chunks:
            by_type[c.metadata["doc_type"]] = by_type.get(c.metadata["doc_type"], 0) + 1
        print(f"\n{Fore.GREEN}{'=' * 60}\nINGESTION COMPLETE\n{'=' * 60}{Style.RESET_ALL}")
        print(f"   Index location : {self.store_path}")
        print(f"   Pages loaded   : {len(documents)}")
        print(f"   Chunks stored  : {stats['num_chunks']}  {by_type}")
        print(f"\n{Fore.YELLOW}Ready. Run: python -m app.main{Style.RESET_ALL}\n")


def main():
    parser = argparse.ArgumentParser(description="Ingest procurement documents into a FAISS index")
    parser.add_argument("strategy", nargs="?", default=None, choices=STRATEGIES,
                        help="chunking strategy (default: value in config.yaml)")
    parser.add_argument("--model", default=None, help="embedding model (default: value in config.yaml)")
    args = parser.parse_args()
    DocumentIngestion(strategy=args.strategy, model_name=args.model).run()


if __name__ == "__main__":
    main()
