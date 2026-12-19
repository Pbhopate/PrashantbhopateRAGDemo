"""
Chunking strategies for procurement documents.

fixed     -- fixed-size character windows with overlap (baseline, ignores structure)
recursive -- recursive character splitting (paragraph -> line -> sentence -> word)
sentence  -- groups whole sentences up to chunk_size, overlapping by sentences
clause    -- procurement-specific: splits at clause/rule headings ("7.6.7 ...", "Rule 171",
             "Clause 4", "Annexure A") so each chunk starts at a clause, then merges small
             clauses up to chunk_size. Oversized clauses fall back to recursive splitting.

Every splitter exposes split_text(text) and split_documents(documents).
"""
import re
from typing import List

try:
    from langchain_core.documents import Document
except ImportError:  # very old installs
    from langchain.schema import Document

STRATEGIES = ("fixed", "recursive", "sentence", "clause")


def _lc_splitters():
    try:
        from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
    except ImportError:
        from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter
    return CharacterTextSplitter, RecursiveCharacterTextSplitter


class _SplitterBase:
    def split_text(self, text: str) -> List[str]:
        raise NotImplementedError

    def split_documents(self, documents: List[Document]) -> List[Document]:
        out = []
        for doc in documents:
            for i, chunk in enumerate(self.split_text(doc.page_content)):
                out.append(Document(page_content=chunk, metadata={**doc.metadata, "chunk_index": i}))
        return out


# ----------------------------------------------------------------------------
# Sentence-based
# ----------------------------------------------------------------------------

_ABBREV = {"rs.", "no.", "nos.", "sr.", "dt.", "viz.", "etc.", "e.g.", "i.e.", "vs.",
           "para.", "sl.", "approx.", "min.", "max.", "dr.", "mr.", "ms.", "m/s."}


def split_sentences(text: str) -> List[str]:
    sentences: List[str] = []
    for paragraph in re.split(r"\n{2,}", text):
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph).strip()
        if not paragraph:
            continue
        for part in re.split(r"(?<=[.!?])\s+", paragraph):
            part = part.strip()
            if not part:
                continue
            if sentences and sentences[-1].split()[-1].lower() in _ABBREV:
                sentences[-1] += " " + part       # "Rs. 5 lakh" must not be cut after "Rs."
            else:
                sentences.append(part)
    return sentences


class SentenceChunker(_SplitterBase):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = min(chunk_overlap, chunk_size // 2)

    def split_text(self, text: str) -> List[str]:
        chunks: List[str] = []
        current: List[str] = []
        length = 0
        stride = max(1, self.chunk_size - self.chunk_overlap)

        for sentence in split_sentences(text):
            if len(sentence) > self.chunk_size:          # one huge "sentence": hard split
                if current:
                    chunks.append(" ".join(current))
                    current, length = [], 0
                for i in range(0, len(sentence), stride):
                    chunks.append(sentence[i:i + self.chunk_size])
                continue

            if current and length + len(sentence) + 1 > self.chunk_size:
                chunks.append(" ".join(current))
                kept, total = [], 0                      # carry trailing sentences as overlap
                for prev in reversed(current):
                    if total + len(prev) > self.chunk_overlap:
                        break
                    kept.insert(0, prev)
                    total += len(prev) + 1
                current, length = kept, total

            current.append(sentence)
            length += len(sentence) + 1

        if current:
            chunks.append(" ".join(current))
        return chunks


# ----------------------------------------------------------------------------
# Clause-aware (procurement specific)
# ----------------------------------------------------------------------------

_HEADING = re.compile(
    r"^[ \t]*(?:"
    r"(?:Rule|Clause|Section|Article|Chapter|Para|Paragraph|Annexure|Appendix|Schedule|Part)\s+[\dIVXA-Z][\w.\-]*"
    r"|\d+(?:\.\d+){1,5}[.)]?\s+\S"        # 7.6.7 Abnormally low bids
    r"|\d{1,2}[.)]\s+[A-Z]"                # 1. Introduction
    r")",
    re.MULTILINE,
)


class ClauseChunker(_SplitterBase):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._fallback = None

    def _recursive(self):
        if self._fallback is None:
            _, Recursive = _lc_splitters()
            self._fallback = Recursive(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
        return self._fallback

    def split_text(self, text: str) -> List[str]:
        starts = sorted({m.start() for m in _HEADING.finditer(text)} | {0})
        bounds = starts + [len(text)]
        blocks = [text[a:b].strip() for a, b in zip(bounds, bounds[1:])]
        blocks = [b for b in blocks if b]

        chunks: List[str] = []
        current = ""
        for block in blocks:
            if len(block) > self.chunk_size:             # a very long clause
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(self._recursive().split_text(block))
            elif current and len(current) + 2 + len(block) > self.chunk_size:
                chunks.append(current)
                current = block
            else:
                current = f"{current}\n\n{block}" if current else block
        if current:
            chunks.append(current)
        return chunks


# ----------------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------------

def get_splitter(strategy: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    if strategy == "fixed":
        CharacterTextSplitter, _ = _lc_splitters()
        return CharacterTextSplitter(separator="", chunk_size=chunk_size,
                                     chunk_overlap=chunk_overlap, length_function=len)
    if strategy == "recursive":
        _, Recursive = _lc_splitters()
        return Recursive(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                         separators=["\n\n", "\n", ". ", " ", ""], length_function=len)
    if strategy == "sentence":
        return SentenceChunker(chunk_size, chunk_overlap)
    if strategy == "clause":
        return ClauseChunker(chunk_size, chunk_overlap)
    raise ValueError(f"Unknown chunking strategy '{strategy}'. Choose from: {', '.join(STRATEGIES)}")
