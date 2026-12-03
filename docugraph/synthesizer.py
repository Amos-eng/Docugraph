"""Extractive answer and citation engine for DocuGraph.

Given the ranked chunks from the retriever, this module *selects* the sentences
that best support a question. It never generates text, so every word of an answer
is quoted from the source, with an exact ``file:start_line-end_line`` citation.

Pipeline
    1. Split each top chunk into sentence-level units, tracking exact line numbers
       (prose is split into sentences, code into lines, fenced blocks into lines).
    2. Greedily pick the units that add the most *new* query-term coverage
       (IDF-weighted), slightly discounted for lower-ranked chunks.
    3. Verify every citation against the real file on disk (catches a stale index).
    4. Score confidence = term coverage x retrieval agreement (x 0.5 if any citation
       failed verification).
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, computed_field

from docugraph.chunker import read_lines
from docugraph.retriever import RRF_K, SearchHit, terms

MIN_UNIT_CHARS = 8
RANK_DISCOUNT = 0.15  # each lower-ranked chunk loses 15% of its evidence weight

_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'`(\[])")

ConfidenceLabel = Literal["high", "medium", "low", "none"]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class Citation(BaseModel):
    path: str
    start_line: int
    end_line: int
    verified: bool | None = None  # None = not checked; False = file no longer matches

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ref(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


class Evidence(BaseModel):
    text: str
    citation: Citation
    score: float  # IDF-weighted share of the query this sentence covers (0-1)
    chunk_title: str
    heading_path: list[str]
    matched_terms: list[str]


class SourceChunk(BaseModel):
    citation: str  # chunk-level file:start-end
    title: str
    kind: str
    score: float
    bm25_rank: int | None
    tfidf_rank: int | None


class Answer(BaseModel):
    query: str
    answer: str | None
    confidence: float
    confidence_label: ConfidenceLabel
    coverage: float  # IDF-weighted share of query terms found in the evidence
    matched_terms: list[str]
    missing_terms: list[str]
    evidence: list[Evidence]
    sources: list[SourceChunk]


@dataclass(frozen=True)
class Unit:
    text: str
    start_line: int
    end_line: int


# --------------------------------------------------------------------------- #
# Splitting chunks into citable units (with exact line numbers)
# --------------------------------------------------------------------------- #
def _paragraph_units(para: list[tuple[str, int]]) -> list[Unit]:
    """Split a paragraph (stripped lines with line numbers) into sentences."""
    offsets: list[int] = []
    line_nos: list[int] = []
    pos = 0
    for text, line_no in para:
        offsets.append(pos)
        line_nos.append(line_no)
        pos += len(text) + 1
    joined = " ".join(text for text, _ in para)

    spans: list[tuple[int, int]] = []
    prev = 0
    for m in _BOUNDARY_RE.finditer(joined):
        spans.append((prev, m.start()))
        prev = m.end()
    spans.append((prev, len(joined)))

    units = []
    for a, b in spans:
        text = joined[a:b].strip()
        if len(text) < MIN_UNIT_CHARS:
            continue
        start = line_nos[bisect.bisect_right(offsets, a) - 1]
        end = line_nos[bisect.bisect_right(offsets, max(a, b - 1)) - 1]
        units.append(Unit(text, start, end))
    return units


def split_units(text: str, first_line: int, kind: str) -> list[Unit]:
    """Split a chunk's text into sentence-level units with exact (1-based) line numbers."""
    lines = text.split("\n")
    if kind.startswith("python"):
        return [Unit(ln.strip(), first_line + i, first_line + i)
                for i, ln in enumerate(lines) if len(ln.strip()) >= MIN_UNIT_CHARS]

    units: list[Unit] = []
    para: list[tuple[str, int]] = []
    in_fence = False

    def flush() -> None:
        if para:
            units.extend(_paragraph_units(para))
            para.clear()

    for i, raw in enumerate(lines):
        line_no, s = first_line + i, raw.strip()
        if _FENCE_RE.match(raw):
            flush()
            in_fence = not in_fence
        elif in_fence or s.startswith("|"):  # code lines and table rows stand alone
            flush()
            if len(s) >= MIN_UNIT_CHARS:
                units.append(Unit(s, line_no, line_no))
        elif not s or _HEADING_RE.match(raw):
            flush()
        elif _BULLET_RE.match(raw):
            flush()
            para.append((s, line_no))
        else:
            para.append((s, line_no))
    flush()
    return units


# --------------------------------------------------------------------------- #
# Citation verification
# --------------------------------------------------------------------------- #
def _normalise(text: str) -> str:
    return " ".join(text.split())


def verify_citation(root: Path, citation: Citation, text: str,
                    cache: dict[str, list[str] | None] | None = None) -> bool:
    """True if the cited lines of the file on disk still contain exactly this text."""
    cache = cache if cache is not None else {}
    if citation.path not in cache:
        file = root / citation.path
        cache[citation.path] = read_lines(file) if file.is_file() else None
    lines = cache[citation.path]
    if lines is None or citation.end_line > len(lines):
        return False
    window = "\n".join(lines[citation.start_line - 1:citation.end_line])
    return _normalise(text) in _normalise(window)


# --------------------------------------------------------------------------- #
# Synthesis
# --------------------------------------------------------------------------- #
@dataclass
class _Candidate:
    unit: Unit
    rank: int  # 1-based rank of the chunk it came from
    hit: SearchHit
    matched: frozenset[str]


def _label(confidence: float) -> ConfidenceLabel:
    return "high" if confidence >= 0.7 else "medium" if confidence >= 0.4 else "low"


def _source(hit: SearchHit) -> SourceChunk:
    c = hit.chunk
    return SourceChunk(citation=c.citation, title=c.title, kind=c.kind.value,
                       score=round(hit.score, 6), bm25_rank=hit.bm25_rank, tfidf_rank=hit.tfidf_rank)


def synthesize(
    query: str,
    hits: list[SearchHit],
    *,
    idf: Callable[[str], float] | None = None,
    root: Path | None = None,
    max_sentences: int = 3,
) -> Answer:
    """Build an extractive, citation-verified answer from retrieved chunks."""
    q_terms = list(dict.fromkeys(terms(query)))
    sources = [_source(h) for h in hits]
    if not hits or not q_terms:
        return Answer(query=query, answer=None, confidence=0.0, confidence_label="none",
                      coverage=0.0, matched_terms=[], missing_terms=q_terms,
                      evidence=[], sources=sources)

    weight = {t: (idf(t) if idf else 1.0) for t in q_terms}
    total = sum(weight.values())

    candidates: list[_Candidate] = []
    for rank, hit in enumerate(hits, 1):
        for unit in split_units(hit.chunk.text, hit.chunk.start_line, hit.chunk.kind.value):
            matched = frozenset(terms(unit.text)) & weight.keys()
            if matched:
                candidates.append(_Candidate(unit, rank, hit, matched))

    chosen: list[_Candidate] = []
    covered: set[str] = set()
    while len(chosen) < max_sentences:
        best: _Candidate | None = None
        best_key: tuple[float, float, int, int] | None = None
        for c in candidates:
            if c in chosen:
                continue
            gain = sum(weight[t] for t in c.matched - covered)
            if gain <= 0:
                continue
            own = sum(weight[t] for t in c.matched) / total
            key = (gain / (1 + RANK_DISCOUNT * (c.rank - 1)), own, -c.rank, -c.unit.start_line)
            if best_key is None or key > best_key:
                best, best_key = c, key
        if best is None:
            break
        chosen.append(best)
        covered |= best.matched

    chosen.sort(key=lambda c: (c.rank, c.unit.start_line))  # read in document order
    cache: dict[str, list[str] | None] = {}
    evidence: list[Evidence] = []
    for c in chosen:
        chunk = c.hit.chunk
        citation = Citation(path=chunk.path, start_line=c.unit.start_line, end_line=c.unit.end_line)
        if root is not None:
            citation.verified = verify_citation(root, citation, c.unit.text, cache)
        evidence.append(Evidence(
            text=c.unit.text, citation=citation,
            score=round(sum(weight[t] for t in c.matched) / total, 4),
            chunk_title=chunk.title, heading_path=chunk.heading_path,
            matched_terms=sorted(c.matched),
        ))

    coverage = sum(weight[t] for t in covered) / total
    top = hits[0]
    agreement = 1.0 if top.bm25_rank is not None and top.tfidf_rank is not None else 0.5
    strength = min(1.0, top.score / (2 / (RRF_K + 1)))
    retrieval_signal = 0.5 * agreement + 0.5 * strength
    confidence = coverage * (0.5 + 0.5 * retrieval_signal)
    if any(e.citation.verified is False for e in evidence):
        confidence *= 0.5  # the index is stale: the file changed after it was indexed
    confidence = round(confidence, 3)

    if not evidence:
        return Answer(query=query, answer=None, confidence=0.0, confidence_label="none",
                      coverage=0.0, matched_terms=[], missing_terms=q_terms,
                      evidence=[], sources=sources)
    return Answer(
        query=query,
        answer=" ".join(e.text for e in evidence),
        confidence=confidence,
        confidence_label=_label(confidence),
        coverage=round(coverage, 3),
        matched_terms=[t for t in q_terms if t in covered],
        missing_terms=[t for t in q_terms if t not in covered],
        evidence=evidence,
        sources=sources,
    )
