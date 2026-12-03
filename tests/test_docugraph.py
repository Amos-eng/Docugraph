"""DocuGraph test suite. Phase 1: chunker. Phase 2: retriever. Phase 3: synthesizer + API."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from docugraph.chunker import (
    Chunk,
    ChunkKind,
    chunk_file,
    chunk_lines,
    file_sha256,
    iter_files,
    read_lines,
)
from docugraph.main import create_app
from docugraph.retriever import DocuGraphIndex, fts_query, rrf_fuse, tokenize
from docugraph.synthesizer import Citation, split_units, synthesize, verify_citation

MARKDOWN = """\
Intro paragraph before any heading.

# Guide

Welcome to the guide.

## Install

Run pip install docugraph.

### Windows

Use Git Bash.

```bash
# this is a comment, not a heading
pip install -e .
```

## Usage

Call the API.
"""

PYTHON = '''\
"""Module docstring."""

import os

MAX = 10


@decorator
def top_level(x: int) -> int:
    """Double x."""
    return x * 2


class Small:
    """A tiny class."""

    def method(self) -> None:
        pass


async def fetch() -> None:
    return None
'''


def assert_exact_ranges(chunks: list[Chunk], lines: list[str]) -> None:
    """The citation invariant: chunk text is exactly the cited line range."""
    for c in chunks:
        assert 1 <= c.start_line <= c.end_line <= len(lines)
        assert c.text == "\n".join(lines[c.start_line - 1:c.end_line]), c.citation


# --------------------------------- markdown -----------------------------------
def test_markdown_sections_keep_heading_hierarchy():
    lines = MARKDOWN.splitlines()
    chunks = chunk_lines(lines, "docs/guide.md")
    by_title = {c.title: c for c in chunks}

    assert [c.title for c in chunks] == ["guide", "Guide", "Install", "Windows", "Usage"]
    assert by_title["guide"].heading_path == []  # preamble
    assert by_title["Windows"].heading_path == ["Guide", "Install", "Windows"]
    assert by_title["Usage"].heading_path == ["Guide", "Usage"]
    assert all(c.kind == ChunkKind.MARKDOWN_SECTION for c in chunks)
    assert_exact_ranges(chunks, lines)


def test_markdown_ignores_headings_inside_code_fences():
    lines = MARKDOWN.splitlines()
    windows = next(c for c in chunk_lines(lines, "g.md") if c.title == "Windows")
    assert "# this is a comment" in windows.text
    assert windows.text.rstrip().endswith("```")
    assert windows.start_line == lines.index("### Windows") + 1


def test_markdown_line_numbers_are_exact():
    lines = MARKDOWN.splitlines()
    install = next(c for c in chunk_lines(lines, "g.md") if c.title == "Install")
    assert (install.start_line, install.end_line) == (7, 9)
    assert install.citation == "g.md:7-9"


def test_heading_with_no_body_is_skipped():
    lines = ["# A", "## B", "text under B"]
    chunks = chunk_lines(lines, "x.md")
    assert [c.title for c in chunks] == ["B"]
    assert chunks[0].heading_path == ["A", "B"]


def test_long_section_is_split_on_blank_lines():
    body = []
    for p in range(10):
        body += [f"paragraph {p} line {i}" for i in range(8)] + [""]
    lines = ["# Big", ""] + body
    chunks = chunk_lines(lines, "big.md", max_lines=30)
    assert len(chunks) > 1
    assert all(c.end_line - c.start_line + 1 <= 30 for c in chunks)
    assert chunks[0].title == "Big (part 1)"
    assert all(c.heading_path == ["Big"] for c in chunks)
    assert_exact_ranges(chunks, lines)
    # pieces are contiguous and cover every non-blank line
    covered = {n for c in chunks for n in range(c.start_line, c.end_line + 1)}
    assert all(i + 1 in covered for i, l in enumerate(lines) if l.strip())


# ---------------------------------- python ------------------------------------
def test_python_boundaries_functions_classes_and_module_code():
    lines = PYTHON.splitlines()
    chunks = chunk_lines(lines, "pkg/mod.py")
    got = [(c.kind, c.title) for c in chunks]
    assert got == [
        (ChunkKind.PYTHON_MODULE, "mod (module)"),
        (ChunkKind.PYTHON_FUNCTION, "top_level"),
        (ChunkKind.PYTHON_CLASS, "Small"),
        (ChunkKind.PYTHON_FUNCTION, "fetch"),
    ]
    assert_exact_ranges(chunks, lines)


def test_python_decorator_is_included_in_function_range():
    lines = PYTHON.splitlines()
    fn = next(c for c in chunk_lines(lines, "mod.py") if c.title == "top_level")
    assert fn.text.startswith("@decorator")
    assert fn.start_line == lines.index("@decorator") + 1
    assert fn.heading_path == ["mod", "top_level"]


def test_large_class_is_split_into_header_and_methods():
    src = ["class Big:", '    """Doc."""', "    X = 1", ""]
    for m in range(4):
        src += [f"    def m{m}(self):"] + [f"        v = {i}" for i in range(10)] + [""]
    chunks = chunk_lines(src, "big.py", max_lines=20)
    titles = [c.title for c in chunks]
    assert titles == ["Big", "Big.m0", "Big.m1", "Big.m2", "Big.m3"]
    assert chunks[1].kind == ChunkKind.PYTHON_METHOD
    assert chunks[1].heading_path == ["big", "Big", "m0"]
    assert_exact_ranges(chunks, src)


def test_python_syntax_error_falls_back_to_text():
    lines = ["def broken(:", "    pass", "", "more text"]
    chunks = chunk_lines(lines, "bad.py")
    assert chunks and all(c.kind == ChunkKind.TEXT_BLOCK for c in chunks)
    assert_exact_ranges(chunks, lines)


# ----------------------------------- text -------------------------------------
def test_text_groups_paragraphs_within_limit():
    lines = ["a1", "a2", "", "b1", "", "", "c1", "c2", "c3"]
    chunks = chunk_lines(lines, "notes.txt", max_lines=5)
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 4), (7, 9)]
    assert all(c.kind == ChunkKind.TEXT_BLOCK for c in chunks)
    assert_exact_ranges(chunks, lines)


def test_empty_file_produces_no_chunks():
    assert chunk_lines([], "empty.md") == []
    assert chunk_lines(["", "   "], "blank.txt") == []


# ------------------------------ hashes & files --------------------------------
def test_hashes_are_stable_and_change_with_content():
    a = chunk_lines(["# T", "body"], "a.md")[0]
    b = chunk_lines(["# T", "body"], "a.md")[0]
    c = chunk_lines(["# T", "body changed"], "a.md")[0]
    assert a.content_hash == b.content_hash and a.chunk_id == b.chunk_id
    assert len(a.content_hash) == 64 and len(a.chunk_id) == 16
    assert a.content_hash != c.content_hash and a.chunk_id != c.chunk_id
    # same text at a different location -> same content hash, different id
    d = chunk_lines(["", "# T", "body"], "a.md")[0]
    assert d.content_hash == a.content_hash and d.chunk_id != a.chunk_id


def test_chunk_file_uses_relative_posix_paths_and_crlf(tmp_path: Path):
    sub = tmp_path / "docs"
    sub.mkdir()
    f = sub / "guide.md"
    f.write_bytes(b"# Title\r\n\r\nLine one.\r\nLine two.\r\n")
    chunks = chunk_file(f, root=tmp_path)
    assert chunks[0].path == "docs/guide.md"
    assert chunks[0].citation == "docs/guide.md:1-4"
    assert "\r" not in chunks[0].text
    assert_exact_ranges(chunks, read_lines(f))

    h1 = file_sha256(f)
    f.write_bytes(b"# Title\r\n\r\nLine one changed.\r\n")
    assert file_sha256(f) != h1


def test_iter_files_filters_types_and_skips_tool_dirs(tmp_path: Path):
    for rel in ["a.md", "b.txt", "c.py", "d.json", "sub/e.md",
                ".venv/lib/x.py", "__pycache__/y.py", ".hidden/z.md", "node_modules/m.md"]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    found = [p.relative_to(tmp_path).as_posix() for p in iter_files(tmp_path)]
    assert found == ["a.md", "b.txt", "c.py", "sub/e.md"]


@pytest.mark.parametrize("name", ["chunker.py", "__init__.py"])
def test_chunker_handles_its_own_source(name):
    path = Path(__file__).resolve().parents[1] / "docugraph" / name
    lines = read_lines(path)
    chunks = chunk_file(path)
    assert chunks
    assert_exact_ranges(chunks, lines)


def test_comment_only_module_blocks_are_skipped():
    lines = ["import os", "", "# ---- helpers ----", "", "def f():", "    return 1",
             "", "# ---- end ----"]
    chunks = chunk_lines(lines, "m.py")
    assert [(c.title, c.start_line, c.end_line) for c in chunks] == [
        ("m (module)", 1, 3), ("f", 5, 6),  # mixed block kept; trailing comments dropped
    ]


# =========================================================================== #
# Phase 2: hybrid retriever
# =========================================================================== #
@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    (tmp_path / "install.md").write_text(
        "# Install\n\nRun pip install to set up the package on Windows.\n\n"
        "## Troubleshooting\n\nIf the install fails, upgrade pip first.\n")
    (tmp_path / "rollout.md").write_text(
        "# Rollouts\n\nFeature flags use deterministic percentage bucketing.\n"
        "Users are hashed with SHA-256 so rollouts stay consistent.\n")
    (tmp_path / "notes.txt").write_text(
        "Meeting notes about the quarterly budget.\n\nAction item: renew the licence.\n")
    (tmp_path / "pricing.py").write_text(
        "def compute_discount(price, rate):\n    \"\"\"Apply a percentage discount.\"\"\"\n"
        "    return price * (1 - rate)\n")
    return tmp_path


@pytest.fixture
def index(corpus: Path):
    idx = DocuGraphIndex()
    idx.index_directory(corpus)
    yield idx
    idx.close()


# ------------------------------ analysis helpers -------------------------------
def test_tokenize_splits_identifiers_and_drops_stop_words():
    assert tokenize("computeDiscount_rate and the SHA256 hash") == [
        "compute", "discount", "rate", "sha256", "hash"]
    assert fts_query("how do I install?") == '"install"'
    assert fts_query("the of and") is None
    assert fts_query('weird "quote" OR AND (') == '"weird" OR "quote"'


def test_rrf_fuse_rewards_agreement_between_rankers():
    fused = dict(rrf_fuse([[1, 2, 3], [3, 1, 4]]))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[4] == pytest.approx(1 / 63)
    order = [i for i, _ in rrf_fuse([[1, 2, 3], [3, 1, 4]])]
    assert order[:2] == [1, 3]  # both lists contain 1 and 3 -> they beat 2 and 4
    assert rrf_fuse([]) == [] and rrf_fuse([[], []]) == []


# ------------------------------ incremental indexing ---------------------------
def test_first_index_adds_everything(corpus: Path):
    idx = DocuGraphIndex()
    r = idx.index_directory(corpus)
    assert (r.files_added, r.files_updated, r.files_unchanged, r.files_removed) == (4, 0, 0, 0)
    assert r.chunks_added > 0 and r.chunks_removed == 0
    assert idx.stats()["files"] == 4


def test_reindex_unchanged_corpus_is_a_noop(corpus: Path):
    idx = DocuGraphIndex()
    first = idx.index_directory(corpus)
    again = idx.index_directory(corpus)
    assert again.files_unchanged == 4
    assert (again.files_added, again.files_updated, again.files_removed) == (0, 0, 0)
    assert (again.chunks_added, again.chunks_removed) == (0, 0)
    assert again.chunks_kept == first.chunks_added


def test_editing_one_section_only_replaces_that_chunk(corpus: Path):
    idx = DocuGraphIndex()
    first = idx.index_directory(corpus)
    f = corpus / "install.md"
    f.write_text(f.read_text().replace("upgrade pip first", "reinstall Python first"))
    r = idx.index_directory(corpus)
    assert (r.files_updated, r.files_unchanged) == (1, 3)
    assert (r.chunks_added, r.chunks_removed) == (1, 1)  # only "Troubleshooting"
    assert r.chunks_kept == first.chunks_added - 1
    assert idx.search("reinstall Python")[0].chunk.path == "install.md"
    assert not any("upgrade pip" in h.chunk.text for h in idx.search("upgrade pip"))


def test_new_and_deleted_files_are_picked_up(corpus: Path)6:
    idx = DocuGraphIndex()
    idx.index_directory(corpus)
    (corpus / "extra.md").write_text("# Extra\n\nThe zeppelin schedule is posted weekly.\n")
    (corpus / "notes.txt").unlink()

    r = idx.index_directory(corpus)
    assert (r.files_added, r.files_removed, r.chunks_removed) == (1, 1, 1)
    assert idx.search("zeppelin")[0].chunk.path == "extra.md"
    assert idx.search("quarterly budget licence") == []  # deleted file is gone from both rankers
    assert idx.stats()["files"] == 4


def test_index_persists_to_disk_and_skips_unchanged_files(corpus: Path, tmp_path: Path):
    db = tmp_path / "idx" / "docugraph.db"
    db.parent.mkdir()
    a = DocuGraphIndex(db)
    a.index_directory(corpus)
    a.close()
    b = DocuGraphIndex(db)
    assert b.index_directory(corpus).files_unchanged == 4
    assert b.search("percentage bucketing")[0].chunk.path == "rollout.md"
    b.close()


# --------------------------------- hybrid ranking ------------------------------
def test_hybrid_search_finds_the_right_document(index):
    top = index.search("deterministic rollout bucketing with SHA-256")[0]
    assert top.chunk.path == "rollout.md"
    assert top.bm25_rank == 1 and top.tfidf_rank == 1
    assert top.score == pytest.approx(2 / 61)  # first in both rankers


def test_bm25_stemming_matches_word_variants(index):
    # "installing" stems to "instal" in FTS5, so BM25 finds "install".
    hits = index.bm25_search("installing")
    assert hits and index.get_chunks([hits[0][0]])[hits[0][0]].path == "install.md"
    # The TF-IDF side has no stemming, so it alone returns nothing for this query.
    assert index.tfidf_search("installing") == []


def test_hybrid_combines_signals_neither_ranker_has_alone(index):
    hits = index.search("installing pip troubleshooting")
    assert hits[0].chunk.path == "install.md"
    assert hits[0].bm25_rank is not None and hits[0].tfidf_rank is not None
    assert len({h.chunk.citation for h in hits}) == len(hits)  # no duplicates


def test_identifier_aware_search_finds_python_functions(index):
    top = index.search("compute discount")[0]
    assert top.chunk.title == "compute_discount"
    assert top.chunk.citation == "pricing.py:1-3"


def test_scores_are_ordered_and_top_k_is_respected(index):
    hits = index.search("pip install package percentage", top_k=3)
    assert len(hits) <= 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_no_match_and_empty_index_return_nothing(index):
    assert index.search("xyzzy plugh") == []
    assert index.search("") == []
    assert index.search("the of and") == []
    empty = DocuGraphIndex()
    assert empty.search("anything") == []
    assert empty.stats()["chunks"] == 0


def test_special_characters_in_queries_do_not_break_fts(index):
    for q in ['"unbalanced', "install AND OR NOT", "a*b:c(d)", "SELECT * FROM chunks; --", "'"]:
        index.search(q)  # must not raise


def test_stats_summarise_the_index(index):
    s = index.stats()
    assert s["files"] == 4 and s["chunks"] >= 5
    assert sum(s["by_extension"].values()) == s["chunks"]
    assert set(s["by_extension"]) == {"md", "txt", "py"}
    assert s["vocabulary"] > 10 and s["avg_chunk_lines"] > 0
    assert sum(s["by_kind"].values()) == s["chunks"]


def test_search_hits_cite_exact_lines_of_the_source_file(index, corpus: Path):
    hit = index.search("upgrade pip first")[0]
    lines = (corpus / hit.chunk.path).read_text().splitlines()
    assert hit.chunk.text == "\n".join(lines[hit.chunk.start_line - 1:hit.chunk.end_line])


# =========================================================================== #
# Phase 3: extractive synthesizer and REST API
# =========================================================================== #
GUIDE_MD = """\
# Guide

DocuGraph indexes markdown files. It splits them by heading.

## Installation

Run pip install -e . to install the package. The install
step needs Python 3.11 or newer.

## Usage

Call the query endpoint with a question. The answer cites exact
line ranges.
"""

ROLLOUT_MD = """\
# Rollouts

Feature flags use deterministic percentage bucketing.
Users are hashed with SHA-256 so rollouts stay consistent.
"""


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "guide.md").write_text(GUIDE_MD)
    (root / "rollout.md").write_text(ROLLOUT_MD)
    return root


@pytest.fixture
def docs_index(docs: Path):
    idx = DocuGraphIndex()
    idx.index_directory(docs)
    yield idx
    idx.close()


def ask(idx: DocuGraphIndex, q: str, **kw):
    return synthesize(q, idx.search(q, 5), idf=idx.idf, root=Path(idx.root), **kw)


# ------------------------------ sentence splitting -----------------------------
def test_split_units_tracks_exact_lines_across_wrapped_sentences():
    text = "Run it now. The install\nstep needs Python.\n\n- a bullet point here\n# Heading"
    units = split_units(text, first_line=10, kind="markdown_section")
    assert [(u.text, u.start_line, u.end_line) for u in units] == [
        ("Run it now.", 10, 10),
        ("The install step needs Python.", 10, 11),  # sentence spans two lines
        ("- a bullet point here", 13, 13),
    ]


def test_split_units_treats_code_fences_and_python_line_by_line():
    md = split_units("Intro sentence here.\n```bash\npip install docugraph\n```", 1, "markdown_section")
    assert [(u.text, u.start_line) for u in md] == [
        ("Intro sentence here.", 1), ("pip install docugraph", 3)]
    py = split_units("def f(x):\n    return x * 2\n", 5, "python_function")
    assert [(u.text, u.start_line) for u in py] == [("def f(x):", 5), ("return x * 2", 6)]


# ------------------------------ extractive answers -----------------------------
def test_answer_cites_exact_line_range_of_the_supporting_sentence(docs_index, docs: Path):
    a = ask(docs_index, "what Python version does the install need")
    ev = a.evidence[0]
    assert ev.text == "The install step needs Python 3.11 or newer."
    assert ev.citation.ref == "guide.md:7-8"  # the sentence wraps across lines 7-8
    assert ev.citation.verified is True
    lines = GUIDE_MD.splitlines()
    window = " ".join(lines[ev.citation.start_line - 1:ev.citation.end_line])
    assert ev.text in " ".join(window.split())
    assert a.answer == ev.text


def test_every_evidence_sentence_is_an_exact_quote_of_its_cited_lines(docs_index, docs: Path):
    for q in ["query endpoint question", "rollouts consistent SHA-256", "install package pip"]:
        for ev in ask(docs_index, q).evidence:
            src = (docs / ev.citation.path).read_text().splitlines()
            window = " ".join(" ".join(src[ev.citation.start_line - 1:ev.citation.end_line]).split())
            assert ev.text in window, ev.citation.ref


def test_multiple_sentences_cover_different_parts_of_the_question(docs_index):
    a = ask(docs_index, "how are rollouts hashed with SHA-256 and deterministic bucketing")
    refs = [e.citation.ref for e in a.evidence]
    assert refs == ["rollout.md:3-3", "rollout.md:4-4"]
    assert a.coverage == 1.0 and a.missing_terms == []
    assert a.confidence_label == "high"


def test_max_sentences_limits_evidence(docs_index):
    a = ask(docs_index, "rollouts hashed SHA-256 deterministic bucketing", max_sentences=1)
    assert len(a.evidence) == 1


def test_confidence_reflects_coverage_and_reports_missing_terms(docs_index):
    full = ask(docs_index, "install Python")
    partial = ask(docs_index, "install Python quantum")
    assert full.confidence > partial.confidence
    assert "quantum" in partial.missing_terms and partial.coverage < 1.0
    assert full.confidence_label == "high"


def test_unanswerable_question_returns_no_answer(docs_index):
    for q in ["xyzzy plugh", "", "the of and"]:
        a = ask(docs_index, q)
        assert a.answer is None and a.evidence == []
        assert (a.confidence, a.confidence_label) == (0.0, "none")


def test_stale_index_is_detected_by_citation_verification(docs_index, docs: Path):
    fresh = ask(docs_index, "what Python version does the install need")
    assert fresh.evidence[0].citation.verified is True

    # Edit the file WITHOUT re-indexing: the cited lines no longer contain the quote.
    guide = docs / "guide.md"
    guide.write_text("# Guide\n\nNew intro line.\nAnother new line.\n" + GUIDE_MD.split("\n", 2)[2])
    stale = ask(docs_index, "what Python version does the install need")
    assert stale.evidence[0].citation.verified is False
    assert stale.confidence == pytest.approx(fresh.confidence / 2, abs=0.001)

    guide.unlink()  # a deleted file also fails verification
    assert ask(docs_index, "what Python version does the install need").evidence[0].citation.verified is False


def test_verify_citation_directly(docs: Path):
    c = Citation(path="rollout.md", start_line=4, end_line=4)
    good = "Users are hashed with SHA-256 so rollouts stay consistent."
    assert verify_citation(docs, c, good) is True
    assert verify_citation(docs, c, "Something that is not there.") is False
    assert verify_citation(docs, Citation(path="rollout.md", start_line=3, end_line=99), good) is False
    assert verify_citation(docs, Citation(path="nope.md", start_line=1, end_line=1), good) is False


def test_python_source_answers_cite_code_lines(tmp_path: Path):
    (tmp_path / "pricing.py").write_text(
        "def compute_discount(price, rate):\n"
        '    """Apply a percentage discount to a price."""\n'
        "    return price * (1 - rate)\n")
    idx = DocuGraphIndex()
    idx.index_directory(tmp_path)
    a = ask(idx, "how is the percentage discount applied")
    assert a.evidence[0].citation.ref == "pricing.py:2-2"
    assert a.evidence[0].citation.verified is True


# ----------------------------------- REST API ----------------------------------
@pytest_asyncio.fixture
async def client(tmp_path: Path):
    app = create_app(str(tmp_path / "api.db"))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


async def test_api_query_before_indexing_is_a_conflict(client):
    r = await client.post("/query", json={"query": "anything"})
    assert r.status_code == 409
    s = (await client.get("/stats")).json()
    assert s["indexed"] is False and s["chunks"] == 0


async def test_api_index_query_and_stats_flow(client, docs: Path):
    r = await client.post("/index", json={"path": str(docs)})
    assert r.status_code == 200
    body = r.json()
    assert body["report"]["files_added"] == 2 and body["files"] == 2 and body["chunks"] >= 4

    r = await client.post("/query", json={"query": "what Python version does the install need"})
    assert r.status_code == 200
    a = r.json()
    assert a["answer"] == "The install step needs Python 3.11 or newer."
    assert a["evidence"][0]["citation"] == {
        "path": "guide.md", "start_line": 7, "end_line": 8, "verified": True, "ref": "guide.md:7-8"}
    assert a["confidence_label"] == "high" and 0 < a["confidence"] <= 1
    assert a["sources"][0]["citation"].startswith("guide.md:")

    s = (await client.get("/stats")).json()
    assert s["indexed"] is True and s["files"] == 2
    assert s["root"] == docs.resolve().as_posix()
    assert s["by_extension"] == {"md": s["chunks"]}


async def test_api_incremental_reindex_reports_changes(client, docs: Path):
    await client.post("/index", json={"path": str(docs)})
    again = (await client.post("/index", json={"path": str(docs)})).json()["report"]
    assert again["files_unchanged"] == 2 and again["chunks_added"] == 0

    (docs / "rollout.md").write_text(ROLLOUT_MD.replace("consistent", "stable"))
    r = (await client.post("/index", json={"path": str(docs)})).json()["report"]
    assert (r["files_updated"], r["files_unchanged"]) == (1, 1)
    assert (r["chunks_added"], r["chunks_removed"]) == (1, 1)

    a = (await client.post("/query", json={"query": "rollouts stay stable"})).json()
    assert a["evidence"][0]["text"].endswith("so rollouts stay stable.")
    assert a["evidence"][0]["citation"]["verified"] is True


async def test_api_unanswerable_query_returns_null_answer(client, docs: Path):
    await client.post("/index", json={"path": str(docs)})
    a = (await client.post("/query", json={"query": "xyzzy plugh"})).json()
    assert a["answer"] is None and a["confidence"] == 0 and a["confidence_label"] == "none"


async def test_api_validation_and_errors(client, docs: Path, tmp_path: Path):
    await client.post("/index", json={"path": str(docs)})
    for bad in [{"query": ""}, {"query": "   "}, {"query": "x", "top_k": 0},
                {"query": "x", "max_sentences": 99}]:
        assert (await client.post("/query", json=bad)).status_code == 422
    assert (await client.post("/index", json={"path": str(tmp_path / "missing")})).status_code == 404
    assert (await client.post("/index", json={"path": ""})).status_code == 422


async def test_api_switching_root_requires_reset(client, docs: Path, tmp_path: Path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "n.md").write_text("# Notes\n\nThe zeppelin leaves at noon every day.\n")
    await client.post("/index", json={"path": str(docs)})

    r = await client.post("/index", json={"path": str(other)})
    assert r.status_code == 409 and "reset" in r.json()["detail"]

    r = await client.post("/index", json={"path": str(other), "reset": True})
    assert r.status_code == 200 and r.json()["files"] == 1
    a = (await client.post("/query", json={"query": "when does the zeppelin leave"})).json()
    assert a["evidence"][0]["citation"]["ref"] == "n.md:3-3"
    old = (await client.post("/query", json={"query": "SHA-256 hashed"})).json()
    assert old["answer"] is None  # the previous corpus is gone


async def test_api_allowed_root_is_enforced(tmp_path: Path, docs: Path):
    app = create_app(str(tmp_path / "a.db"), allowed_root=str(docs))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            assert (await c.post("/index", json={"path": str(tmp_path)})).status_code == 403
            assert (await c.post("/index", json={"path": str(docs)})).status_code == 200


async def test_index_survives_restart_and_remembers_its_root(docs: Path, tmp_path: Path):
    db = str(tmp_path / "persist.db")
    for first_run in (True, False):
        app = create_app(db)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                if first_run:
                    await c.post("/index", json={"path": str(docs)})
                else:  # new process, nothing re-indexed, query still works and verifies
                    a = (await c.post("/query", json={"query": "install Python"})).json()
                    assert a["evidence"][0]["citation"]["verified"] is True
