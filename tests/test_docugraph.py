"""DocuGraph test suite. Phase 1: chunker."""

from __future__ import annotations

from pathlib import Path

import pytest

from docugraph.chunker import (
    Chunk,
    ChunkKind,
    chunk_file,
    chunk_lines,
    file_sha256,
    iter_files,
    read_lines,
)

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
