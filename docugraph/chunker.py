"""Structure-aware chunker for DocuGraph.

Splits files into retrievable chunks while keeping their structure:

* ``.md``  -> one chunk per heading section, with the full heading path
              (``["Guide", "Install", "Windows"]``); headings inside fenced
              code blocks are ignored.
* ``.py``  -> one chunk per top-level function / class (decorators included);
              large classes are split into a header chunk plus one chunk per
              method; module-level code (imports, constants) gets its own chunks.
              Files that fail to parse fall back to plain-text chunking.
* ``.txt`` -> paragraphs grouped up to ``max_lines``.

Every chunk carries exact 1-based inclusive line numbers. The invariant
``chunk.text == "\\n".join(file_lines[start_line - 1 : end_line])`` always holds,
so citations like ``guide.md:12-30`` point at exactly the text that was indexed.
Each chunk and each file also gets a SHA-256 hash for incremental re-indexing.
"""

from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, computed_field

DEFAULT_MAX_LINES = 60
SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".py"}
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache",
             ".mypy_cache", "dist", "build"}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


class ChunkKind(StrEnum):
    MARKDOWN_SECTION = "markdown_section"
    TEXT_BLOCK = "text_block"
    PYTHON_MODULE = "python_module"
    PYTHON_CLASS = "python_class"
    PYTHON_FUNCTION = "python_function"
    PYTHON_METHOD = "python_method"


class Chunk(BaseModel):
    path: str  # POSIX path relative to the indexed root
    kind: ChunkKind
    title: str
    heading_path: list[str] = Field(default_factory=list)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    text: str

    @computed_field  # type: ignore[prop-decorator]
    @property
    def content_hash(self) -> str:
        return sha256_text(self.text)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def chunk_id(self) -> str:
        raw = f"{self.path}:{self.start_line}:{self.end_line}:{self.content_hash}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


# --------------------------------------------------------------------------- #
# Hashing & file discovery
# --------------------------------------------------------------------------- #
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path: Path) -> list[str]:
    """Read a file as lines (newlines stripped, any line-ending style)."""
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def iter_files(root: Path) -> Iterator[Path]:
    """Yield supported files under root, skipping hidden and tooling directories."""
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(p in SKIP_DIRS or p.startswith(".") for p in rel_parts[:-1]):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def _make(
    lines: list[str], path: str, kind: ChunkKind, title: str,
    heading_path: list[str], start: int, end: int,
) -> Chunk | None:
    """Build a chunk for lines[start..end] (1-based inclusive), trimming blank edges."""
    while start <= end and not lines[start - 1].strip():
        start += 1
    while end >= start and not lines[end - 1].strip():
        end -= 1
    if start > end:
        return None
    return Chunk(
        path=path, kind=kind, title=title, heading_path=list(heading_path),
        start_line=start, end_line=end, text="\n".join(lines[start - 1:end]),
    )


def _split_range(lines: list[str], start: int, end: int, max_lines: int) -> list[tuple[int, int]]:
    """Split [start, end] into pieces of <= max_lines, preferring blank-line breaks."""
    pieces: list[tuple[int, int]] = []
    cur = start
    while cur <= end:
        limit = min(cur + max_lines - 1, end)
        if limit == end:
            pieces.append((cur, end))
            break
        cut = limit
        # Look back for a blank line in the second half of the window.
        for i in range(limit, cur + max_lines // 2 - 1, -1):
            if not lines[i - 1].strip():
                cut = i
                break
        pieces.append((cur, cut))
        cur = cut + 1
    return pieces


def _emit(
    lines: list[str], path: str, kind: ChunkKind, title: str,
    heading_path: list[str], start: int, end: int, max_lines: int,
) -> list[Chunk]:
    """Emit one chunk, or several (titled "title (part n)") if the range is too long."""
    pieces = _split_range(lines, start, end, max_lines)
    chunks: list[Chunk] = []
    for n, (s, e) in enumerate(pieces, 1):
        t = title if len(pieces) == 1 else f"{title} (part {n})"
        if (c := _make(lines, path, kind, t, heading_path, s, e)) is not None:
            chunks.append(c)
    return chunks


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def chunk_markdown(lines: list[str], path: str, max_lines: int = DEFAULT_MAX_LINES) -> list[Chunk]:
    headings: list[tuple[int, int, str]] = []  # (line_no, level, title)
    in_fence = False
    for i, line in enumerate(lines, 1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence and (m := _HEADING_RE.match(line)):
            headings.append((i, len(m.group(1)), m.group(2).strip()))

    chunks: list[Chunk] = []
    doc_title = Path(path).stem
    first = headings[0][0] if headings else len(lines) + 1
    if first > 1:  # preamble before the first heading
        chunks += _emit(lines, path, ChunkKind.MARKDOWN_SECTION, doc_title, [],
                        1, first - 1, max_lines)

    stack: list[tuple[int, str]] = []  # (level, title)
    for idx, (line_no, level, title) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        end = headings[idx + 1][0] - 1 if idx + 1 < len(headings) else len(lines)
        has_body = any(lines[j - 1].strip() for j in range(line_no + 1, end + 1))
        if not has_body:
            continue  # heading immediately followed by a sub-headingbjbj
        chunks += _emit(lines, path, ChunkKind.MARKDOWN_SECTION, title,
                        [t for _, t in stack], line_no, end, max_lines)
    return chunks


# --------------------------------------------------------------------------- #
# Plain text
# --------------------------------------------------------------------------- #
def chunk_text(lines: list[str], path: str, max_lines: int = DEFAULT_MAX_LINES) -> list[Chunk]:
    paragraphs: list[tuple[int, int]] = []
    start: int | None = None
    for i, line in enumerate(lines, 1):
        if line.strip():
            start = i if start is None else start
        elif start is not None:
            paragraphs.append((start, i - 1
                            ))
            start = None
    if start is not None:
        paragraphs.append((start, len(lines)))

    # Group consecutive paragraphs while the group stays within max_lines.
    groups: list[tuple[int, int]] = []
    for s, e in paragraphs:
        if groups and e - groups[-1][0] + 1 <= max_lines:
            groups[-1] = (groups[-1][0], e)
        else:
            groups.append((s, e))

    stem = Path(path).stem
    chunks: list[Chunk] = []
    for n, (s, e) in enumerate(groups, 1):
        chunks += _emit(lines, path, ChunkKind.TEXT_BLOCK, f"{stem} #{n}", [], s, e, max_lines)
    return chunks


# --------------------------------------------------------------------------- #
# Python
# --------------------------------------------------------------------------- #
_DefNode = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _span(node: _DefNode) -> tuple[int, int]:
    start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    return start, node.end_lineno or node.lineno


def chunk_python(lines: list[str], path: str, max_lines: int = DEFAULT_MAX_LINES) -> list[Chunk]:
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return chunk_text(lines, path, max_lines)

    module = Path(path).stem
    chunks: list[Chunk] = []
    covered_until = 0  # last line consumed by a def/class

    def flush_module_code(upto: int) -> None:
        if upto <= covered_until:
            return
        body = [ln.strip() for ln in lines[covered_until:upto] if ln.strip()]
        if all(ln.startswith("#") for ln in body):
            return  # only blank lines / section-divider comments: no search value
        chunks.extend(_emit(lines, path, ChunkKind.PYTHON_MODULE, f"{module} (module)",
                            [module], covered_until + 1, upto, max_lines))

    for node in tree.body:
        if not isinstance(node, _DefNode):
            continue
        start, end = _span(node)
        flush_module_code(start - 1)
        covered_until = end

        if isinstance(node, ast.ClassDef):
            chunks += _chunk_class(node, lines, path, module, start, end, max_lines)
        else:
            chunks += _emit(lines, path, ChunkKind.PYTHON_FUNCTION, node.name,
                            [module, node.name], start, end, max_lines)

    flush_module_code(len(lines))
    chunks.sort(key=lambda c: c.start_line)
    return chunks


def _chunk_class(
    node: ast.ClassDef, lines: list[str], path: str, module: str,
    start: int, end: int, max_lines: int,
) -> list[Chunk]:
    if end - start + 1 <= max_lines:
        return _emit(lines, path, ChunkKind.PYTHON_CLASS, node.name,
                     [module, node.name], start, end, max_lines)

    # Large class: header (everything that is not a method) + one chunk per method.
    methods = [n for n in node.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    chunks: list[Chunk] = []
    cursor = start
    for m in methods:
        m_start, m_end = _span(m)
        if m_start > cursor:
            chunks += _emit(lines, path, ChunkKind.PYTHON_CLASS, node.name,
                            [module, node.name], cursor, m_start - 1, max_lines)
        chunks += _emit(lines, path, ChunkKind.PYTHON_METHOD, f"{node.name}.{m.name}",
                        [module, node.name, m.name], m_start, m_end, max_lines)
        cursor = m_end + 1
    if cursor <= end:
        chunks += _emit(lines, path, ChunkKind.PYTHON_CLASS, node.name,
                        [module, node.name], cursor, end, max_lines)
    return chunks


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def chunk_lines(lines: list[str], path: str, max_lines: int = DEFAULT_MAX_LINES) -> list[Chunk]:
    """Chunk already-read lines, choosing the strategy from the path's suffix."""
    suffix = Path(path).suffix.lower()
    if suffix in {".md", ".markdown"}:
        return chunk_markdown(lines, path, max_lines)
    if suffix == ".py":
        return chunk_python(lines, path, max_lines)
    return chunk_text(lines, path, max_lines)


def chunk_file(path: Path, root: Path | None = None, max_lines: int = DEFAULT_MAX_LINES) -> list[Chunk]:
    rel = path.relative_to(root).as_posix() if root else path.as_posix()
    return chunk_lines(read_lines(path), rel, max_lines)

