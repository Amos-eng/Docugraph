"""DocuGraph REST API.

Run:  uvicorn docugraph.main:app --reload
Docs: http://127.0.0.1:8000/docs

Environment:
    DOCUGRAPH_DB            SQLite file for the index (default ./docugraph.db)
    DOCUGRAPH_ALLOWED_ROOT  if set, /index only accepts directories inside it
"""

from __future__ import annotations

import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

from docugraph.retriever import DocuGraphIndex, IndexReport, RootMismatchError
from docugraph.synthesizer import Answer, synthesize

DEFAULT_DB = "docugraph.db"


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class IndexRequest(BaseModel):
    path: str = Field(min_length=1, description="Directory of .md / .txt / .py files to index")
    reset: bool = Field(default=False, description="Wipe the index first (needed to change root)")


class IndexResponse(BaseModel):
    root: str
    report: IndexReport
    files: int
    chunks: int


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20, description="Chunks to retrieve and read")
    max_sentences: int = Field(default=3, ge=1, le=10, description="Evidence sentences to return")

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v.strip()


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def create_app(db_path: str | None = None, allowed_root: str | None = None) -> FastAPI:
    db = db_path or os.getenv("DOCUGRAPH_DB", DEFAULT_DB)
    allowed = allowed_root or os.getenv("DOCUGRAPH_ALLOWED_ROOT")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.index = DocuGraphIndex(db)
        app.state.db_path = db
        app.state.lock = threading.RLock()  # one SQLite connection: serialise access
        app.state.allowed_root = Path(allowed).resolve() if allowed else None
        yield
        app.state.index.close()

    app = FastAPI(
        title="DocuGraph",
        version="0.3.0",
        description="Hybrid FTS5 + TF-IDF search with citation-verified extractive answers.",
        lifespan=lifespan,
    )

    @app.post("/index", response_model=IndexResponse, tags=["index"])
    def index_directory(body: IndexRequest, request: Request) -> IndexResponse:
        root = Path(body.path).expanduser().resolve()
        allowed_root: Path | None = request.app.state.allowed_root
        if allowed_root is not None and not root.is_relative_to(allowed_root):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"path must be inside {allowed_root}")
        if not root.is_dir():
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"directory not found: {root}")

        index: DocuGraphIndex = request.app.state.index
        with request.app.state.lock:
            if body.reset:
                index.reset()
            try:
                report = index.index_directory(root)
            except RootMismatchError as exc:
                raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
            stats = index.stats()
        return IndexResponse(root=root.as_posix(), report=report,
                             files=stats["files"], chunks=stats["chunks"])

    @app.post("/query", response_model=Answer, tags=["query"])
    def query(body: QueryRequest, request: Request) -> Answer:
        index: DocuGraphIndex = request.app.state.index
        with request.app.state.lock:
            if index.root is None:
                raise HTTPException(status.HTTP_409_CONFLICT, "nothing indexed yet: POST /index first")
            hits = index.search(body.query, top_k=body.top_k)
            return synthesize(body.query, hits, idf=index.idf, root=Path(index.root),
                              max_sentences=body.max_sentences)

    @app.get("/stats", tags=["index"])
    def stats(request: Request) -> dict[str, Any]:
        index: DocuGraphIndex = request.app.state.index
        with request.app.state.lock:
            return {"indexed": index.root is not None, "root": index.root,
                    "db_path": request.app.state.db_path, **index.stats()}

    return app


app = create_app()
