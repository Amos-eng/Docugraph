# DocuGraph

Pure-Python hybrid search over your docs and code: **SQLite FTS5 (BM25) + TF-IDF cosine similarity**, fused with **Reciprocal Rank Fusion**. No GPU, no embeddings model, no network.

## Status

| Module | State |
|---|---|
| `chunker.py`: structure-aware chunks with exact line ranges and SHA-256 hashes | done |
| `retriever.py`: hybrid ranking and incremental re-indexing | done |
| `synthesizer.py`: extractive answers with citations | next |
| `main.py`: `POST /index`, `POST /query`, `GET /stats` | next |

## Quick start

```bash
python -m venv .venv
source .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

```python
from docugraph.retriever import DocuGraphIndex

idx = DocuGraphIndex("docugraph.db")
print(idx.index_directory("./docs"))        # unchanged files are skipped on re-runs
for hit in idx.search("how do I install", top_k=3):
    print(hit.chunk.citation, round(hit.score, 4))
```
