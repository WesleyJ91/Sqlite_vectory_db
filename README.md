# sqlite-procedure-search

Portable offline search for requirements and operating-procedure documents with plain Python `sqlite3`.

No `sqlite-vec` or `sqlite-vss` is required.

The tool uses:

- SQLite tables for documents and chunks
- SQLite FTS5 for keyword search
- NumPy vectors stored as regular SQLite BLOBs
- Python cosine/dot-product similarity for vector reranking
- Hybrid search that combines keyword and vector scores
- A local `BAAI/bge-small-en-v1.5` sentence-transformers model stored at `models/bge-small-en-v1.5`
- Text extraction for `.txt`, `.md`, text-based `.pdf`, and `.docx` files
- PDF page-number metadata and simple section-heading detection for traceable citations

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .[docs,test]
opsdoc-search init data/knowledge.db
opsdoc-search ingest data/knowledge.db documents/raw
opsdoc-search search data/knowledge.db "backup restore procedure" --mode hybrid
```

If `python -m venv` is unavailable on Ubuntu/Debian, use `uv` instead:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e .[docs,test]
```

## Local embedding model

This project is designed to run exclusively offline. Ingest and vector/hybrid search always use the local BGE model at:

```text
models/bge-small-en-v1.5
```

Keep that directory with the project when copying it to another machine or USB drive. The CLI intentionally does not expose provider/model flags; this keeps every database built with one consistent embedding model.

Rebuild the database after changing the document corpus:

```bash
opsdoc-search init data/knowledge-bge.db
opsdoc-search ingest data/knowledge-bge.db documents/raw
```

Search the rebuilt database:

```bash
opsdoc-search search data/knowledge-bge.db "material control and accounting records" --mode hybrid
```

Machine-readable JSON output for integrations:

```bash
opsdoc-search search data/knowledge-bge.db "material control and accounting records" --mode hybrid --format json
```

Vector and hybrid search validate that the local embedding model matches the embeddings stored in the database. If a database was built with an older test/hash embedder or a different model path, rebuild it with `opsdoc-search ingest`.

Keyword-only search stays available and does not load the embedding model:

```bash
opsdoc-search search data/knowledge-bge.db "material control and accounting records" --mode keyword
```

Inspect database quality after ingest:

```bash
opsdoc-search stats data/knowledge-bge.db
opsdoc-search stats data/knowledge-bge.db --format json
```

The stats command reports document count, chunk count, file-type counts, embedding models/dimensions, chunks missing page numbers, PDF chunks missing page numbers, and chunks missing embeddings.
