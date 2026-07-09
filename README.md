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
opsdoc-search-cli init data/knowledge.db
opsdoc-search-cli ingest data/knowledge.db documents/raw
opsdoc-search-cli search data/knowledge.db "backup restore procedure" --mode hybrid
```

If `python -m venv` is unavailable on Ubuntu/Debian, use `uv` instead:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e .[docs,test]
```

On Windows PowerShell, quote the editable install target so the extras are not treated as a wildcard pattern:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -e ".[docs,test]"
```

## PyQt5 desktop app

The primary interface is now the PyQt5 desktop app:

```bash
opsdoc-search
```

The app lets you choose the SQLite database, initialize it, ingest a document directory, view database quality stats, and run keyword/vector/hybrid searches without using CLI arguments. Long-running ingest and search work runs in a background Qt worker so the window stays responsive.

On Windows, `opsdoc-search` is installed as a GUI script so launching it does not leave an extra console window open. In the portable project layout, the GUI detects the project root from `.venv-win\Scripts\opsdoc-search.exe` so the bundled local embedding model is found at `models\bge-small-en-v1.5` even when launched from a shortcut.

The legacy Typer CLI is still available for scripts and tests as:

```bash
opsdoc-search-cli init data/knowledge.db
opsdoc-search-cli ingest data/knowledge.db documents/raw
opsdoc-search-cli search data/knowledge.db "backup restore procedure" --mode hybrid
```

## Local embedding model

This project is designed to run exclusively offline. Ingest and vector/hybrid search always use the local BGE model at:

```text
models/bge-small-en-v1.5
```

Keep that directory with the project when copying it to another machine or USB drive. The CLI intentionally does not expose provider/model flags; this keeps every database built with one consistent embedding model.

Rebuild the database after changing the document corpus:

```bash
opsdoc-search-cli init data/knowledge-bge.db
opsdoc-search-cli ingest data/knowledge-bge.db documents/raw
```

Search the rebuilt database:

```bash
opsdoc-search-cli search data/knowledge-bge.db "material control and accounting records" --mode hybrid
```

Machine-readable JSON output for integrations:

```bash
opsdoc-search-cli search data/knowledge-bge.db "material control and accounting records" --mode hybrid --format json
```

Vector and hybrid search validate that the local embedding model matches the embeddings stored in the database. If a database was built with an older test/hash embedder or a different model path, rebuild it with `opsdoc-search-cli ingest`.

## Fine-tuning the embedding model

You can fine-tune the bundled sentence-transformers model with query/positive training pairs. Create a JSON Lines file where each line has the search text that should find a relevant chunk:

```jsonl
{"query": "backup proof", "positive": "Restore evidence must be recorded."}
{"query": "valve lineup", "positive": "Operators verify valve alignment before startup."}
```

Run fine-tuning into a new local model directory:

```bash
opsdoc-search-cli finetune training-pairs.jsonl models/bge-small-en-v1.5-finetuned --base-model models/bge-small-en-v1.5 --epochs 1
```

Before replacing the bundled model, evaluate the tuned model against the current corpus. Evaluation embeds chunk text on the fly with the model under test, so it does not depend on or replace the embeddings already stored in the SQLite database:

```bash
opsdoc-search-cli evaluate data/knowledge-bge.db eval-pairs.jsonl --model models/bge-small-en-v1.5 --k 1 --k 5 --k 10
opsdoc-search-cli evaluate data/knowledge-bge.db eval-pairs.jsonl --model models/bge-small-en-v1.5-finetuned --k 1 --k 5 --k 10 --format json
```

The evaluation JSONL uses the same `{query, positive}` shape. The command reports `recall@k` and `mrr@k`, plus per-query hit ranks so you can compare the base and tuned models before deciding to swap models.

To use the tuned model with the current fixed-model CLI, replace `models/bge-small-en-v1.5` with the tuned output, then rebuild the database so every chunk is embedded with the same tuned model:

```bash
mv models/bge-small-en-v1.5 models/bge-small-en-v1.5-base
mv models/bge-small-en-v1.5-finetuned models/bge-small-en-v1.5
opsdoc-search-cli init data/knowledge-bge.db
opsdoc-search-cli ingest data/knowledge-bge.db documents/raw
```

Keyword-only search stays available and does not load the embedding model:

```bash
opsdoc-search-cli search data/knowledge-bge.db "material control and accounting records" --mode keyword
```

Inspect database quality after ingest:

```bash
opsdoc-search-cli stats data/knowledge-bge.db
opsdoc-search-cli stats data/knowledge-bge.db --format json
```

The stats command reports document count, chunk count, file-type counts, embedding models/dimensions, chunks missing page numbers, PDF chunks missing page numbers, and chunks missing embeddings.
