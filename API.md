# Phase 7 — API, CLI, CSV Exports & Report Payload

The FastAPI app and the CLI call the same functions in `src/api/services.py`.
Neither sends email; `/report/summary` only returns a Gmail-ready payload. The
Phase 8 n8n workflow that delivers it is documented in `README.md`; the
Streamlit UI can trigger that workflow through its webhook (see `UI.md`).

## Start the API

```powershell
python -m pip install -e .
python -m src.api.cli ingest
uvicorn src.api.app:app --reload
```

Interactive docs are at `http://127.0.0.1:8000/docs`.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /ingest` | Ingest/index `CORPUS_DIR` (JSON body) or uploaded CSV/Markdown files (multipart) |
| `POST /analyze` | Eight grounded questions, theme ranking, constraint gate, evidence log |
| `GET /export/csv?type=insights\|opportunities\|evidence_log` | Download a CSV for a run |
| `GET /report/summary?format=html\|markdown` | Gmail-ready subject/body payload |

`run_id` is optional on the two GET endpoints; it defaults to the most recent
`/analyze` run in the process. Runs are held in memory, so restart the process
after a deploy and call `/analyze` again before exporting.

### Examples

```powershell
curl -X POST http://127.0.0.1:8000/ingest -H "Content-Type: application/json" -d "{}"

curl -X POST http://127.0.0.1:8000/analyze -H "Content-Type: application/json" -d @analyze.json

curl "http://127.0.0.1:8000/export/csv?type=insights" -o insights.csv
curl "http://127.0.0.1:8000/export/csv?type=opportunities&bom=true" -o opportunities.csv
curl "http://127.0.0.1:8000/export/csv?type=evidence_log" -o evidence_log.csv

curl "http://127.0.0.1:8000/report/summary?format=html"
```

Example `analyze.json`:

```json
{
  "question_id": "all",
  "filters": {"city": "Bengaluru", "service_category": "plumbing"},
  "top_k": 20,
  "include_opportunities": true,
  "dry_run": false,
  "candidate_ideas": ["offer a discount"]
}
```

Uploaded files can be sent instead:

```powershell
curl -F "files=@docs/play_store_reviews.csv" -F "source_hint=play" http://127.0.0.1:8000/ingest
```

Every insight, opportunity, rejection and evidence-log row carries the full
traceability fields: `doc_id`, `chunk_id`, `source_platform`, `city`,
`service_category`, `source_url`, and the verbatim `quote`.

## CLI

```powershell
python -m src.api.cli --help
python -m src.api.cli ingest
python -m src.api.cli analyze --dry-run --opportunities --json-report > run.json
python -m src.api.cli eval --min-recall 0.8
python -m src.api.cli export --type insights --input run.json --bom
python -m src.api.cli export --type all --input run.json --output data/exports --bom
python -m src.api.cli export --type evidence_log --output data/exports/evidence_log.csv
python -m src.api.cli report --format markdown --input run.json --output report.md
python -m src.api.cli export-chunks --limit 5
```

`--type all` writes `insights.csv`, `opportunities.csv` and `evidence_log.csv`
into `--output` (default `data/exports/`). Otherwise `export` and `report` use
the most recent in-process run. Pass `--input` with a saved `AnalyzeResponse`
JSON to work across processes, or let them run a fresh offline analysis
automatically when no run exists.

CSV exports use deterministic column order, UTF-8 encoding, and add a BOM with
`bom=true` (API) or `--bom` (CLI) for Excel.

## Verification

```powershell
python -m pytest tests/test_api.py -q
python -m pytest -q
python -m eval.run_eval
```
