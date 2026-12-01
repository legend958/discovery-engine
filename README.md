# Urban Company Discovery Engine

Bias-aware RAG over customer reviews for repeat-booking research. The engine
answers eight grounded questions, ranks **customer-side-only** opportunities,
and links every insight, theme, score and rejection to verbatim evidence. Each
opportunity carries a **focus hypothesis**, a **target segment** and a written
justification based on the available discovery evidence; these are hypotheses
to validate, not measured lifts.

> It never sends email. `GET /report/summary` returns a Gmail-ready payload and
> the n8n workflow in `n8n/discovery_report_workflow.json` delivers it (ADR-5).

Detailed interface docs: [API.md](API.md) and [UI.md](UI.md).

## 1. Prerequisites

- Python 3.11+
- Groq API key for live analysis (optional — `--dry-run` / `dry_run: true` works offline)
- `yt-dlp` only if you need to regenerate the YouTube CSV
- n8n with a Gmail OAuth2 credential only if you want scheduled email delivery

Install:

```powershell
python -m pip install -e ".[dev]"
cp .env.example .env
```

Edit `.env` (see `.env.example`): the validated setup uses
`LLM_PROVIDER=groq`, `LLM_MODEL=qwen/qwen3.8-27b` and `GROQ_API_KEY`.
Embeddings are computed locally and deterministically during indexing; no
embedding API key is needed. Copy any Groq key into `.env` only — `.env` is
git-ignored.

## 2. Corpus and indexing

`CORPUS_DIR=docs` is the corpus root. All 27 CSV files are user-review exports
and are ingested; `problemstatement.txt` and `fetch_youtube_comments.py` are
not ingestion inputs. The shareholder-letter Markdown supplies macro context.

YouTube comments were generated from `docs/fetch_youtube_comments.py`:

```powershell
python -m pip install yt-dlp
cd docs
python fetch_youtube_comments.py
cd ..
python -m src.api.cli ingest
```

This writes `docs/urban_company_youtube_comments.csv` (370 comments across six
videos) and the ignored `docs/yt_comments_raw/` cache. The loader tolerates a
missing YouTube CSV and reports it as an observability gap instead of failing.

Indexing writes ChromaDB vectors, SQLite metadata and a BM25 index under
`.store/`. To refresh the text/embedding inspection files:

```powershell
python -m src.api.cli export-chunks
```

## 3. CLI

```powershell
python -m src.api.cli ingest
python -m src.api.cli analyze --dry-run --opportunities --json-report > run.json
python -m src.api.cli analyze --city Bengaluru --service-category plumbing
python -m src.api.cli eval --min-recall 0.8
python -m src.api.cli export --type all --input run.json --output data/exports --bom
python -m src.api.cli export --type evidence_log --output data/exports/evidence_log.csv
python -m src.api.cli report --format html --input run.json --output report.html
```

`export --type all` writes `insights.csv`, `opportunities.csv` and
`evidence_log.csv` into `--output` (default `data/exports/`). `--bom` adds a
UTF-8 BOM for Excel. `export` and `report` reuse the latest in-process run;
`--input run.json` lets you work across processes using a saved
`AnalyzeResponse`.

All CLI commands delegate to `src/api/services.py`, the same functions the API
uses (ADR-2), so HTTP and CLI behavior cannot drift apart.

## 4. API

```powershell
uvicorn src.api.app:app --reload
```

Swagger UI: `http://127.0.0.1:8000/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `POST /ingest` | Index `CORPUS_DIR` (JSON) or uploaded CSV/Markdown files (multipart) |
| `POST /analyze` | Eight grounded questions, ranking, constraint gate, evidence log |
| `GET /export/csv?type=insights\|opportunities\|evidence_log` | Download one CSV |
| `GET /report/summary?format=html\|markdown` | Gmail-ready subject/body payload |

```powershell
curl -X POST http://127.0.0.1:8000/ingest -H "Content-Type: application/json" -d "{}"
curl -X POST http://127.0.0.1:8000/analyze -H "Content-Type: application/json" -d "{\"dry_run\":true,\"include_opportunities\":true}"
curl "http://127.0.0.1:8000/export/csv?type=insights" -o insights.csv
curl "http://127.0.0.1:8000/report/summary?format=html"
```

The `run_id` returned by `/analyze` may be passed to the two GET endpoints.
Runs are held **in memory**: do not restart the API between `/analyze` and the
exports/report, and do not reuse a `run_id` from a previous process.

## 5. n8n report workflow

1. Start the API and leave it running for the whole workflow execution.
2. In n8n, import `n8n/discovery_report_workflow.json` (**Workflows → Import from File**).
3. Open **Workflow Config** and replace the placeholders:
   - `baseUrl` — `http://localhost:8000` for host n8n; `http://host.docker.internal:8000` for Docker; a reachable deployed URL in production.
   - `recipient` — your test email address.
   - `dryRun` — `true` for the offline analyst; `false` for Groq (requires the API process to have a valid key).
   - `topK` — retrieval depth (20 by default).
4. Open **Send Report** and select a Gmail OAuth2 credential. In Google Cloud,
   enable the Gmail API, create an OAuth client, allow the `gmail.send` scope,
   and add the credential in n8n **Credentials → Gmail account**.
5. Execute the workflow manually. Expect one email containing the HTML report
   and three CSV attachments (`insights.csv`, `opportunities.csv`,
   `evidence_log.csv`).

The workflow calls `/analyze`, passes its `run_id` to each export and to the
report node, stages each CSV as a named binary property, and combines them in
**Prepare Email** before the Gmail node. All four branches (three CSVs plus the
report) feed into the single input of **Prepare Email**; its Code node returns
nothing until all four have produced data, then emits exactly one email. No
credential IDs or API keys are stored in the JSON. To schedule it, replace
**Manual Trigger** with a Schedule Trigger and reconnect it to **Workflow
Config**.

### Triggering it from the UI

The same workflow also starts from the **Report Request** webhook node. Activate
the workflow, copy the production webhook URL from that node, and put it in
`.env` as `N8N_WEBHOOK_URL`. Also set `ENGINE_PUBLIC_URL` to the public address
the workflow can use to reach this API (a Cloudflare tunnel URL in this setup)
and `DEFAULT_REPORT_RECIPIENT`. These settings are hidden from end users. The
Streamlit **Reports & email** tab shows only a recipient email field and a
**Send email** button; it POSTs the chosen question, filters, `topK`, `dryRun`,
candidate ideas and recipient to the configured workflow. **Workflow Config**
reads those values from the webhook body, falling back to safe defaults for
manual runs. See `UI.md` for details. The webhook URL should be kept private.

### Verify the chain without Gmail

With the API running:

```powershell
$run = (Invoke-RestMethod -Method Post http://127.0.0.1:8000/analyze -ContentType application/json -Body '{"dry_run":true}')
Invoke-WebRequest "http://127.0.0.1:8000/export/csv?type=insights&run_id=$($run.run_id)" -OutFile insights.csv
Invoke-WebRequest "http://127.0.0.1:8000/export/csv?type=opportunities&run_id=$($run.run_id)" -OutFile opportunities.csv
Invoke-WebRequest "http://127.0.0.1:8000/export/csv?type=evidence_log&run_id=$($run.run_id)" -OutFile evidence_log.csv
Invoke-RestMethod "http://127.0.0.1:8000/report/summary?format=html&run_id=$($run.run_id)"
```

## 6. Evaluation and acceptance

```powershell
python -m eval.run_eval
python -m pytest -q
```

`eval/report.json` records the eight gates: groundedness, 1:1 evidence-log
linkage, retrieval recall, required citations, stratified balance, constraint
compliance, theme coverage and raw-vs-stratified comparison. The last gate
records the bias check: raw top-k one-star share versus stratified top-k.

| Success criterion | Verification |
|---|---|
| SC-1 groundedness | Eval gate `groundedness=PASS`; 0 fabricated quotes / ungrounded claims |
| SC-2 constraint compliance | Eval gate `constraint_compliance=PASS`; prohibited ideas logged with rejection reasons |
| SC-3 retrieval | Eval gates `retrieval_recall`, `stratification_balance`, `raw_vs_stratified_included` |
| SC-4 traceability | Every insight/theme/score/rejection carries `doc_id`, `chunk_id`, platform, city, category, URL and verbatim quote; CSV exports preserve them |
| SC-5 end-to-end | `ingest` → `eval` → `export --type all` → all API endpoints; `tests/test_e2e.py` validates the workflow wiring and the local API chain |

### Phase 8 verification status

Verified: workflow JSON structure and wiring tests, local `POST /analyze` → three
CSV downloads → HTML report chain, CLI `export --type all`, the full pytest/eval
suites, and a manual n8n Cloud run that delivered the report with three CSV
attachments to Gmail. The engine was exposed to n8n through a temporary
Cloudflare tunnel; if that URL expires, restart the tunnel and update
**Workflow Config** `baseUrl`.

## 7. Troubleshooting

- **`unknown run id`** — the API process restarted, or the n8n `baseUrl` points
  to a different process. Call `/analyze` again in the same process.
- **Groq 403 / `model_not_found`** — confirm `LLM_PROVIDER=groq`, a valid
  `GROQ_API_KEY`, and a currently available `LLM_MODEL`. Use `dry_run: true` to
  bypass the provider entirely.
- **`no youtube evidence in top-k`** — check the query/filter first. If
  `docs/urban_company_youtube_comments.csv` is missing, run the helper in
  section 2 and re-index.
- **Excel shows garbled quotes** — add `bom=true` to `/export/csv` or `--bom`
  to the CLI export.
