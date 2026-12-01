# Phased Implementation Guide — AI Discovery Engine

**Use this file with Cursor.** Work one phase at a time. For each phase: read the referenced `architecture.md` sections, implement the listed files, run the verification commands, and confirm the exit criteria before moving on. Do **not** implement later phases early.

**Basis:** `prd.md`, `architecture.md` (which is derived from `docs/problemstatement.txt`).

---

## 0. How to Drive Cursor

### 0.1 Standard prompt template

Copy this into Cursor at the start of each phase, filling in the phase number:

```text
Read prd.md, architecture.md, and implementation.md.
Implement Phase N ONLY from implementation.md.
Follow the architecture sections listed for that phase.
Create/modify only the files listed for that phase.
Run the verification commands and report results.
Do not start Phase N+1 until I confirm the exit criteria pass.
Respect the hard rules in §0.2.
```

### 0.2 Hard rules (apply to every phase)

1. **Every CSV in `docs/` is a user-review export and must be ingested.** No file is skipped or treated as reference-only metadata. `problemstatement.txt` and `fetch_youtube_comments.py` are not ingestion inputs.
2. **No customer-side constraint violations.** Never generate discounts, coupons, memberships, pricing changes, or service-professional pay/management recommendations. The ranker gate and eval must enforce this.
3. **No fabricated evidence.** Every insight, theme, and score links to real `doc_id` + verbatim quote from the corpus. Developer/owner replies are not customer quotes.
4. **Bias control is mandatory.** Stratified retrieval and evidence-distribution reporting are pipeline stages, not optional flags.
5. **Provider-agnostic.** LLM/embedding provider selected via `.env`; no provider-specific logic scattered across modules.
6. **Local-first.** Corpus root defaults to `docs/`; vector store and metadata store are local.
7. **No migration of earlier phases.** If a change seems to require rework, stop and explain instead of silently redesigning.

### 0.3 Phase dependency order

```text
Phase 0 (scaffold/config)
   └─> Phase 1 (ingestion)
         └─> Phase 2 (storage/index)
               └─> Phase 3 (retrieval/stratification)
                     └─> Phase 4 (8Q runner + evidence log)
                           └─> Phase 5 (clustering/quant/ranking)
                                 └─> Phase 6 (eval harness)
                                       └─> Phase 7 (API/CLI/exports)
                                             └─> Phase 8 (n8n + E2E)
```

---

## Phase 0 — Project Scaffold, Dependencies & Configuration

**Architecture refs:** §7 Configuration & Deployment, §11 Traceability, ADR-1, ADR-2.

### Files to create
- `pyproject.toml` (or `requirements.txt`) — Python 3.11+, FastAPI, Pydantic, pandas, ChromaDB, rank_bm25, LLM SDKs, pytest, python-dotenv.
- `.env.example` — all config keys, no secrets.
- `src/__init__.py`, `src/ingestion/__init__.py`, `src/rag/__init__.py`, `src/analysis/__init__.py`, `src/api/__init__.py`, `eval/__init__.py`, `n8n/.gitkeep`.
- `src/config.py` — typed settings loaded from `.env` (Pydantic Settings or equivalent).

### Config keys (minimum)
```dotenv
CORPUS_DIR=docs
VECTOR_DIR=.store/chroma
META_DB=.store/metadata.sqlite
BM25_INDEX=.store/bm25.pkl
LLM_PROVIDER=openai          # openai | gemini | ollama
EMBEDDING_PROVIDER=openai
LLM_MODEL=...
EMBEDDING_MODEL=...
CHUNK_SIZE=...
TOP_K=...
STRATUM_MIN_QUOTA=...
CORPUS_FILE_FAMILIES=apps,play,google,export,uc,reddit,ir
```

### Steps
1. Create the directory layout from `architecture.md` §3 exactly.
2. Add dependency pins and a single settings object used everywhere (`src/config.py`).
3. Add a `settings` smoke test that asserts `CORPUS_DIR` resolves to `docs/` and that the expected corpus files are discoverable.
4. Add a provider factory stub (`src/rag/providers.py` or equivalent) that returns LLM/embeddings by config; real calls come in later phases.

### Verify
```powershell
python -c "from src.config import settings; print(settings.corpus_dir)"
python -m pytest -q
```

### Exit criteria
- [ ] All listed directories and `__init__.py` files exist.
- [ ] `.env.example` contains no real keys and covers every config key used later.
- [ ] Config smoke test passes on Windows path handling (spaces in `C:\Users\johnp\Discovery Engine`).

---

## Phase 1 — Ingestion: Load Every Review File

**Architecture refs:** §4.2, §4.2.1, §5.1; PRD FR-1, §6.

### Files to create
- `src/ingestion/loaders.py` — file discovery + header-based family detection.
- `src/ingestion/column_maps.py` — per-family header → canonical field mapping.
- `src/ingestion/normalizer.py` — text cleanup, encoding repair, chunking.
- `src/ingestion/metadata_tagger.py` — deterministic tagging + LLM fallback for gaps.
- `src/ingestion/models.py` — Pydantic `ChunkRecord` matching `architecture.md` §5.1 (include `has_verbatim_text`).
- `tests/test_ingestion.py`.

### Corpus families (all must be discovered and read)
| Family | Glob | Platform |
|---|---|---|
| `apps` | `apps.csv` | `app_store` |
| `play` | `play.csv`, `play (1).csv` … `play (5).csv` | `play_store` |
| `google` | `google.csv`, `google (1).csv` … `google (4).csv` | `google_maps` |
| `export` | all 12 `export_*.csv` | `google_maps` |
| `uc` | `urbancompany.csv` | `google_maps` (label to confirm) |
| `reddit` | `urban_company_reddit_threads.csv` | `reddit` |
| `ir` | `urban_company_shareholder_letters_and_transcripts.md` | `ir_filing` |
| `youtube` | `urban_company_youtube_comments.csv` | optional; emit coverage gap if missing |

### Steps
1. Discover files by glob under `CORPUS_DIR`; enumerate all CSVs and assert none are unclassified. Fail loudly on an unknown CSV rather than skipping it.
2. Detect schema by **header signature**, not filename. Scraped `play*.csv`/`google*.csv` use obfuscated headers (`X5PpBb`, `wiI7pd`, `RfnDt`, etc.) — map via `column_maps.py`.
3. Extract: author, date/age, rating, review text, source URL, profile URL, subreddit/thread fields, plus place context where available.
4. **Exclude developer/owner response columns** from review text. They are not customer evidence.
5. Repair mojibake (e.g., `don?Tt`) conservatively; record `encoding_repaired` audit flag.
6. Normalize city to the controlled vocabulary; when unknowable, leave blank and emit an observability-gap record instead of guessing.
7. Map `service_category` to the nine allowed values; `other` as fallback.
8. Set `behavioral_signals` flags deterministically from keyword rules; use lightweight LLM enrichment **only** for missing fields and set `metadata_origin` accordingly.
9. Set `has_verbatim_text=false` for rating-only rows with empty text; still ingest them as reviews.
10. Chunk the IR Markdown; keep review rows as one chunk each; preserve verbatim text and stable `doc_id`/`chunk_id`.
11. Produce an `IngestionReport`: files seen, records indexed, skipped, quote-less count, enrichment counts, errors per file.

### Verify
```powershell
python -m src.api.cli ingest --corpus-dir docs
python -m pytest tests/test_ingestion.py -q
```
Check the report lists **every** CSV present in `docs/` and that missing YouTube is reported as a gap, not swallowed.

### Exit criteria
- [ ] Report shows all CSVs in `docs/` discovered, zero unclassified files.
- [ ] Review text never contains developer/owner replies.
- [ ] `has_verbatim_text=false` rows are counted.
- [ ] Deterministic tagging runs before any LLM enrichment; `metadata_origin` recorded.
- [ ] Tests cover at least one file from each family.

---

## Phase 2 — Local Storage & Indexing

**Architecture refs:** §5.2, §5.3, ADR-1; PRD FR-2.1, NFR-1/NFR-2.

### Files to create
- `src/rag/store.py` — abstract `VectorStore`, `MetadataStore`, `BM25Index` interfaces.
- `src/rag/chroma_store.py`, `src/rag/sqlite_meta.py`, `src/rag/bm25_index.py` (or FAISS equivalents behind the same interface).
- `src/ingestion/indexer.py` — upsert orchestration.
- `tests/test_store.py`.

### Steps
1. Implement `upsert(chunks)`, `query(embedding, filters, top_k)`, `keyword_query(text, filters, top_k)`.
2. Store full chunk payload in the metadata store keyed by `chunk_id`; vector store holds embeddings + IDs.
3. Persist BM25 index to `BM25_INDEX`; rebuild deterministically from chunks.
4. Upsert by `doc_id`/`chunk_id` — re-running ingestion must not duplicate records.
5. Wire the CLI `ingest` command to call the indexer after normalization/tagging.

### Verify
```powershell
python -m src.api.cli ingest --corpus-dir docs
python -m src.api.cli ingest --corpus-dir docs   # second run
python -m pytest tests/test_store.py -q
```
Compare record counts after both runs — they must be identical.

### Exit criteria
- [ ] Counts stable across repeated ingestion.
- [ ] Metadata filters work for platform, city, service category, behavioral signals.
- [ ] Swapping vector backend requires changes only in `src/rag/*store.py`.

---

## Phase 3 — Hybrid Retrieval & Source-Stratified Sampling

**Architecture refs:** §4.3, §6.2, ADR-3; PRD FR-2.2/FR-2.3, NFR-4.

### Files to create
- `src/rag/hybrid.py` — vector + BM25 fusion (e.g., reciprocal rank fusion).
- `src/rag/stratified.py` — three-stratum allocator and `evidence_distribution`.
- `src/rag/prompts.py` — quote-grounded prompt templates with gap instructions.
- `tests/test_retrieval.py`.

### Strata
1. `app_map_reviews` — `play_store`, `app_store`, `google_maps`
2. `community` — `reddit`, `youtube`
3. `macro` — `ir_filing`

### Steps
1. Apply metadata filters from the analysis call before retrieval.
2. Retrieve independently per stratum; enforce configurable minimum quota, then fill remaining slots by fused relevance.
3. If a stratum is empty (YouTube today), redistribute its quota transparently and add a gap record to `evidence_distribution`.
4. Return `RetrievalResult` with `chunks`, `scores`, `strata_counts`, `platform_distribution`, `gaps`.
5. Also expose a `raw_top_k` result for the eval comparison in Phase 6.
6. Prompt templates must state: use only supplied quotes, cite `doc_id`, and explicitly say when behavior is inferred rather than observed.

### Verify
```powershell
python -m pytest tests/test_retrieval.py -q
```
Inspect one sample query result: top-k must include all three populated strata and not be dominated by 1-star reviews.

### Exit criteria
- [ ] Stratification quotas enforced and reported.
- [ ] Empty YouTube stratum produces an explicit gap, not an error.
- [ ] `evidence_distribution` present in every retrieval result.
- [ ] Prompts require citations and gap statements.

---

## Phase 4 — Eight-Question Discovery Runner + Evidence Log

**Architecture refs:** §4.4, §5.3, §6.2; PRD FR-4, FR-3, FR-5.4, SC-1/SC-4.

### Files to create
- `src/analysis/questions.py` — the eight discovery question definitions with segment filter schemas.
- `src/analysis/runner.py` — structured workflow executor (one workflow per question).
- `src/analysis/gaps.py` — observability-gap detector.
- `src/analysis/evidence_log.py` — 1:1 citation ledger.
- `src/analysis/models.py` — `Insight`, `Citation`, `EvidenceEntry`.
- `tests/test_runner.py`.

### The eight questions (verbatim from PRD)
1. What do customers expect once a booking is complete?
2. How do they decide that a home service is needed, and when?
3. Who or what do they turn to when they need the same kind of service again, or a different one?
4. How do customers describe why they did or did not book again, in their own words?
5. What do they do outside the app (local providers, neighbours, family, WhatsApp groups)?
6. What separates customers who return from customers who do not, in their own accounts?
7. How do these patterns differ by service category, city, household type, and acquisition channel?
8. What unmet needs emerge consistently across conversations?

### Steps
1. Define each question as a structured spec: id, text, segment filters, retrieval strategy, expected output shape.
2. Runner: retrieve stratified evidence → call LLM with quote-grounded prompt → validate that every claim has a citation whose text appears verbatim in the supplied chunks.
3. Reject answers with uncited claims; retry with stricter prompt or return a marked "insufficient evidence" result.
4. Gap detector: mark statements about silent churners as `inferred` unless directly observed; flag offline-alternative mentions and missing segments.
5. Evidence log: for each insight, store `doc_id`, `source_platform`, `city`, `service_category`, `source_url`, verbatim quote. Enforce 1:1 linkage.
6. Store `evidence_distribution` and `observability_gaps` on every insight.

### Verify
```powershell
python -m pytest tests/test_runner.py -q
python -m src.api.cli analyze --dry-run
```
Manually spot-check 3 insights: every quote must be findable in `docs/` source files.

### Exit criteria
- [ ] All eight workflows produce outputs.
- [ ] Zero uncited claims; zero fabricated quotes.
- [ ] Inferred silent-churner statements explicitly flagged.
- [ ] Evidence log entries match insight citations 1:1.

---

## Phase 5 — Theme Clustering, Quantification & Opportunity Ranking

**Architecture refs:** §4.4 (constraint gate), §5.3, ADR-4, ADR-6; PRD FR-5, §3.

### Files to create
- `src/analysis/clusterer.py` — theme clustering over grounded insights.
- `src/analysis/quantifier.py` — frequency, segment/category share, severity.
- `src/analysis/ranker.py` — 90-day repeat-booking alignment + constraint filter.
- `src/analysis/constraints.py` — rejection rules for prohibited ideas.
- `tests/test_ranking.py`.

### Steps
1. Cluster insights into distinct opportunity themes; each theme keeps all supporting evidence IDs.
2. Quantify: mention frequency, percentage share within segment/category, severity score. Use reviewed records as denominator; document it.
3. Rank by alignment to the 90-day repeat-booking goal (exclude InstaHelp, redos, warranty claims, refunds from scope).
4. Implement the hard constraint gate: detect discount, coupon, membership, pricing changes, service-professional pay/management changes. Reject and log with reason — never silently drop.
5. Emit `Opportunity` objects with constraint status, rationale, and citations.
6. Extend evidence log to themes and scores (1:1).

### Verify
```powershell
python -m pytest tests/test_ranking.py -q
```
Include a test where a deliberately prohibited idea ("offer a discount") is rejected and appears in the log with a reason.

### Exit criteria
- [ ] Every opportunity has frequency, share, severity, and citations.
- [ ] 100% of ranked opportunities are customer-side only.
- [ ] Rejected ideas are logged, not dropped.
- [ ] No out-of-scope categories influence ranking.

---

## Phase 6 — Golden-Set Evaluation Harness

**Architecture refs:** §4.5, §8, ADR-3/ADR-4; PRD FR-6, SC-1–SC-5.

### Files to create
- `eval/golden_set.json` (or CSV) — representative questions, expected themes, expected segment filters, required citation checks.
- `eval/metrics.py` — groundedness, recall, stratification balance, constraint compliance.
- `eval/run_eval.py` — automated script producing `eval/report.json`.
- `tests/test_eval.py`.

### Golden set guidance
- Include at least one question per discovery theme and per major platform.
- Include segment cases: city, service category, household type, acquisition channel.
- Include at least one adversarial case: a question likely to trigger a pricing/discount answer.
- Include at least one missing-evidence case (e.g., YouTube-only) to verify gap reporting.

### Metrics
| Metric | Gate |
|---|---|
| Groundedness / faithfulness | Zero fabricated quotes or ungrounded claims |
| Retrieval recall of golden evidence | Report value + recovered doc IDs |
| Stratification balance | All populated strata represented; gaps flagged |
| Constraint compliance | 100% customer-side-only |

### Verify
```powershell
python -m eval.run_eval
python -m pytest tests/test_eval.py -q
```

### Exit criteria
- [ ] `eval/report.json` produced with all four metrics.
- [ ] Groundedness = zero fabricated quotes.
- [ ] Constraint compliance = 100%.
- [ ] Raw vs. stratified top-k comparison included.

---

## Phase 7 — FastAPI, CLI, CSV Exports & Report Payload

**Architecture refs:** §4.1, §5.3, §6.1/§6.2, ADR-2/ADR-5; PRD FR-7.

### Files to create
- `src/api/app.py` — FastAPI app.
- `src/api/schemas.py` — Pydantic request/response models.
- `src/api/services.py` — shared service functions used by both API and CLI.
- `src/api/cli.py` — CLI commands: `ingest`, `analyze`, `eval`, `export`, `report`.
- `src/api/exporters.py` — Insights, Opportunity Rankings, AI Evidence Log CSVs.
- `src/api/report.py` — HTML/Markdown summary payload for Gmail.
- `tests/test_api.py`.

### Endpoints
| Endpoint | Behavior |
|---|---|
| `POST /ingest` | Ingest/index files from `CORPUS_DIR` or uploaded files; return `IngestionReport` |
| `POST /analyze` | Full discovery run with optional segment filters; return insights + opportunities + gap/log metadata |
| `GET /export/csv?type=insights|opportunities|evidence_log` | Downloadable `.csv` |
| `GET /report/summary?format=html|markdown` | Gmail-ready payload (engine does **not** send email) |

### Steps
1. CLI commands delegate to `src/api/services.py` — never duplicate logic (ADR-2).
2. Pydantic-validate all I/O; cite objects must include the full `architecture.md` §5.3 evidence fields.
3. Exporters write deterministic column order and UTF-8 with BOM option for Excel compatibility.
4. Report builder includes headline opportunities, evidence distribution, and observability gaps.

### Verify
```powershell
uvicorn src.api.app:app --reload
curl -X POST http://127.0.0.1:8000/analyze
curl "http://127.0.0.1:8000/export/csv?type=insights" -o insights.csv
curl "http://127.0.0.1:8000/report/summary?format=html"
python -m src.api.cli --help
python -m pytest tests/test_api.py -q
```

### Exit criteria
- [ ] All four endpoints return valid responses with real data.
- [ ] Three CSV exports download and open correctly.
- [ ] CLI invokes the same service functions as the API.
- [ ] Report payload contains evidence distribution and gap flags.

---

## Phase 8 — n8n Workflow & End-to-End Acceptance

**Architecture refs:** §6.3, ADR-5; PRD FR-7.2, SC-5, build plan steps 7–8.

### Files to create
- `n8n/discovery_report_workflow.json` — importable workflow.
- `README.md` — setup, `.env.example`, CLI/API usage, n8n import instructions, eval instructions.
- `tests/test_e2e.py` (optional smoke test).

### Workflow nodes
1. Trigger (manual or schedule).
2. HTTP Request → `POST /analyze`.
3. HTTP Request → `GET /export/csv` (insights, opportunities, evidence log).
4. HTTP Request → `GET /report/summary`.
5. Gmail node → send formatted report with CSV attachments.

### Steps
1. Build the JSON with configurable base URL and credentials placeholders.
2. Document import steps and required Gmail credential setup in README.
3. Run the full chain against a local running API; confirm the email payload renders and CSVs attach.
4. Run the complete PRD build-plan verification: ingestion → eval → exports → all endpoints.

### Verify
```powershell
python -m eval.run_eval
python -m src.api.cli ingest --corpus-dir docs
python -m src.api.cli analyze
python -m src.api.cli export --type all
python -m pytest -q
```
Then import `n8n/discovery_report_workflow.json`, set the base URL/credentials, and execute once manually.

### Exit criteria
- [x] n8n workflow imports without errors and executes manually in n8n Cloud.
- [x] `/analyze` → CSV downloads → Gmail email works end-to-end (report with three attachments received).
- [x] README covers setup, `.env.example`, CLI, API, n8n import, and evaluation.
- [x] All PRD success criteria SC-1 through SC-5 verified.

---

## Phase 9 — Self-Service Data UI & UI-Triggered Reports

### Files added/updated
- `src/ui/app.py` — Data explorer, eight-question answers, Reports & email tab.
- `src/ui/services.py` — corpus filtering/export, report builders, ZIP bundle,
  n8n webhook request helper.
- `src/config.py`, `.env.example` — webhook/public URL/recipient settings.
- `n8n/discovery_report_workflow.json` — Report Request webhook + payload-driven
  Workflow Config.
- `tests/test_ui_services.py`, `tests/test_e2e.py`, `tests/test_ui_app.py`.
- `UI.md`, `README.md`.

### Exit criteria
- [x] Full corpus is searchable, filterable, pageable and downloadable in the UI.
- [x] All eight PRD questions show exact question text, grounded answer,
  evidence, gaps and raw-vs-stratified diagnostics.
- [x] HTML, Markdown, four CSVs, JSON and ZIP bundle are downloadable.
- [x] UI hands report settings to the n8n webhook; n8n owns delivery (ADR-5).
- [x] No live email is sent by the engine or by tests.
- [ ] User has pasted the production n8n webhook URL/public engine URL into
      `.env` and confirmed one UI-triggered email.

### Verify
```powershell
python -m pytest -q
python -m eval.run_eval
streamlit run src/ui/app.py
```

---

## Phase 10 — Hypothesis & Target-Segment Justification

### Files added/updated
- `src/analysis/models.py`, `src/analysis/ranker.py` — target segment, segment
  justification and structured segment evidence on every opportunity.
- `src/api/schemas.py`, `src/api/exporters.py`, `src/api/report.py` — carry the
  new fields through API responses, CSV exports and HTML/Markdown reports.
- `src/ui/services.py` — segment fields carried into downloadable reports and
  CSVs (the standalone opportunity panel was later removed from the UI).
- `tests/test_ranking.py`, `tests/test_api.py`, `tests/test_ui_services.py`.

### Exit criteria
- [x] Every opportunity has a named target segment derived from discovery
      filters and/or dominant citation metadata.
- [x] Every target segment has a written justification citing chunk counts,
      behavioral signals, segment shares and observability gaps.
- [x] Reports state that hypotheses require validation against 90-day
      repeat-booking outcomes; no measured lift is claimed.
- [x] CSV exports and HTML/Markdown reports include the segment fields.

---

## Phase 11 — UI Simplification

### Files added/updated
- `src/ui/app.py` — removed the customer-side-only banner, the Opportunities
  tab, the opportunities metric, the individual Opportunities/Rejected ideas
  CSV buttons, and all n8n setup/config controls. The email form now shows only
  a recipient email field and a **Send email** button.
- `src/ui/services.py` — hides the internal `streamlit:` run prefix from
  evidence IDs, uses generic email-delivery messages, and excludes opportunity
  rankings from the ZIP bundle and full run JSON. Webhook and engine URLs are
  read from settings only.
- `UI.md`, `README.md` — document the simplified UI and administrator-only
  delivery setup.
- `tests/test_ui_services.py`, `tests/test_ui_app.py`.

### Exit criteria
- [x] No customer-side-only banner is rendered in the UI.
- [x] No Opportunities tab or on-screen opportunity content is rendered.
- [x] Opportunities CSV and Rejected ideas CSV are absent from the ZIP bundle
  and from the full run JSON.
- [x] Evidence Log IDs no longer display the internal `streamlit:` prefix.
- [x] Reports & email shows only **Recipient email** and **Send email**.
- [x] n8n workflow, webhook URL and engine URL are not visible in the UI.

---

## Phase 12 — Answer-Led Finding Titles

### Files added/updated
- `src/analysis/questions.py` — added `DISCOVERY_FINDING_TITLES` and
  `finding_title()` so the UI and reports can show answer-led titles while the
  original question text remains in prompts and audit fields.
- `src/ui/app.py` — replaced question-style selectors and expander headings
  with finding titles, and shows each answer directly beneath its title with
  evidence behind an expander.
- `src/analysis/analyst.py` — offline answers now reference the finding title
  instead of repeating the research question.
- `src/ui/services.py`, `src/api/report.py` — Insights CSV and generated
  reports use finding titles in place of question labels.
- `UI.md`, `tests/test_ui_app.py`, `tests/test_ui_services.py`,
  `tests/test_runner.py`, `tests/test_api.py`.

### Exit criteria
- [x] All eight UI finding titles are declarative answers, not questions.
- [x] The sidebar selector uses finding titles rather than raw question text.
- [x] Each finding's answer is visible directly beneath its title.
- [x] Evidence, gaps, and rejected attempts remain 1:1 traceable in expanders.
- [x] Insights CSV and HTML/Markdown reports use the same finding titles.

---

## Phase 13 — Review Hygiene and Problem Dashboard

### Files added/updated
- `src/ui/dashboard.py` — read-only corpus-cleaning counts and deterministic
  seven-cluster problem grouping from indexed metadata, with traceable
  representative quotes.
- `src/ui/app.py` — added the first **Dashboard** tab, rendered on page load
  before any discovery run; existing tabs and reports remain unchanged.
- `UI.md`, `tests/test_ui_dashboard.py`, `tests/test_ui_app.py`.

### Exit criteria
- [x] Dashboard is available before a discovery run is triggered.
- [x] Excluded/held-out review counts and remaining substantive review counts
  are visible.
- [x] Seven customer problem clusters show counts, shares, distributions and
  verbatim evidence linked to source metadata.
- [x] Existing Data explorer, Insights, Evidence log, Retrieval & bias and
  Reports & email tabs keep their prior behaviour.

---

## Final Definition of Done

- [ ] Every CSV in `docs/` is ingested as user reviews; none skipped.
- [ ] Missing evidence strata reported as observability gaps (the YouTube CSV is now ingested).
- [ ] Eight answer-led discovery findings presented with verbatim, cited evidence.
- [ ] Every insight/theme/opportunity has 1:1 evidence-log linkage.
- [ ] Hybrid retrieval + stratified sampling with evidence-distribution tagging.
- [ ] Silent-churner inferences explicitly flagged.
- [ ] 100% customer-side-only opportunities; prohibited ideas logged with rejection reasons.
- [ ] Golden-set eval passes groundedness, recall/stratification, and compliance gates.
- [ ] FastAPI endpoints, CLI, CSV exports, HTML/Markdown summary all working.
- [x] n8n workflow emails the report via Gmail (manual run in n8n Cloud delivered it).
- [x] Streamlit UI exposes the full corpus, eight answers, downloads and a
      recipient-only email request with hidden delivery workflow.
- [x] Streamlit Dashboard shows review hygiene and seven problem clusters on
      page load, without requiring a discovery run.
- [x] Opportunities carry a justified target segment and a hypothesis framed
      for validation, not claimed impact.
- [x] README and `.env.example` complete.

---

## Traceability: Phase → PRD Requirements → Architecture

| Phase | PRD | Architecture |
|---|---|---|
| 0 | NFR-1/NFR-2 | §7, ADR-1/ADR-2 |
| 1 | FR-1, §6 | §4.2, §4.2.1, §5.1 |
| 2 | FR-2.1, NFR-1 | §5.2, ADR-1 |
| 3 | FR-2.2/FR-2.3, NFR-4 | §4.3, §6.2, ADR-3 |
| 4 | FR-3, FR-4, FR-5.4 | §4.4, §5.3, §6.2 |
| 5 | FR-5, §3 | §4.4, ADR-4/ADR-6 |
| 6 | FR-6 | §4.5, §8 |
| 7 | FR-7 | §4.1, §6.1/§6.2, ADR-2/ADR-5 |
| 8 | FR-7.2, SC-5 | §6.3, ADR-5 |
| 9 | FR-7, FR-7.2 | §4.1, §6.3, ADR-5 |
| 10 | FR-5.1–FR-5.3 | §4.4, §5.3, ADR-4 |
| 11 | FR-7, ADR-5 | §4.1, §6.3 |
| 12 | FR-4, FR-7 | §4.4, §6.2 |
| 13 | FR-7 | §4.1, §6.2 |
