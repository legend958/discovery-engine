# Product Requirements Document — RAG-Based AI Discovery Engine

**Product:** AI Discovery Engine for Urban Company repeat-booking research
**Source:** `docs/problemstatement.txt`
**Status:** Draft for implementation
**Target stack:** Python 3.11+, FastAPI, Pydantic, pandas, ChromaDB (or FAISS + SQLite), rank_bm25, configurable LLM/embeddings via `.env` (OpenAI / Gemini / Ollama)

---

## 1. Problem Statement

Repeat customers account for approximately **84% of Urban Company's net transaction value**, but the team lacks visibility into what separates customers who book another core-category service from those who silently churn.

The business question the product must answer:

> Why do Urban Company customers book — or not book — another core-category service within **90 days** of a completed anchor booking (excluding InstaHelp, redos, warranty claims, and refunds)?

Existing public feedback data (app/map reviews, Reddit, YouTube, shareholder letters) is heterogeneous, biased toward extreme experiences, and not structured around behavioral questions. Generic summarization/Q&A over these sources is insufficient: silent churners leave no trace, 1-star reviews dominate raw top-k retrieval, and answers cannot be trusted without verbatim, traceable evidence.

## 2. Product Goal

Build a **production-ready, bias-aware hybrid RAG discovery engine** that ingests multi-source customer feedback, runs structured analytical workflows to answer eight defined discovery questions, quantifies and ranks customer-side opportunity areas against the 90-day repeat-booking goal, and delivers evidence-linked insights via API, CLI, CSV exports, and an automated n8n → Gmail report.

### 2.1 Success Criteria

| # | Criterion | Target |
|---|---|---|
| SC-1 | Groundedness / faithfulness | Zero fabricated quotes or ungrounded claims |
| SC-2 | Constraint compliance | 100% of generated opportunities are customer-side only |
| SC-3 | Retrieval | Recall of golden-set evidence; balanced stratification across source platforms |
| SC-4 | Traceability | Every insight/theme/score links 1:1 to doc IDs, source platform, city, service category, source URL, and verbatim quote |
| SC-5 | End-to-end | Ingestion on local CSV/Markdown files, golden-set eval, CSV exports, and all API endpoints verified working |

## 3. Strict Solution Constraint (Non-Negotiable)

Any opportunity area, product hypothesis, or recommendation produced by the system **must operate strictly from the customer's side**.

**Excluded from all outputs:**
- Discounts, coupons, memberships, pricing changes
- Changes to service-professional pay or management

The ranker and evaluator must **filter out or flag** any idea that violates this constraint. Constraint compliance of 100% is required.

## 4. Users & Use Cases

| User | Need | Touchpoint |
|---|---|---|
| Product / discovery lead | Understand repeat vs. churn behavior in customers' own words | `/analyze`, `/report/summary`, n8n email report |
| Research / insights analyst | Trace every theme back to verbatim, cited evidence | AI Evidence Log CSV, API exports |
| Data / ML engineer | Ingest new sources, tune retrieval, run evals | CLI, `/ingest`, `eval/` suite |
| Automation operator | Schedule and distribute recurring discovery reports | `n8n_workflow.json` via HTTP Request/Webhook + Gmail node |

## 5. Scope

### 5.1 In Scope
1. Ingestion and normalization of local CSV and Markdown/PDF files into a unified schema.
2. Local hybrid retrieval (vector + BM25) with metadata filtering and source-stratified sampling.
3. Structured discovery workflows for eight core questions, grounded in verbatim quotes.
4. Theme clustering, frequency/share/severity quantification, and constraint-filtered opportunity ranking.
5. Golden-set evaluation harness with groundedness, retrieval/stratification, and constraint metrics.
6. FastAPI REST API + CLI, CSV exporters, HTML/Markdown summary payload.
7. Importable n8n workflow template that calls `/analyze`, downloads CSVs, and emails the report via Gmail.

### 5.2 Out of Scope
- Pricing, discount, membership, coupon, or service-professional pay/management recommendations (hard constraint).
- Transactional/CRM system integration or direct customer outreach.
- Training a custom model from scratch; LLM/embedding provider is configurable via `.env`.
- Analysis of bookings outside the defined anchor-booking → 90-day window and excluded categories.

## 6. Input Data Corpus

**All source resources live in the `docs/` folder** at the repository root. Ingestion must read from `docs/` by default; no source files are expected at the root.

| Source | Actual files under `docs/` | `source_platform` | Notes |
|---|---|---|---|
| Apple App Store reviews | `apps.csv` | `app_store` | Columns: `title`, `date`, `author`, `content`, developer response fields |
| Google Play Store reviews | `play.csv`, `play (1).csv` … `play (5).csv` | `play_store` | Scraped CSVs with obfuscated headers; contains author, date, rating text, review text, developer reply |
| Google Maps reviews | `google.csv`, `google (1).csv` … `google (4).csv` | `google_maps` | Scraped review rows with obfuscated headers; includes author, relative date, review text, owner response |
| Google Maps reviews (bulk exports) | All 12 `export_<uuid>_<hash>_<timestamp>.csv` files | `google_maps` | Review exports with author, date, rating, review text (sometimes blank/rating-only), language, profile URL, review URL |
| Other user-review export | `urbancompany.csv` | `google_maps` (to confirm) | Columns: service/category, author, rating, review text |
| Community discussions | `urban_company_reddit_threads.csv` | `reddit` | Columns: `source`, `subreddit`, `thread_id`, `thread_title`, `url`, `author`, `age`, `comment_text` |
| Video discussions | `urban_company_youtube_comments.csv` (referenced by the problem statement) | `youtube` | Generated from `fetch_youtube_comments.py` and ingested; loader still tolerates absence and flags the observability gap |
| Macro / business context | `urban_company_shareholder_letters_and_transcripts.md` | `ir_filing` | Shareholder letters and earnings call transcripts |
| Problem statement | `problemstatement.txt` | — | Requirement source, not ingestion input |

Notes:
- **Every CSV in `docs/` is a user-review export and must be included in ingestion.** No CSV should be skipped or treated as reference/lookup metadata.
- Column headers differ by export family; the loader must detect/map schemas by header signature, not by filename alone.
- Some Google Maps export rows are **rating-only reviews with empty review text**. Ingest them as review records for quantitative signals (rating, date, platform, source URL), but only rows with non-empty text can yield verbatim quotes; report the quote-less share in evidence distribution.
- Developer/owner responses present in Play/Google/App Store files are **not customer quotes** and must never be attributed as customer evidence.
- Scraped files use non-semantic/obfuscated column headers (e.g., `X5PpBb`, `wiI7pd`); mapping must be explicit and configurable per file family.
- Text encoding issues (e.g., mojibake such as `�?Tt`) should be detected and repaired/normalized where safe during loading.
- Missing YouTube data must be surfaced as a documented coverage gap, not silently ignored.

### 6.1 Required Metadata Schema (per document/chunk)

Every ingested record must be tagged via deterministic parsing, with lightweight LLM enrichment only where fields are missing:

| Field | Description / Allowed values |
|---|---|
| `doc_id` | Stable unique identifier |
| `source_platform` | `play_store`, `app_store`, `google_maps`, `reddit`, `youtube`, `ir_filing` |
| `city` / `location` | Normalized: Bengaluru, Mumbai, Chennai, Delhi NCR, Tier-2, Pan-India |
| `service_category` | `ac_service_repair`, `deep_cleaning`, `bathroom_cleaning`, `plumbing`, `electrical`, `carpentry`, `salon_beauty`, `appliance_repair`, `other` |
| `rating` | If applicable |
| `sentiment_polarity` | Derived sentiment |
| `date` / `age` | Timestamp or relative age |
| `behavioral_signals` | Flags: `repeat_user_signal`, `churn_signal`, `offline_alternative_mentioned`, `post_service_expectation`, `unmet_need` |
| `offline_alternative_detail` | Local technician, maid, neighbour, family, WhatsApp group, brand service centre, NoBroker |
| `source_url` | Full traceability |
| `author` | Full traceability |
| `has_verbatim_text` | Whether the record contains customer review text (rating-only rows = false) |

## 7. Functional Requirements

### FR-1 — Ingestion & Normalization (`src/ingestion/`)
- **FR-1.1** Loaders must accept heterogeneous local CSV and Markdown/PDF files from the defined corpus.
- **FR-1.2** Normalize all records into the unified schema in §6.1.
- **FR-1.3** Tag metadata deterministically where possible; use lightweight LLM enrichment only for missing fields.
- **FR-1.4** Chunk documents for indexing; preserve exact verbatim quote text and `doc_id` linkage.
- **FR-1.5** `/ingest` and CLI ingestion must index new CSV/Markdown files into the local store.
- **FR-1.6** Ingestion must be verifiable against the local files and report counts/errors.

### FR-2 — Bias-Aware Hybrid RAG (`src/rag/`)
- **FR-2.1** Store normalized chunks + metadata in a local vector store (ChromaDB or FAISS + SQLite metadata).
- **FR-2.2** Combine vector similarity with BM25 keyword retrieval; support metadata filtering (platform, city, service category, date, behavioral signals).
- **FR-2.3** Implement **source-stratified retrieval**: force balanced retrieval across (a) app/map reviews, (b) Reddit/YouTube discussions, and (c) IR macro baselines, preventing 1-star complaints from dominating top-k.
- **FR-2.4** Provide reusable prompt templates that require grounded, quote-backed answers.

### FR-3 — Evidence Distribution & Observability Gaps
- **FR-3.1** Tag every synthesized insight with its **evidence distribution across sources**.
- **FR-3.2** Explicitly flag **observability gaps** where silent-churner behavior is inferred rather than directly observed.
- **FR-3.3** Never present inferred silent-churner behavior as directly observed evidence.

### FR-4 — Discovery Analysis Engine (`src/analysis/`) — 8 Core Questions
The engine must run **structured analytical workflows**, not generic Q&A. Each answer must be grounded in verbatim quotes:

1. What do customers expect once a booking is complete?
2. How do they decide that a home service is needed, and when?
3. Who or what do they turn to when they need the same kind of service again, or a different one?
4. How do customers describe why they did or did not book again, in their own words?
5. What do they do outside the app (local providers, neighbours, family, WhatsApp groups)?
6. What separates customers who return from customers who do not, in their own accounts?
7. How do these patterns differ by service category, city, household type, and acquisition channel?
8. What unmet needs emerge consistently across conversations?

Each workflow should support segment filters (service category, city, household type, acquisition channel) and return cited evidence.

### FR-5 — Opportunity Quantification & AI Evidence Log
- **FR-5.1** Group findings into distinct opportunity areas via theme clustering.
- **FR-5.2** Quantify mention frequency, percentage share within each segment/category, and severity.
- **FR-5.3** Rank opportunities against the **90-day repeat-booking goal**; filter/reject ideas violating the customer-side-only constraint.
- **FR-5.4** **AI Evidence Log:** every insight, theme, and opportunity score must link 1:1 to `doc_id`, `source_platform`, `city`, `service_category`, `source_url`, and verbatim customer quotes.

### FR-6 — Golden Set Evaluation Harness (`eval/`)
- **FR-6.1** Curated Golden Evaluation Set (JSON/CSV) containing representative discovery questions, expected grounded themes, expected segment filters, and required citation checks.
- **FR-6.2** Measure and report:
  - Groundedness / faithfulness (zero fabricated quotes or ungrounded claims)
  - Retrieval recall and stratification balance across platforms
  - Constraint compliance (100% customer-side-only solutions)
- **FR-6.3** Automated evaluation script runnable against the engine.

### FR-7 — API, CLI & Reporting Integration (`src/api/`)
- **FR-7.1** FastAPI REST API and CLI invocable by n8n via HTTP Request/Webhook:
  - `POST /ingest` — ingest and index new CSV/Markdown files
  - `POST /analyze` — run full discovery Q&A, theme quantification, opportunity ranking
  - `GET /export/csv` — export structured Insights, Opportunity Rankings, and AI Evidence Log as downloadable `.csv` files
  - `GET /report/summary` — return HTML/Markdown executive summary payload ready for Gmail
- **FR-7.2** `n8n/discovery_report_workflow.json`: importable template that triggers `/analyze`, downloads CSV exports, and emails the formatted discovery report via the Gmail node.

## 8. API Contract (Proposed)

| Endpoint | Method | Purpose | Key Inputs | Output |
|---|---|---|---|---|
| `/ingest` | POST | Ingest/index files | File paths or uploaded CSV/Markdown; source hints | Ingestion summary: records indexed, skipped, metadata coverage, errors |
| `/analyze` | POST | Full discovery run | Optional segment filters (city, service category, household type, acquisition channel) | 8 grounded answers, themes, quantified opportunities, evidence distribution, observability gaps |
| `/export/csv` | GET | Download exports | Export type (insights / opportunities / evidence_log), optional filters | Downloadable `.csv` file(s) |
| `/report/summary` | GET | Executive summary | Optional run id / filters | HTML or Markdown payload ready for Gmail delivery |

All analysis responses should be Pydantic-validated and include citation objects that satisfy FR-5.4.

## 9. Outputs / Deliverables

1. **Structured Insights** — answers to all 8 discovery questions with verbatim citations.
2. **Opportunity Rankings** — clustered themes with frequency, segment share, severity, and 90-day-repeat alignment; constraint-violating ideas excluded.
3. **AI Evidence Log** — 1:1 mapping of insights/themes/scores to source metadata and quotes.
4. **CSV exports** — downloadable files for all three structured outputs.
5. **Executive summary** — HTML/Markdown payload for Gmail.
6. **n8n workflow template** — end-to-end automation.
7. **Evaluation report** — groundedness, retrieval/stratification, constraint compliance.

## 10. Non-Functional Requirements

- **NFR-1 Reproducibility:** Local vector store and metadata store with deterministic ingestion; corpus root configurable via `.env` (default `docs/`) with `.env.example` committed.
- **NFR-2 Provider flexibility:** LLM and embedding provider configurable (OpenAI / Gemini / Ollama) without code changes.
- **NFR-3 Traceability:** No insight without a citation; no quote without a source URL/author where available.
- **NFR-4 Bias control:** Stratified retrieval and evidence-distribution tagging are mandatory, not optional flags.
- **NFR-5 Maintainability:** Clear module boundaries per the layout in §11; README with setup, CLI/API usage, and n8n import instructions.

## 11. Architecture & Repository Layout

```text
src/
  ingestion/     # loaders, normalizers, metadata tagger
  rag/           # hybrid retriever, stratified sampler, prompt templates
  analysis/      # 8-question discovery runner, theme clusterer, opportunity ranker, evidence logger
  api/           # FastAPI endpoints for n8n + CSV/HTML report exporters
eval/            # golden set + automated evaluation script
n8n/discovery_report_workflow.json
README.md        # setup, .env.example, CLI & API usage, n8n import instructions
```

## 12. Build & Verification Plan

1. **Set up** project structure, dependencies, `.env.example`, provider configuration.
2. **Implement ingestion** and verify on all local CSV/Markdown files under `docs/`; validate schema/tagging coverage.
3. **Implement hybrid RAG** (vector + BM25 + metadata filters) and source-stratified sampling.
4. **Implement discovery runner** for the 8 questions with grounded, cited answers and observability-gap flags.
5. **Implement clustering, quantification, ranking**, and the AI Evidence Log with the hard constraint filter.
6. **Build eval/ golden set** and run automated evaluation; report all required metrics.
7. **Build API + CLI** endpoints and exporters; confirm all four endpoints work end-to-end.
8. **Build n8n workflow** and validate `/analyze` → CSV download → Gmail email flow.

## 13. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Selection/survivorship bias: reviews over-represent extreme negatives; silent churners leave no trace | Source-stratified retrieval, evidence-distribution tagging, explicit observability-gap flags |
| Fabricated or ungrounded claims | Citation-required prompts, golden-set faithfulness checks, strict evidence log |
| Constraint violations (pricing/discount/supply-side ideas) | Ranker filtering + 100% compliance eval gate |
| Metadata missing or inconsistent across sources | Deterministic parsing first, lightweight LLM enrichment only for gaps |
| Provider differences in output quality | Configurable provider via `.env`; eval suite as regression gate |

## 14. Open Questions / To Confirm During Build

- Confirmation of `urbancompany.csv` platform origin and whether it is Google Maps, direct site export, or another source.
- Confirmation of how to obtain `urban_company_youtube_comments.csv` (currently absent from `docs/` despite the fetch script being present).
- Whether PDF sources exist in addition to the named Markdown shareholder file.
- Target latency/volume thresholds for `/analyze` at production scale (not specified in source).
- Gmail/n8n credentials and delivery schedule for the automated report.
