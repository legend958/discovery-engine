# Architecture Document — RAG-Based AI Discovery Engine

**Basis:** `prd.md` (derived from `docs/problemstatement.txt`)
**Status:** Draft for implementation
**Scope:** Technical design for ingestion, bias-aware hybrid RAG, discovery analysis, evaluation, API/CLI, and n8n reporting.

---

## 1. Architecture Principles

| # | Principle | Source Requirement |
|---|---|---|
| P-1 | **Evidence-first:** no insight without a citation to `doc_id`, platform, city, service category, URL, and verbatim quote | FR-3, FR-5.4, NFR-3, SC-1, SC-4 |
| P-2 | **Bias-aware by construction:** stratified retrieval and evidence-distribution tagging are pipeline stages, not optional flags | FR-2.3, FR-3.1, NFR-4 |
| P-3 | **Constraint as a gate:** customer-side-only filtering is enforced in the ranking stage and verified in evaluation | §3, FR-5.3, FR-6.2, SC-2 |
| P-4 | **Local-first, provider-pluggable:** local vector/metadata stores; LLM and embeddings configured via `.env` | FR-2.1, NFR-1, NFR-2 |
| P-5 | **Modular boundaries:** ingestion → RAG → analysis → API, each independently testable | §11, NFR-5 |
| P-6 | **Determinism where possible:** deterministic parsing before LLM enrichment; reproducible indexing and evaluation | FR-1.3, NFR-1 |

---

## 2. System Context

```mermaid
flowchart LR
    subgraph Inputs["Local Corpus"]
        CSV["docs/*.csv — Play Store, App Store, Maps, Reddit exports"]
        MD["docs/urban_company_shareholder_letters_and_transcripts.md"]
    end

    subgraph Engine["Discovery Engine"]
        API["FastAPI + CLI"]
        ING["Ingestion"]
        RAG["Hybrid RAG + Stratified Retrieval"]
        AN["Discovery Analysis + Ranking + Evidence Log"]
        STORE[("Vector Store + Metadata Store")]
        EVAL["Golden-Set Eval Harness"]
    end

    subgraph Delivery["Delivery"]
        N8N["n8n workflow"]
        GMAIL["Gmail"]
        CSVS["CSV exports"]
    end

    CSV --> ING
    MD --> ING
    ING --> STORE
    API --> ING
    API --> AN
    AN --> RAG
    RAG --> STORE
    AN --> CSVS
    AN --> EVAL
    EVAL --> RAG
    EVAL --> AN
    API --> N8N
    N8N --> GMAIL
    N8N --> CSVS
```

**External actors:** analyst/product lead (via API/CLI or emailed report), data engineer (ingestion/evals), n8n automation (scheduled/report trigger).

---

## 3. High-Level Component Architecture

```mermaid
flowchart TB
    subgraph API_LAYER["src/api/ — Interface Layer"]
        FAST["FastAPI app"]
        CLI["CLI entrypoint"]
        EXP["CSV exporters"]
        REP["HTML/Markdown report builder"]
    end

    subgraph ANALYSIS["src/analysis/ — Discovery Layer"]
        RUN["8-Question Discovery Runner"]
        CLUST["Theme Clusterer"]
        QUANT["Quantifier (frequency, share, severity)"]
        RANK["Opportunity Ranker + Constraint Filter"]
        ELOG["AI Evidence Log"]
        GAP["Observability-Gap Detector"]
    end

    subgraph RAG_LAYER["src/rag/ — Retrieval Layer"]
        HYB["Hybrid Retriever (vector + BM25)"]
        STRAT["Source-Stratified Sampler"]
        FILT["Metadata Filter"]
        PROMPT["Prompt Templates"]
    end

    subgraph INGEST["src/ingestion/ — Data Layer"]
        LOAD["Loaders (CSV, MD, PDF)"]
        NORM["Normalizer / Chunker"]
        TAG["Metadata Tagger (deterministic + LLM fallback)"]
    end

    subgraph STORAGE["Local Persistence"]
        VEC[("ChromaDB — embeddings")]
        META[("SQLite / sidecar JSON — metadata + quotes")]
        BM[("BM25 index")]
    end

    subgraph EVAL_LAYER["eval/ — Quality Gate"]
        GOLD["Golden Set (JSON/CSV)"]
        MET["Metrics: groundedness, recall/stratification, compliance"]
        SCRIPT["Automated eval script"]
    end

    FAST --> RUN
    FAST --> INGEST
    FAST --> EXP
    FAST --> REP
    CLI --> FAST
    RUN --> STRAT
    STRAT --> FILT
    FILT --> HYB
    HYB --> VEC
    HYB --> BM
    HYB --> META
    RUN --> PROMPT
    RUN --> GAP
    RUN --> ELOG
    RUN --> CLUST
    CLUST --> QUANT
    QUANT --> RANK
    RANK --> ELOG
    SCRIPT --> GOLD
    SCRIPT --> MET
    MET --> RAG_LAYER
    MET --> ANALYSIS
```

---

## 4. Component Responsibilities

### 4.1 Interface Layer — `src/api/`

| Component | Responsibility | Key Interfaces |
|---|---|---|
| FastAPI app | Expose n8n-callable endpoints; Pydantic-validated I/O | `POST /ingest`, `POST /analyze`, `GET /export/csv`, `GET /report/summary` |
| CLI | Local equivalent of API operations for engineers | `ingest`, `analyze`, `eval`, `export`, `report` |
| CSV exporters | Materialize Insights, Opportunity Rankings, AI Evidence Log | `export_insights()`, `export_opportunities()`, `export_evidence_log()` |
| Report builder | Render executive summary payload for Gmail | HTML and Markdown renderers |

Design notes:
- CLI commands call the same service functions as the API handlers to avoid divergent behavior.
- `/export/csv` returns downloadable files; n8n downloads and attaches them.
- `/report/summary` returns a payload, not an email — Gmail delivery stays in n8n (PRD FR-7.2).

### 4.2 Data Layer — `src/ingestion/`

| Component | Responsibility |
|---|---|
| Loaders | Read **every CSV** in the `docs/` corpus as user reviews: `apps.csv` (App Store), `play*.csv` (Play Store), `google*.csv` + all 12 `export_*.csv` + `urbancompany.csv` (Maps/other), `urban_company_reddit_threads.csv` (Reddit), plus `urban_company_shareholder_letters_and_transcripts.md` (IR). YouTube file is optional/absent — see §4.2.1 |
| Normalizer / Chunker | Map to the unified schema (§5.1), chunk long documents, preserve verbatim text |
| Metadata Tagger | Deterministic parsing first; lightweight LLM enrichment only for missing fields |

Tagger rules:
- `source_platform` derived from input file/source hint.
- `city`/`location` normalized to the controlled vocabulary (Bengaluru, Mumbai, Chennai, Delhi NCR, Tier-2, Pan-India).
- `service_category` mapped to the nine allowed values.
- `behavioral_signals` set as boolean flags: `repeat_user_signal`, `churn_signal`, `offline_alternative_mentioned`, `post_service_expectation`, `unmet_need`.
- `rating`, `sentiment_polarity`, `date`/`age`, `source_url`, `author` populated where available.
- Enrichment results are marked with their origin (`deterministic` vs `llm`) so trust can be assessed downstream.

#### 4.2.1 Corpus Layout & Loader Detection

All source resources reside in **`docs/`**; the corpus root is configurable (`CORPUS_DIR`, default `docs/`).

```text
docs/
  problemstatement.txt                              # requirements source, not ingested
  apps.csv                                          # app_store
  play.csv, play (1).csv … play (5).csv              # play_store
  google.csv, google (1).csv … google (4).csv        # google_maps (scraped)
  export_<uuid>_<hash>_<timestamp>.csv  (12 files)    # google_maps user reviews
  urbancompany.csv                                  # maps/other — origin to confirm
  urban_company_reddit_threads.csv                  # reddit
  urban_company_shareholder_letters_and_transcripts.md  # ir_filing
  urban_company_youtube_comments.csv                # youtube; generated by the helper
  fetch_youtube_comments.py                         # helper; not an ingestion input
```

Loader requirements driven by this layout:
- **Include every CSV:** all CSVs in `docs/` are user-review exports. Discovery must enumerate and ingest them all; no file is reference-only metadata.
- **Header-based schema mapping:** column layouts differ per export family (e.g., `export_*.csv` review rows have Author, Date, Rating, Review, Profile Url, Review Url, Message Translated; `urbancompany.csv` has service/category, author, rating, review text). Map by header signature, not filename.
- **Rating-only reviews:** some Maps export rows have a rating and URL but empty review text. Ingest them as reviews for quantitative signals, tag `has_verbatim_text=false`, and exclude them from quote-backed claims; report their share in evidence distribution.
- **Response fields are not customer quotes:** developer/owner replies in `play*.csv`, `google*.csv`, and `apps.csv` must be excluded from customer-evidence attribution.
- **Obfuscated headers:** scraped `play*.csv` / `google*.csv` files use non-semantic column names (e.g., `X5PpBb`, `wiI7pd`, `RfnDt`). Maintain a per-file-family column map in configuration.
- **Encoding repair:** samples contain mojibake (e.g., `don?Tt`); normalize text where safe and record when repair was applied.
- **City derivation:** most review rows lack a city column; derive from thread/subreddit, place context, or profile text where reliable; otherwise leave unassigned and record an observability gap rather than guessing.
- **Missing YouTube corpus:** `urban_company_youtube_comments.csv` is referenced by the problem statement but not present. The loader registers it as an optional source and emits a coverage/observability-gap record; stratification dimensions that rely on YouTube (§4.3) must report the reduced stratum explicitly.

### 4.3 Retrieval Layer — `src/rag/`

| Component | Responsibility |
|---|---|
| Hybrid Retriever | Vector similarity (ChromaDB) + BM25 keyword retrieval; fuse result lists |
| Metadata Filter | Restrict candidates by platform, city, service category, date, behavioral signals |
| Source-Stratified Sampler | Allocate top-k across three strata: app/map reviews, Reddit/YouTube, IR macro |
| Prompt Templates | Enforce quote-grounded answers and explicit uncertainty/gap statements |

Stratification design (FR-2.3):
1. Apply metadata filters from the analysis workflow.
2. Retrieve candidates independently per stratum.
3. Allocate a minimum quota per stratum (configurable), then fill remaining slots by fused relevance.
4. Emit `evidence_distribution` = counts/share of chunks by platform per answer.
5. Preserve a raw top-k comparison for eval to demonstrate that 1-star reviews do not dominate.
6. If a stratum has no data (e.g., YouTube in the current corpus), redistribute its quota transparently and record the gap in `evidence_distribution`.

### 4.4 Discovery Layer — `src/analysis/`

| Component | Responsibility |
|---|---|
| 8-Question Runner | Structured workflow per discovery question with segment filters and citation requirements |
| Theme Clusterer | Group grounded findings into distinct opportunity themes |
| Quantifier | Mention frequency, percentage share within segment/category, severity |
| Opportunity Ranker | Rank against 90-day repeat-booking goal; enforce customer-side-only constraint |
| Observability-Gap Detector | Flag inferred (not observed) silent-churner behavior |
| AI Evidence Log | 1:1 linkage of insights/themes/scores to exact evidence |

Constraint gate (FR-5.3, §3):
- Reject/flag any theme containing discount, coupon, membership, pricing, or service-professional pay/management changes.
- Rejected ideas are recorded in the evidence log with a rejection reason for auditability, not silently dropped.

### 4.5 Quality Gate — `eval/`

| Component | Responsibility |
|---|---|
| Golden Set | Representative questions, expected themes, expected segment filters, required citation checks |
| Metrics | Groundedness/faithfulness, retrieval recall + stratification balance, constraint compliance |
| Eval script | Automated run producing a machine-readable report |

Gates aligned to PRD success criteria: zero fabricated quotes, 100% constraint compliance, balanced platform retrieval, recoverable golden-set evidence.

---

## 5. Data Model & Storage

### 5.1 Unified Chunk Record (canonical schema)

```json
{
  "doc_id": "string",
  "chunk_id": "string",
  "text": "verbatim text",
  "source_platform": "play_store | app_store | google_maps | reddit | youtube | ir_filing",
  "city": "Bengaluru | Mumbai | Chennai | Delhi NCR | Tier-2 | Pan-India",
  "service_category": "ac_service_repair | deep_cleaning | bathroom_cleaning | plumbing | electrical | carpentry | salon_beauty | appliance_repair | other",
  "rating": "number | null",
  "sentiment_polarity": "number",
  "date": "ISO-8601 | null",
  "age": "string | null",
  "behavioral_signals": {
    "repeat_user_signal": false,
    "churn_signal": false,
    "offline_alternative_mentioned": false,
    "post_service_expectation": false,
    "unmet_need": false
  },
  "offline_alternative_detail": "string | null",
  "source_url": "string",
  "author": "string",
  "metadata_origin": "deterministic | llm",
  "has_verbatim_text": true
}
```

### 5.2 Storage Layout

| Store | Contents | Rationale |
|---|---|---|
| ChromaDB | Embeddings + chunk payload | Local vector search (PRD FR-2.1) |
| SQLite / sidecar JSON | Full metadata, exact quotes, audit fields | Precise filtering and traceability |
| BM25 index (`rank_bm25`) | Tokenized chunk text | Keyword complement to dense retrieval |

Alternative (PRD-permitted): FAISS vectors + SQLite metadata. The retrieval interface should be abstracted so the backend is swappable via configuration.

### 5.3 Derived Output Models

- **Insight:** question id, segment filters, answer text, citations[], evidence_distribution, observability_gaps[].
- **Opportunity:** theme id, frequency, segment/category share, severity, 90-day alignment rationale, constraint status, citations[].
- **Evidence Log entry:** insight/theme/score id → `doc_id`, `source_platform`, `city`, `service_category`, `source_url`, verbatim quote.

---

## 6. Key Data Flows

### 6.1 Ingestion Flow

```mermaid
sequenceDiagram
    participant U as Engineer / n8n
    participant A as API / CLI
    participant L as Loaders
    participant N as Normalizer
    participant T as Tagger
    participant S as Stores
    U->>A: POST /ingest (files)
    A->>L: read docs/*.csv, docs/*.md (optional PDF)
    L->>N: raw records
    N->>T: normalized + chunked records
    T->>T: deterministic tags; LLM only for gaps
    T->>S: upsert embeddings + metadata + BM25 tokens
    S-->>A: counts, coverage, errors
    A-->>U: ingestion summary
```

### 6.2 Analysis Flow

```mermaid
sequenceDiagram
    participant U as Analyst / n8n
    participant A as API / CLI
    participant R as 8Q Runner
    participant S as Stratified Retriever
    participant L as LLM
    participant C as Cluster/Quant/Rank
    participant E as Evidence Log
    participant X as Exporters/Report
    U->>A: POST /analyze (optional filters)
    A->>R: run workflows 1..8
    loop per question
        R->>S: retrieve with filters + quotas per stratum
        S-->>R: evidence + distribution
        R->>L: grounded prompt (quotes required)
        L-->>R: cited answer + gap flags
        R->>E: log citations
    end
    R->>C: cluster themes, quantify, rank, constraint gate
    C->>E: log theme/scores with evidence
    C-->>A: insights + opportunities + gaps
    A->>X: CSV exports + summary payload
    X-->>U: results (or n8n downloads/emails)
```

### 6.3 Automated Report Flow (n8n)

```mermaid
sequenceDiagram
    participant T as n8n Trigger
    participant H as HTTP Request node
    participant API as Discovery Engine
    participant D as Download nodes
    participant G as Gmail node
    T->>H: start
    H->>API: POST /analyze
    API-->>H: run result / run id
    H->>API: GET /export/csv (3 exports)
    API-->>D: .csv files
    H->>API: GET /report/summary
    API-->>H: HTML/Markdown payload
    H->>G: report + attachments
    G-->>T: emailed discovery report
```

---

## 7. Configuration & Deployment

- **Configuration:** `.env` with provider selection (OpenAI / Gemini / Ollama), API keys/endpoints, embedding model, chunk size, top-k values, stratum quotas, `CORPUS_DIR=docs` (default corpus root), and store paths. Commit `.env.example` only.
- **Runtime:** single local Python service (FastAPI) with a CLI wrapper; no external managed database required.
- **Idempotency:** ingestion upserts by `doc_id`/`chunk_id`; re-running on unchanged files should not duplicate records.
- **Evaluation runs:** read-only against the store; produce reports without mutating production indexes.

---

## 8. Error Handling & Observability

- **Ingestion errors:** per-file/row error capture with counts; malformed records skipped and reported, not silently discarded.
- **Retrieval errors:** missing strata reported explicitly in `evidence_distribution` with observability-gap flags.
- **Groundedness failures:** answers without required citations are rejected before export; golden-set eval gates the release.
- **Constraint violations:** logged with reason; excluded from ranked opportunities.
- **Auditability:** every derived object carries its evidence log IDs; enrichment origin recorded.

---

## 9. Security & Compliance

- Secrets (LLM provider keys, Gmail credentials) live in `.env` / n8n credentials, never in code or exports.
- Citation URLs and authors are public-source metadata; no PII enrichment beyond what exists in the corpus.
- CSV exports contain verbatim public quotes with source attribution.

---

## 10. Architecture Decisions (ADRs)

| # | Decision | Alternatives | Rationale |
|---|---|---|---|
| ADR-1 | ChromaDB + SQLite/BM25 as default | FAISS + SQLite | PRD-permitted; ChromaDB gives simple local vector + payload storage; retrieval interface stays swappable |
| ADR-2 | CLI delegates to service functions used by API | Duplicate CLI logic | Single source of truth for behavior (NFR-5) |
| ADR-3 | Stratification as an explicit pipeline stage | Post-hoc re-ranking only | Makes bias control mandatory and measurable (P-2) |
| ADR-4 | Constraint filter in ranker + eval gate | Prompt-only instruction | Enforces 100% compliance with auditable rejections (P-3) |
| ADR-5 | n8n owns email delivery | Engine sends email | Matches PRD: engine returns payload; n8n Gmail node delivers (FR-7.2) |
| ADR-6 | Record rejected ideas in evidence log | Silently drop | Supports audit and clarifies constraint compliance |

---

## 11. Traceability to PRD Requirements

| PRD Requirement | Architecture Coverage |
|---|---|
| FR-1 ingestion/normalization | §4.2, §5.1, §6.1 |
| FR-2 hybrid RAG + stratification | §4.3, §5.2, §6.2 |
| FR-3 evidence distribution + gaps | §4.3, §4.4, §5.3, §8 |
| FR-4 eight discovery questions | §4.4, §6.2 |
| FR-5 clustering/quantification/ranking/evidence log | §4.4, §5.3, ADR-4/6 |
| FR-6 golden-set evaluation | §4.5, §1, §8 |
| FR-7 API/CLI/n8n/Gmail | §4.1, §6.3, ADR-5 |
| NFR-1/NFR-2 local-first, pluggable | §5.2, §7, ADR-1 |
| NFR-3 traceability | P-1, §5.1, §5.3, §8 |
| NFR-4 bias control | P-2, §4.3, ADR-3 |
| NFR-5 maintainability | P-5, §3, ADR-2 |

---

## 12. Open Design Questions

- Source platform of `urbancompany.csv` (all CSVs are user reviews; only the exact platform label needs confirmation).
- How to obtain `urban_company_youtube_comments.csv` (fetch helper exists, output CSV does not).
- Whether PDF inputs beyond the named Markdown file exist.
- Concrete stratum quota values and fused-ranking weights — tune during golden-set evaluation.
- Scale/latency targets for `/analyze` at production volume (not specified in PRD).
- n8n trigger schedule and Gmail recipient configuration.
