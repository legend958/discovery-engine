# Streamlit browser UI

Interactive UI for the bias-aware RAG discovery engine. It is an add-on outside
the original Phase 7 plan; the core phases are unchanged. The REST API and CLI
are documented in `API.md`; full setup and the n8n report workflow are in
`README.md`.

## Local run

```powershell
python -m pip install -e .[ui]
python -m src.api.cli ingest
streamlit run src/ui/app.py
```

Open the URL Streamlit prints (normally `http://localhost:8501`).

If the local indexes are missing, the app shows a **Rebuild local index**
button. You can also rebuild with:

```powershell
python -m src.api.cli ingest
```

## What you can do in the UI

- Open the **Dashboard** tab, available on page load without running discovery.
  It shows corpus cleaning counts, the seven recurring customer problem
  clusters, their platform/category distributions, and a traceable verbatim
  quote with `doc_id`, platform, city, category and source URL where available.
- Choose one answer-led finding or all discovery findings. The dropdown and
  insights show titles that state each finding; internal `q1`–`q8` identifiers
  and the original research questions remain in analysis prompts and audit
  records only, not in the UI or downloadable reports.
- Apply city, service category, household type, and acquisition-channel filters.
- Select `top-k` for retrieval.
- Run with the live Groq analyst or the deterministic offline analyst.
- Rank customer-side opportunities through the built-in constraint gate.
  Ranking artifacts are not shown in a separate tab, ZIP bundle or full run JSON.
- Browse the **entire** indexed corpus in the **Data explorer** tab: search
  text/doc ids/URLs, filter by platform, city, service category, rating and
  verbatim availability, page through results, see corpus-shape charts, and
  download the filtered rows as CSV.
- Inspect grounded claims, verbatim quotes, evidence-log entries, and
  raw-vs-stratified retrieval diagnostics.
- Download HTML and Markdown executive summaries, insights CSV, evidence log
  CSV, and full run JSON individually from **Reports & email**. The ZIP bundle
  contains the same five artifacts; opportunity rankings are not included in
  the ZIP or the JSON.
- Enter a recipient email and click **Send email** in **Reports & email**; the
  report is generated again with the same controls and delivered by email.
  Delivery settings are configured by the administrator and are hidden from
  the UI.
- Opportunity rankings are not shown in the UI, ZIP bundle or full run JSON.

`GROQ_API_KEY` is read from `.env` locally. It is never displayed in the UI.

## Email delivery setup (administrator)

The UI shows only a **Recipient email** field and a **Send email** button. The
delivery workflow is configured once and stays hidden from end users.

1. Import `n8n/discovery_report_workflow.json` in n8n and select a Gmail OAuth2
   credential on **Send Report**.
2. Activate the workflow. Open the **Report Request** node and copy its
   **production webhook URL** (it looks like
   `https://<instance>.app.n8n.cloud/webhook/discovery-report`).
3. In `.env`, set:

   ```dotenv
   N8N_WEBHOOK_URL=https://<instance>.app.n8n.cloud/webhook/discovery-report
   ENGINE_PUBLIC_URL=https://<public-api-host>
   ```

   `ENGINE_PUBLIC_URL` must be reachable by the delivery workflow, not from
   this PC. Leave `DEFAULT_REPORT_RECIPIENT` unset so the field starts blank;
   each user types the recipient before sending. Set it only if you want a
   prefilled default address.
4. Restart Streamlit. Users run a discovery, open **Reports & email**, enter
   a recipient email and click **Send email**. The UI returns immediately;
   the email arrives once the workflow finishes.

Keep the webhook URL private: anyone holding it can trigger a report. Optionally
set `N8N_WEBHOOK_TOKEN` and add a matching **Header Auth** credential on the
**Report Request** node with field name `X-Discovery-Token`.

> The emailed report is a **fresh** analysis using the controls sent by the UI,
> not a copy of the local in-memory run.

## Render.com deployment

`render.yaml` defines a Blueprint web service.

1. Push the project to a Git provider supported by Render.
2. In Render, choose **New → Blueprint** and select the repository.
3. When prompted, set `GROQ_API_KEY` as a secret environment variable.
4. Render builds with:

   ```powershell
   pip install -r requirements.txt
   python -m src.api.cli ingest
   ```

5. Render starts with:

   ```powershell
   streamlit run src/ui/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
   ```

The health endpoint is `/_stcore/health`.

Render's filesystem is ephemeral, so the build step indexes the corpus into the
service image. If you change the corpus, redeploy or use the in-app rebuild
button.

## Notes

- Embeddings stay local/deterministic (384-dim hash embeddings); Groq is used
  only for LLM analysis.
- YouTube comments are ingested from `urban_company_youtube_comments.csv`;
  missing strata are still reported as observability gaps.
- The UI never proposes discounts, coupons, memberships, pricing changes, or
  service-professional pay/management changes.
