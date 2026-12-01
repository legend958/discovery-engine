"""Interactive Streamlit browser UI for the discovery engine.

Run locally::

    streamlit run src/ui/app.py

Render.com deployment settings live in ``render.yaml``. The Groq key is read
from the ``GROQ_API_KEY`` environment variable and is never displayed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.questions import QUESTION_SPECS, finding_title  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.rag.stratified import build_stratified_retriever  # noqa: E402
from src.ui.dashboard import build_dashboard_data  # noqa: E402
from src.ui.formatting import markdown_bullets, markdown_table  # noqa: E402
from src.ui.services import (  # noqa: E402
    DiscoveryRun,
    clean_evidence_id,
    corpus_count,
    corpus_csv,
    corpus_distribution,
    corpus_rows,
    evidence_log_csv,
    filter_options,
    insights_csv,
    rebuild_index,
    report_bundle_zip,
    report_html,
    report_markdown,
    report_request_payload,
    run_discovery,
    run_json,
    send_report_via_n8n,
    store_status,
)

st.set_page_config(
    page_title="UC Discovery Engine",
    page_icon=":mag:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading retrieval stores...")
def cached_retriever():
    return build_stratified_retriever(get_settings())


@st.cache_data(show_spinner=False)
def cached_filter_options():
    return filter_options()


@st.cache_data(show_spinner="Preparing review dashboard...")
def cached_dashboard_data(meta_db: str):
    return build_dashboard_data(meta_db)


def _short(value: str, limit: int = 300) -> str:
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _render_dashboard(settings) -> None:
    data = cached_dashboard_data(str(settings.meta_db))

    st.subheader("Review hygiene")
    st.caption(
        "Built directly from the indexed corpus, so it is available on page "
        "load without running discovery."
    )
    if data.total_documents == 0:
        st.info("No indexed reviews are available yet. Build the local index first.")
        return

    excluded_total = (
        data.empty_excluded
        + data.non_review_excluded
        + data.owner_reply_excluded
        + data.promo_excluded
        + data.low_information_held_out
        + data.duplicates_removed
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed documents", f"{data.total_documents:,}")
    c2.metric("Substantive reviews", f"{data.substantive_reviews:,}")
    c3.metric("Problem reviews", f"{data.problem_reviews:,}")
    c4.metric("Removed / held out", f"{excluded_total:,}")

    st.markdown(
        markdown_table(
            ("cleaning step", "rows", "action"),
            (
                ("Empty or no-verbatim rows", data.empty_excluded, "excluded"),
                ("IR / non-review rows", data.non_review_excluded, "excluded"),
                ("Company / owner replies", data.owner_reply_excluded, "excluded"),
                ("Link or promo-only comments", data.promo_excluded, "excluded"),
                (
                    "Low-information generic reviews",
                    data.low_information_held_out,
                    "held out",
                ),
                ("Exact text duplicates", data.duplicates_removed, "deduplicated"),
            ),
        )
    )
    st.caption(
        f"{data.total_chunks:,} indexed chunks were collapsed into "
        f"{data.total_documents:,} source documents before cleaning."
    )

    if data.platforms:
        st.markdown("**Substantive review mix by platform**")
        st.bar_chart(data.platforms)

    st.subheader("Top 7 problem clusters")
    st.caption(
        f"{data.problem_reviews:,} substantive reviews matched a clear problem "
        f"signal; {data.multi_theme_reviews:,} matched more than one theme. "
        "Each review is assigned one primary cluster for non-overlapping counts."
    )
    if not data.themes:
        st.info("No problem themes were detected in the indexed corpus.")
        return

    st.markdown(
        markdown_table(
            ("#", "problem cluster", "reviews", "share", "main platforms", "top categories"),
            (
                (
                    index,
                    theme.title,
                    f"{theme.count:,}",
                    f"{theme.share:.1%}",
                    ", ".join(
                        f"{platform} {count}"
                        for platform, count in list(theme.platforms.items())[:2]
                    ),
                    ", ".join(
                        f"{category} {count}"
                        for category, count in list(theme.categories.items())[:2]
                    ),
                )
                for index, theme in enumerate(data.themes, start=1)
            ),
        )
    )

    for index, theme in enumerate(data.themes, start=1):
        with st.expander(
            f"{index}. {theme.title} — {theme.count:,} reviews ({theme.share:.1%})",
            expanded=index == 1,
        ):
            p1, p2 = st.columns(2)
            with p1:
                st.markdown("**Platforms**")
                st.markdown(
                    markdown_table(
                        ("platform", "reviews"),
                        ((key, f"{value:,}") for key, value in theme.platforms.items()),
                    )
                )
            with p2:
                st.markdown("**Service categories**")
                st.markdown(
                    markdown_table(
                        ("service category", "reviews"),
                        ((key, f"{value:,}") for key, value in theme.categories.items()),
                    )
                )
            st.markdown("**Representative verbatim evidence**")
            st.markdown("> " + theme.example_quote.replace("\r", " ").replace("\n", " "))
            st.markdown(
                f"`{theme.example_doc_id}` · {theme.example_platform} · "
                f"{theme.example_city} · {theme.example_category}"
            )
            if theme.example_source_url.startswith("http"):
                st.markdown(f"[source URL]({theme.example_source_url})")
            else:
                st.caption("Source URL: not available in the originating export.")

    st.caption(
        "Method: auditable keyword/context rules over cleaned review text. "
        "City is unresolved for most app-store reviews, so these are corpus-level "
        "problem clusters rather than city-level rankings."
    )


def _render_citations(citations) -> None:
    for citation in citations:
        location = " / ".join(
            part
            for part in (
                citation.source_platform,
                citation.city or "unspecified",
                citation.service_category,
            )
            if part
        )
        rating = "—" if citation.rating is None else f"{citation.rating:g}"
        st.markdown(
            f"`{citation.doc_id}` · {location} · rating {rating} · "
            f"signals: churn={citation.churn_signal}, "
            f"unmet={citation.unmet_need}, "
            f"offline={citation.offline_alternative_mentioned}"
        )
        st.markdown("> " + citation.quote.replace("\r", " ").replace("\n", " "))
        if citation.source_url.startswith("http"):
            st.markdown(f"[source URL]({citation.source_url})")
        st.caption(f"chunk_id: `{citation.chunk_id}` · author: {citation.author or '—'}")


def _render_insights(result: DiscoveryRun) -> None:
    st.subheader("Evidence-backed findings")
    st.caption(
        "Each title states the finding; the supporting answer and verbatim "
        "evidence appear underneath."
    )
    for insight in result.insights:
        with st.container(border=True):
            st.markdown(f"### {finding_title(insight.question_id)}")
            st.caption(
                f"{insight.question_id} · {insight.status} · "
                f"{len(insight.claims)} cited claim(s)"
            )
            st.markdown(insight.answer or "_No answer returned._")
            if insight.segment_filters:
                st.caption(f"Segments: {insight.segment_filters}")
            with st.expander("Evidence and observability", expanded=False):
                st.markdown("**Observability gaps**")
                st.markdown(markdown_bullets(insight.observability_gaps))
                if insight.rejected_answers:
                    st.caption("Rejected analyst attempts: " + _short(
                        " | ".join(insight.rejected_answers)
                    ))
                for index, claim in enumerate(insight.claims, start=1):
                    st.markdown(
                        f"**Claim {index} [{claim.observation_status}]** "
                        f"{claim.statement}"
                    )
                    _render_citations(claim.citations)


def _render_evidence(result: DiscoveryRun) -> None:
    st.caption(
        f"{len(result.evidence_entries)} layered evidence entries · "
        "insight → theme → score, each with a verbatim quote"
    )
    if result.evidence_log_error:
        st.error(f"Evidence log validation failed: {result.evidence_log_error}")
    st.markdown(
        markdown_table(
            (
                "claim_id",
                "theme_id",
                "score_id",
                "doc_id",
                "platform",
                "city",
                "quote",
            ),
            (
                (
                    clean_evidence_id(entry.claim_id),
                    entry.theme_id or "—",
                    entry.score_id or "—",
                    entry.citation.doc_id,
                    entry.citation.source_platform,
                    entry.citation.city or "—",
                    _short(entry.citation.quote, 160),
                )
                for entry in result.evidence_entries[:100]
            ),
        )
    )
    if len(result.evidence_entries) > 100:
        st.caption(f"Showing first 100 of {len(result.evidence_entries)} entries.")
    st.download_button(
        "Download full evidence log CSV",
        evidence_log_csv(result.evidence_entries),
        file_name="evidence_log.csv",
        mime="text/csv",
    )


def _render_bias(result: DiscoveryRun) -> None:
    retrieval = result.retrieval
    st.caption(
        f"Top-k diagnostics for {finding_title(retrieval.question_id)} "
        f"(k={retrieval.top_k}). Stratified retrieval reserves slots for "
        "app/map reviews, community and IR macro sources before filling by "
        "fused relevance."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Raw one-star chunks", retrieval.raw_one_star)
    c2.metric("Stratified one-star chunks", retrieval.stratified_one_star)
    c3.metric("Strata represented", len(retrieval.strata))

    st.subheader("Stratum distribution")
    st.markdown(
        markdown_table(
            ("stratum", "chunks"),
            sorted(retrieval.strata.items()),
        )
    )

    st.subheader("Raw vs stratified platform distribution")
    platforms = sorted(set(retrieval.raw_platforms) | set(retrieval.platforms))
    st.markdown(
        markdown_table(
            ("platform", "raw top-k", "stratified top-k"),
            (
                (platform, retrieval.raw_platforms.get(platform, 0), retrieval.platforms.get(platform, 0))
                for platform in platforms
            ),
        )
    )

    st.subheader("Retrieval gaps / observability")
    st.markdown(markdown_bullets(retrieval.gaps))
    if any("youtube" in gap.lower() for gap in retrieval.gaps):
        st.warning(
            "This query/filter returned no YouTube evidence. Check the filters "
            "or re-ingest the YouTube CSV; the gap is reported explicitly."
        )


def _render_data(settings, options: dict[str, list[str]]) -> None:
    st.subheader("Browse the full evidence corpus")
    st.caption(
        "Every indexed review, community comment and IR passage is searchable "
        "here. Filter first, then download exactly the rows you are looking at."
    )
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        search = c1.text_input("Search text / doc id / URL", key="corpus_search")
        platform = c2.selectbox(
            "Platform", ["(all)", *options["platform"]], key="corpus_platform"
        )
        city = c3.selectbox("City", ["(all)", *options["city"]], key="corpus_city")
        category = c4.selectbox(
            "Service category", ["(all)", *options["service_category"]],
            key="corpus_category",
        )
        c5, c6, c7 = st.columns(3)
        rating = c5.selectbox(
            "Rating", ["(all)", "1", "2", "3", "4", "5"], key="corpus_rating"
        )
        only_verbatim = c6.checkbox(
            "Rows with verbatim quotes only", value=False, key="corpus_verbatim"
        )
        page_size = c7.selectbox(
            "Rows per page", [25, 50, 100], index=1, key="corpus_page_size"
        )

    filters = {
        "search": search,
        "platform": platform,
        "city": city,
        "service_category": category,
        "rating": rating,
        "only_verbatim": only_verbatim,
    }
    total = corpus_count(settings=settings, **filters)
    max_page = max(1, (total + page_size - 1) // page_size)
    page = st.number_input(
        "Page", min_value=1, max_value=max_page, value=1, key="corpus_page"
    )
    rows = corpus_rows(
        settings=settings,
        limit=page_size,
        offset=(page - 1) * page_size,
        **filters,
    )
    start = (page - 1) * page_size + 1 if rows else 0
    st.caption(f"Showing {start}–{start + len(rows) - 1} of {total:,} matching rows.")
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.info("No corpus rows match these filters.")
    st.download_button(
        "Download filtered corpus CSV",
        corpus_csv(**filters),
        file_name="corpus_filtered.csv",
        mime="text/csv",
        disabled=total == 0,
    )

    st.subheader("Corpus shape")
    for column, label in (
        ("source_platform", "By platform"),
        ("city", "By city"),
        ("service_category", "By service category"),
    ):
        with st.expander(label, expanded=column == "source_platform"):
            counts = corpus_distribution(column, settings=settings)
            if counts:
                st.bar_chart(counts)
            else:
                st.caption("No indexed metadata available.")


def _render_reports(
    result: DiscoveryRun, settings, controls: dict[str, object]
) -> None:
    st.subheader("Download reports")
    st.caption(
        "These are generated from the run currently on screen. Emailing runs "
        "the same analysis again with the same controls and sends the result "
        "to the recipient below."
    )
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "Executive summary (HTML)",
        report_html(result),
        file_name="discovery_report.html",
        mime="text/html",
    )
    c2.download_button(
        "Executive summary (Markdown)",
        report_markdown(result),
        file_name="discovery_report.md",
        mime="text/markdown",
    )
    c3.download_button(
        "Full run JSON",
        run_json(result),
        file_name="discovery_run.json",
        mime="application/json",
    )
    c4, c5 = st.columns(2)
    c4.download_button(
        "Insights CSV",
        insights_csv(result.insights),
        file_name="insights.csv",
        mime="text/csv",
    )
    c5.download_button(
        "Evidence log CSV",
        evidence_log_csv(result.evidence_entries),
        file_name="evidence_log.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download all reports (ZIP)",
        report_bundle_zip(result),
        file_name="discovery_reports.zip",
        mime="application/zip",
        type="primary",
        width="stretch",
    )

    st.divider()
    st.subheader("Email the Report")
    with st.form("email_report_form"):
        recipient = st.text_input(
            "Recipient email", value=settings.default_report_recipient
        )
        submitted = st.form_submit_button("Send email", type="primary")
    if submitted:
        if not recipient.strip():
            st.error("Enter a recipient email address.")
            return
        webhook = settings.n8n_webhook_url
        base_url = settings.engine_public_url
        if not webhook or not base_url:
            st.error("Email delivery is not configured. Please contact the administrator.")
            return
        payload = report_request_payload(
            recipient=recipient.strip(),
            base_url=base_url,
            dry_run=bool(controls["dry_run"]),
            top_k=int(controls["top_k"]),
            question_id=str(controls["question_id"]),
            filters=controls["filters"],
            candidate_ideas=controls["candidate_ideas"],
            include_opportunities=bool(controls["include_opportunities"]),
        )
        with st.spinner("Sending report..."):
            delivery = send_report_via_n8n(
                webhook_url=webhook,
                payload=payload,
                token=settings.n8n_webhook_token,
            )
        if delivery.ok:
            st.success(delivery.message)
        else:
            st.error(delivery.message)


def _render_setup(status: dict[str, object]) -> None:
    st.warning(
        "The local indexes are not available yet. Build them before running "
        "discovery so retrieval has vector, metadata and BM25 stores."
    )
    st.markdown(
        markdown_table(
            ("artifact", "present"),
            (
                ("metadata SQLite", status["metadata_exists"]),
                ("Chroma vectors", status["vector_exists"]),
                ("BM25 index", status["bm25_exists"]),
            ),
        )
    )
    confirm = st.checkbox("I understand this rebuilds the local stores from docs/")
    if confirm and st.button("Rebuild local index", type="primary"):
        with st.spinner("Ingesting corpus and rebuilding indexes..."):
            summary = rebuild_index()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success(
            f"Indexed {summary['indexed']} chunks from "
            f"{summary['files_seen']} files. Reloading..."
        )
        st.rerun()


def main() -> None:
    settings = get_settings()
    status = store_status(settings)
    options = cached_filter_options()

    with st.sidebar:
        st.header("Controls")
        st.caption(f"Indexed chunks: {status['metadata_count']:,}")
        has_key = bool(settings.groq_api_key)
        use_groq = st.toggle(
            "Use live Groq analyst",
            value=has_key and settings.llm_provider == "groq",
            disabled=not has_key,
            help="When disabled, the deterministic offline analyst is used.",
        )
        if not has_key:
            st.caption("GROQ_API_KEY is not set; offline analyst only.")

        question_id = st.selectbox(
            "Finding",
            ["all", *QUESTION_SPECS],
            format_func=lambda value: (
                "All eight findings"
                if value == "all"
                else f"{value} · {finding_title(value)}"
            ),
        )
        top_k = st.slider("Retrieval top-k", min_value=5, max_value=40, value=settings.top_k)
        city = st.selectbox("City", ["(all)", *options["city"]])
        service_category = st.selectbox(
            "Service category", ["(all)", *options["service_category"]]
        )
        household_type = st.text_input("Household type", "")
        acquisition_channel = st.text_input("Acquisition channel", "")
        st.caption(
            "Household type and acquisition channel are not present in the "
            "current chunk metadata; they are reported as unavailable filters."
        )
        include_opportunities = st.checkbox("Rank opportunities", value=True)
        candidate_text = st.text_area(
            "Candidate ideas to screen",
            placeholder="offer a discount\nlaunch a membership",
            help="Each line is passed through the customer-side constraint gate.",
        )
        run_clicked = st.button(
            "Run discovery", type="primary", width="stretch"
        )

        st.divider()
        st.subheader("Index maintenance")
        if st.button("Export chunks + embeddings to data/", width="stretch"):
            from src.ingestion.export import export_chunks_to_text

            with st.spinner("Writing data/*.txt..."):
                export = export_chunks_to_text(settings=settings)
            st.caption(
                f"chunks.txt: {export.chunks_written} · "
                f"embeddings.txt: {export.embeddings_written} · "
                f"dim={export.embedding_dim}"
            )

    st.title("Urban Company — Repeat-Booking Discovery Engine")
    st.caption(
        "Bias-aware RAG over customer reviews, community posts and IR macro "
        "sources. All outputs are grounded in verbatim quotes."
    )

    filters: dict[str, str] = {}
    if city != "(all)":
        filters["city"] = city
    if service_category != "(all)":
        filters["service_category"] = service_category
    if household_type.strip():
        filters["household_type"] = household_type.strip()
    if acquisition_channel.strip():
        filters["acquisition_channel"] = acquisition_channel.strip()
    candidate_ideas = [
        line.strip() for line in candidate_text.splitlines() if line.strip()
    ]
    controls: dict[str, object] = {
        "question_id": question_id,
        "filters": filters,
        "top_k": top_k,
        "include_opportunities": include_opportunities,
        "dry_run": not use_groq,
        "candidate_ideas": candidate_ideas,
    }

    if run_clicked:
        if not status["ready"]:
            st.error("Build the local index before running discovery.")
        else:
            try:
                with st.spinner("Retrieving evidence and grounding claims..."):
                    result = run_discovery(
                        question_id=question_id,
                        filters=filters,
                        top_k=top_k,
                        include_opportunities=include_opportunities,
                        dry_run=not use_groq,
                        candidate_ideas=candidate_ideas,
                        settings=settings,
                        retriever=cached_retriever(),
                    )
                st.session_state["last_run"] = result
                st.session_state["last_controls"] = controls
            except Exception as exc:  # noqa: BLE001 - UI should not crash on provider errors
                st.exception(exc)
                st.stop()

    result = st.session_state.get("last_run")
    controls = st.session_state.get("last_controls", controls)

    tab_dashboard, tab_data, tab_insights, tab_evidence, tab_bias, tab_reports = st.tabs(
        [
            "Dashboard",
            "Data explorer",
            "Insights",
            "Evidence log",
            "Retrieval & bias",
            "Reports & email",
        ]
    )
    with tab_dashboard:
        _render_dashboard(settings)

    if not status["ready"]:
        with tab_data:
            _render_setup(status)
        for tab, message in (
            (tab_insights, "Build the local index to see discovery findings."),
            (tab_evidence, "Build the local index to create the evidence ledger."),
            (tab_bias, "Build the local index to see raw vs stratified retrieval."),
            (tab_reports, "Build the local index to generate downloadable reports."),
        ):
            with tab:
                st.info(message)
        return

    with tab_data:
        _render_data(settings, options)

    if result is None:
        for tab, message in (
            (tab_insights, "Run discovery to see the eight evidence-backed findings."),
            (tab_evidence, "Run discovery to build the evidence ledger."),
            (tab_bias, "Run discovery to see raw vs stratified retrieval."),
            (tab_reports, "Run discovery to generate downloadable reports."),
        ):
            with tab:
                st.info(message)
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Insights", len(result.insights))
    c2.metric("Claims", sum(len(item.claims) for item in result.insights))
    c3.metric("Evidence entries", len(result.evidence_entries))
    st.caption(f"Analyst mode: {result.provider_mode}")
    if result.analyst_error:
        st.warning("Provider failed; used offline fallback: " + _short(result.analyst_error))

    with tab_insights:
        _render_insights(result)
    with tab_evidence:
        _render_evidence(result)
    with tab_bias:
        _render_bias(result)
    with tab_reports:
        _render_reports(result, settings, controls)


if __name__ == "__main__":
    main()
