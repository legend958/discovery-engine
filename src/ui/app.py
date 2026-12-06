"""Interactive Streamlit browser UI for the discovery engine.

Run locally::

    streamlit run src/ui/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.questions import QUESTION_SPECS, finding_title, match_discovery_question  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.rag.stratified import build_stratified_retriever  # noqa: E402
from src.ui.dashboard import build_dashboard_data  # noqa: E402
from src.ui.formatting import markdown_bullets  # noqa: E402
from src.ui.services import (  # noqa: E402
    DiscoveryRun,
    rebuild_index,
    report_html,
    report_markdown,
    report_request_payload,
    run_discovery,
    send_report_via_n8n,
    store_status,
)

st.set_page_config(page_title="UC Discovery Engine", page_icon=":mag:", layout="wide")


@st.cache_resource(show_spinner="Loading retrieval stores...")
def cached_retriever():
    return build_stratified_retriever(get_settings())


@st.cache_data(show_spinner="Preparing review dashboard...")
def cached_dashboard_data(meta_db: str):
    return build_dashboard_data(meta_db)


def _short(value: str, limit: int = 320) -> str:
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _render_dashboard(settings) -> None:
    from src.ui.formatting import markdown_table

    data = cached_dashboard_data(str(settings.meta_db))
    st.subheader("Review hygiene")
    st.caption("Built directly from the indexed corpus, so it is available on page load without running discovery.")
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
                ("Low-information generic reviews", data.low_information_held_out, "held out"),
                ("Exact text duplicates", data.duplicates_removed, "deduplicated"),
            ),
        )
    )
    if data.platforms:
        st.markdown("**Substantive review mix by platform**")
        st.bar_chart(data.platforms)

    st.subheader("Top 7 problem clusters")
    if not data.themes:
        st.info("No problem themes were detected in the indexed corpus.")
        return
    st.markdown(
        markdown_table(
            ("#", "problem cluster", "reviews", "share", "main platforms"),
            (
                (
                    index,
                    theme.title,
                    f"{theme.count:,}",
                    f"{theme.share:.1%}",
                    ", ".join(f"{platform} {count}" for platform, count in list(theme.platforms.items())[:2]),
                )
                for index, theme in enumerate(data.themes, start=1)
            ),
        )
    )
    for index, theme in enumerate(data.themes, start=1):
        with st.expander(f"{index}. {theme.title} — {theme.count:,} reviews ({theme.share:.1%})", expanded=index == 1):
            st.markdown("> " + theme.example_quote.replace("\r", " ").replace("\n", " "))
            st.markdown(f"`{theme.example_doc_id}` · {theme.example_platform} · {theme.example_city} · {theme.example_category}")
            if theme.example_source_url.startswith("http"):
                st.markdown(f"[source URL]({theme.example_source_url})")
            else:
                st.caption("Source URL: not available in the originating export.")


def _source_link_markdown(url: str) -> str:
    value = str(url or "").strip()
    if value.startswith("http://") or value.startswith("https://"):
        return f"[Source link]({value})"
    return "Source link unavailable"


def _render_citations(citations) -> None:
    for citation in citations:
        location = " / ".join(
            part for part in (citation.source_platform, citation.city or "unspecified", citation.service_category) if part
        )
        rating = "—" if citation.rating is None else f"{citation.rating:g}"
        st.markdown(f"`{citation.doc_id}` · {location} · rating {rating}")
        st.markdown("> " + citation.quote.replace("\r", " ").replace("\n", " "))
        st.markdown(_source_link_markdown(citation.source_url))


def _render_answer(result: DiscoveryRun) -> None:
    insight = result.insights[0]
    st.markdown(f"### {finding_title(insight.question_id)}")
    st.caption(f"{insight.status} · {len(insight.claims)} cited claim(s) · Analyst mode: {result.provider_mode}")
    st.markdown(insight.answer or "_No answer returned._")
    if result.analyst_error:
        st.warning("Provider failed; used offline fallback: " + _short(result.analyst_error))
    if insight.observability_gaps:
        with st.expander("Observability gaps", expanded=False):
            st.markdown(markdown_bullets(insight.observability_gaps))
    st.markdown("**Claims and evidence**")
    if not insight.claims:
        st.info("No cited claims were returned for this question.")
    for index, claim in enumerate(insight.claims, start=1):
        with st.container(border=True):
            st.markdown(f"**Claim {index} [{claim.observation_status}]** {claim.statement}")
            if claim.citations:
                _render_citations(claim.citations)
            else:
                st.caption("Source link unavailable")


def _render_report_actions(result: DiscoveryRun, settings, controls: dict[str, object]) -> None:
    st.divider()
    st.subheader("Download or email this answer")
    html = report_html(result)
    markdown = report_markdown(result)
    c1, c2 = st.columns(2)
    c1.download_button("Download report (HTML)", html, file_name="discovery_answer.html", mime="text/html")
    c2.download_button("Download report (Markdown)", markdown, file_name="discovery_answer.md", mime="text/markdown")

    with st.form("email_answer_form", clear_on_submit=False):
        recipient = st.text_input("Recipient email", value="")
        submitted = st.form_submit_button("Send email", type="primary")
    if submitted:
        if not recipient.strip():
            st.error("Enter a recipient email address.")
            return
        webhook = settings.n8n_webhook_url
        if not webhook:
            st.error("Email delivery is not configured. Please contact the administrator.")
            return
        insight = result.insights[0]
        payload = report_request_payload(
            recipient=recipient.strip(),
            base_url=settings.engine_public_url or "https://discovery-engine-api-o35v.onrender.com",
            dry_run=bool(controls["dry_run"]),
            top_k=int(controls["top_k"]),
            question_id=insight.question_id,
            filters={},
            include_opportunities=False,
        )
        payload["subject"] = f"Urban Company discovery report — {finding_title(insight.question_id)}"
        payload["html"] = html
        payload["markdown"] = markdown
        with st.spinner("Sending report..."):
            delivery = send_report_via_n8n(webhook_url=webhook, payload=payload, token=settings.n8n_webhook_token)
        if delivery.ok:
            st.success(delivery.message)
        else:
            st.error(delivery.message)


def _render_setup(status: dict[str, object]) -> None:
    from src.ui.formatting import markdown_table

    st.warning("The local indexes are not available yet. Build them before running discovery.")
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
        st.success(f"Indexed {summary['indexed']} chunks from {summary['files_seen']} files. Reloading...")
        st.rerun()


def _run_selected_question(question_id: str, *, dry_run: bool, top_k: int, retriever, settings) -> DiscoveryRun:
    return run_discovery(
        question_id=question_id,
        filters={},
        top_k=top_k,
        include_opportunities=False,
        dry_run=dry_run,
        settings=settings,
        retriever=retriever,
    )


def main() -> None:
    settings = get_settings()
    status = store_status(settings)

    st.title("Urban Company — Discovery Assistant")
    st.caption("Ask one of the eight discovery questions. Answers are grounded in verbatim evidence with source links.")

    tab_dashboard, tab_assistant = st.tabs(["Dashboard", "FAQ assistant"])

    with tab_dashboard:
        _render_dashboard(settings)

    with tab_assistant:
        if not status["ready"]:
            _render_setup(status)
            return

        with st.expander("Advanced settings", expanded=False):
            has_key = bool(settings.groq_api_key)
            use_groq = st.toggle(
                "Use live Groq analyst",
                value=has_key and settings.llm_provider == "groq",
                disabled=not has_key,
                help="When disabled, the deterministic offline analyst is used.",
            )
            if not has_key:
                st.caption("GROQ_API_KEY is not set; offline analyst only.")
            top_k = st.slider("Retrieval top-k", min_value=5, max_value=40, value=settings.top_k)
        if "use_groq" not in locals():
            use_groq = bool(settings.groq_api_key) and settings.llm_provider == "groq"
            top_k = settings.top_k

        st.subheader("Ask a discovery question")
        st.caption("Pick a suggested question or type your own. The assistant answers the closest supported discovery question.")
        prompt_cols = st.columns(2)
        for index, (question_id, spec) in enumerate(QUESTION_SPECS.items()):
            label = finding_title(question_id)
            if prompt_cols[index % 2].button(label, key=f"qbtn_{question_id}", use_container_width=True):
                st.session_state["faq_prompt"] = spec.text
                st.session_state["run_question_id"] = question_id

        prompt = st.chat_input("Ask one of the 8 discovery questions...")
        if prompt:
            st.session_state["faq_prompt"] = prompt
            matched = match_discovery_question(prompt)
            st.session_state["run_question_id"] = matched.id if matched else None
            if matched is None:
                st.session_state["faq_unmatched"] = prompt

        selected_id = st.session_state.get("run_question_id")
        unmatched = st.session_state.get("faq_unmatched")
        if unmatched and not selected_id:
            st.warning("I can answer only the 8 supported discovery questions. Pick one of the suggested questions above.")
            st.caption(f"Unmatched question: {unmatched}")

        controls = {"dry_run": not use_groq, "top_k": top_k}

        if selected_id:
            current = st.session_state.get("faq_result")
            current_controls = st.session_state.get("faq_controls")
            if (
                current is None
                or current.insights[0].question_id != selected_id
                or current_controls != controls
            ):
                try:
                    with st.spinner("Retrieving evidence and generating the answer..."):
                        result = _run_selected_question(
                            selected_id,
                            dry_run=not use_groq,
                            top_k=top_k,
                            retriever=cached_retriever(),
                            settings=settings,
                        )
                    st.session_state["faq_result"] = result
                    st.session_state["faq_controls"] = controls
                    st.session_state.pop("faq_unmatched", None)
                except Exception as exc:  # noqa: BLE001
                    st.exception(exc)
                    return

        result = st.session_state.get("faq_result")
        if result is None:
            st.info("Select a suggested question to generate a grounded answer.")
            return

        _render_answer(result)
        _render_report_actions(result, settings, st.session_state.get("faq_controls", controls))


if __name__ == "__main__":
    main()
