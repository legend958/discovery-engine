"""Interactive Streamlit browser UI for the discovery engine.

Run locally::

    streamlit run src/ui/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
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

# Okabe-Ito inspired color-blind-safe palette (blue/orange/gray). Use text + icons, not color alone.
PALETTE = {
    "primary": "#0072B2",   # blue
    "accent": "#E69F00",    # orange
    "neutral": "#4B5563",
    "bg": "#F7F9FB",
    "border": "#D0D7DE",
}


def _inject_styles() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {PALETTE['bg']}; }}
        .block-container {{ padding-top: 1.5rem; max-width: 1200px; }}
        .step-card {{
            border: 1px solid {PALETTE['border']};
            border-left: 6px solid {PALETTE['primary']};
            background: #FFFFFF;
            padding: 0.8rem 1rem;
            border-radius: 0.5rem;
            margin-bottom: 0.75rem;
        }}
        .step-muted {{ border-left-color: #9CA3AF; }}
        .step-active {{ border-left-color: {PALETTE['accent']}; }}
        .status-pill {{
            display: inline-block;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            border: 1px solid {PALETTE['border']};
            background: #FFFFFF;
            font-size: 0.85rem;
            margin-right: 0.4rem;
        }}
        .source-ok {{ color: {PALETTE['primary']}; font-weight: 600; }}
        .source-missing {{ color: #8A4B00; font-weight: 600; }}
        div[data-testid="stMetric"] {{
            background: #FFFFFF;
            border: 1px solid {PALETTE['border']};
            padding: 0.5rem 0.75rem;
            border-radius: 0.5rem;
        }}
        .small-note {{ color: {PALETTE['neutral']}; font-size: 0.9rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading retrieval stores...")
def cached_retriever():
    return build_stratified_retriever(get_settings())


@st.cache_data(show_spinner="Preparing review dashboard...")
def cached_dashboard_data(meta_db: str):
    return build_dashboard_data(meta_db)


def _short(value: str, limit: int = 320) -> str:
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _step(label: str, state: str, detail: str) -> None:
    # state: done/current/todo
    marker = {"done": "[Done]", "current": "[Current]", "todo": "[Next]"}.get(state, "[Next]")
    css = {"done": "step-card", "current": "step-card step-active", "todo": "step-card step-muted"}.get(state, "step-card step-muted")
    st.markdown(
        f"""<div class="{css}"><strong>{marker} {label}</strong><div class="small-note">{detail}</div></div>""",
        unsafe_allow_html=True,
    )


def _status_pills(items: list[str]) -> None:
    pills = "".join(f'<span class="status-pill">{item}</span>' for item in items)
    st.markdown(pills, unsafe_allow_html=True)


def _platform_chart(platforms: dict[str, int]) -> None:
    if not platforms:
        st.caption("No platform data available.")
        return
    frame = pd.DataFrame({"Platform": list(platforms.keys()), "Reviews": list(platforms.values())})
    chart = (
        alt.Chart(frame)
        .mark_bar(color=PALETTE["primary"])
        .encode(
            x=alt.X("Platform:N", sort="-y", title="Platform"),
            y=alt.Y("Reviews:Q", title="Substantive reviews"),
            tooltip=["Platform", "Reviews"],
        )
        .properties(height=260)
    )
    labels = chart.mark_text(dy=-6, color="#1F2937").encode(text="Reviews:Q")
    st.altair_chart(chart + labels, width="stretch")


def _render_dashboard(settings) -> None:
    from src.ui.formatting import markdown_table

    data = cached_dashboard_data(str(settings.meta_db))
    st.subheader("Review hygiene")
    st.caption("Built from the indexed corpus. This view is available before asking a question.")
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
        _platform_chart(data.platforms)
        st.caption("Chart uses a single blue color and labels so it remains readable without color cues.")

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
        with st.expander(f"{index}. {theme.title} - {theme.count:,} reviews ({theme.share:.1%})", expanded=index == 1):
            st.markdown("> " + theme.example_quote.replace("\r", " ").replace("\n", " "))
            st.markdown(f"**Evidence ID:** `{theme.example_doc_id}`  ")
            st.markdown(
                f"**Details:** {theme.example_platform} | {theme.example_city} | {theme.example_category}"
            )
            if theme.example_source_url.startswith("http"):
                st.markdown(f"**Source:** [Open source link]({theme.example_source_url})")
            else:
                st.markdown("**Source:** Source link unavailable (no URL in the source export).")


def _source_link_markdown(url: str) -> str:
    value = str(url or "").strip()
    if value.startswith("http://") or value.startswith("https://"):
        return f'<span class="source-ok">Source:</span> [Open source link]({value})'
    return '<span class="source-missing">Source:</span> Source link unavailable'


def _render_citations(citations) -> None:
    for citation in citations:
        location = " / ".join(
            part for part in (citation.source_platform, citation.city or "unspecified", citation.service_category) if part
        )
        rating = "-" if citation.rating is None else f"{citation.rating:g}"
        st.markdown(f"**Evidence ID:** `{citation.doc_id}` | **Location:** {location} | **Rating:** {rating}")
        st.markdown("> " + citation.quote.replace("\r", " ").replace("\n", " "))
        st.markdown(_source_link_markdown(citation.source_url), unsafe_allow_html=True)


def _render_answer(result: DiscoveryRun) -> None:
    insight = result.insights[0]
    st.subheader("Answer")
    _status_pills([
        f"Status: {insight.status}",
        f"Cited claims: {len(insight.claims)}",
        f"Mode: {result.provider_mode}",
    ])
    st.markdown(f"### {finding_title(insight.question_id)}")
    st.markdown(insight.answer or "_No answer returned._")
    if result.analyst_error:
        st.warning("Provider issue detected. Showing offline grounded answer. Details: " + _short(result.analyst_error))
    if insight.observability_gaps:
        with st.expander("Observability gaps (what the data cannot confirm)", expanded=False):
            st.markdown(markdown_bullets(insight.observability_gaps))

    st.markdown("**Claims and evidence**")
    st.caption("Each claim includes verbatim evidence and a source link when available.")
    if not insight.claims:
        st.info("No cited claims were returned for this question.")
    for index, claim in enumerate(insight.claims, start=1):
        with st.container(border=True):
            st.markdown(f"**Claim {index} [{claim.observation_status}]** {claim.statement}")
            if claim.citations:
                _render_citations(claim.citations)
            else:
                st.markdown('<span class="source-missing">Source:</span> Source link unavailable', unsafe_allow_html=True)


def _render_report_actions(result: DiscoveryRun, settings, controls: dict[str, object]) -> None:
    st.divider()
    st.subheader("Step 3: Download or email this report")
    st.caption("The report contains the answer and source links shown above.")
    html = report_html(result)
    markdown = report_markdown(result)
    c1, c2 = st.columns(2)
    c1.download_button("Download report (HTML)", html, file_name="discovery_answer.html", mime="text/html", width="stretch")
    c2.download_button("Download report (Markdown)", markdown, file_name="discovery_answer.md", mime="text/markdown", width="stretch")

    with st.form("email_answer_form", clear_on_submit=False):
        recipient = st.text_input("Recipient email", value="", placeholder="name@example.com")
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
        payload["subject"] = f"Urban Company discovery report - {finding_title(insight.question_id)}"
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

    st.warning("Local indexes are not available yet. Build them before asking questions.")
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
    _inject_styles()
    settings = get_settings()
    status = store_status(settings)

    st.title("Urban Company - Discovery Assistant")
    st.caption("Evidence-grounded answers for 8 repeat-booking discovery questions. Every claim includes a source link.")
    _status_pills([
        f"Index: {'Ready' if status['ready'] else 'Not ready'}",
        f"Indexed chunks: {status.get('metadata_count', 0):,}",
        "Email: Available" if settings.n8n_webhook_url else "Email: Not configured",
    ])

    tab_dashboard, tab_assistant = st.tabs(["Dashboard", "FAQ assistant"])

    with tab_dashboard:
        _render_dashboard(settings)

    with tab_assistant:
        if not status["ready"]:
            _render_setup(status)
            return

        with st.expander("Advanced settings (optional)", expanded=False):
            has_key = bool(settings.groq_api_key)
            use_groq = st.toggle(
                "Use live Groq analyst",
                value=has_key and settings.llm_provider == "groq",
                disabled=not has_key,
                help="When off, the deterministic offline analyst is used.",
            )
            if not has_key:
                st.caption("GROQ_API_KEY is not set; offline analyst only.")
            top_k = st.slider("Retrieval top-k", min_value=5, max_value=40, value=settings.top_k)
        if "use_groq" not in locals():
            use_groq = bool(settings.groq_api_key) and settings.llm_provider == "groq"
            top_k = settings.top_k

        controls = {"dry_run": not use_groq, "top_k": top_k}
        selected_id = st.session_state.get("run_question_id")
        result = st.session_state.get("faq_result")

        st.subheader("Ask a discovery question")
        st.caption("Step 1 of 3: Choose a question")
        st.caption("Pick one of the 8 supported questions. This keeps answers focused and fast (Hick's law).")
        prompt_cols = st.columns(2)
        for index, (question_id, spec) in enumerate(QUESTION_SPECS.items()):
            label = finding_title(question_id)
            is_selected = selected_id == question_id
            button_label = f"{'[Selected] ' if is_selected else ''}{label}"
            if prompt_cols[index % 2].button(button_label, key=f"qbtn_{question_id}", width="stretch"):
                st.session_state["faq_prompt"] = spec.text
                st.session_state["run_question_id"] = question_id
                st.session_state.pop("faq_unmatched", None)
                st.rerun()

        st.markdown("**Or type your question**")
        prompt = st.chat_input("Type a question (it will be matched to one of the 8 supported questions)...")
        if prompt:
            st.session_state["faq_prompt"] = prompt
            matched = match_discovery_question(prompt)
            st.session_state["run_question_id"] = matched.id if matched else None
            if matched is None:
                st.session_state["faq_unmatched"] = prompt
            else:
                st.session_state.pop("faq_unmatched", None)
            st.rerun()

        unmatched = st.session_state.get("faq_unmatched")
        if unmatched and not selected_id:
            st.warning("I can answer only the 8 supported discovery questions. Please pick one of the suggested questions above.")
            st.caption(f"Unmatched question: {unmatched}")

        st.divider()
        st.subheader("Step 2: Review the answer")
        if selected_id:
            st.caption(f"Selected question: {finding_title(selected_id)}")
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
                except Exception as exc:  # noqa: BLE001
                    st.exception(exc)
                    return
            result = st.session_state.get("faq_result")
            _render_answer(result)
            _render_report_actions(result, settings, st.session_state.get("faq_controls", controls))

            # Progress indicator (Zeigarnik): show completed/remaining after an answer.
            answered = selected_id
            st.divider()
            st.markdown("**Progress**")
            done_count = 1 if answered else 0
            st.caption(f"{done_count} of 8 questions answered in this view. You can select another question any time.")
        else:
            _step("Choose a question", "current", "Select one of the 8 suggested questions or type your own.")
            _step("Review the answer", "todo", "The answer will appear here with claims and source links.")
            _step("Download or email report", "todo", "Generate a report after the answer is ready.")
            st.info("Select a suggested question to generate a grounded answer.")


if __name__ == "__main__":
    main()
