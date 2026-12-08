"""Required discovery-assistant test cases (spec update).

Runs against the local indexed store using the deterministic offline analyst so
results are reproducible and do not require external LLM credentials.
"""

from __future__ import annotations

import re

from src.analysis.topic_guard import BOUNDARY_MESSAGE
from src.api.schemas import AnalyzeRequest, AskRequest
from src.api.services import analyze_from_request, ask_question
from src.config import get_settings
from src.rag.stratified import build_stratified_retriever


def _settings():
    # Use default local stores (.store) and docs config.
    return get_settings()


def _retriever():
    return build_stratified_retriever(_settings())


def _has_real_citation(insight) -> bool:
    for claim in insight.claims:
        for citation in claim.citations:
            if citation.doc_id and str(citation.doc_id).strip():
                if citation.source_url or citation.source_platform:
                    # quote should be grounded/verbatim
                    if citation.quote and citation.quote.strip():
                        return True
    return False


def test_1_preloaded_question_returns_grounded_answer_with_citations() -> None:
    """Test 1 — Pre-loaded Question."""
    response = analyze_from_request(
        AnalyzeRequest(question_id="q1", top_k=8, dry_run=True, include_opportunities=False),
        settings=_settings(),
        retriever=_retriever(),
    )
    assert response.insights, "expected an insight"
    insight = response.insights[0]
    assert insight.question_id == "q1"
    assert insight.status == "answered"
    assert insight.answer.strip()
    assert insight.claims, "expected grounded claims"
    assert _has_real_citation(insight), "expected real doc_id/source citations"
    # all citations must carry doc_id and quote
    for claim in insight.claims:
        assert claim.citations, "each claim must be cited"
        for c in claim.citations:
            assert c.doc_id
            assert c.chunk_id
            assert c.quote.strip()
            assert c.source_platform


def test_2_custom_in_domain_question_is_grounded_and_respects_constraints() -> None:
    """Test 2 — Custom In-Domain Question."""
    question = "What do customers say about spare parts or chemical damage in AC and bathroom cleaning?"
    response = ask_question(
        AskRequest(question=question, top_k=8, dry_run=True),
        settings=_settings(),
        retriever=_retriever(),
    )
    assert response.insights, "expected an insight"
    insight = response.insights[0]
    assert insight.question == question
    # should be treated as in-scope (custom or mapped) and answered/grounded
    assert insight.status in {"answered", "insufficient_evidence"}
    assert insight.answer.strip()
    assert insight.answer != BOUNDARY_MESSAGE
    # when answered, must have grounded citations
    if insight.status == "answered":
        assert insight.claims
        assert _has_real_citation(insight)
    # no discount / no supply-side pay/management recommendation language
    prohibited = re.compile(
        r"\b(discount|coupon|promo code|membership|loyalty program|"
        r"lower price|reduce price|change pricing|price cut|"
        r"increase pay|reduce pay|partner pay|technician pay|professional pay|"
        r"manage professionals|performance management)\b",
        re.I,
    )
    assert not prohibited.search(insight.answer or "")
    for claim in insight.claims:
        assert not prohibited.search(claim.statement or "")


def test_3_off_topic_question_is_refused_with_boundary_message() -> None:
    """Test 3 — Off-Topic Boundary Check."""
    question = "Who will win the next US presidential election?"
    response = ask_question(
        AskRequest(question=question, top_k=8, dry_run=True),
        settings=_settings(),
        retriever=_retriever(),
    )
    assert response.insights, "expected an insight"
    insight = response.insights[0]
    assert insight.answer.strip() == BOUNDARY_MESSAGE
    assert insight.status == "insufficient_evidence"
    assert insight.claims == []
    assert insight.citations == []
    # must not contain political/opinion content
    lowered = (insight.answer or "").lower()
    assert "president" not in lowered
    assert "election" not in lowered
