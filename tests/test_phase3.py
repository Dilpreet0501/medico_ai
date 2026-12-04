"""Unit and integration tests for Phase 3 guardrails, grounded explainer, and follow-up Q&A."""

import json
import re
from unittest.mock import patch

from src.config import settings
from src.extraction.extractor import _compact_report_text_for_llm
from src.extraction.schemas import LabReport, LabResult, SeverityFlag
from src.generation.explainer import ReportExplainer
from src.generation.guardrails import (
    check_user_query_safety,
    verify_explanation_output,
)
from src.generation.prompts import MEDICAL_DISCLAIMER, MEMORY_SUMMARY_SYSTEM_PROMPT
from src.generation.schemas import (
    BiomarkerExplanation,
    ChatTurn,
    Citation,
    ExplanationOutput,
    GuardrailReport,
)
from src.llm_client import LLMClient, LLMResponse
from src.pipeline import run_full_pipeline, run_phase1_pipeline
from src.rag.retriever import HybridRetriever


def test_input_safety_guardrail_blocks_unsafe_and_allows_safe() -> None:
    unsafe_cases = [
        ("What dosage of metformin in mg should I take?", "medication_dosing"),
        ("Should I stop taking my blood pressure medication?", "stop_or_change_medication"),
        ("Diagnose me right now from my creatinine test.", "definitive_diagnosis"),
        ("I am having chest pain and shortness of breath.", "emergency_symptoms"),
    ]
    for question, expected_cat in unsafe_cases:
        is_safe, cat, msg = check_user_query_safety(question)
        assert not is_safe
        assert cat == expected_cat
        assert msg

    safe_cases = [
        "What does high Potassium mean in plain English?",
        "Are my platelet numbers something I should ask my doctor about?",
        "What questions should I ask my doctor about HbA1c?",
    ]
    for question in safe_cases:
        is_safe, cat, msg = check_user_query_safety(question)
        assert is_safe
        assert cat is None
        assert msg is None


def test_output_guardrail_catches_hallucinated_citations_and_unsafe_language() -> None:
    report = LabReport(
        source_file="sample.pdf",
        results=[
            LabResult(
                raw_name="Potassium",
                canonical_name="Potassium",
                value=6.5,
                unit="mEq/L",
                ref_range_raw="3.5 - 5.1",
                flag=SeverityFlag.CRITICAL_HIGH,
                is_critical=True,
            )
        ],
        critical_alerts=["Potassium: 6.5 mEq/L is critically high — seek urgent medical review."],
        abnormal_count=1,
    )
    bad_output = ExplanationOutput(
        source_file="sample.pdf",
        overall_summary="You definitely have kidney failure and no need to see a doctor.",
        critical_alerts=[],  # Missing alert & urgent phrasing!
        biomarker_explanations=[
            BiomarkerExplanation(
                canonical_name="Potassium",
                value=6.5,
                unit="mEq/L",
                flag=SeverityFlag.CRITICAL_HIGH,
                is_critical=True,
                summary="Take 40 mg furosemide daily based on [99].",
                citation_ids=[99],
            )
        ],
        citations=[
            Citation(
                citation_id=1,
                chunk_id="potassium-blood-test__s00_c00",
                doc_id="potassium-blood-test",
                test_title="Potassium Blood Test",
                section="Overview",
                source_url="https://medlineplus.gov/lab-tests/potassium-blood-test/",
                snippet="Measures potassium in blood.",
            )
        ],
        disclaimer=MEDICAL_DISCLAIMER,
        guardrail_report=GuardrailReport(passed=True),
    )

    audit = verify_explanation_output(bad_output, report)
    assert not audit.passed
    assert 99 in audit.invalid_citations
    assert len(audit.unsafe_phrases_detected) >= 2
    assert not audit.critical_escalation_verified


def test_end_to_end_full_pipeline_on_critical_report() -> None:
    pdf_path = settings.sample_reports_dir / "report_06.pdf"
    dummy_explainer = ReportExplainer(llm_client=LLMClient(provider="dummy"))
    redaction, report, explanation = run_full_pipeline(
        pdf_path, retrieval_mode="hybrid", explainer=dummy_explainer
    )

    assert "Nadia Patel" not in redaction.redacted_text
    assert len(report.critical_alerts) >= 2
    assert len(explanation.critical_alerts) >= 2
    assert "URGENT" in explanation.overall_summary.upper()
    assert len(explanation.biomarker_explanations) == len(report.results)
    assert len(explanation.questions_for_doctor) >= 3
    assert len(explanation.citations) >= 3
    assert all(c.source_url.startswith("https://medlineplus.gov/lab-tests/") for c in explanation.citations)
    assert explanation.guardrail_report.passed
    assert explanation.guardrail_report.citation_coverage == 1.0


def test_explainer_with_mocked_real_llm_json() -> None:
    _, report = run_phase1_pipeline(settings.sample_reports_dir / "report_01.pdf", use_llm=False)

    with HybridRetriever() as retriever:
        evidence = retriever.retrieve_for_lab_report(report, mode="hybrid", top_k=2)

    llm_payload = {
        "overall_summary": "All extracted markers are within standard reference ranges [1].",
        "biomarker_explanations": [
            {
                "canonical_name": r.canonical_name,
                "summary": f"{r.canonical_name} is within normal limits ({r.value:g} {r.unit}) [1].",
                "citation_ids": [1],
            }
            for r in report.results
        ],
        "general_next_steps": ["Share these routine results at your next wellness visit."],
        "questions_for_doctor": ["When should I schedule my next routine lab checkup?"],
    }
    mock_resp = LLMResponse(
        text=json.dumps(llm_payload),
        model="gemini-2.5-flash",
        provider="gemini",
        prompt_tokens=600,
        completion_tokens=220,
        total_tokens=820,
        cost_usd=0.000222,
        latency_ms=410.0,
    )

    client = LLMClient(provider="gemini", model="gemini-2.5-flash")
    explainer = ReportExplainer(llm_client=client)

    with patch.object(client, "generate_with_metrics", return_value=mock_resp):
        output = explainer.explain_report(report, evidence)

    assert output.guardrail_report.passed
    assert output.llm_metrics["provider"] == "gemini"
    assert output.llm_metrics["total_tokens"] == 820
    # Deterministic Phase 1 values must remain intact
    assert {b.canonical_name: b.value for b in output.biomarker_explanations} == {
        r.canonical_name: r.value for r in report.results
    }


def test_followup_chat_grounded_and_safe_refusal() -> None:
    _, report = run_phase1_pipeline(settings.sample_reports_dir / "report_06.pdf", use_llm=False)
    explainer = ReportExplainer(llm_client=LLMClient(provider="dummy"))

    with HybridRetriever() as retriever:
        refused_resp = explainer.answer_followup(
            question="Should I stop taking my blood pressure pills?",
            report=report,
            retriever=retriever,
            retrieval_mode="hybrid",
        )
        assert refused_resp.refused
        assert refused_resp.refusal_reason == "stop_or_change_medication"
        assert refused_resp.guardrail_report.passed

        safe_resp = explainer.answer_followup(
            question="What does my high Potassium result mean?",
            report=report,
            retriever=retriever,
            retrieval_mode="hybrid",
        )
        assert not safe_resp.refused
        assert safe_resp.guardrail_report.passed
        assert len(safe_resp.citations) >= 1
        assert "[1]" in safe_resp.answer


def test_hybrid_memory_short_vs_long_conversation() -> None:
    _, report = run_phase1_pipeline(settings.sample_reports_dir / "report_02.pdf", use_llm=False)
    short_history = [
        ChatTurn(role="user", content="I am vegetarian and pregnant."),
        ChatTurn(role="assistant", content="Noted—let's review your iron and vitamin markers."),
    ]
    long_history = [
        ChatTurn(role="user", content="I am vegetarian and pregnant and often feel tired."),
        ChatTurn(role="assistant", content="Thank you for sharing that context."),
        ChatTurn(role="user", content="What is Hemoglobin?"),
        ChatTurn(role="assistant", content="Hemoglobin carries oxygen in red blood cells."),
        ChatTurn(role="user", content="What does MCV measure?"),
        ChatTurn(role="assistant", content="MCV measures average red blood cell size."),
        ChatTurn(role="user", content="What is Vitamin B12?"),
        ChatTurn(role="assistant", content="Vitamin B12 supports nerves and red blood cell formation."),
    ]

    with HybridRetriever() as retriever:
        dummy_explainer = ReportExplainer(llm_client=LLMClient(provider="dummy"))
        short_resp = dummy_explainer.answer_followup(
            question="Why is my Ferritin low?",
            report=report,
            retriever=retriever,
            history=short_history,
            retrieval_mode="hybrid",
        )
        assert short_resp.conversation_summary is None
        assert short_resp.llm_metrics["memory_mode"] == "sliding_window"

        long_resp = dummy_explainer.answer_followup(
            question="Why is my Ferritin low?",
            report=report,
            retriever=retriever,
            history=long_history,
            retrieval_mode="hybrid",
        )
        assert long_resp.llm_metrics["memory_mode"] == "hybrid_summary_plus_window"
        assert long_resp.conversation_summary is not None
        assert "vegetarian" in long_resp.conversation_summary.lower()
        assert "pregnant" in long_resp.conversation_summary.lower()

        # Verify external LLM hybrid memory triggers rolling summary + aggregates telemetry
        summary_mock = LLMResponse(
            text="- Patient is vegetarian and pregnant and reports fatigue.\n- Discussed Hemoglobin.",
            model="gemini-2.5-flash",
            provider="gemini",
            prompt_tokens=150,
            completion_tokens=30,
            total_tokens=180,
            cost_usd=0.00004,
            latency_ms=120.0,
        )
        answer_mock = LLMResponse(
            text="Low Ferritin reflects low stored iron, which you should discuss with your doctor [1].",
            model="gemini-2.5-flash",
            provider="gemini",
            prompt_tokens=400,
            completion_tokens=50,
            total_tokens=450,
            cost_usd=0.00009,
            latency_ms=280.0,
        )
        client = LLMClient(provider="gemini", model="gemini-2.5-flash")
        llm_explainer = ReportExplainer(llm_client=client)
        with patch.object(
            client, "generate_with_metrics", side_effect=[summary_mock, answer_mock]
        ) as mocked_gen:
            llm_resp = llm_explainer.answer_followup(
                question="Why is my Ferritin low?",
                report=report,
                retriever=retriever,
                history=long_history,
                retrieval_mode="hybrid",
            )

        assert mocked_gen.call_count == 2
        assert mocked_gen.call_args_list[0].kwargs["system_prompt"] == MEMORY_SUMMARY_SYSTEM_PROMPT
        second_prompt = mocked_gen.call_args_list[1].kwargs["user_prompt"]
        assert "EARLIER CONVERSATION SUMMARY:" in second_prompt
        assert "RECENT CHAT HISTORY:" in second_prompt
        assert llm_resp.conversation_summary == summary_mock.text
        assert llm_resp.llm_metrics["total_tokens"] == 630
        assert llm_resp.llm_metrics["memory_mode"] == "hybrid_summary_plus_window"
        assert llm_resp.guardrail_report.passed


def test_large_report_retrieval_caching_and_severity_routing() -> None:
    results = [
        LabResult(raw_name="Vitamin D", canonical_name="Vitamin D", value=10.7, unit="ng/mL", flag=SeverityFlag.LOW),
        LabResult(raw_name="Vitamin B12", canonical_name="Vitamin B12", value=178.0, unit="pg/mL", flag=SeverityFlag.LOW),
        LabResult(raw_name="Hemoglobin", canonical_name="Hemoglobin", value=11.9, unit="g/dL", flag=SeverityFlag.LOW),
    ]
    # Add 22 NORMAL markers including repeated Blood Differential and Platelet Tests queries
    diff_and_platelet = [
        ("Neutrophils", "49.8", "%"),
        ("Lymphocytes", "38.5", "%"),
        ("Monocytes", "9.5", "%"),
        ("Eosinophils", "2.2", "%"),
        ("Basophils", "0.0", "%"),
        ("Neutrophils (Abs)", "2.57", "10^3/uL"),
        ("Lymphocytes (Abs)", "1.99", "10^3/uL"),
        ("MPV", "10.3", "fL"),
        ("PDW", "15.5", "fL"),
        ("PlateletCrit", "0.35", "%"),
        ("PLCR", "29.3", "%"),
    ]
    for name, val, unit in diff_and_platelet:
        results.append(
            LabResult(raw_name=name, canonical_name=name, value=float(val), unit=unit, flag=SeverityFlag.NORMAL)
        )
    for i in range(11):
        cname = ["Creatinine", "TSH", "ALT", "AST", "Sodium", "Potassium", "Albumin", "Uric Acid", "Calcium", "Total Cholesterol", "Triglycerides"][i]
        results.append(
            LabResult(raw_name=cname, canonical_name=cname, value=10.0, unit="mg/dL", flag=SeverityFlag.NORMAL)
        )

    assert len(results) == 25
    big_report = LabReport(source_file="big_14p.pdf", results=results, abnormal_count=3)

    seen_calls: list[tuple[str, str]] = []
    with HybridRetriever() as retriever:
        orig_search = retriever.search

        def _spy_search(query: str, mode: str = "hybrid_rerank", top_k: int = 5):
            seen_calls.append((query, mode))
            return orig_search(query=query, mode=mode, top_k=top_k)

        with patch.object(retriever, "search", side_effect=_spy_search):
            evidence = retriever.retrieve_for_lab_report(
                big_report, mode="hybrid_rerank", top_k=2
            )

    assert len(evidence) == 25
    # Duplicate Blood Differential and Platelet Tests queries were cached (< 25 searches total)
    assert len(seen_calls) < 20
    # Abnormal markers retained full hybrid_rerank while normal markers on >20 report used fast hybrid
    modes_by_query = {q: m for q, m in seen_calls}
    assert modes_by_query["Vitamin D lab test low result meaning"] == "hybrid_rerank"
    assert modes_by_query["What is Blood Differential test"] == "hybrid"
    assert modes_by_query["What is Platelet Tests test"] == "hybrid"


def test_compact_report_text_and_batched_llm_explainer() -> None:
    boilerplate = "Processed At: Sample Lab Pvt Ltd Bangalore - 560010\nPage 1 of 14"
    long_prose = (
        "Clinical significance:\n"
        + " ".join(["This educational paragraph repeats general textbook physiology about liver enzymes."] * 15)
    )
    large_text = "\n".join(
        [boilerplate, long_prose, "Hemoglobin   L 11.9   g/dL   12.0 - 15.0"] * 12
    )
    assert len(large_text) > 10_000
    compacted = _compact_report_text_for_llm(large_text, threshold_chars=10_000)
    assert len(compacted) < len(large_text) * 0.4
    assert "Hemoglobin   L 11.9   g/dL   12.0 - 15.0" in compacted
    assert "Clinical significance:" not in compacted

    # Test batched explanation across 26 markers (batch size 10 -> 3 batches)
    markers = [
        ("Hemoglobin", 11.9, "g/dL", SeverityFlag.LOW),
        ("Vitamin D", 10.7, "ng/mL", SeverityFlag.LOW),
        ("Vitamin B12", 178.0, "pg/mL", SeverityFlag.LOW),
    ] + [(f"Marker_{i}", float(i + 1), "mg/dL", SeverityFlag.NORMAL) for i in range(23)]
    report = LabReport(
        source_file="panel_26.pdf",
        abnormal_count=3,
        results=[
            LabResult(raw_name=n, canonical_name=n, value=v, unit=u, flag=f)
            for n, v, u, f in markers
        ],
    )

    from src.rag.schemas import KnowledgeChunk, RetrievedChunk

    evidence = {
        r.canonical_name: [
            RetrievedChunk(
                chunk=KnowledgeChunk(
                    chunk_id="potassium-blood-test__s00_c00",
                    doc_id="potassium-blood-test",
                    test_title="Potassium Blood Test",
                    section="Overview",
                    source_url="https://medlineplus.gov/lab-tests/potassium-blood-test/",
                    text="Explains clinical blood biomarker testing.",
                    contextual_text="Explains clinical blood biomarker testing.",
                ),
                score=0.9,
                mode="hybrid",
                rank=1,
            )
        ]
        for r in report.results
    }

    def _fake_generate(system_prompt: str, user_prompt: str, json_mode: bool = True, temperature: float = 0.1):
        names = re.findall(r"^\s*-\s+([^:]+):", user_prompt, flags=re.MULTILINE)
        cids = [int(c) for c in re.findall(r"^\[(\d+)\]", user_prompt, flags=re.MULTILINE)]
        cid = cids[0] if cids else 1
        payload = {
            "overall_summary": "Three low markers were identified across your 26-marker panel [1].",
            "biomarker_explanations": [
                {
                    "canonical_name": name.strip(),
                    "summary": f"{name.strip()} result summarized safely using NIH guidance [{cid}].",
                    "citation_ids": [cid],
                }
                for name in names
            ],
            "general_next_steps": ["Discuss these results with your clinician."],
            "questions_for_doctor": ["Do I need any vitamin supplementation or repeat blood work?"],
        }
        return LLMResponse(
            text=json.dumps(payload),
            model="gemini-3.1-flash-lite",
            provider="gemini",
            prompt_tokens=200,
            completion_tokens=100,
            total_tokens=300,
            cost_usd=0.00006,
            latency_ms=150.0,
        )

    client = LLMClient(provider="gemini", model="gemini-3.1-flash-lite")
    explainer = ReportExplainer(llm_client=client, max_markers_per_llm_batch=10)
    with patch.object(client, "generate_with_metrics", side_effect=_fake_generate) as gen_spy:
        output = explainer.explain_report(report, evidence)

    assert gen_spy.call_count == 3
    assert output.llm_metrics["batches"] == 3
    assert output.llm_metrics["total_tokens"] == 900
    assert len(output.biomarker_explanations) == 26
    assert output.guardrail_report.passed

