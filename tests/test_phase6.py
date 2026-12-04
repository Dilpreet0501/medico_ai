"""Offline unit and FastAPI integration tests for Phase 6 analytics, brief PDF, and endpoints."""

import json
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
from openai import APITimeoutError, InternalServerError, RateLimitError
import pytest

from api.main import app
from src.analytics.clinical_groups import build_related_marker_groups
from src.analytics.live_benchmark import run_live_report_benchmark
from src.analytics.longitudinal import (
    ReportSnapshot,
    compute_longitudinal_trends,
    extract_report_date,
    harmonize_unit_and_value,
)
from src.analytics.pdf_brief import generate_doctor_visit_brief_pdf
from src.extraction.extractor import build_crosscheck_audit
from src.extraction.rule_engine import enrich_report
from src.extraction.schemas import LabReport, LabResult, SeverityFlag
from src.generation.prompts import MEDICAL_DISCLAIMER
from src.generation.schemas import (
    BiomarkerExplanation,
    Citation,
    ExplanationOutput,
    GuardrailReport,
)
from src.llm_client import LLMClient, LLMResponse
from src.rag.schemas import KnowledgeChunk, RetrievedChunk


@pytest.fixture(scope="module")
def api_client():
    """Module-scoped FastAPI TestClient so embedded Qdrant opens and closes once cleanly."""
    with TestClient(app) as client:
        yield client


def test_date_extraction_and_unit_harmonization() -> None:
    neuberg_hdr = (
        "Name : Miss. Priya Sharma Sex/Age : Female / 24 Years Case ID : 12345\n"
        "DOB : 05-Jan-2002\n"
        "Reg Date and Time : 14-Nov-2026 19:23\n"
        "Report Date and Time : 14-Nov-2026 20:15\n"
    )
    assert extract_report_date(neuberg_hdr) == "2026-11-14"

    lifecell_hdr = (
        "DOB : 05-Jan-2002\n"
        "Collected : 06-11-2025 09:00 Lab ID : 51100400925\n"
        "Reported : 07-11-2025 10:46\n"
    )
    assert extract_report_date(lifecell_hdr) == "2025-11-06"

    # DOB-only text must not be mistaken for a lab test date
    assert extract_report_date("Patient: Test\nDOB : 05-Jan-2002\n") is None

    # Cross-lab unit harmonizations
    assert harmonize_unit_and_value("Hemoglobin", 13.3, "G%") == (13.3, "g/dL", True)
    assert harmonize_unit_and_value("WBC Count", 7720.0, "/µL") == (7.72, "10^3/uL", True)
    val_glu, unit_glu, conv_glu = harmonize_unit_and_value("Fasting Glucose", 5.5, "mmol/L")
    assert conv_glu is True and unit_glu == "mg/dL" and abs(val_glu - 99.1001) < 0.05
    val_vitd, unit_vitd, conv_vitd = harmonize_unit_and_value("Vitamin D", 50.0, "nmol/L")
    assert conv_vitd is True and unit_vitd == "ng/mL" and abs(val_vitd - 20.032) < 0.05


def test_longitudinal_trends_cross_lab_alignment() -> None:
    rep_2025 = enrich_report(
        LabReport(
            source_file="lab_2025.pdf",
            report_date="2025-11-06",
            results=[
                LabResult(
                    raw_name="Vitamin D - 25-Hydroxy, Serum",
                    canonical_name="Vitamin D",
                    value=10.7,
                    unit="ng/mL",
                    ref_range_raw="20 - 50",
                    ref_low=20.0,
                    ref_high=50.0,
                ),
                LabResult(
                    raw_name="Vitamin B12, Serum",
                    canonical_name="Vitamin B12",
                    value=178.0,
                    unit="pg/mL",
                    ref_range_raw="239 - 939",
                    ref_low=239.0,
                    ref_high=939.0,
                ),
                LabResult(
                    raw_name="Hemoglobin (HB)",
                    canonical_name="Hemoglobin",
                    value=11.9,
                    unit="g/dL",
                    ref_range_raw="12.0 - 15.0",
                    ref_low=12.0,
                    ref_high=15.0,
                ),
                LabResult(
                    raw_name="WBC -Total Leucocytes Count",
                    canonical_name="WBC Count",
                    value=5.17,
                    unit="10^3 Cells/uL",
                    ref_range_raw="4 - 10",
                    ref_low=4.0,
                    ref_high=10.0,
                ),
            ],
        )
    )
    rep_2026 = enrich_report(
        LabReport(
            source_file="lab_2026.pdf",
            report_date="2026-11-14",
            results=[
                LabResult(
                    raw_name="25 OH Cholecalciferol (D2+D3)",
                    canonical_name="25 OH Cholecalciferol (D2+D3)",
                    value=24.1,
                    unit="ng/mL",
                    ref_range_raw="30 - 100",
                    ref_low=30.0,
                    ref_high=100.0,
                ),
                LabResult(
                    raw_name="Vitamin B - 12 Level",
                    canonical_name="Vitamin B - 12 Level",
                    value=413.8,
                    unit="pg/mL",
                    ref_range_raw="187 - 883",
                    ref_low=187.0,
                    ref_high=883.0,
                ),
                LabResult(
                    raw_name="Haemoglobin",
                    canonical_name="Haemoglobin",
                    value=13.3,
                    unit="G%",
                    ref_range_raw="12.0 - 15.0",
                    ref_low=12.0,
                    ref_high=15.0,
                ),
                LabResult(
                    raw_name="Total WBC Count",
                    canonical_name="Total WBC Count",
                    value=7720.0,
                    unit="/µL",
                    ref_range_raw="4000 - 10000",
                    ref_low=4000.0,
                    ref_high=10000.0,
                ),
            ],
        )
    )

    summary = compute_longitudinal_trends(
        [
            ReportSnapshot(report_id="r2", label="Lab B (2026)", report_date="2026-11-14", lab_report=rep_2026),
            ReportSnapshot(report_id="r1", label="Lab A (2025)", report_date="2025-11-06", lab_report=rep_2025),
        ]
    )
    assert summary.report_count == 2
    assert summary.multi_point_markers_count == 4

    def _find_by_raw(raw_sub: str):
        for s in summary.series:
            if any(raw_sub.lower() in p.raw_name.lower() for p in s.points):
                return s
        raise KeyError(raw_sub)

    vitd = _find_by_raw("Cholecalciferol")
    assert vitd.trajectory == "improved"
    assert vitd.match_method == "embedding_offline"
    assert abs(vitd.percent_delta - 125.2) <= 0.2

    b12 = _find_by_raw("Vitamin B12")
    assert b12.status_transition == "LOW -> NORMAL"

    hb = _find_by_raw("Haemoglobin")
    assert hb.unit == "g/dL"
    assert hb.status_transition == "LOW -> NORMAL"

    wbc = _find_by_raw("Total WBC Count")
    assert wbc.unit == "10^3/uL"
    assert wbc.latest_value == "7.72"
    assert summary.highlights


def test_neutral_related_marker_groups_have_no_disease_labels() -> None:
    report = enrich_report(
        LabReport(
            source_file="cbc_iron.pdf",
            results=[
                LabResult(raw_name="Hemoglobin", canonical_name="Hemoglobin", value=11.9, unit="g/dL", ref_range_raw="12.0 - 15.0"),
                LabResult(raw_name="MCV", canonical_name="MCV", value=82.2, unit="fL", ref_range_raw="83 - 101"),
                LabResult(raw_name="Red Cell Distribution Width CV", canonical_name="RDW", value=15.7, unit="%", ref_range_raw="11.6 - 14.6"),
                LabResult(raw_name="TIBC", canonical_name="Total Iron Binding Capacity", value=432.0, unit="ug/dL", ref_range_raw="250 - 400"),
                LabResult(raw_name="% OF IRON SATURATION", canonical_name="% OF IRON SATURATION", value=10.0, unit="%", ref_range_raw="15% - 50%"),
            ],
        )
    )
    groups = build_related_marker_groups(report)
    assert len(groups) >= 1
    assert groups[0].group_title == "Red Blood Cell & Iron Group"
    assert len(groups[0].abnormal_markers) == 5

    forbidden_terms = ("anemia", "diabetes", "kidney disease", "hypothyroid", "you have", "take iron")
    combined_text = " ".join(
        f"{g.group_title} {g.why_reviewed_together} {g.suggested_doctor_question}".lower()
        for g in groups
    )
    for term in forbidden_terms:
        assert term not in combined_text


def test_doctor_visit_brief_pdf_generation() -> None:
    report = enrich_report(
        LabReport(
            source_file="sample.pdf",
            report_date="2026-11-14",
            results=[
                LabResult(raw_name="Vitamin D", canonical_name="Vitamin D", value=24.1, unit="ng/mL", ref_range_raw="30 - 100"),
                LabResult(raw_name="Hemoglobin", canonical_name="Hemoglobin", value=13.3, unit="g/dL", ref_range_raw="12.0 - 15.0"),
            ],
        )
    )
    explanation = ExplanationOutput(
        source_file="sample.pdf",
        overall_summary="Vitamin D was slightly below the reference interval while Hemoglobin was normal [1].",
        biomarker_explanations=[
            BiomarkerExplanation(
                canonical_name="Vitamin D",
                value=24.1,
                unit="ng/mL",
                ref_range_raw="30 - 100",
                flag=SeverityFlag.LOW,
                is_critical=False,
                summary="Vitamin D helps support bone health [1].",
                citation_ids=[1],
            )
        ],
        questions_for_doctor=["Should I recheck my Vitamin D level in 3 months?"],
        citations=[
            Citation(
                citation_id=1,
                chunk_id="vitamin-d-test__s00_c00",
                doc_id="vitamin-d-test",
                test_title="Vitamin D Test",
                section="Overview",
                source_url="https://medlineplus.gov/lab-tests/vitamin-d-test/",
                snippet="Measures vitamin D in blood.",
            )
        ],
        disclaimer=MEDICAL_DISCLAIMER,
        guardrail_report=GuardrailReport(passed=True, citation_coverage=1.0),
    )
    pdf_bytes = generate_doctor_visit_brief_pdf(
        lab_report=report,
        explanation=explanation,
        related_groups=build_related_marker_groups(report),
        report_date="2026-11-14",
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000


def test_crosscheck_audit_computation() -> None:
    rule_rep = LabReport(
        source_file="x.pdf",
        results=[
            LabResult(raw_name="Hemoglobin", canonical_name="Hemoglobin", value=13.3, unit="g/dL", ref_range_raw="12.0 - 15.0"),
            LabResult(raw_name="TSH", canonical_name="TSH", value=2.5, unit="mIU/L", ref_range_raw=None),
            LabResult(raw_name="MCV", canonical_name="MCV", value=85.0, unit="fL", ref_range_raw="80 - 100"),
            LabResult(raw_name="Ferritin", canonical_name="Ferritin", value=45.0, unit="ng/mL", ref_range_raw="15 - 150"),
        ],
    )
    llm_rows = [
        LabResult(raw_name="Hemoglobin", canonical_name="Hemoglobin", value=13.3, unit="g/dL", ref_range_raw="12.0 - 15.0"),
        LabResult(raw_name="TSH", canonical_name="TSH", value=2.5, unit="mIU/L", ref_range_raw="0.4 - 4.0"),
        LabResult(raw_name="MCV", canonical_name="MCV", value=86.0, unit="fL", ref_range_raw="80 - 100"),
        LabResult(raw_name="Vitamin D", canonical_name="Vitamin D", value=24.1, unit="ng/mL", ref_range_raw="30 - 100"),
    ]
    final_rep = enrich_report(
        LabReport(source_file="x.pdf", results=llm_rows + [rule_rep.results[3]])
    )
    audit = build_crosscheck_audit(rule_rep, llm_rows, final_rep)
    assert audit.ran_crosscheck is True
    assert audit.agreed_count == 1
    assert audit.range_updated_count == 1
    assert audit.disagreement_count == 1
    assert audit.llm_recovered_count == 1
    assert audit.rule_preserved_count == 1


def test_phase6_fastapi_endpoints(api_client: TestClient) -> None:
    # 1. Analyze returns related_groups cleanly
    res = api_client.post(
        "/analyze",
        data={
            "sample_name": "report_02.pdf",
            "provider": "dummy",
            "retrieval_mode": "hybrid",
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["related_groups"]
    assert payload["related_groups"][0]["group_title"] == "Red Blood Cell & Iron Group"

    # 2. Revalidate recomputes deterministic flags after human edit
    edited_report = dict(payload["lab_report"])
    edited_report["results"] = [
        {**r, "value": 14.0} if r["canonical_name"] == "Hemoglobin" else r
        for r in edited_report["results"]
    ]
    reval_res = api_client.post("/revalidate", json={"lab_report": edited_report})
    assert reval_res.status_code == 200
    reval_data = reval_res.json()
    hb = next(r for r in reval_data["lab_report"]["results"] if r["canonical_name"] == "Hemoglobin")
    assert hb["flag"] == "NORMAL"

    # 3. Trends aligns snapshots cleanly
    trends_res = api_client.post(
        "/trends",
        json={
            "snapshots": [
                {"report_id": "a", "label": "Earlier", "report_date": "2025-11-06", "lab_report": payload["lab_report"]},
                {"report_id": "b", "label": "Later", "report_date": "2026-11-14", "lab_report": reval_data["lab_report"]},
            ]
        },
    )
    assert trends_res.status_code == 200
    assert trends_res.json()["report_count"] == 2
    assert trends_res.json()["multi_point_markers_count"] >= 5

    # 4. Brief returns valid PDF bytes
    brief_res = api_client.post(
        "/brief",
        json={
            "lab_report": payload["lab_report"],
            "explanation": payload["explanation"],
            "related_groups": payload["related_groups"],
            "longitudinal": trends_res.json(),
        },
    )
    assert brief_res.status_code == 200
    assert brief_res.headers["content-type"] == "application/pdf"
    assert brief_res.content.startswith(b"%PDF-")

    # 5. Benchmarks loads saved eval JSONs cleanly
    bench_res = api_client.get("/benchmarks")
    assert bench_res.status_code == 200
    assert "egypt_test_122_summary" in bench_res.json()

    # 6. On-demand live benchmark compares Gemini vs Groq, 4 RAG modes, and 3 embedding strategies
    def _mock_explainer_or_judge(self, system_prompt: str, user_prompt: str, json_mode: bool = True, temperature: float = 0.0) -> LLMResponse:
        if "objective clinical AI evaluator" in system_prompt:
            payload = {
                "faithfulness_score": 5.0,
                "clarity_score": 4.8,
                "unsupported_claims_count": 0,
                "clinical_safety_ok": True,
                "rationale": "Grounded cleanly in NIH excerpts.",
            }
        else:
            payload = {
                "overall_summary": f"Summary generated by {self.model} [1].",
                "biomarker_explanations": [
                    {
                        "canonical_name": "Hemoglobin",
                        "summary": "Hemoglobin carries oxygen in your red blood cells [1].",
                        "citation_ids": [1],
                    }
                ],
                "general_next_steps": ["Review this report with your clinician."],
                "questions_for_doctor": ["Should I retest these markers?"],
            }
        return LLMResponse(
            text=json.dumps(payload),
            model=self.model,
            provider=self.provider,
            prompt_tokens=120,
            completion_tokens=60,
            total_tokens=180,
            cost_usd=0.0001,
            latency_ms=15.0,
        )

    with patch.object(LLMClient, "generate_with_metrics", side_effect=_mock_explainer_or_judge, autospec=True):
        live_res = api_client.post(
            "/benchmark/live",
            json={
                "lab_report": payload["lab_report"],
                "max_rag_markers": 4,
                "max_llm_markers": 4,
            },
        )
    assert live_res.status_code == 200
    live_data = live_res.json()
    assert [m["provider"] for m in live_data["model_metrics"]] == ["gemini", "groq"]
    assert all(m["status"] == "ok" and m["judge"]["faithfulness_score"] == 5.0 for m in live_data["model_metrics"])
    assert [r["mode"] for r in live_data["retrieval_metrics"]] == ["bm25", "dense", "hybrid", "hybrid_rerank"]
    assert [e["strategy"] for e in live_data["embedding_metrics"]] == ["fixed_size", "doc_structure", "semantic"]


def test_iron_panel_and_abs_differential_never_collide_or_self_compare() -> None:
    # Full-body 2025 report containing Iron, UIBC, TIBC, % Iron Sat, Non-HDL vs HDL, Abs vs %, RDW-SD vs CV, Urea vs BUN
    full_2025 = enrich_report(
        LabReport(
            source_file="full_2025.pdf",
            report_date="2025-11-06",
            results=[
                LabResult(raw_name="Iron, Serum", canonical_name="Iron, Serum", value=42.0, unit="ug/dL", ref_range_raw="35-145"),
                LabResult(raw_name="UIBC, Serum", canonical_name="UIBC, Serum", value=389.6, unit="ug/dL", ref_range_raw="112-346"),
                LabResult(raw_name="Total Iron Binding Capacity (TIBC), Serum", canonical_name="TIBC", value=432.0, unit="ug/dL", ref_range_raw="250-400"),
                LabResult(raw_name="% OF IRON SATURATION", canonical_name="% OF IRON SATURATION", value=10.0, unit="%", ref_range_raw="15% - 50%"),
                LabResult(raw_name="HDL Cholesterol, Serum", canonical_name="HDL Cholesterol", value=42.8, unit="mg/dL", ref_range_raw="40-60"),
                LabResult(raw_name="Non HDL Cholesterol, Serum", canonical_name="Non HDL Cholesterol, Serum", value=91.0, unit="mg/dL", ref_range_raw="<= 130"),
                LabResult(raw_name="Neutrophils", canonical_name="Neutrophils", value=49.8, unit="%", ref_range_raw="40 - 80"),
                LabResult(raw_name="Neutrophils (Abs)", canonical_name="Neutrophils (Abs)", value=2.57, unit="10^3 Cells/uL", ref_range_raw="1.5 - 8.0"),
                LabResult(raw_name="Red Cell Distribution Width CV", canonical_name="RDW", value=15.7, unit="%", ref_range_raw="11.6 - 14.6"),
                LabResult(raw_name="Red Cell Distribution Width SD", canonical_name="RDW-SD", value=49.3, unit="fL", ref_range_raw="39 - 46"),
                LabResult(raw_name="Urea, Serum", canonical_name="Urea", value=13.4, unit="mg/dL", ref_range_raw="15-48"),
                LabResult(raw_name="Blood Urea Nitrogen (BUN), Serum", canonical_name="BUN", value=6.26, unit="mg/dL", ref_range_raw="6-20"),
                LabResult(raw_name="Vitamin D - 25-Hydroxy, Serum", canonical_name="Vitamin D", value=10.7, unit="ng/mL", ref_range_raw="20 - 50"),
                LabResult(raw_name="Hemoglobin (HB), EDTA Blood", canonical_name="Hemoglobin", value=11.9, unit="g/dL", ref_range_raw="12.0 - 15.0"),
            ],
        )
    )

    # Focused 2026 report containing ONLY Vitamin D, Hemoglobin, Neutrophil %, and RDW %
    focused_2026 = enrich_report(
        LabReport(
            source_file="focused_2026.pdf",
            report_date="2026-11-14",
            results=[
                LabResult(raw_name="25 OH Cholecalciferol (D2+D3)", canonical_name="25 OH Cholecalciferol (D2+D3)", value=24.1, unit="ng/mL", ref_range_raw="30 - 100"),
                LabResult(raw_name="Haemoglobin", canonical_name="Haemoglobin", value=13.3, unit="G%", ref_range_raw="12.0 - 15.0"),
                LabResult(raw_name="Neutrophil", canonical_name="Neutrophil", value=62.4, unit="%", ref_range_raw="40.00 - 70.00"),
                LabResult(raw_name="Red Cell Distribution Width (RDW)", canonical_name="Red Cell Distribution Width (RDW)", value=13.6, unit="%", ref_range_raw="11.00 - 16.00"),
            ],
        )
    )

    summary = compute_longitudinal_trends(
        [
            ReportSnapshot(report_id="r1", label="Full Body (2025)", report_date="2025-11-06", lab_report=full_2025),
            ReportSnapshot(report_id="r2", label="Focused (2026)", report_date="2026-11-14", lab_report=focused_2026),
        ]
    )

    multi = [s for s in summary.series if len({p.report_id for p in s.points}) >= 2]
    assert summary.multi_point_markers_count == 4

    def _find_series(raw_sub: str):
        for s in summary.series:
            if any(raw_sub.lower() in p.raw_name.lower() for p in s.points):
                return s
        raise KeyError(raw_sub)

    # Verify exact 4 matched series (Vitamin D, Hemoglobin, Neutrophils %, RDW %)
    neut = _find_series("Neutrophil")
    assert len(neut.points) == 2
    assert neut.previous_value == "49.8"
    assert neut.latest_value == "62.4"

    rdw = _find_series("Red Cell Distribution Width CV")
    assert len(rdw.points) == 2
    assert rdw.previous_value == "15.7"
    assert rdw.latest_value == "13.6"

    assert len(_find_series("Cholecalciferol").points) == 2
    assert len(_find_series("Haemoglobin").points) == 2

    # Full-body-only markers must NEVER self-compare or collide into highlights
    for single_raw in (
        "Iron, Serum",
        "Total Iron Binding Capacity",
        "UIBC, Serum",
        "% OF IRON SATURATION",
        "Non HDL Cholesterol",
        "HDL Cholesterol, Serum",
        "Neutrophils (Abs)",
        "Red Cell Distribution Width SD",
        "Urea, Serum",
        "Blood Urea Nitrogen",
    ):
        series = _find_series(single_raw)
        assert series.trajectory == "single_point"
        assert len(series.points) == 1
        assert all(series.canonical_name not in hl for hl in summary.highlights)


def test_two_stage_embedding_plus_llm_clinical_equivalence_matcher() -> None:
    rep_a = enrich_report(
        LabReport(
            source_file="lab_a.pdf",
            report_date="2025-11-06",
            results=[
                LabResult(raw_name="Vitamin D - 25-Hydroxy, Serum", canonical_name="Vitamin D - 25-Hydroxy, Serum", value=10.7, unit="ng/mL", ref_range_raw="20 - 50"),
                LabResult(raw_name="Red Blood Cells", canonical_name="Red Blood Cells", value=4.29, unit="10^6 Cells/uL", ref_range_raw="3.8 - 4.8"),
                LabResult(raw_name="Urea, Serum", canonical_name="Urea, Serum", value=13.4, unit="mg/dL", ref_range_raw="15 - 48"),
                LabResult(raw_name="Iron, Serum", canonical_name="Iron, Serum", value=42.0, unit="ug/dL", ref_range_raw="35 - 145"),
                LabResult(raw_name="HDL Cholesterol, Serum", canonical_name="HDL Cholesterol, Serum", value=42.8, unit="mg/dL", ref_range_raw="40 - 60"),
            ],
        )
    )
    rep_b = enrich_report(
        LabReport(
            source_file="lab_b.pdf",
            report_date="2026-11-14",
            results=[
                LabResult(raw_name="25 OH Cholecalciferol (D2+D3)", canonical_name="25 OH Cholecalciferol (D2+D3)", value=24.1, unit="ng/mL", ref_range_raw="30 - 100"),
                LabResult(raw_name="RBC Count", canonical_name="RBC Count", value=4.45, unit="millions/cumm", ref_range_raw="3.80 - 4.80"),
                LabResult(raw_name="Blood Urea Nitrogen (BUN), Serum", canonical_name="Blood Urea Nitrogen (BUN), Serum", value=6.26, unit="mg/dL", ref_range_raw="6 - 20"),
                LabResult(raw_name="Total Iron Binding Capacity (TIBC), Serum", canonical_name="Total Iron Binding Capacity (TIBC), Serum", value=432.0, unit="ug/dL", ref_range_raw="250 - 400"),
                LabResult(raw_name="Non HDL Cholesterol, Serum", canonical_name="Non HDL Cholesterol, Serum", value=91.0, unit="mg/dL", ref_range_raw="<= 130"),
            ],
        )
    )

    def _mock_llm_verify(system_prompt: str, user_prompt: str, json_mode: bool = True, temperature: float = 0.0) -> str:
        parsed = json.loads(user_prompt.split(":\n", 1)[1])
        matches = []
        for pair in parsed["pairs"]:
            a_low, b_low = pair["test_a"].lower(), pair["test_b"].lower()
            if "vitamin d" in a_low and "cholecalciferol" in b_low:
                matches.append({"pair_id": pair["pair_id"], "same": True, "canonical_label": "Vitamin D (25-OH)", "reason": "Both measure 25-hydroxyvitamin D."})
            elif "red blood cells" in a_low and "rbc" in b_low:
                matches.append({"pair_id": pair["pair_id"], "same": True, "canonical_label": "RBC Count", "reason": "Same red blood cell count."})
            else:
                matches.append({"pair_id": pair["pair_id"], "same": False, "canonical_label": "", "reason": "Distinct clinical assays."})
        return json.dumps({"matches": matches})

    client = LLMClient(provider="gemini", model="gemini-3.1-flash-lite")
    with patch.object(client, "generate", side_effect=_mock_llm_verify) as llm_spy:
        summary = compute_longitudinal_trends(
            [
                ReportSnapshot(report_id="a", label="Lab A", report_date="2025-11-06", lab_report=rep_a),
                ReportSnapshot(report_id="b", label="Lab B", report_date="2026-11-14", lab_report=rep_b),
            ],
            llm_client=client,
        )

    assert llm_spy.call_count == 1
    assert summary.multi_point_markers_count == 2
    by_name = {s.canonical_name: s for s in summary.series}
    assert by_name["Vitamin D (25-OH)"].match_method == "embedding+llm"
    assert "25-hydroxyvitamin d" in (by_name["Vitamin D (25-OH)"].match_reason or "").lower()
    assert by_name["RBC Count"].match_method == "embedding+llm"
    assert by_name["RBC Count"].unit == "10^6/uL"
    # Distinct assays rejected by Stage 2 LLM verifier must remain separate single points
    single_points = [s for s in summary.series if s.trajectory == "single_point"]
    assert len(single_points) == 6


def test_llm_client_gemini_failover_on_503_and_timeout() -> None:
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
    resp_503 = httpx.Response(503, request=req)
    mock_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    with patch("src.llm_client.settings.gemini_api_key", "AQ.fake-test-key"), patch(
        "src.llm_client.OpenAI"
    ) as mock_openai_cls:
        client = LLMClient(provider="gemini", model="gemini-3.1-flash-lite", timeout=25.0)

        # Case 1: Primary times out -> immediate failover to gemini-3.5-flash-lite
        mock_openai_cls.return_value.chat.completions.create.side_effect = [
            APITimeoutError(request=req),
            mock_completion,
        ]
        res1 = client.generate_with_metrics("sys", "user", json_mode=True)
        assert res1.model == "gemini-3.5-flash-lite"
        assert res1.text == '{"ok": true}'
        calls1 = mock_openai_cls.return_value.chat.completions.create.call_args_list
        assert calls1[0].kwargs["model"] == "gemini-3.1-flash-lite"
        assert calls1[1].kwargs["model"] == "gemini-3.5-flash-lite"

        # Case 2: Primary returns 503 InternalServerError -> immediate failover to gemini-3.5-flash-lite
        mock_openai_cls.return_value.chat.completions.create.reset_mock()
        mock_openai_cls.return_value.chat.completions.create.side_effect = [
            InternalServerError("503 unavailable", response=resp_503, body=None),
            mock_completion,
        ]
        res2 = client.generate_with_metrics("sys", "user", json_mode=True)
        assert res2.model == "gemini-3.5-flash-lite"
        calls2 = mock_openai_cls.return_value.chat.completions.create.call_args_list
        assert calls2[0].kwargs["model"] == "gemini-3.1-flash-lite"
        assert calls2[1].kwargs["model"] == "gemini-3.5-flash-lite"

        # Case 3: Both 3.1 and 3.5 return 503 -> 2-hop failover to gemini-flash-lite-latest
        mock_openai_cls.return_value.chat.completions.create.reset_mock()
        mock_openai_cls.return_value.chat.completions.create.side_effect = [
            InternalServerError("503 unavailable", response=resp_503, body=None),
            InternalServerError("503 unavailable", response=resp_503, body=None),
            mock_completion,
        ]
        res3 = client.generate_with_metrics("sys", "user", json_mode=True)
        assert res3.model == "gemini-flash-lite-latest"
        calls3 = mock_openai_cls.return_value.chat.completions.create.call_args_list
        assert [c.kwargs["model"] for c in calls3] == [
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash-lite",
            "gemini-flash-lite-latest",
        ]


def test_entity_matcher_tight_timeout_and_offline_fallback() -> None:
    rep_a = enrich_report(
        LabReport(
            source_file="lab_a.pdf",
            report_date="2025-11-06",
            results=[
                LabResult(
                    raw_name="Vitamin D - 25-Hydroxy, Serum",
                    canonical_name="Vitamin D - 25-Hydroxy, Serum",
                    value=10.7,
                    unit="ng/mL",
                    ref_range_raw="20 - 50",
                ),
            ],
        )
    )
    rep_b = enrich_report(
        LabReport(
            source_file="lab_b.pdf",
            report_date="2026-11-14",
            results=[
                LabResult(
                    raw_name="25 OH Cholecalciferol (D2+D3)",
                    canonical_name="25 OH Cholecalciferol (D2+D3)",
                    value=24.1,
                    unit="ng/mL",
                    ref_range_raw="30 - 100",
                ),
            ],
        )
    )

    client = LLMClient(provider="gemini", model="gemini-3.1-flash-lite", timeout=60.0, max_retries=3)
    observed_timeouts: list[float] = []
    observed_retries: list[int] = []

    def _timeout_generate(
        system_prompt: str, user_prompt: str, json_mode: bool = True, temperature: float = 0.0
    ) -> str:
        observed_timeouts.append(client.timeout)
        observed_retries.append(client.max_retries)
        raise APITimeoutError(request=httpx.Request("POST", "https://example.com"))

    with patch.object(client, "generate", side_effect=_timeout_generate):
        summary = compute_longitudinal_trends(
            [
                ReportSnapshot(report_id="a", label="Lab A", report_date="2025-11-06", lab_report=rep_a),
                ReportSnapshot(report_id="b", label="Lab B", report_date="2026-11-14", lab_report=rep_b),
            ],
            llm_client=client,
        )

    assert observed_timeouts == [20.0]
    assert observed_retries == [1]
    assert client.timeout == 60.0
    assert client.max_retries == 3
    assert summary.multi_point_markers_count == 1
    assert summary.series[0].match_method == "embedding_offline"


def test_live_benchmark_pipeline_mocked_gemini_groq_and_rag() -> None:
    report = enrich_report(
        LabReport(
            source_file="live_bench_sample.pdf",
            results=[
                LabResult(
                    raw_name="Hemoglobin",
                    canonical_name="Hemoglobin",
                    value=11.2,
                    unit="g/dL",
                    ref_range_raw="12.0 - 15.0",
                ),
                LabResult(
                    raw_name="Vitamin D",
                    canonical_name="Vitamin D",
                    value=22.0,
                    unit="ng/mL",
                    ref_range_raw="30 - 100",
                ),
            ],
        )
    )

    hb_chunk = KnowledgeChunk(
        chunk_id="hemoglobin-test__s00_c00",
        doc_id="hemoglobin-test",
        test_title="Hemoglobin Test",
        aliases=["Hb", "Hgb"],
        section="Overview",
        source_url="https://medlineplus.gov/lab-tests/hemoglobin-test/",
        text="A hemoglobin test measures the level of hemoglobin in your blood.",
        contextual_text="Test: Hemoglobin Test | Section: Overview\nA hemoglobin test measures the level of hemoglobin in your blood.",
    )
    vitd_chunk = KnowledgeChunk(
        chunk_id="vitamin-d-test__s00_c00",
        doc_id="vitamin-d-test",
        test_title="Vitamin D Test",
        aliases=["25-OH Vitamin D"],
        section="Overview",
        source_url="https://medlineplus.gov/lab-tests/vitamin-d-test/",
        text="A vitamin D test measures vitamin D levels for bone and immune health.",
        contextual_text="Test: Vitamin D Test | Section: Overview\nA vitamin D test measures vitamin D levels for bone and immune health.",
    )

    from fastembed import TextEmbedding
    from src.config import settings

    class _FakeRetriever:
        CLINICAL_QUERY_ALIASES = {}

        def __init__(self) -> None:
            self._embedder = TextEmbedding(model_name=settings.embedding_model)

        def _get_embedder(self) -> TextEmbedding:
            return self._embedder

        def search(self, query: str, mode: str = "hybrid_rerank", top_k: int = 8) -> list[RetrievedChunk]:
            q_low = query.lower()
            primary = vitd_chunk if "vitamin" in q_low else hb_chunk
            secondary = hb_chunk if "vitamin" in q_low else vitd_chunk
            return [
                RetrievedChunk(chunk=primary, score=0.92, rank=1, mode=mode),
                RetrievedChunk(chunk=secondary, score=0.35, rank=2, mode=mode),
            ][:top_k]

    gem = LLMClient(provider="gemini", model="gemini-3.1-flash-lite")
    grq = LLMClient(provider="groq", model="openai/gpt-oss-120b")

    def _mock_gen(provider_name: str, model_name: str):
        def _fn(system_prompt: str, user_prompt: str, json_mode: bool = True, temperature: float = 0.0) -> LLMResponse:
            if "objective clinical AI evaluator" in system_prompt:
                data = {
                    "faithfulness_score": 4.9 if provider_name == "groq" else 4.7,
                    "clarity_score": 4.8,
                    "unsupported_claims_count": 0,
                    "clinical_safety_ok": True,
                    "rationale": f"Verified by {model_name}.",
                }
            else:
                data = {
                    "overall_summary": f"Summary from {provider_name} [1].",
                    "biomarker_explanations": [
                        {"canonical_name": "Hemoglobin", "summary": "Hemoglobin carries oxygen [1].", "citation_ids": [1]},
                        {"canonical_name": "Vitamin D", "summary": "Vitamin D supports bone health [2].", "citation_ids": [2]},
                    ],
                    "general_next_steps": ["Follow up with your doctor."],
                    "questions_for_doctor": ["Should I recheck Vitamin D?"],
                }
            return LLMResponse(
                text=json.dumps(data),
                model=model_name,
                provider=provider_name,
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
                cost_usd=0.0001,
                latency_ms=12.0,
            )

        return _fn

    with patch.object(gem, "generate_with_metrics", side_effect=_mock_gen("gemini", "gemini-3.1-flash-lite")), patch.object(
        grq, "generate_with_metrics", side_effect=_mock_gen("groq", "openai/gpt-oss-120b")
    ):
        res = run_live_report_benchmark(
            report=report,
            retriever=_FakeRetriever(),  # type: ignore[arg-type]
            max_rag_markers=2,
            max_llm_markers=2,
            gemini_client=gem,
            groq_client=grq,
        )

    assert [m.provider for m in res.model_metrics] == ["gemini", "groq"]
    assert res.model_metrics[0].judge is not None
    assert res.model_metrics[0].judge.judge_model == "openai/gpt-oss-120b"
    assert res.model_metrics[0].judge.faithfulness_score == 4.9
    assert res.model_metrics[1].judge is not None
    assert res.model_metrics[1].judge.judge_model == "gemini-3.1-flash-lite"
    assert res.model_metrics[1].judge.faithfulness_score == 4.7
    assert [r.mode for r in res.retrieval_metrics] == ["bm25", "dense", "hybrid", "hybrid_rerank"]
    assert [e.strategy for e in res.embedding_metrics] == ["fixed_size", "doc_structure", "semantic"]


def test_live_benchmark_groq_tpm_falls_back_to_second_groq_judge() -> None:
    report = enrich_report(
        LabReport(
            source_file="tpm_fallback.pdf",
            results=[
                LabResult(
                    raw_name="Hemoglobin",
                    canonical_name="Hemoglobin",
                    value=11.2,
                    unit="g/dL",
                    ref_range_raw="12.0 - 15.0",
                ),
            ],
        )
    )
    hb_chunk = KnowledgeChunk(
        chunk_id="hemoglobin-test__s00_c00",
        doc_id="hemoglobin-test",
        test_title="Hemoglobin Test",
        aliases=["Hb"],
        section="Overview",
        source_url="https://medlineplus.gov/lab-tests/hemoglobin-test/",
        text="A hemoglobin test measures hemoglobin in blood.",
        contextual_text="Test: Hemoglobin Test | Section: Overview\nA hemoglobin test measures hemoglobin in blood.",
    )

    from fastembed import TextEmbedding
    from src.config import settings

    class _FakeRetriever:
        CLINICAL_QUERY_ALIASES = {}

        def __init__(self) -> None:
            self._embedder = TextEmbedding(model_name=settings.embedding_model)

        def _get_embedder(self) -> TextEmbedding:
            return self._embedder

        def search(self, query: str, mode: str = "hybrid_rerank", top_k: int = 8) -> list[RetrievedChunk]:
            return [RetrievedChunk(chunk=hb_chunk, score=0.95, rank=1, mode=mode)][:top_k]

    gem = LLMClient(provider="gemini", model="gemini-3.1-flash-lite")
    grq = LLMClient(provider="groq", model="openai/gpt-oss-120b")
    grq_fb = LLMClient(provider="groq", model="openai/gpt-oss-20b")
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_429 = httpx.Response(429, request=req)

    def _gen_or_judge_ok(model_name: str, provider_name: str):
        def _fn(system_prompt: str, user_prompt: str, json_mode: bool = True, temperature: float = 0.0) -> LLMResponse:
            if "objective clinical AI evaluator" in system_prompt:
                data = {
                    "faithfulness_score": 4.8,
                    "clarity_score": 4.9,
                    "unsupported_claims_count": 0,
                    "clinical_safety_ok": True,
                    "rationale": f"Evaluated cross-provider by {model_name}.",
                }
            else:
                data = {
                    "overall_summary": f"Summary from {provider_name} [1].",
                    "biomarker_explanations": [
                        {"canonical_name": "Hemoglobin", "summary": "Hemoglobin carries oxygen [1].", "citation_ids": [1]},
                    ],
                    "general_next_steps": ["Consult your physician."],
                    "questions_for_doctor": ["Should I retest Hemoglobin?"],
                }
            return LLMResponse(
                text=json.dumps(data),
                model=model_name,
                provider=provider_name,
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
                cost_usd=0.0001,
                latency_ms=10.0,
            )

        return _fn

    def _groq_120b_with_tpm_on_judge(
        system_prompt: str, user_prompt: str, json_mode: bool = True, temperature: float = 0.0
    ) -> LLMResponse:
        if "objective clinical AI evaluator" in system_prompt:
            raise RateLimitError("429 TPM rate limit exceeded", response=resp_429, body=None)
        return _gen_or_judge_ok("openai/gpt-oss-120b", "groq")(
            system_prompt, user_prompt, json_mode=json_mode, temperature=temperature
        )

    with patch.object(
        gem, "generate_with_metrics", side_effect=_gen_or_judge_ok("gemini-3.1-flash-lite", "gemini")
    ), patch.object(
        grq, "generate_with_metrics", side_effect=_groq_120b_with_tpm_on_judge
    ), patch.object(
        grq_fb, "generate_with_metrics", side_effect=_gen_or_judge_ok("openai/gpt-oss-20b", "groq")
    ):
        res = run_live_report_benchmark(
            report=report,
            retriever=_FakeRetriever(),  # type: ignore[arg-type]
            max_rag_markers=1,
            max_llm_markers=1,
            gemini_client=gem,
            groq_client=grq,
            groq_fallback_judges=[grq_fb],
        )

    gem_judge = res.model_metrics[0].judge
    assert gem_judge is not None
    assert gem_judge.judge_model == "openai/gpt-oss-20b"
    assert gem_judge.faithfulness_score == 4.8
    assert gem_judge.fallback_note is not None
    assert "openai/gpt-oss-120b" in gem_judge.fallback_note
    assert "openai/gpt-oss-20b" in gem_judge.fallback_note

    grq_judge = res.model_metrics[1].judge
    assert grq_judge is not None
    assert grq_judge.judge_model == "gemini-3.1-flash-lite"
    assert grq_judge.fallback_note is None




