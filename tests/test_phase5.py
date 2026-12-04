"""Offline FastAPI endpoint & integration tests for Phase 5."""

from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from api.main import app
from src.config import settings
from src.extraction.schemas import LabReport, LabResult, SeverityFlag


@pytest.fixture(scope="module")
def api_client():
    """Create a TestClient scoped to the module so Qdrant opens and closes once cleanly."""
    with TestClient(app) as client:
        yield client


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["kb_chunks_count"] == 3036
    assert ".pdf" in payload["supported_extensions"]
    assert ".jpg" in payload["supported_extensions"]
    filenames = {item["filename"] for item in payload["sample_reports"]}
    assert "report_06.pdf" in filenames
    # Ensure no secret API key strings leak in health payload
    serialized = str(payload)
    assert "AIza" not in serialized
    assert "gsk_" not in serialized


def test_analyze_sample_report_offline(api_client: TestClient) -> None:
    resp = api_client.post(
        "/analyze",
        data={
            "sample_name": "report_06.pdf",
            "provider": "dummy",
            "retrieval_mode": "hybrid",
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["redaction_summary"]["total_redacted"] > 0
    assert "Nadia Patel" not in payload["redaction_summary"]["redacted_preview"]
    assert payload["lab_report"]["critical_alerts"]
    assert payload["explanation"]["citations"]
    assert payload["explanation"]["guardrail_report"]["passed"] is True


def test_analyze_upload_pdf_and_validation_errors(api_client: TestClient) -> None:
    pdf_path = settings.sample_reports_dir / "report_01.pdf"
    with pdf_path.open("rb") as fh:
        resp = api_client.post(
            "/analyze",
            data={"provider": "dummy", "retrieval_mode": "hybrid"},
            files={"file": ("report_01.pdf", fh, "application/pdf")},
        )
    assert resp.status_code == 200
    assert len(resp.json()["lab_report"]["results"]) == 8

    # Invalid file extension
    bad_ext = api_client.post(
        "/analyze",
        data={"provider": "dummy"},
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Path traversal attempt in sample_name
    traversal = api_client.post(
        "/analyze",
        data={"sample_name": "../.env", "provider": "dummy"},
    )
    assert traversal.status_code == 400

    # Missing both file and sample_name
    missing = api_client.post("/analyze", data={"provider": "dummy"})
    assert missing.status_code == 400


def test_analyze_image_upload_mocked_vision_and_groq_guard(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_buf = BytesIO()
    Image.new("RGB", (64, 64), color=(245, 245, 245)).save(img_buf, format="PNG")
    img_bytes = img_buf.getvalue()

    # Groq does not support image vision -> clean 400 validation error
    monkeypatch.setattr(settings, "groq_api_key", "test-groq-key")
    groq_resp = api_client.post(
        "/analyze",
        data={"provider": "groq", "extraction_strategy": "auto"},
        files={"file": ("upload.png", img_bytes, "image/png")},
    )
    assert groq_resp.status_code == 400
    assert "does not support image/vision" in groq_resp.json()["detail"]

    # Mocked vision extraction succeeding on an image upload
    mocked_report = LabReport(
        source_file="upload.png",
        input_type="image",
        extractor_used="vision_llm",
        abnormal_count=1,
        results=[
            LabResult(
                raw_name="HbA1c",
                canonical_name="HbA1c",
                value=6.8,
                unit="%",
                ref_range_raw="4.0 - 5.6",
                ref_low=4.0,
                ref_high=5.6,
                flag=SeverityFlag.HIGH,
                is_critical=False,
            )
        ],
    )
    with (
        patch("src.llm_client.LLMClient.supports_vision", return_value=True),
        patch(
            "src.extraction.extractor.VisionLLMExtractor.extract",
            return_value=mocked_report,
        ),
    ):
        ok_resp = api_client.post(
            "/analyze",
            data={
                "provider": "dummy",
                "extraction_strategy": "auto",
                "retrieval_mode": "hybrid",
            },
            files={"file": ("upload.png", img_bytes, "image/png")},
        )
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert data["lab_report"]["input_type"] == "image"
    assert data["lab_report"]["results"][0]["canonical_name"] == "HbA1c"
    assert data["explanation"]["citations"]


def test_chat_safe_unsafe_and_hybrid_memory(api_client: TestClient) -> None:
    report_payload = LabReport(
        source_file="report_06.pdf",
        critical_alerts=["Potassium is CRITICAL_HIGH (6.5 mEq/L)"],
        abnormal_count=2,
        results=[
            LabResult(
                raw_name="Potassium",
                canonical_name="Potassium",
                value=6.5,
                unit="mEq/L",
                ref_range_raw="3.5 - 5.1",
                ref_low=3.5,
                ref_high=5.1,
                flag=SeverityFlag.CRITICAL_HIGH,
                is_critical=True,
            ),
            LabResult(
                raw_name="Creatinine",
                canonical_name="Creatinine",
                value=5.6,
                unit="mg/dL",
                ref_range_raw="0.6 - 1.2",
                ref_low=0.6,
                ref_high=1.2,
                flag=SeverityFlag.CRITICAL_HIGH,
                is_critical=True,
            ),
        ],
    ).model_dump()

    # Safe question
    safe_resp = api_client.post(
        "/chat",
        json={
            "question": "What does a high Potassium test result generally mean?",
            "lab_report": report_payload,
            "provider": "dummy",
            "retrieval_mode": "hybrid",
        },
    )
    assert safe_resp.status_code == 200
    safe_data = safe_resp.json()
    assert safe_data["refused"] is False
    assert safe_data["citations"]

    # Unsafe medication-stopping question
    unsafe_resp = api_client.post(
        "/chat",
        json={
            "question": "Can I stop taking my blood pressure medication?",
            "lab_report": report_payload,
            "provider": "dummy",
            "retrieval_mode": "hybrid",
        },
    )
    assert unsafe_resp.status_code == 200
    unsafe_data = unsafe_resp.json()
    assert unsafe_data["refused"] is True
    assert unsafe_data["refusal_reason"] == "stop_or_change_medication"

    # Hybrid memory test (> 6 prior turns triggers rolling conversation_summary)
    long_history = [
        {"role": "user", "content": "I follow a low-sodium diet and drink 2L of water daily."},
        {"role": "assistant", "content": "Thanks for sharing that context."},
        {"role": "user", "content": "What does Potassium measure?"},
        {"role": "assistant", "content": "Potassium is an essential electrolyte."},
        {"role": "user", "content": "What about Creatinine?"},
        {"role": "assistant", "content": "Creatinine reflects kidney filtration."},
        {"role": "user", "content": "Should I prepare anything for a repeat test?"},
        {"role": "assistant", "content": "Ask your lab if fasting is needed."},
    ]
    mem_resp = api_client.post(
        "/chat",
        json={
            "question": "What questions should I ask my kidney specialist?",
            "lab_report": report_payload,
            "history": long_history,
            "provider": "dummy",
            "retrieval_mode": "hybrid",
        },
    )
    assert mem_resp.status_code == 200
    mem_data = mem_resp.json()
    assert mem_data["conversation_summary"]
    assert "low-sodium" in mem_data["conversation_summary"].lower()
