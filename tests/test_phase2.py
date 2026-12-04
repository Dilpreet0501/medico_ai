"""Unit and integration tests for Phase 2 KB, 3 chunking strategies, LiteLLM, and 4-mode retrieval."""

import json
from types import SimpleNamespace
from unittest.mock import patch

from src.config import settings
from src.llm_client import LLMClient
from src.pipeline import run_phase1_pipeline
from src.rag.chunker import build_chunks, chunk_document
from src.rag.retriever import HybridRetriever, medical_tokenize
from src.rag.schemas import MedicalDocument, MedlineSection


def test_llm_client_dummy_metrics_and_openai_compat_routing() -> None:
    dummy = LLMClient(provider="dummy", model="dummy-model")
    json_resp = dummy.generate_with_metrics("Extract labs", "Hemoglobin 14.0 g/dL", json_mode=True)
    assert json.loads(json_resp.text) == {"results": []}
    assert json_resp.cost_usd == 0.0
    assert json_resp.latency_ms >= 0.0

    text_out = dummy.generate("Explain lab", "Potassium is 6.5 mEq/L", json_mode=False)
    assert "DUMMY LLM RESPONSE" in text_out

    mock_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
    )
    with patch("src.llm_client.settings.gemini_api_key", "AQ.fake-test-key"), patch(
        "src.llm_client.OpenAI"
    ) as mock_openai_cls:
        mock_openai_cls.return_value.chat.completions.create.return_value = mock_completion
        gemini_client = LLMClient(provider="gemini", model="gemini-3.1-flash-lite")
        res = gemini_client.generate_with_metrics("sys", "user", json_mode=True)

        assert res.text == '{"ok": true}'
        assert res.model == "gemini-3.1-flash-lite"
        assert res.total_tokens == 1500
        assert res.cost_usd > 0.0
        init_kwargs = mock_openai_cls.call_args.kwargs
        assert init_kwargs["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai/"
        assert init_kwargs["api_key"] == "AQ.fake-test-key"
        create_kwargs = mock_openai_cls.return_value.chat.completions.create.call_args.kwargs
        assert create_kwargs["model"] == "gemini-3.1-flash-lite"
        assert create_kwargs["response_format"] == {"type": "json_object"}


def test_section_aware_chunker_adds_context_headers() -> None:
    long_text = " ".join(f"Sentence {i} explains potassium electrolyte regulation." for i in range(60))
    doc = MedicalDocument(
        doc_id="potassium-blood-test",
        title="Potassium Blood Test",
        aliases=["K+", "Serum Potassium"],
        source_url="https://medlineplus.gov/lab-tests/potassium-blood-test/",
        sections=[
            MedlineSection(heading="What is it?", content="Measures potassium in your blood."),
            MedlineSection(heading="What do the results mean?", content=long_text),
        ],
    )
    chunks = chunk_document(doc, max_words=90, overlap_words=20)
    assert len(chunks) >= 3
    assert chunks[0].section == "What is it?"
    assert all(c.section in ("What is it?", "What do the results mean?") for c in chunks)
    assert "Test: Potassium Blood Test | Aliases: K+, Serum Potassium | Section:" in chunks[0].contextual_text


def test_all_three_chunking_strategies() -> None:
    doc = MedicalDocument(
        doc_id="tsh-test",
        title="TSH Test",
        aliases=["Thyrotropin"],
        source_url="https://medlineplus.gov/lab-tests/tsh-test/",
        sections=[
            MedlineSection(
                heading="What is a TSH test?",
                content="A TSH test measures thyroid-stimulating hormone in blood. It checks pituitary control of thyroid hormone production and overall metabolic rate.",
            ),
            MedlineSection(
                heading="What do the results mean?",
                content="High TSH levels often point to an underactive thyroid gland called hypothyroidism. Low TSH levels may suggest an overactive thyroid called hyperthyroidism.",
            ),
        ],
    )
    fixed = build_chunks([doc], strategy="fixed_size")
    struct = build_chunks([doc], strategy="doc_structure")
    semantic = build_chunks([doc], strategy="semantic")

    assert len(fixed) >= 1 and not fixed[0].contextual_text.startswith("Test:")
    assert len(struct) == 2 and "Section: What do the results mean?" in struct[1].contextual_text
    assert len(semantic) >= 1 and semantic[0].contextual_text.startswith("Test: TSH Test")


def test_medical_tokenizer_preserves_clinical_acronyms() -> None:
    tokens = medical_tokenize("What does high HbA1c, Vitamin B12, K+, and 25-OH Vitamin D mean?")
    for expected in ("hba1c", "b12", "k+", "25-oh"):
        assert expected in tokens
    assert "what" not in tokens


def test_medlineplus_kb_populated_with_real_sources() -> None:
    assert settings.kb_raw_path.exists()
    docs = json.loads(settings.kb_raw_path.read_text(encoding="utf-8"))
    assert len(docs) >= 250
    for d in docs[:10]:
        assert d["source_url"].startswith("https://medlineplus.gov/lab-tests/")
        assert len(d["sections"]) >= 1


def test_hybrid_retriever_all_four_modes() -> None:
    with HybridRetriever() as retriever:
        for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
            hits = retriever.search("What does high HbA1c blood sugar mean?", mode=mode, top_k=3)
            assert len(hits) == 3
            assert hits[0].mode == mode
            assert hits[0].rank == 1
            assert hits[0].chunk.source_url.startswith("https://medlineplus.gov/lab-tests/")


def test_phase1_to_phase2_integration() -> None:
    pdf_path = settings.sample_reports_dir / "report_06.pdf"
    _redaction, report = run_phase1_pipeline(pdf_path, use_llm=False)

    with HybridRetriever() as retriever:
        evidence = retriever.retrieve_for_lab_report(report, mode="hybrid_rerank", top_k=2)

    for expected_marker in ("Potassium", "Creatinine", "Hemoglobin"):
        assert expected_marker in evidence
        assert len(evidence[expected_marker]) == 2
        assert evidence[expected_marker][0].chunk.source_url.startswith("https://medlineplus.gov/lab-tests/")
