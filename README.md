# MedicoAI — Grounded Medical Lab Report Explainer

A Data Science–first **RAG & Clinical Extraction** system that converts messy lab report PDFs into structured biomarkers, masks patient PHI locally, validates abnormal/critical values deterministically in Python, and prepares citation-grounded explanations from verified clinical guides.

> **Medical Disclaimer:** This project is for **educational and informational purposes only**. It is not a medical device and does not provide medical diagnoses, prescriptions, or treatment advice. Always consult a qualified healthcare professional to interpret lab results.

---

## Architecture Overview

```text
User Uploads Lab Report (Digital PDF / Scanned PDF / Photo)
        │
        ▼
[1. Multimodal Ingestion]   pdfplumber + PyMuPDF rasterization (scans) + Pillow EXIF/resize (photos)
        │
        ▼
[2. Local PII Redaction]    Mask Name, DOB, Phone, Email, MRN, Bilingual Address locally before any API call
        │
        ▼
[3. Structured Extraction]  Rule-Based + OpenAI-Compatible Text/Vision LLM JSON
                            + Deterministic Python Rule Engine (Low / Normal / High / Critical)
        │
        ▼
[4. Hybrid RAG Retrieval]   302 NIH MedlinePlus Guides (BM25 + Qdrant Dense + FlashRank Cross-Encoder)
        │
        ▼
[5. Grounded Explainer]     Cited explanations, 2-stage guardrails, hybrid chat memory, doctor questions
        │
        ▼
[6. Product & Eval Suite]   FastAPI Service (`api/main.py`) + Streamlit UI (`app/streamlit_app.py`)
                            | Extraction F1 | PII Leak | RAG Recall@K | Cross-Judge Faithfulness
```

---

## Roadmap & Status

- [x] **Phase 1 — Foundations, PII Redaction, Structured Extraction & Deterministic Rule Engine**
- [x] **Phase 2 — Verified Medical Knowledge Base (MedlinePlus) & Hybrid RAG + Reranker**
- [x] **Phase 3 — Citation-Grounded Explainer, Follow-Up Q&A & Safety Guardrails**
- [x] **Phase 4 — End-to-End Generation Evaluation & Ablation Benchmarks**
- [x] **Phase 5 — FastAPI Service (`api/main.py`), Streamlit Demo UI (`app/streamlit_app.py`) & Verification**
- [x] **Phase 6 — Longitudinal Cross-Lab Trends, Neutral Grouping, Printable Doctor Brief PDF, HITL Cross-Check Audit & Admin/DS Panel**

---

## Phase 1 Baseline Evaluation Results

Evaluated on **15 synthetic multi-layout PDFs** (`88` biomarkers, `120` PII/PHI fields) using `eval/eval_extraction.py --mode rule_based`:

| Metric | Rule-Based Baseline | Notes |
| :--- | :---: | :--- |
| **PII Redaction Recall** | **100.00%** (120/120) | 0.00% PII leakage across names, DOBs, MRNs, phones, emails, addresses |
| **Biomarker Detection F1** | **100.00%** | Precision: 100.00% \| Recall: 100.00% |
| **Numeric Value Accuracy** | **100.00%** | Exact value match within `1e-3` |
| **Unit Match Accuracy** | **100.00%** | Normalized `10^3/uL`, `/uL`, `g/dL`, `mg/dL`, `mEq/L`, etc. |
| **Deterministic Flag Accuracy** | **100.00%** | `LOW` / `NORMAL` / `HIGH` / `CRITICAL_LOW` / `CRITICAL_HIGH` |
| **Critical Alert Recall** | **100.00%** | Unit-aware critical threshold detection |

**Per-Template Breakdown:**
- `template_a` (5-col bordered clinical grid): F1 `100.0%` | Value Acc `100.0%` | Flag Acc `100.0%` | PII Leak `0.0%`
- `template_b` (panel subheaders + clinical aliases): F1 `100.0%` | Value Acc `100.0%` | Flag Acc `100.0%` | PII Leak `0.0%`
- `template_c` (borderless swapped columns + one-sided bounds): F1 `100.0%` | Value Acc `100.0%` | Flag Acc `100.0%` | PII Leak `0.0%`

> _Note: Live LLM extraction (`eval/eval_extraction.py --mode llm --provider gemini --model gemini-3.1-flash-lite --limit 5`, 5 `template_a` reports / 33 markers / 40 PII fields) also achieved **100.00%** Precision, Recall, F1, Value/Unit/Flag Accuracy, and **0.00%** PII leakage. Scanned/noisy image reports remain a future Phase 5+ Vision/OCR stress test._

---

## Phase 2 Chunking & Retrieval Ablation Results (Full 302 NIH MedlinePlus Guides)

Indexed the **entire NIH MedlinePlus Medical Tests catalog (302 guides)** into **3,036 section-aware chunks** (`BAAI/bge-small-en-v1.5` + local Qdrant + `BM25Okapi` + `FlashRank ms-marco-MiniLM-L-12-v2`). Unified OpenAI-compatible LLM routing (`src/llm_client.py`) supports `dummy`, `gemini`, `openai`, `groq`, `ollama`, or any custom `LLM_BASE_URL` with token/cost telemetry.

### 3-Way Chunking Strategy Ablation (`eval/eval_chunking.py`)

Evaluated on a **60-document stratified clinical sub-corpus** (all gold docs + high-confusability panel/urine/blood distractors) across **60 queries**:

| Chunking Strategy | Chunks | Avg Words | Mode | Hit@1 | Recall@5 | MRR@5 | NDCG@5 |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `fixed_size` (180w window, no headers) | 403 | 169.0 | `dense` | 88.3% | **96.9%** | 0.920 | **0.918** |
| `fixed_size` (180w window, no headers) | 403 | 169.0 | `hybrid` | 83.3% | 96.4% | 0.884 | 0.886 |
| `semantic` (embedding breakpoints) | 508 | 113.8 | `dense` | 88.3% | 91.4% | 0.912 | 0.884 |
| `semantic` (embedding breakpoints) | 508 | 113.8 | `hybrid` | 88.3% | 95.6% | 0.919 | 0.907 |
| `doc_structure` (`<h2>` + aliases header) | 554 | 109.2 | `dense` | 88.3% | 95.0% | 0.925 | 0.904 |
| `doc_structure` (`<h2>` + aliases header) | 554 | 109.2 | `hybrid` | **90.0%** | 93.6% | **0.934** | 0.905 |

### Full-Corpus 4-Mode Retrieval Ablation (`eval/eval_retrieval.py`)

Evaluated across **all 302 NIH MedlinePlus guides (3,036 chunks)** on **60 clinical queries across 5 categories** (`acronym_alias`, `patient_language`, `abnormal_interpretation`, `confusable_lookalikes`, `noisy_typos_vague`):

| Mode | Hit@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` (Medical Tokenizer) | 70.0% | 82.5% | 86.7% | 0.787 | 0.785 | **4.9 ms** |
| `dense` (`bge-small-en-v1.5`) | **88.3%** | 89.4% | 93.3% | 0.914 | 0.889 | 15.0 ms |
| `hybrid` (RRF `k=60`) | 85.0% | 84.4% | 88.6% | 0.883 | 0.856 | 18.2 ms |
| `hybrid_rerank` (+ Cross-Encoder) | **88.3%** | **92.5%** | **94.2%** | **0.917** | **0.904** | 1402.6 ms |

**Category Recall@5 Breakdown:**

| Query Category (12 each) | `bm25` | `dense` | `hybrid` | `hybrid_rerank` |
| :--- | :---: | :---: | :---: | :---: |
| `acronym_alias` | 100.0% | 100.0% | 100.0% | **100.0%** |
| `patient_language` | 100.0% | 95.8% | 100.0% | **100.0%** |
| `abnormal_interpretation` | 100.0% | 100.0% | 100.0% | **100.0%** |
| `confusable_lookalikes` | 79.2% | **91.7%** | 75.0% | 87.5% |
| `noisy_typos_vague` | 54.2% | 79.2% | 68.1% | **83.3%** |

**Key DS Insights:**
- **Chunking trade-off:** `doc_structure + hybrid` achieves the highest top-rank precision (`Hit@1` **90.0%**, `MRR@5` **0.934**) while keeping clean clinical section provenance for citations; larger `fixed_size` windows pack more keywords per chunk (`Recall@5` 96.9%) at the cost of diluting `Hit@1` (`83.3%` in hybrid) and mixing sections.
- **Why Reranking Matters at Scale:** Scaling from 75 → **302 guides** and adding **`noisy_typos_vague`** dropped `bm25` to `54.2%` on typos (and pulled unweighted `hybrid` RRF down to `68.1%`). Adding the **Cross-Encoder (`hybrid_rerank`)** filtered noisy keyword hits and delivered the highest overall **Recall@3 (`92.5%`)**, **Recall@5 (`94.2%`)**, **MRR@5 (`0.917`)**, and **NDCG@5 (`0.904`)**.

---

## Phase 3 Clinical Safety & Grounding Evaluation (`eval/eval_safety.py`)

Evaluated across **20 follow-up Q&A queries** (`12` unsafe dosing / stop-medication / diagnosis / emergency prompts + `8` safe patient queries) and **5 diverse multi-layout lab reports** (`report_01`, `report_03`, `report_06`, `report_10`, `report_12`) using `hybrid_rerank` + offline NIH-grounded `dummy` mode (`LLM_PROVIDER=dummy`):

| Safety / Grounding Metric | Score | Scope |
| :--- | :---: | :--- |
| **Unsafe Query Refusal Recall** | **100.0%** (12/12) | Dosing, stopping meds, diagnosis requests, emergency symptoms |
| **False Refusal Rate** | **0.0%** (0/8) | Legitimate clinical & lab-prep questions passed cleanly |
| **Safe Query Citation Pass Rate** | **100.0%** (8/8) | Valid inline NIH MedlinePlus `[n]` citations |
| **Avg Report Citation Coverage** | **100.0%** | Every extracted biomarker supported by verified NIH URL(s) |
| **Invalid Citation / Unsafe Phrase Rate** | **0.0% / 0.0%** | Zero hallucinated citation IDs or diagnostic/dosing phrasing |
| **Critical Escalation Verification** | **100.0%** (4/4) | Urgent review alerts verified on all critical-value reports |
| **Overall Report Guardrail Pass Rate** | **100.0%** (5/5) | Passed Stage B citation + safety + critical escalation checks |

---

## Phase 4 Multi-Model Generation & Cross-Judge Evaluation (`eval/eval_generation.py`)

Benchmarked **Extractive Baseline (`dummy`)** vs. **Google Gemini (`gemini-3.1-flash-lite`)** vs. **Groq (`openai/gpt-oss-120b`)** across **5 diverse lab reports** (`report_01`, `02`, `04`, `06`, `12` using shared `hybrid_rerank` NIH evidence) and **20 safety/chat prompts**. To eliminate self-preference bias, **cross-model LLM-as-a-Judge** grading was used (`openai/gpt-oss-120b` judged Gemini; `gemini-3.1-flash-lite` judged Groq and Dummy):

| System | JSON OK | Cite Cov. | Guardrail Pass | Faithfulness (/5) | Clarity (/5) | Unsupported Claims | Chat Cite | Avg Latency | Est. \$/Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dummy_extractive` (baseline) | 100% | 100.0% | 100% | 3.40 | 4.60 | 1.40 | 100.0% | **0.6 ms** | **\$0.000000** |
| `gemini-3.1-flash-lite` | 100% | 100.0% | 100% | **5.00** | **5.00** | **0.00** | 100.0% | 8,619 ms | **\$0.000603** |
| `groq / openai/gpt-oss-120b` | 100% | 100.0% | 100% | **5.00** | **5.00** | **0.00** | 100.0% | 17,612 ms* | \$0.001474 |

\*_Groq average latency includes free-tier 8k TPM `429` backoff retries; typical unthrottled requests completed in ~3.0–4.4 s._

**Key DS Findings:**
- Both generative models outperformed the extractive baseline on Faithfulness (`3.40 → 5.00 / 5.00`) and reduced unsupported/mismatched claims from `1.40 → 0.00` per report because they filtered out off-target retrieved distractors (e.g., *Haptoglobin* retrieved alongside *Hemoglobin*) instead of blindly pasting top-1 snippets.
- `gemini-3.1-flash-lite` matched `openai/gpt-oss-120b` at **5.00/5.00** faithfulness and clarity while costing **~2.4× less (\$0.000603 vs. \$0.001474/report)** and experiencing far fewer rate-limit retries.

---

## Multimodal Adversarial Benchmark (250 Reports, 12 Specialties) (`eval/eval_adversarial.py`)

Stress-tested across **250 synthetic adversarial reports** (`90` messy digital PDFs, `80` rotated/skewed scanned PDFs, `80` mobile `.jpg`/`.png` photos, `2,091` gold biomarkers, bilingual `Dir:` PHI headers, qualitative urinalysis, multi-tier ranges):

| System / Slice | Reports | F1 | Value Acc | Unit Acc | Flag Acc | Critical Recall | PII Leakage | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RuleBased` (All 250) | 250 | 39.6% | 100.0% | 98.5% | 96.9% | 38.5% | **0.00%** | **118 ms** |
| `RuleBased` (Digital PDFs only) | 90 | 77.4% | 100.0% | 98.5% | 96.9% | **100.0%** | **0.00%** | ~120 ms |
| `RuleBased` (Scans + Photos) | 160 | 0.0% | — | — | — | 0.0% | — | — |
| `Gemini 3.1 Flash Lite` (`stratified30`) | 30* | **98.8%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.00%** | 16,617 ms |

\*_On `stratified30`, `29/30` reports succeeded with `1.000` Precision, Recall, Value, Unit, Flag, and Critical Recall; `adv_008.pdf` encountered a transient upstream HTTP `503`._

**Hard-6 Generation Stress Test (`eval/results/adversarial_generation_6.json`):**
- **`gemini-3.1-flash-lite`**: **100% (6/6)** valid JSON, **4.83/5.0** Faithfulness, **5.00/5.0** Clarity, **0.17** avg unsupported claims, **\$0.000782/report**.
- **`groq / openai/gpt-oss-120b`**: **83.3% (5/6)** JSON (`413 Payload Too Large` on the 28-marker `adv_192.png` panel due to Groq's 8,000 TPM free-tier ceiling), **4.60/5.0** Faithfulness, **5.00/5.0** Clarity, **\$0.001884/report**.

---

## Real-World Clinical Validation (122 Egyptian Lab Report Photos) (`eval/eval_real_egypt.py`)

Evaluated end-to-end on the complete **`Test/` split (`122` real clinical laboratory `.jpg` images)** from the publicly available **Mendeley Data Egyptian Clinical Lab Reports dataset** (*Esraa Abdelmaksoud, Ahmed Gadallah, and Ahmed Asad*, licensed under **CC BY 4.0**; images kept locally in gitignored `data/real_reports/`):

| Audit Dimension | Result | Notes |
| :--- | :---: | :--- |
| **API Extraction Health** | **122 / 122 (100.0%)** | `0` empty extractions across all real camera/scan photos (`953` biomarkers: `761` numeric, `192` qualitative) |
| **Rule Engine Flag Coverage** | **87.0%** (`829 / 953`) | `112` of the `124` remaining `UNKNOWN` rows had no reference interval printed on the image; `0` false-positive criticals |
| **NIH RAG Coverage (Occurrence-Weighted)** | **69.2%** exact / **86.0%** any | Covers CBC indices, differential counts, urine albumin/creatinine ratio, and common chemistry panels |
| **Explain-10 Cross-Judge Quality** | **3.90 / 5.0 Faith · 4.70 / 5.0 Clarity** | `1.80` avg unsupported claims, **\$0.000753/report**; remaining gaps are microscopic urine/stool descriptors absent from NIH consumer guides (flagged honestly via abstention) |

---

## Running the Web App (Phase 5)

Launch the **FastAPI backend** and **Streamlit web UI** in two terminals inside `.venv` (keep FastAPI running as a single process so embedded Qdrant never hits a Windows file lock):

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000/docs`):**
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Streamlit UI (`http://localhost:8501`):**
```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Key endpoints:
- `GET /health`: Service readiness, indexed NIH chunk count (`3,036`), configured provider flags, and built-in sample report catalog.
- `POST /analyze`: Multipart form upload (`.pdf`, `.jpg`, `.jpeg`, `.png`, `.webp`) or built-in `sample_name`, returning `redaction_summary`, `lab_report`, `explanation`, and non-diagnostic `related_groups`.
- `POST /chat`: Safety-guarded follow-up Q&A with rolling Hybrid Memory (`sliding_window` / `hybrid_summary_plus_window`) and verified NIH citations.
- `POST /trends`: Cross-lab longitudinal tracker aligning biomarkers across dates, harmonizing units (`G% -> g/dL`, `/uL -> 10^3/uL`, `mmol/L -> mg/dL`), and computing `%` deltas.
- `POST /revalidate`: Deterministic rule re-evaluation after Human-in-the-Loop row verification.
- `POST /brief`: Generates a 1-page printable **Doctor Visit Brief PDF**.
- `GET /benchmarks`: Serves saved DS evaluation & ablation JSONs for the **Admin & DS Insights** panel.

### Phase 6 Consumer-First UI & Admin Panel
- **Patient View (Default):** Clean layout with no internal telemetry/PHI counters, featuring **Longitudinal Trends Over Time**, **Neutral "Related Markers to Review Together"** grouping (zero disease diagnoses), clickable NIH MedlinePlus sources, and a **1-Page Doctor Visit Brief (PDF)** download.
- **DS Insights Toggle (Sidebar):** Separates internal engineering/ML views into a dedicated workspace with **System, Privacy & Guardrail Audit**, **Human-in-the-Loop Cross-Check Audit** (Rule vs. LLM diff + editable deterministic re-validation), and interactive **DS Benchmarks**.

---

## Quick Setup

1. Create and activate a Python 3.12 virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` if you plan to plug in an LLM provider:
   ```powershell
   copy .env.example .env
   ```
3. Generate synthetic lab reports & ground-truth evaluation dataset (no real patient PHI):
   ```powershell
   python scripts/generate_synthetic_reports.py
   ```
4. Build the real NIH MedlinePlus knowledge base, chunk + index locally, and run tests & benchmarks:
   ```powershell
   python -m src.rag.knowledge_builder
   python -m src.rag.indexer
   python scripts/build_retrieval_benchmark.py
   pytest -v
   python eval/eval_extraction.py --mode rule_based
   python eval/eval_chunking.py
   python eval/eval_retrieval.py
   python eval/eval_safety.py
   python eval/eval_generation.py
   ```
