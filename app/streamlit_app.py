"""Streamlit consumer-first UI & hidden Admin/DS Insights panel for MedicoAI."""

import html
import os
from pathlib import Path
import sys
import threading
import time

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import altair as alt
import httpx
import pandas as pd
import streamlit as st

from src.generation.prompts import MEDICAL_DISCLAIMER

API_BASE_URL = os.getenv("MEDICO_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _sync_streamlit_secrets_to_env() -> None:
    """Copy Streamlit Cloud Secrets (e.g. GEMINI_API_KEY, GROQ_API_KEY) into os.environ."""
    global API_BASE_URL
    try:
        for key, val in st.secrets.items():
            if isinstance(val, (str, int, float, bool)):
                os.environ.setdefault(str(key), str(val))
    except Exception:
        return
    API_BASE_URL = os.getenv("MEDICO_API_URL", API_BASE_URL).rstrip("/")


@st.cache_resource(show_spinner="Starting MedicoAI clinical engine (first boot may take ~20s)...")
def _ensure_embedded_api_started(api_base_url: str) -> bool:
    """Auto-launch FastAPI in a background thread for single-process hosts like Streamlit Cloud."""
    try:
        r = httpx.get(f"{api_base_url}/health", timeout=1.5)
        if r.status_code == 200:
            return True
    except Exception:
        pass

    if not api_base_url.startswith(("http://127.0.0.1:8000", "http://localhost:8000")):
        return False

    _sync_streamlit_secrets_to_env()
    import uvicorn

    class _BackgroundUvicornServer(uvicorn.Server):
        def install_signal_handlers(self) -> None:
            pass

    config = uvicorn.Config("api.main:app", host="127.0.0.1", port=8000, log_level="warning")
    server = _BackgroundUvicornServer(config)
    threading.Thread(target=server.run, daemon=True).start()

    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{api_base_url}/health", timeout=1.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.4)
    return False

_SEVERITY_ORDER: dict[str, int] = {
    "CRITICAL_HIGH": 0,
    "CRITICAL_LOW": 0,
    "HIGH": 1,
    "LOW": 1,
    "NORMAL": 2,
    "UNKNOWN": 3,
}

_FLAG_BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    "CRITICAL_HIGH": ("#FEE2E2", "#991B1B", "CRITICAL HIGH"),
    "CRITICAL_LOW": ("#FEE2E2", "#991B1B", "CRITICAL LOW"),
    "HIGH": ("#FEF3C7", "#92400E", "HIGH"),
    "LOW": ("#FEF3C7", "#92400E", "LOW"),
    "NORMAL": ("#DCFCE7", "#166534", "NORMAL"),
    "UNKNOWN": ("#F1F5F9", "#475569", "UNKNOWN"),
}


def _inject_clean_css() -> None:
    """Hide only the Deploy button and footer while keeping sidebar toggle, status/Stop widget, and theme menu."""
    st.markdown(
        """
        <style>
        [data-testid="stDeployButton"],
        [data-testid="stAppDeployButton"] {
            display: none !important;
        }
        footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _fetch_health() -> tuple[dict | None, str | None]:
    try:
        resp = httpx.get(f"{API_BASE_URL}/health", timeout=3.5)
        resp.raise_for_status()
        return resp.json(), None
    except Exception as exc:
        return None, str(exc)


def _fetch_benchmarks() -> dict:
    try:
        resp = httpx.get(f"{API_BASE_URL}/benchmarks", timeout=10.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


def _format_value(item: dict) -> str:
    val = item.get("value")
    if val is not None:
        return f"{float(val):g}"
    return str(item.get("value_text") or "N/A")


def _flag_badge_html(flag: str) -> str:
    bg, fg, label = _FLAG_BADGE_STYLES.get(flag, ("#F1F5F9", "#475569", flag))
    return (
        f'<span style="background:{bg};color:{fg};padding:3px 9px;border-radius:999px;'
        f'font-weight:600;font-size:0.78rem;white-space:nowrap;">{html.escape(label)}</span>'
    )


def _sort_by_severity(items: list[dict]) -> list[dict]:
    return sorted(
        items,
        key=lambda x: (
            _SEVERITY_ORDER.get(str(x.get("flag", "UNKNOWN")), 3),
            str(x.get("canonical_name", "")),
        ),
    )


def _render_biomarker_table(results: list[dict]) -> None:
    rows_html: list[str] = []
    for item in _sort_by_severity(results):
        name = html.escape(str(item.get("canonical_name", "")))
        raw_name = html.escape(str(item.get("raw_name", "")))
        val = html.escape(_format_value(item))
        unit = html.escape(str(item.get("unit") or "—"))
        ref = html.escape(str(item.get("ref_range_raw") or "—"))
        badge = _flag_badge_html(str(item.get("flag", "UNKNOWN")))
        name_cell = f"<strong>{name}</strong>"
        if raw_name and raw_name.lower() != name.lower():
            name_cell += f'<br><span style="opacity:0.72;font-size:0.8rem;">Reported as: {raw_name}</span>'

        rows_html.append(
            f"<tr>"
            f"<td style='padding:10px 12px;border-bottom:1px solid rgba(128,128,128,0.22);'>{name_cell}</td>"
            f"<td style='padding:10px 12px;border-bottom:1px solid rgba(128,128,128,0.22);font-weight:600;'>{val}</td>"
            f"<td style='padding:10px 12px;border-bottom:1px solid rgba(128,128,128,0.22);'>{unit}</td>"
            f"<td style='padding:10px 12px;border-bottom:1px solid rgba(128,128,128,0.22);'>{ref}</td>"
            f"<td style='padding:10px 12px;border-bottom:1px solid rgba(128,128,128,0.22);'>{badge}</td>"
            f"</tr>"
        )

    table_html = (
        "<div style='overflow-x:auto;border:1px solid rgba(128,128,128,0.25);border-radius:10px;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.93rem;'>"
        "<thead><tr style='background:var(--secondary-background-color, rgba(128,128,128,0.12));text-align:left;color:inherit;'>"
        "<th style='padding:10px 12px;border-bottom:2px solid rgba(128,128,128,0.35);'>Test</th>"
        "<th style='padding:10px 12px;border-bottom:2px solid rgba(128,128,128,0.35);'>Value</th>"
        "<th style='padding:10px 12px;border-bottom:2px solid rgba(128,128,128,0.35);'>Unit</th>"
        "<th style='padding:10px 12px;border-bottom:2px solid rgba(128,128,128,0.35);'>Reference Range</th>"
        "<th style='padding:10px 12px;border-bottom:2px solid rgba(128,128,128,0.35);'>Status</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _format_citation_links(cit_ids: list[int], cit_map: dict[int, dict]) -> str:
    links: list[str] = []
    for cid in cit_ids:
        cit = cit_map.get(cid)
        if cit:
            title = cit.get("test_title", f"Source {cid}")
            url = cit.get("source_url", "")
            if url:
                links.append(f"[{cid} · {title}]({url})")
            else:
                links.append(f"[{cid} · {title}]")
    return " | ".join(links)


def _handle_api_error(resp: httpx.Response, prefix: str) -> None:
    if resp.status_code >= 400:
        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except Exception:
            pass
        raise RuntimeError(f"{prefix} ({resp.status_code}): {detail}")


def _post_analyze(
    uploaded_file,
    sample_name: str | None,
    provider: str,
    extraction_strategy: str,
    retrieval_mode: str,
) -> dict:
    data = {
        "provider": provider,
        "extraction_strategy": extraction_strategy,
        "retrieval_mode": retrieval_mode,
        "top_k_per_marker": "3",
    }
    files = None
    if uploaded_file is not None:
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "application/octet-stream",
            )
        }
    elif sample_name:
        data["sample_name"] = sample_name

    with httpx.Client(timeout=300.0) as client:
        resp = client.post(f"{API_BASE_URL}/analyze", data=data, files=files)
    _handle_api_error(resp, "API Error")
    return resp.json()


def _post_chat(
    question: str,
    lab_report: dict,
    history: list[dict],
    conversation_summary: str | None,
    provider: str,
    retrieval_mode: str,
) -> dict:
    payload = {
        "question": question,
        "lab_report": lab_report,
        "history": history,
        "conversation_summary": conversation_summary,
        "provider": provider,
        "retrieval_mode": retrieval_mode,
        "top_k": 4,
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{API_BASE_URL}/chat", json=payload)
    _handle_api_error(resp, "Chat Error")
    return resp.json()


def _post_trends(entries: list[dict]) -> dict:
    snapshots = [
        {
            "report_id": e["id"],
            "label": e["label"],
            "report_date": e.get("report_date") or None,
            "order_index": idx,
            "lab_report": e["analysis"]["lab_report"],
        }
        for idx, e in enumerate(entries)
    ]
    payload = {
        "snapshots": snapshots,
        "provider": st.session_state.get("active_provider"),
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{API_BASE_URL}/trends", json=payload)
    _handle_api_error(resp, "Trends Error")
    return resp.json()


def _get_cached_trends(entries: list[dict]) -> dict | None:
    """Return session-cached `/trends` result keyed by report IDs, dates, and active provider."""
    if len(entries) < 2:
        return None
    cache_key = (
        tuple((e["id"], e.get("report_date", "")) for e in entries),
        st.session_state.get("active_provider"),
    )
    cache: dict = st.session_state.trends_cache
    if cache_key not in cache:
        cache[cache_key] = _post_trends(entries)
    return cache[cache_key]


def _post_revalidate(lab_report: dict) -> dict:
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(f"{API_BASE_URL}/revalidate", json={"lab_report": lab_report})
    _handle_api_error(resp, "Revalidate Error")
    return resp.json()


def _post_brief_pdf(entry: dict, longitudinal: dict | None = None) -> bytes:
    analysis = entry["analysis"]
    payload = {
        "lab_report": analysis["lab_report"],
        "explanation": analysis["explanation"],
        "related_groups": analysis.get("related_groups", []),
        "longitudinal": longitudinal,
        "report_date": entry.get("report_date") or analysis["lab_report"].get("report_date"),
    }
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(f"{API_BASE_URL}/brief", json=payload)
    _handle_api_error(resp, "PDF Brief Error")
    return resp.content


def _post_live_benchmark(lab_report: dict) -> dict:
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(
            f"{API_BASE_URL}/benchmark/live",
            json={"lab_report": lab_report},
        )
    _handle_api_error(resp, "Live Benchmark Error")
    return resp.json()


def _init_session_state() -> None:
    if "analyzed_reports" not in st.session_state:
        st.session_state.analyzed_reports = []
    if "active_report_idx" not in st.session_state:
        st.session_state.active_report_idx = 0
    if "active_provider" not in st.session_state:
        st.session_state.active_provider = "gemini"
    if "active_retrieval_mode" not in st.session_state:
        st.session_state.active_retrieval_mode = "hybrid_rerank"
    if "brief_pdf_cache" not in st.session_state:
        st.session_state.brief_pdf_cache = {}
    if "trends_cache" not in st.session_state:
        st.session_state.trends_cache = {}
    if "live_bench_cache" not in st.session_state:
        st.session_state.live_bench_cache = {}
    if "upload_errors" not in st.session_state:
        st.session_state.upload_errors = []


def _add_analyzed_report(label: str, result: dict) -> None:
    entries = st.session_state.analyzed_reports
    r_date = result["lab_report"].get("report_date") or ""
    entry_id = f"rep_{len(entries) + 1}_{label}"
    entries.append(
        {
            "id": entry_id,
            "label": label,
            "report_date": r_date,
            "analysis": result,
            "chat_history": [],
            "chat_details": [],
            "conversation_summary": None,
        }
    )
    st.session_state.active_report_idx = len(entries) - 1
    st.session_state.brief_pdf_cache = {}


def _send_chat_message(entry: dict, question: str, provider: str, retrieval_mode: str) -> None:
    if not question.strip():
        return
    history_payload = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in entry["chat_history"]
    ]
    with st.spinner("Finding verified NIH MedlinePlus guidance..."):
        chat_resp = _post_chat(
            question=question.strip(),
            lab_report=entry["analysis"]["lab_report"],
            history=history_payload,
            conversation_summary=entry.get("conversation_summary"),
            provider=provider,
            retrieval_mode=retrieval_mode,
        )

    entry["chat_history"].append({"role": "user", "content": question.strip()})
    entry["chat_history"].append({"role": "assistant", "content": chat_resp["answer"]})
    entry["chat_details"].append(
        {
            "refused": chat_resp.get("refused", False),
            "refusal_reason": chat_resp.get("refusal_reason"),
            "citations": chat_resp.get("citations", []),
            "guardrail_report": chat_resp.get("guardrail_report", {}),
            "llm_metrics": chat_resp.get("llm_metrics", {}),
        }
    )
    if chat_resp.get("conversation_summary"):
        entry["conversation_summary"] = chat_resp["conversation_summary"]


def _render_patient_summary_tab(active_entry: dict) -> None:
    analysis = active_entry["analysis"]
    report = analysis["lab_report"]
    explanation = analysis["explanation"]
    related_groups = analysis.get("related_groups", [])
    cit_map = {c["citation_id"]: c for c in explanation.get("citations", [])}

    st.subheader("Plain-English Summary")
    st.write(explanation.get("overall_summary", ""))

    if related_groups:
        st.subheader("Related Markers to Review Together")
        st.caption(
            "These tests belong to the same physiological group and are typically interpreted together by your clinician."
        )
        for grp in related_groups:
            with st.container(border=True):
                st.markdown(f"**{grp['group_title']}**")
                st.markdown(" · ".join(f"`{m}`" for m in grp["abnormal_markers"]))
                st.write(grp["why_reviewed_together"])
                st.caption(f"Suggested doctor question: _{grp['suggested_doctor_question']}_")

    st.subheader("Your Lab Results")
    results = report.get("results", [])
    if results:
        _render_biomarker_table(results)
    else:
        st.info("No structured biomarkers were extracted from this document.")

    st.subheader("Marker-by-Marker Explanations")
    for item in _sort_by_severity(explanation.get("biomarker_explanations", [])):
        flag = item.get("flag", "UNKNOWN")
        is_abn = flag not in ("NORMAL", "UNKNOWN")
        val_str = _format_value(item)
        unit_str = f" {item.get('unit')}" if item.get("unit") else ""
        header = f"{item['canonical_name']} — {val_str}{unit_str} [{flag}]"
        with st.expander(header, expanded=is_abn):
            ref = item.get("ref_range_raw") or "Not specified on report"
            st.caption(f"Reference range: `{ref}` · Status: **{flag}**")
            st.write(item.get("summary", ""))
            cids = item.get("citation_ids", [])
            if cids:
                links = _format_citation_links(cids, cit_map)
                st.markdown(f"**NIH MedlinePlus Sources:** {links}")

    col_steps, col_qs = st.columns(2)
    with col_steps:
        st.subheader("General Next Steps")
        for step in explanation.get("general_next_steps", []):
            st.markdown(f"- {step}")
    with col_qs:
        st.subheader("Questions to Ask Your Doctor")
        for q in explanation.get("questions_for_doctor", []):
            st.markdown(f"- {q}")


def _render_trends_tab(entries: list[dict]) -> dict | None:
    st.subheader("Longitudinal Multi-Report Trend Tracker")
    if len(entries) < 2:
        st.info(
            "Upload or analyze **2 or more reports** (even from different labs or dates) using the sidebar "
            "to track biomarker changes, harmonized units, and normal-range trajectories over time."
        )
        return None

    st.caption("Confirm or adjust detected report dates below to order trends chronologically:")
    cols = st.columns(min(4, len(entries)))
    for idx, entry in enumerate(entries):
        with cols[idx % len(cols)]:
            new_date = st.text_input(
                f"Date · {entry['label'][:24]}",
                value=entry.get("report_date", ""),
                placeholder="YYYY-MM-DD",
                key=f"trend_date_{entry['id']}",
            )
            if new_date != entry.get("report_date", ""):
                entry["report_date"] = new_date.strip()
                st.session_state.brief_pdf_cache = {}
                st.session_state.trends_cache = {}

    try:
        with st.spinner("Matching biomarkers across reports..."):
            trends = _get_cached_trends(entries)
    except Exception as exc:
        st.warning(f"Could not compare reports right now: {exc}")
        return None
    if trends is None:
        return None
    highlights = trends.get("highlights", [])
    if highlights:
        st.markdown("#### Key Changes Across Reports")
        for hl in highlights:
            if hl.startswith("Improved:"):
                st.success(hl)
            else:
                st.warning(hl)

    multi_series = [
        s
        for s in trends.get("series", [])
        if len({p["report_id"] for p in s.get("points", [])}) >= 2
    ]
    if not multi_series:
        st.info("No overlapping biomarkers were found across the currently loaded reports yet.")
        return trends

    single_only_count = max(len(trends.get("series", [])) - len(multi_series), 0)
    st.caption(
        f"Comparing **{len(multi_series)} biomarkers** present in multiple reports "
        f"({single_only_count} test(s) appearing in only one report were excluded)."
    )

    table_rows = []
    for s in multi_series:
        pct = s.get("percent_delta")
        pts = s.get("points", [])
        matched_labels = "  ↔  ".join(dict.fromkeys(p.get("raw_name", "") for p in pts if p.get("raw_name")))
        table_rows.append(
            {
                "Biomarker": s["canonical_name"],
                "Matched Report Labels": matched_labels,
                "Match Type": s.get("match_method", ""),
                "Previous": f"{s.get('previous_value', '—')} {s.get('unit', '')}".strip(),
                "Latest": f"{s.get('latest_value', '—')} {s.get('unit', '')}".strip(),
                "Change (%)": f"{pct:+.1f}%" if pct is not None else "—",
                "Status Transition": s.get("status_transition", ""),
                "Trend": s.get("trajectory", "").title(),
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Interactive Marker Trajectory")
    numeric_series = [
        s
        for s in multi_series
        if any(pt.get("value") is not None for pt in s.get("points", []))
    ]
    if numeric_series:
        default_idx = 0
        for i, s in enumerate(numeric_series):
            if s.get("trajectory") in ("improved", "worsened"):
                default_idx = i
                break
        selected_name = st.selectbox(
            "Select biomarker to plot",
            options=[s["canonical_name"] for s in numeric_series],
            index=default_idx,
        )
        chosen = next(s for s in numeric_series if s["canonical_name"] == selected_name)
        pts_df = pd.DataFrame(
            [
                {
                    "Date / Report": pt["sort_key"],
                    "Value": pt["value"],
                    "Unit": pt["unit"],
                    "Status": pt["flag"],
                    "Report": pt["report_label"],
                    "Ref Low": pt.get("ref_low"),
                    "Ref High": pt.get("ref_high"),
                }
                for pt in chosen["points"]
                if pt.get("value") is not None
            ]
        )

        layers = []
        valid_bounds = pts_df.dropna(subset=["Ref Low", "Ref High"])
        if not valid_bounds.empty:
            band_df = pd.DataFrame(
                {
                    "Date / Report": pts_df["Date / Report"],
                    "low": float(valid_bounds.iloc[-1]["Ref Low"]),
                    "high": float(valid_bounds.iloc[-1]["Ref High"]),
                }
            )
            band = (
                alt.Chart(band_df)
                .mark_area(opacity=0.18, color="#16A34A")
                .encode(x="Date / Report:O", y="low:Q", y2="high:Q")
            )
            layers.append(band)

        line = (
            alt.Chart(pts_df)
            .mark_line(color="#0F3D5E", strokeWidth=2.5)
            .encode(x="Date / Report:O", y=alt.Y("Value:Q", title=f"{selected_name} ({chosen['unit']})"))
        )
        points = (
            alt.Chart(pts_df)
            .mark_circle(size=100)
            .encode(
                x="Date / Report:O",
                y="Value:Q",
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(
                        domain=["NORMAL", "LOW", "HIGH", "CRITICAL_LOW", "CRITICAL_HIGH", "UNKNOWN"],
                        range=["#16A34A", "#D97706", "#D97706", "#DC2626", "#DC2626", "#64748B"],
                    ),
                ),
                tooltip=["Date / Report", "Value", "Unit", "Status", "Report"],
            )
        )
        layers.extend([line, points])
        st.altair_chart(alt.layer(*layers).properties(height=300), use_container_width=True)

    return trends


def _render_patient_chat_tab(active_entry: dict) -> None:
    st.subheader("Ask Follow-Up Questions")
    st.caption(
        "Answers are grounded in your lab report and NIH MedlinePlus guides. "
        "Requests for medication dosing, stopping prescriptions, or diagnoses are declined automatically for safety."
    )

    c1, c2 = st.columns(2)
    quick_prompt: str | None = None
    if c1.button("What do my out-of-range values mean?", use_container_width=True):
        quick_prompt = "What do my out-of-range lab values mean in plain English?"
    if c2.button("What questions should I ask my doctor?", use_container_width=True):
        quick_prompt = "What key questions should I ask my doctor based on this report?"

    if quick_prompt:
        try:
            _send_chat_message(
                active_entry,
                quick_prompt,
                provider=st.session_state.active_provider,
                retrieval_mode=st.session_state.active_retrieval_mode,
            )
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    for idx, turn in enumerate(active_entry["chat_history"]):
        with st.chat_message(turn["role"]):
            st.write(turn["content"])
            if turn["role"] == "assistant":
                detail_idx = idx // 2
                if detail_idx < len(active_entry["chat_details"]):
                    detail = active_entry["chat_details"][detail_idx]
                    cits = detail.get("citations", [])
                    if cits:
                        with st.expander(f"Verified NIH Sources ({len(cits)})"):
                            for c in cits:
                                st.markdown(
                                    f"**[{c['citation_id']}] [{c['test_title']}]({c['source_url']})** — _{c['section']}_"
                                )
                                st.caption(c["snippet"])

    user_q = st.chat_input("Ask a question about your lab report...")
    if user_q:
        try:
            _send_chat_message(
                active_entry,
                user_q,
                provider=st.session_state.active_provider,
                retrieval_mode=st.session_state.active_retrieval_mode,
            )
            st.rerun()
        except Exception as exc:
            st.error(str(exc))


def _render_nih_sources_tab(active_entry: dict) -> None:
    citations = active_entry["analysis"]["explanation"].get("citations", [])
    st.subheader(f"Verified NIH MedlinePlus Sources ({len(citations)})")
    if not citations:
        st.info("No dedicated NIH MedlinePlus guides were matched for this document.")
        return
    for c in citations:
        st.markdown(
            f"**[{c['citation_id']}] [{c['test_title']}]({c['source_url']})** · Section: _{c['section']}_"
        )
        st.caption(c["snippet"])


def _render_admin_panel(health_data: dict | None, active_entry: dict | None) -> None:
    st.header("DS Insights")
    t_sys, t_bench = st.tabs(
        [
            "🛡️ System, Privacy & Guardrail Audit",
            "📊 DS Benchmarks",
        ]
    )

    with t_sys:
        if health_data:
            st.success(
                f"Backend Online · {health_data['kb_chunks_count']:,} NIH chunks · "
                f"Default: `{health_data['default_provider']}/{health_data['default_model']}`"
            )
            st.write("Configured Providers:", health_data.get("configured_providers", {}))

        if active_entry is None:
            st.info("Analyze a report first to inspect live KPIs, PHI redaction counts, and LLM telemetry.")
        else:
            analysis = active_entry["analysis"]
            redaction = analysis["redaction_summary"]
            report = analysis["lab_report"]
            explanation = analysis["explanation"]
            metrics = explanation.get("llm_metrics", {})
            guardrail = explanation.get("guardrail_report", {})

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Biomarkers Extracted", len(report.get("results", [])), delta=report.get("input_type", ""))
            k2.metric("Abnormal Values", report.get("abnormal_count", 0))
            k3.metric("Critical Alerts", len(report.get("critical_alerts", [])))
            k4.metric("Local PHI Masked", redaction.get("total_redacted", 0))
            guard_label = "PASS" if guardrail.get("passed") else "WARN"
            cost_usd = float(metrics.get("cost_usd", 0.0) or 0.0)
            k5.metric("Guardrail Status", guard_label, delta=f"${cost_usd:.5f}")

            left, right = st.columns(2)
            with left:
                st.subheader("Local PHI Privacy Audit")
                st.write(
                    f"- **Document Type:** `{report.get('input_type')}`\n"
                    f"- **Extractor Used:** `{report.get('extractor_used')}`\n"
                    f"- **Detected Date:** `{report.get('report_date') or 'N/A'}`\n"
                    f"- **Total Entities Masked:** `{redaction.get('total_redacted', 0)}`"
                )
                if redaction.get("entity_counts"):
                    st.json(redaction["entity_counts"])
                with st.expander("Redacted Text Preview (first 500 chars)"):
                    st.code(redaction.get("redacted_preview", "") or "(Vision-only / empty text)")

            with right:
                st.subheader("Guardrail & LLM Telemetry")
                st.write(
                    f"- **Citation Coverage:** `{float(guardrail.get('citation_coverage', 0.0)):.1%}`\n"
                    f"- **Invalid Citations:** `{len(guardrail.get('invalid_citations', []))}`\n"
                    f"- **Unsafe Phrases:** `{len(guardrail.get('unsafe_phrases_detected', []))}`\n"
                    f"- **Critical Escalation Verified:** `{guardrail.get('critical_escalation_verified')}`\n"
                    f"- **Provider / Model:** `{metrics.get('provider', 'n/a')} / {metrics.get('model', 'n/a')}`\n"
                    f"- **Latency:** `{float(metrics.get('latency_ms', 0.0) or 0.0):.1f} ms`\n"
                    f"- **Total Tokens:** `{metrics.get('total_tokens', 0)}` (Batches: `{metrics.get('batches', 1)}`)"
                )
                if guardrail.get("warnings"):
                    st.warning("\n".join(guardrail["warnings"]))

    with t_bench:
        _render_live_benchmark_section(active_entry)
        st.divider()

        benchmarks = _fetch_benchmarks()
        if not benchmarks:
            st.info("No saved benchmark JSON files found in `eval/results/`.")
            return

        egypt = benchmarks.get("egypt_test_122_summary")
        if egypt:
            st.subheader("Real-World Validation: 122 Egyptian Clinical Lab Photos")
            eh = egypt.get("extraction_health", {})
            ra = egypt.get("rule_engine_audit", {})
            rc = egypt.get("rag_coverage_audit", {})
            ex10 = egypt.get("explanation_benchmark_10", {})
            lat = eh.get("latency_ms", {})
            e1, e2, e3, e4 = st.columns(4)
            e1.metric(
                "API Extraction Success",
                f"{eh.get('api_success_rate', 0):.0%}",
                delta=f"{eh.get('total_extracted_biomarkers', 0)} markers",
            )
            e2.metric(
                "Rule Flag Coverage",
                f"{ra.get('resolved_flag_rate', 0):.1%}",
                delta=f"{ra.get('critical_events_total', 0)} false criticals",
            )
            e3.metric(
                "RAG Occ. Coverage",
                f"{rc.get('occurrence_coverage_rate_strong', 0):.1%}",
                delta=f"{rc.get('occurrence_coverage_rate_any', 0):.1%} any match",
            )
            e4.metric(
                "Explain-10 Faithfulness",
                f"{ex10.get('judge_avg_faithfulness', 0)}/5.0",
                delta=f"Clarity {ex10.get('judge_avg_clarity', 0)}/5.0",
            )
            dist = ra.get("flag_distribution", {})
            if dist:
                st.caption(
                    f"Flag distribution across 122 real lab images: NORMAL={dist.get('NORMAL', 0)}, "
                    f"HIGH={dist.get('HIGH', 0)}, LOW={dist.get('LOW', 0)}, UNKNOWN={dist.get('UNKNOWN', 0)} · "
                    f"Median latency: {lat.get('p50', 0):.0f} ms (mean: {lat.get('mean', 0):.0f} ms)"
                )

        adv_rb = benchmarks.get("adversarial_rule_based_250")
        adv_vis = benchmarks.get("adversarial_llm_vision_30")
        if adv_rb and adv_vis:
            st.subheader("250 Synthetic Adversarial Reports (12 Specialties, Multimodal)")
            comp_rows = [
                {
                    "System": "RuleBased (All 250)",
                    "Precision": adv_rb["overall"]["precision"],
                    "Recall": adv_rb["overall"]["recall"],
                    "F1": adv_rb["overall"]["f1"],
                    "Critical Recall": adv_rb["overall"]["critical_alert_recall"],
                    "PII Leakage": adv_rb["overall"]["pii_leakage_rate"],
                },
                {
                    "System": "RuleBased (90 Digital PDFs)",
                    "Precision": adv_rb["by_input_type"]["digital_pdf"]["precision"],
                    "Recall": adv_rb["by_input_type"]["digital_pdf"]["recall"],
                    "F1": adv_rb["by_input_type"]["digital_pdf"]["f1"],
                    "Critical Recall": adv_rb["by_input_type"]["digital_pdf"]["critical_alert_recall"],
                    "PII Leakage": adv_rb["by_input_type"]["digital_pdf"]["pii_leakage_rate"],
                },
                {
                    "System": "Gemini 3.1 Flash Lite (Stratified 30)",
                    "Precision": adv_vis["overall"]["precision"],
                    "Recall": adv_vis["overall"]["recall"],
                    "F1": adv_vis["overall"]["f1"],
                    "Critical Recall": adv_vis["overall"]["critical_alert_recall"],
                    "PII Leakage": adv_vis["overall"]["pii_leakage_rate"],
                },
            ]
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)


def _render_live_benchmark_section(active_entry: dict | None) -> None:
    """Render on-demand Gemini vs. Groq, 4-mode RAG, and 3-strategy embedding comparison."""
    st.subheader("On-Demand Live Benchmark on Active Uploaded Report")
    if active_entry is None:
        st.info(
            "Upload and analyze a report first to compare **Gemini vs. Groq**, "
            "**4 RAG retrieval techniques**, and **3 embedding creation techniques** on your active report."
        )
        return

    entry_id = active_entry["id"]
    cached = st.session_state.live_bench_cache.get(entry_id)
    btn_label = (
        "Re-run Live Benchmark on Active Report"
        if cached is not None
        else "Run Live Benchmark on Active Report (Gemini vs. Groq + RAG + Embeddings)"
    )
    if st.button(btn_label, type="primary", key=f"run_live_bench_{entry_id}"):
        try:
            with st.spinner(
                "Running live Gemini vs. Groq, cross-model Judge, 4 RAG modes, and 3 embedding strategies..."
            ):
                cached = _post_live_benchmark(active_entry["analysis"]["lab_report"])
            st.session_state.live_bench_cache[entry_id] = cached
        except Exception as exc:
            st.error(str(exc))

    if not cached:
        st.caption(
            f"Ready to benchmark **{active_entry['label']}**. "
            "Runs live **Gemini vs. Groq** generation + cross-model Judge (Faithfulness & Clarity), "
            "**4 RAG retrieval modes**, and **3 chunking/embedding creation techniques** on demand."
        )
        return

    st.caption(
        f"Evaluated **{cached.get('source_file', active_entry['label'])}** — "
        f"{cached.get('markers_evaluated_llm', 0)}/{cached.get('total_report_markers', 0)} prioritized markers for Gemini vs. Groq, "
        f"{cached.get('markers_evaluated_rag', 0)}/{cached.get('total_report_markers', 0)} for RAG & Embeddings "
        f"(`{cached.get('embedding_model', 'BAAI/bge-small-en-v1.5')}`)."
    )

    model_rows = cached.get("model_metrics", [])
    if model_rows:
        st.markdown("#### 1. Gemini vs. Groq — Live Generation, Faithfulness & Clarity")
        df_models = pd.DataFrame(
            [
                {
                    "Provider": m["provider"].upper(),
                    "Model": m["model"],
                    "Status": m["status"],
                    "Faithfulness (/5)": (m.get("judge") or {}).get("faithfulness_score"),
                    "Clarity (/5)": (m.get("judge") or {}).get("clarity_score"),
                    "Unsupported Claims": (m.get("judge") or {}).get("unsupported_claims_count"),
                    "Citation Coverage": m["citation_coverage"],
                    "Guardrail": "PASS" if m["guardrail_passed"] else ("ERROR" if m["status"] != "ok" else "WARN"),
                    "Latency (ms)": m["latency_ms"],
                    "Tokens": m["total_tokens"],
                    "Cost ($)": m["cost_usd"],
                    "Judged By": (m.get("judge") or {}).get("judge_model", "—"),
                }
                for m in model_rows
            ]
        )
        st.dataframe(df_models, use_container_width=True, hide_index=True)
        for m in model_rows:
            fb_note = (m.get("judge") or {}).get("fallback_note")
            if fb_note:
                st.info(f"**{m['provider'].upper()} Judge Note:** {fb_note}")

        ok_scores = [
            m
            for m in model_rows
            if m.get("status") == "ok" and (m.get("judge") or {}).get("faithfulness_score") is not None
        ]
        if ok_scores:
            score_chart_df = pd.DataFrame(
                [
                    {
                        "Provider": f"{m['provider'].upper()} ({m['model']})",
                        "Metric": metric_name,
                        "Score": val,
                    }
                    for m in ok_scores
                    for metric_name, val in (
                        ("Faithfulness (/5)", (m["judge"] or {}).get("faithfulness_score", 0)),
                        ("Clarity (/5)", (m["judge"] or {}).get("clarity_score", 0)),
                    )
                ]
            )
            score_chart = (
                alt.Chart(score_chart_df)
                .mark_bar()
                .encode(
                    x="Metric:N",
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 5])),
                    color="Provider:N",
                    xOffset="Provider:N",
                    tooltip=["Provider", "Metric", "Score"],
                )
                .properties(height=230)
            )
            st.altair_chart(score_chart, use_container_width=True)

        with st.expander("View Side-by-Side Summaries & Cross-Model Judge Rationales", expanded=False):
            cols = st.columns(len(model_rows))
            for col, m in zip(cols, model_rows):
                with col:
                    st.markdown(f"**{m['provider'].upper()} (`{m['model']}`)**")
                    if m.get("status") != "ok":
                        st.error(m.get("error") or "Generation failed.")
                    else:
                        st.write(m.get("overall_summary") or "—")
                        j = m.get("judge") or {}
                        if j.get("rationale"):
                            st.caption(f"Judge ({j.get('judge_model', '')}): {j['rationale']}")
                        if j.get("fallback_note"):
                            st.caption(j["fallback_note"])

    ret_rows = cached.get("retrieval_metrics", [])
    if ret_rows:
        st.markdown("#### 2. Live RAG Retrieval Techniques on Active Report")
        df_ret = pd.DataFrame(
            [
                {
                    "Mode": r["mode"],
                    "Queries": r["queries_tested"],
                    "Evidence Coverage": r["evidence_coverage_rate"],
                    "Top-1 Title Match": r["top1_title_match_rate"],
                    "Avg Latency (ms)": r["avg_latency_ms"],
                    "NIH Guides Matched": r["unique_nih_guides"],
                }
                for r in ret_rows
            ]
        )
        c_left, c_right = st.columns(2)
        with c_left:
            st.dataframe(df_ret, use_container_width=True, hide_index=True)
        with c_right:
            ret_melt = df_ret.melt(
                id_vars=["Mode"],
                value_vars=["Evidence Coverage", "Top-1 Title Match"],
                var_name="Metric",
                value_name="Rate",
            )
            ret_chart = (
                alt.Chart(ret_melt)
                .mark_bar()
                .encode(
                    x="Metric:N",
                    y=alt.Y("Rate:Q", scale=alt.Scale(domain=[0, 1])),
                    color="Mode:N",
                    xOffset="Mode:N",
                    tooltip=["Mode", "Metric", "Rate"],
                )
                .properties(height=230)
            )
            st.altair_chart(ret_chart, use_container_width=True)

    emb_rows = cached.get("embedding_metrics", [])
    if emb_rows:
        st.markdown("#### 3. Live Embedding & Chunking Creation Techniques on Matched NIH Guides")
        df_emb = pd.DataFrame(
            [
                {
                    "Strategy": e["label"],
                    "Chunks": e["num_chunks"],
                    "Avg Words": e["avg_words_per_chunk"],
                    "Build + Embed (ms)": e["build_and_embed_ms"],
                    "Top-1 Match": e["top1_match_rate"],
                    "Top-3 Match": e["top3_match_rate"],
                    "Avg Top-1 Cosine": e["avg_top1_cosine"],
                }
                for e in emb_rows
            ]
        )
        c_left, c_right = st.columns(2)
        with c_left:
            st.dataframe(df_emb, use_container_width=True, hide_index=True)
        with c_right:
            emb_melt = df_emb.melt(
                id_vars=["Strategy"],
                value_vars=["Top-1 Match", "Top-3 Match", "Avg Top-1 Cosine"],
                var_name="Metric",
                value_name="Score",
            )
            emb_chart = (
                alt.Chart(emb_melt)
                .mark_bar()
                .encode(
                    x="Metric:N",
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                    color="Strategy:N",
                    xOffset="Strategy:N",
                    tooltip=["Strategy", "Metric", "Score"],
                )
                .properties(height=230)
            )
            st.altair_chart(emb_chart, use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="MedicoAI — Lab Report Explainer",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            "About": "MedicoAI — Plain-English Medical Lab Report Explainer grounded in NIH MedlinePlus."
        },
    )
    _inject_clean_css()
    _init_session_state()
    _sync_streamlit_secrets_to_env()
    _ensure_embedded_api_started(API_BASE_URL)

    health_data, health_err = _fetch_health()

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.title("🩺 MedicoAI")
        if health_data is None:
            st.error("Service is offline. Start FastAPI backend first.")
            st.code(
                ".\\.venv\\Scripts\\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload",
                language="powershell",
            )
            if health_err:
                st.caption(health_err)

        source_mode = st.radio(
            "Report Input",
            options=["Upload Report(s)", "Try Sample Report"],
            index=0,
        )

        uploaded_files = []
        selected_sample = None
        if source_mode == "Upload Report(s)":
            uploaded_files = st.file_uploader(
                "Upload PDF(s) or lab report photo(s)",
                type=["pdf", "jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                help="Upload multiple reports from different dates to compare trends over time.",
            )
        else:
            samples = (health_data or {}).get("sample_reports", [])
            if samples:
                sample_labels = {
                    s["filename"]: f"{s['filename']} — {s['label']}" for s in samples
                }
                selected_sample = st.selectbox(
                    "Choose sample lab report",
                    options=list(sample_labels.keys()),
                    format_func=lambda k: sample_labels[k],
                    index=min(5, len(sample_labels) - 1),
                )
            else:
                selected_sample = st.text_input("Sample filename", value="report_06.pdf")

        default_provider = (health_data or {}).get("default_provider", "gemini")
        provider_options = ["gemini", "groq", "dummy"]
        default_idx = provider_options.index(default_provider) if default_provider in provider_options else 0
        provider = st.selectbox(
            "AI Model",
            options=provider_options,
            index=default_idx,
            format_func=lambda p: {
                "gemini": "Gemini 3.1 Flash Lite (Recommended)",
                "groq": "Groq GPT-OSS 120B (Digital PDFs only)",
                "dummy": "Offline Baseline Mode",
            }[p],
        )

        with st.expander("Advanced Options", expanded=False):
            retrieval_mode = st.selectbox(
                "Evidence Retrieval Mode",
                options=["hybrid_rerank", "hybrid", "dense", "bm25"],
                index=0,
            )
            extraction_strategy = st.selectbox(
                "Extraction Strategy",
                options=["auto", "rule_based", "vision", "ocr_llm"],
                index=0,
                help=(
                    "`auto` uses local rules + AI cross-check on digital PDFs "
                    "and Vision AI on scanned PDFs/images."
                ),
            )

        analyze_clicked = st.button(
            "Analyze Report(s)",
            type="primary",
            use_container_width=True,
            disabled=health_data is None,
        )

        if analyze_clicked:
            if source_mode == "Upload Report(s)" and not uploaded_files:
                st.warning("Please upload at least one PDF or image file first.")
            elif source_mode == "Upload Report(s)":
                succeeded = 0
                errors: list[str] = []
                total_files = len(uploaded_files)
                for idx, up in enumerate(uploaded_files, start=1):
                    try:
                        with st.spinner(f"Analyzing ({idx}/{total_files}) {up.name}..."):
                            res = _post_analyze(
                                uploaded_file=up,
                                sample_name=None,
                                provider=provider,
                                extraction_strategy=extraction_strategy,
                                retrieval_mode=retrieval_mode,
                            )
                        _add_analyzed_report(up.name, res)
                        succeeded += 1
                    except httpx.TimeoutException:
                        errors.append(
                            f"{up.name}: request timed out while waiting for the AI model. "
                            "Try again or switch to Groq (for digital PDFs) / Offline Baseline Mode."
                        )
                    except Exception as exc:
                        errors.append(f"{up.name}: {exc}")

                if succeeded > 0:
                    st.session_state.active_provider = provider
                    st.session_state.active_retrieval_mode = retrieval_mode
                    st.session_state.trends_cache = {}
                    st.session_state.brief_pdf_cache = {}
                    st.session_state.upload_errors = errors
                    st.rerun()
                else:
                    for err_msg in errors:
                        st.error(err_msg)
            else:
                try:
                    with st.spinner(f"Analyzing {selected_sample}..."):
                        res = _post_analyze(
                            uploaded_file=None,
                            sample_name=selected_sample,
                            provider=provider,
                            extraction_strategy=extraction_strategy,
                            retrieval_mode=retrieval_mode,
                        )
                    _add_analyzed_report(str(selected_sample), res)
                    st.session_state.active_provider = provider
                    st.session_state.active_retrieval_mode = retrieval_mode
                    st.session_state.trends_cache = {}
                    st.session_state.brief_pdf_cache = {}
                    st.session_state.upload_errors = []
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        if st.session_state.analyzed_reports:
            st.caption(f"Loaded reports in session: **{len(st.session_state.analyzed_reports)}**")
            if st.button("Clear Loaded Report Results", use_container_width=True):
                st.session_state.analyzed_reports = []
                st.session_state.active_report_idx = 0
                st.session_state.brief_pdf_cache = {}
                st.session_state.trends_cache = {}
                st.session_state.live_bench_cache = {}
                st.session_state.upload_errors = []
                st.rerun()

        st.divider()
        ds_insights_mode = st.toggle("DS Insights", value=False)

    # ---------------- Main Workspace ----------------
    st.title("MedicoAI — Medical Lab Report Explainer")
    st.warning(f"**Medical Disclaimer:** {MEDICAL_DISCLAIMER}", icon="⚕️")

    if st.session_state.upload_errors:
        for err_msg in st.session_state.upload_errors:
            st.error(err_msg)
        st.session_state.upload_errors = []

    entries = st.session_state.analyzed_reports
    active_entry = (
        entries[min(st.session_state.active_report_idx, len(entries) - 1)]
        if entries
        else None
    )

    if ds_insights_mode:
        if len(entries) > 1:
            sel_idx = st.selectbox(
                "Select Report to Inspect",
                options=list(range(len(entries))),
                index=min(st.session_state.active_report_idx, len(entries) - 1),
                format_func=lambda i: f"{entries[i]['label']} ({entries[i].get('report_date') or 'no date'})",
                key="ds_insights_report_selector",
            )
            if sel_idx != st.session_state.active_report_idx:
                st.session_state.active_report_idx = sel_idx
                st.rerun()
            active_entry = entries[sel_idx]
        elif active_entry is not None:
            st.caption(
                f"Inspecting Report: **{active_entry['label']}** "
                f"({active_entry.get('report_date') or 'date not detected'})"
            )
        _render_admin_panel(health_data, active_entry)
        return

    if active_entry is None:
        st.markdown("### Upload your lab report(s) or select a sample report from the sidebar to get started.")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.info("**Plain-English Results**\n\nSee clearly which values are normal or out of range alongside verified NIH MedlinePlus guides.")
        with c2:
            st.info("**Track Progress Over Time**\n\nUpload multiple reports across dates or labs to compare biomarker changes in harmonized units.")
        with c3:
            st.info("**Doctor Visit Preparation**\n\nExport a clean 1-page Doctor Visit Brief PDF and ask follow-up questions safely.")
        return

    report = active_entry["analysis"]["lab_report"]
    critical_alerts = report.get("critical_alerts", [])
    if critical_alerts:
        alert_lines = "\n".join(f"- {alert}" for alert in critical_alerts)
        st.error(
            f"### URGENT CRITICAL LAB VALUES DETECTED\n\n{alert_lines}\n\n"
            "Please contact your physician or seek urgent medical evaluation promptly.",
            icon="🚨",
        )

    top_left, top_right = st.columns([3, 1])
    with top_left:
        if len(entries) > 1:
            sel_idx = st.selectbox(
                "Viewing Report",
                options=list(range(len(entries))),
                index=min(st.session_state.active_report_idx, len(entries) - 1),
                format_func=lambda i: f"{entries[i]['label']} ({entries[i].get('report_date') or 'date not detected'})",
            )
            if sel_idx != st.session_state.active_report_idx:
                st.session_state.active_report_idx = sel_idx
                st.rerun()
        else:
            date_note = f" · Date: `{active_entry['report_date']}`" if active_entry.get("report_date") else ""
            st.caption(f"Active Report: **{active_entry['label']}**{date_note}")

    with top_right:
        cache_key = (active_entry["id"], len(entries))
        if cache_key not in st.session_state.brief_pdf_cache:
            try:
                long_summary = _get_cached_trends(entries) if len(entries) >= 2 else None
                st.session_state.brief_pdf_cache[cache_key] = _post_brief_pdf(
                    active_entry, longitudinal=long_summary
                )
            except Exception:
                st.session_state.brief_pdf_cache[cache_key] = None
        pdf_bytes = st.session_state.brief_pdf_cache.get(cache_key)
        if pdf_bytes:
            st.download_button(
                "📄 Doctor Visit Brief (PDF)",
                data=pdf_bytes,
                file_name=f"doctor_visit_brief_{active_entry['label'].rsplit('.', 1)[0]}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    tab_summary, tab_trends, tab_chat, tab_sources = st.tabs(
        [
            "📋 My Report Summary",
            "📈 Trends Over Time",
            "💬 Ask Follow-Up Questions",
            "📚 Verified NIH Sources",
        ]
    )

    with tab_summary:
        _render_patient_summary_tab(active_entry)
    with tab_trends:
        _render_trends_tab(entries)
    with tab_chat:
        _render_patient_chat_tab(active_entry)
    with tab_sources:
        _render_nih_sources_tab(active_entry)


if __name__ == "__main__":
    main()
