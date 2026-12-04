"""Build a verified clinical knowledge base from NIH MedlinePlus Medical Tests.

All articles fetched here are real public-domain consumer health guides from the
U.S. National Library of Medicine (https://medlineplus.gov/lab-tests/).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import time
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag
import httpx

from src.config import settings
from src.rag.schemas import MedicalDocument, MedlineSection

MEDLINEPLUS_INDEX_URL = "https://medlineplus.gov/lab-tests/"
USER_AGENT = "MedicoAI-Educational-RAG/1.0 (https://github.com/medico_ai)"

_SKIP_SECTION_HEADINGS = {
    "related health topics",
    "related medical tests",
    "references",
    "learn more",
    "other",
}


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _fetch_with_retry(client: httpx.Client, url: str, retries: int = 3) -> str:
    """Fetch a webpage with simple exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.get(url, follow_redirects=True)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            last_exc = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url} after {retries} retries: {last_exc}")


def discover_lab_test_urls(html: str, max_docs: int | None = None) -> list[tuple[str, str]]:
    """Parse MedlinePlus Lab Tests index HTML into `(slug, full_url)` pairs.

    When `max_docs` is None, returns all discovered clinical lab test pages.
    """
    soup = BeautifulSoup(html, "html.parser")
    slug_to_url: dict[str, str] = {}

    for link in soup.find_all("a", href=True):
        href = str(link["href"]).strip()
        abs_url = urljoin(MEDLINEPLUS_INDEX_URL, href)
        match = re.match(
            r"^https?://medlineplus\.gov/lab-tests/([a-z0-9\-]+)/?$",
            abs_url,
            flags=re.IGNORECASE,
        )
        if not match:
            continue
        slug = match.group(1).lower()
        if slug in ("how-to-understand-your-lab-results", "about-medlineplus"):
            continue
        canonical_url = f"https://medlineplus.gov/lab-tests/{slug}/"
        slug_to_url.setdefault(slug, canonical_url)

    ordered = sorted(slug_to_url.items())
    if max_docs is not None:
        return ordered[:max_docs]
    return ordered


def _extract_block_text(elements: list[Tag]) -> str:
    """Convert paragraphs and lists inside a section into clean readable text."""
    parts: list[str] = []
    for el in elements:
        if el.name == "p":
            txt = _clean_whitespace(el.get_text(" ", strip=True))
            if txt:
                parts.append(txt)
        elif el.name in ("ul", "ol"):
            bullets = [
                f"- {_clean_whitespace(li.get_text(' ', strip=True))}"
                for li in el.find_all("li", recursive=False)
            ]
            bullets = [b for b in bullets if len(b) > 2]
            if bullets:
                parts.append("\n".join(bullets))
        else:
            nested = el.find_all(["p", "ul", "ol"], recursive=False)
            if nested:
                nested_txt = _extract_block_text(nested)
                if nested_txt:
                    parts.append(nested_txt)
            else:
                txt = _clean_whitespace(el.get_text(" ", strip=True))
                if txt:
                    parts.append(txt)
    return "\n\n".join(parts).strip()


def _extract_aliases(sections: list[MedlineSection], full_text: str) -> list[str]:
    """Extract clinical aliases from MedlinePlus 'Other names:' / 'Also called:' lines."""
    aliases: list[str] = []
    search_pool = full_text
    for sec in sections:
        if "other name" in sec.heading.lower() or "what is" in sec.heading.lower():
            search_pool = sec.content + "\n" + search_pool
            break

    match = re.search(
        r"(?:Other names|Also called|Alternative names)\s*:\s*([^\n.]+)",
        search_pool,
        flags=re.IGNORECASE,
    )
    if match:
        raw_aliases = re.split(r"[,;]", match.group(1))
        for item in raw_aliases:
            cleaned = _clean_whitespace(item).strip(".")
            if cleaned and len(cleaned) <= 80 and cleaned not in aliases:
                aliases.append(cleaned)
    return aliases


def parse_medlineplus_article(slug: str, url: str, html: str) -> MedicalDocument | None:
    """Parse a single MedlinePlus lab-test page into a structured MedicalDocument."""
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    title = _clean_whitespace(h1.get_text(" ", strip=True)) if h1 else slug.replace("-", " ").title()
    if not title:
        return None

    container = soup.find(id="mplus-content") or soup.find("article") or soup.find("main") or soup.body
    if container is None:
        return None

    sections: list[MedlineSection] = []

    html_sections = [sec for sec in container.find_all("section") if sec.find("h2")]
    if html_sections:
        for sec in html_sections:
            h2 = sec.find("h2")
            heading = _clean_whitespace(h2.get_text(" ", strip=True)) if h2 else "Overview"
            if heading.lower() in _SKIP_SECTION_HEADINGS:
                continue
            body_div = sec.find(class_="section-body")
            if body_div:
                content = _extract_block_text(
                    [child for child in body_div.children if isinstance(child, Tag)]
                )
            else:
                children = [
                    child
                    for child in sec.children
                    if isinstance(child, Tag) and child.name not in ("h2", "div")
                    or (
                        isinstance(child, Tag)
                        and child.name == "div"
                        and "section-header" not in (child.get("class") or [])
                    )
                ]
                content = _extract_block_text(children)
            if content:
                sections.append(MedlineSection(heading=heading, content=content))
    else:
        current_heading = "Overview"
        bucket: list[Tag] = []
        for child in container.find_all(["h2", "p", "ul", "ol"]):
            if child.name == "h2":
                if bucket and current_heading.lower() not in _SKIP_SECTION_HEADINGS:
                    txt = _extract_block_text(bucket)
                    if txt:
                        sections.append(MedlineSection(heading=current_heading, content=txt))
                current_heading = _clean_whitespace(child.get_text(" ", strip=True))
                bucket = []
            else:
                if child.find_parent(["ul", "ol"]) is None:
                    bucket.append(child)
        if bucket and current_heading.lower() not in _SKIP_SECTION_HEADINGS:
            txt = _extract_block_text(bucket)
            if txt:
                sections.append(MedlineSection(heading=current_heading, content=txt))

    if not sections:
        return None

    full_text = "\n".join(s.content for s in sections)
    aliases = _extract_aliases(sections, full_text)

    return MedicalDocument(
        doc_id=slug,
        title=title,
        aliases=aliases,
        source_url=url,
        source_org="NIH MedlinePlus",
        sections=sections,
    )


def build_medlineplus_kb(
    max_docs: int | None = None,
    max_workers: int = 4,
    output_path: str | None = None,
) -> list[MedicalDocument]:
    """Download, parse, and persist all discovered NIH MedlinePlus lab test guides."""
    out_file = settings.kb_raw_path if output_path is None else settings.knowledge_base_dir / output_path
    out_file.parent.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": USER_AGENT}
    documents: list[MedicalDocument] = []

    with httpx.Client(
        timeout=20.0,
        headers=headers,
        limits=httpx.Limits(max_connections=max_workers + 2),
    ) as client:
        print(f"Fetching MedlinePlus index: {MEDLINEPLUS_INDEX_URL}")
        index_html = _fetch_with_retry(client, MEDLINEPLUS_INDEX_URL)
        candidates = discover_lab_test_urls(index_html, max_docs=max_docs)
        print(f"Discovered {len(candidates)} MedlinePlus lab test pages.")

        def _fetch_one(slug: str, url: str) -> MedicalDocument | None:
            page_html = _fetch_with_retry(client, url)
            return parse_medlineplus_article(slug, url, page_html)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(_fetch_one, slug, url): slug
                for slug, url in candidates
            }
            for idx, future in enumerate(as_completed(future_map), start=1):
                slug = future_map[future]
                try:
                    doc = future.result()
                    if doc is not None:
                        documents.append(doc)
                except Exception as exc:
                    print(f"  [WARN] Skipped {slug}: {exc}")
                if idx % 50 == 0 or idx == len(candidates):
                    print(f"  Processed {idx}/{len(candidates)} pages (saved {len(documents)} docs)")

    documents.sort(key=lambda d: d.doc_id)
    serialized = [doc.model_dump() for doc in documents]
    out_file.write_text(json.dumps(serialized, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(documents)} NIH MedlinePlus documents to {out_file}")
    return documents


if __name__ == "__main__":
    build_medlineplus_kb()
