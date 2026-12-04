"""Unified document ingestion for digital PDFs, scanned PDFs, and lab report images."""

import base64
from io import BytesIO
from pathlib import Path
import re

import fitz  # PyMuPDF
from PIL import Image, ImageOps
import pdfplumber

from src.extraction.schemas import ParsedDocument
from src.ingestion.ocr import is_ocr_available, ocr_image_bytes

SUPPORTED_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_EXTENSIONS = SUPPORTED_PDF_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS

_SCANNED_TEXT_MIN_CHARS = 40


def _clean_cell(cell: str | None) -> str:
    """Normalize table cell text by stripping whitespace and newlines."""
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell)).strip()


def _clean_table(raw_table: list[list[str | None]]) -> list[list[str]]:
    """Convert a raw pdfplumber table into cleaned non-empty rows."""
    cleaned: list[list[str]] = []
    for row in raw_table:
        if not row:
            continue
        cleaned_row = [_clean_cell(cell) for cell in row]
        if any(cleaned_row):
            cleaned.append(cleaned_row)
    return cleaned


def _prepare_image_b64(img: Image.Image, max_dim: int = 2048) -> tuple[bytes, str]:
    """Fix EXIF orientation, convert to RGB, resize proportionally, and encode as JPEG."""
    oriented = ImageOps.exif_transpose(img).convert("RGB")
    oriented.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = BytesIO()
    oriented.save(buf, format="JPEG", quality=88)
    raw_bytes = buf.getvalue()
    return raw_bytes, base64.b64encode(raw_bytes).decode("ascii")


def _render_pdf_pages_to_images(
    path: Path,
    dpi: int = 200,
    max_pages: int = 10,
) -> tuple[int, list[bytes], list[str]]:
    """Rasterize PDF pages via PyMuPDF into JPEG bytes and base64 strings."""
    img_bytes_list: list[bytes] = []
    b64_list: list[str] = []
    with fitz.open(path) as doc:
        page_count = len(doc)
        for page in doc[:max_pages]:
            pix = page.get_pixmap(dpi=dpi)
            pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            raw_bytes, b64 = _prepare_image_b64(pil_img)
            img_bytes_list.append(raw_bytes)
            b64_list.append(b64)
    return page_count, img_bytes_list, b64_list


def parse_document(
    file_path: Path | str,
    enable_ocr: bool = True,
    max_pages: int = 10,
) -> ParsedDocument:
    """Parse a digital PDF, scanned image-only PDF, or lab report image (.jpg/.png/etc.)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Lab report file not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{path.suffix}'. Supported formats: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    # 1. Direct Image Input (mobile photo or flatbed scan)
    if suffix in SUPPORTED_IMAGE_EXTENSIONS:
        try:
            with Image.open(path) as img:
                img_bytes, b64 = _prepare_image_b64(img)
        except Exception as exc:
            raise ValueError(f"Failed to read image '{path.name}': {exc}") from exc

        ocr_text = ""
        ocr_used = False
        parser_used = "image_raw"
        if enable_ocr and is_ocr_available():
            ocr_text = ocr_image_bytes(img_bytes)
            ocr_used = True
            parser_used = "image_rapidocr"

        return ParsedDocument(
            source_file=path.name,
            page_count=1,
            raw_text=ocr_text,
            tables=[],
            parser_used=parser_used,
            input_type="image",
            image_b64_pages=[b64],
            ocr_used=ocr_used,
            needs_vision=True,
        )

    # 2. PDF Input (digital or scanned image-only)
    text_pages: list[str] = []
    tables: list[list[list[str]]] = []
    page_count = 0
    parser_used = "pdfplumber"

    try:
        with pdfplumber.open(path) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                page_text = page.extract_text(layout=True) or ""
                if not page_text.strip():
                    page_text = page.extract_text() or ""
                if page_text.strip():
                    # Remove trailing whitespace on lines while keeping column spacing
                    lines = [line.rstrip() for line in page_text.splitlines()]
                    text_pages.append("\n".join(lines))

                for raw_table in page.extract_tables() or []:
                    cleaned = _clean_table(raw_table)
                    if cleaned:
                        tables.append(cleaned)
    except Exception as exc:
        raise ValueError(f"Failed to read PDF '{path.name}': {exc}") from exc

    combined_text = "\n\n".join(text_pages).strip()

    if not combined_text:
        # Fallback to PyMuPDF if pdfplumber yielded empty text
        try:
            with fitz.open(path) as doc:
                page_count = len(doc)
                fallback_pages = [page.get_text("text").strip() for page in doc]
                combined_text = "\n\n".join(p for p in fallback_pages if p).strip()
                if combined_text:
                    parser_used = "pymupdf_fallback"
        except Exception as exc:
            raise ValueError(
                f"Both pdfplumber and PyMuPDF failed to parse '{path.name}': {exc}"
            ) from exc

    # Detect scanned/image-only PDF when selectable text is nearly absent
    non_ws_len = len(re.sub(r"\s+", "", combined_text))
    if non_ws_len < _SCANNED_TEXT_MIN_CHARS:
        page_count, img_bytes_list, b64_pages = _render_pdf_pages_to_images(
            path, dpi=200, max_pages=max_pages
        )
        ocr_used = False
        parser_used = "scanned_pdf_image_only"
        if enable_ocr and is_ocr_available():
            ocr_pages = [ocr_image_bytes(b) for b in img_bytes_list]
            combined_text = "\n\n".join(p for p in ocr_pages if p.strip()).strip()
            ocr_used = True
            parser_used = "scanned_pdf_rapidocr"

        return ParsedDocument(
            source_file=path.name,
            page_count=page_count,
            raw_text=combined_text,
            tables=tables,
            parser_used=parser_used,
            input_type="scanned_pdf",
            image_b64_pages=b64_pages,
            ocr_used=ocr_used,
            needs_vision=True,
        )

    return ParsedDocument(
        source_file=path.name,
        page_count=page_count,
        raw_text=combined_text,
        tables=tables,
        parser_used=parser_used,
        input_type="digital_pdf",
        image_b64_pages=[],
        ocr_used=False,
        needs_vision=False,
    )


def parse_pdf(pdf_path: Path | str, enable_ocr: bool = True) -> ParsedDocument:
    """Backward-compatible helper specifically validating and parsing `.pdf` files."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")
    return parse_document(path, enable_ocr=enable_ocr)
