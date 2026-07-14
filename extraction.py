"""
Extraction Layer.

Responsible for turning an uploaded financial document (PDF, PNG, JPG, JPEG)
into plain text so it can be chunked and embedded.

Strategy:
  * PDFs: try direct text extraction with pdfplumber (fast, works for
    text-based PDFs like most statements/invoices exported digitally).
    If a page yields little/no text (common for scanned statements or
    screenshots saved as PDF), fall back to OCR on a rasterized image
    of that page.
  * Images (PNG/JPG/JPEG): run OCR directly with pytesseract.
"""
import os
from typing import List

import pdfplumber
import pytesseract
from PIL import Image

# pdf2image is only needed for the OCR fallback path on scanned PDFs.
try:
    from pdf2image import convert_from_path
    _PDF2IMAGE_AVAILABLE = True
except ImportError:
    _PDF2IMAGE_AVAILABLE = False

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}

# A page is considered "text-poor" (likely scanned) if it has fewer than
# this many non-whitespace characters, triggering the OCR fallback.
MIN_CHARS_PER_PAGE = 20


def _ocr_image(image: Image.Image) -> str:
    """Run Tesseract OCR on a PIL image and return extracted text."""
    return pytesseract.image_to_string(image)


def extract_text_from_image(file_path: str) -> str:
    """Extract text from a standalone image file (receipt / screenshot)."""
    image = Image.open(file_path)
    text = _ocr_image(image)
    return text.strip()


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF, page by page.

    Uses native text extraction where possible and falls back to OCR
    (rasterize page -> Tesseract) for pages with little/no extractable text.
    """
    page_texts: List[str] = []
    pages_needing_ocr: List[int] = []

    with pdfplumber.open(file_path) as pdf:
        for idx, page in enumerate(pdf.pages):
            text = (page.extract_text() or "").strip()
            if len(text) < MIN_CHARS_PER_PAGE:
                pages_needing_ocr.append(idx)
                page_texts.append("")  # placeholder, filled in below
            else:
                page_texts.append(text)

    if pages_needing_ocr:
        if not _PDF2IMAGE_AVAILABLE:
            # No OCR fallback available; return whatever native text we have.
            print(
                "[extraction] Warning: some pages appear to be scanned/image-based "
                "but pdf2image is not installed, so OCR fallback was skipped. "
                "Install poppler-utils + pdf2image for full OCR support."
            )
        else:
            images = convert_from_path(file_path)
            for idx in pages_needing_ocr:
                if idx < len(images):
                    page_texts[idx] = _ocr_image(images[idx]).strip()

    return "\n\n".join(t for t in page_texts if t)


def extract_text(file_path: str) -> str:
    """
    Dispatch extraction based on file extension.

    Raises:
        ValueError: if the file type is not supported.
        FileNotFoundError: if the file does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".pdf":
        text = extract_text_from_pdf(file_path)
    else:
        text = extract_text_from_image(file_path)

    if not text.strip():
        raise ValueError(
            "No text could be extracted from this document. "
            "It may be blank, corrupted, or too low-resolution for OCR."
        )

    return text
