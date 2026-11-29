"""Programmatically generated PDFs for tests (no sample files are committed)."""

import io
from pathlib import Path

from fpdf import FPDF
from pypdf import PdfReader, PdfWriter

# Shipped with fpdf2? No: use a system TrueType font for Unicode when available.
_UNICODE_FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/Nirmala.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
)


def text_pdf(pages: list[str], *, title: str | None = None, font_path: Path | None = None) -> bytes:
    pdf = FPDF()
    pdf.set_compression(True)
    if title is not None:
        pdf.set_title(title)
    if font_path is not None:
        pdf.add_font("U", fname=str(font_path))
        pdf.set_font("U", size=11)
    else:
        pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
    return bytes(pdf.output())


def image_only_pdf(page_count: int = 2) -> bytes:
    """Pages with only vector drawing (no text objects): mimics scanned PDFs."""
    pdf = FPDF()
    for i in range(page_count):
        pdf.add_page()
        pdf.set_fill_color(40 * i % 255, 120, 200)
        pdf.rect(20, 20, 150, 200, style="F")
        pdf.line(10, 10, 200, 280)
    return bytes(pdf.output())


def encrypted_pdf(source: bytes, *, user_password: str, owner_password: str = "owner") -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(source)))
    writer.encrypt(user_password=user_password, owner_password=owner_password, algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def unicode_font() -> Path | None:
    return next((p for p in _UNICODE_FONT_CANDIDATES if p.exists()), None)
