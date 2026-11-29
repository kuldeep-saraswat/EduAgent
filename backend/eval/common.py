"""Shared helpers for the evaluation scripts (not part of the app or the test suite).

The corpus is original study notes written for this project (no copyrighted
material). PDFs are generated in memory from ``corpus/*.md`` at run time;
pages are separated by a line ``=== page ===``. Nothing is written to disk
except the JSON report.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from fpdf import FPDF

EVAL_DIR = Path(__file__).resolve().parent
CORPUS_DIR = EVAL_DIR / "corpus"
REPORTS_DIR = EVAL_DIR / "reports"
PAGE_BREAK = "=== page ==="

# fontTools (used by fpdf2 for font subsetting) is noisy at INFO level.
logging.getLogger("fontTools").setLevel(logging.ERROR)

_FONTS = [
    (Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/seguisym.ttf")),
    (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), None),
    (Path("/Library/Fonts/Arial Unicode.ttf"), None),
]


@dataclass(frozen=True)
class CorpusDocument:
    name: str  # file stem, used as expected_document in questions.jsonl
    title: str
    pages: list[str]


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    expected_document: str | None
    expected_pages: list[int]
    answerable: bool
    reference_answer: str | None


def load_corpus() -> list[CorpusDocument]:
    docs = []
    for path in sorted(CORPUS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title, _, body = text.partition("\n")
        pages = [p.strip() for p in body.split(PAGE_BREAK)]
        docs.append(CorpusDocument(path.stem, title.lstrip("# ").strip(), pages))
    return docs


def load_questions() -> list[Question]:
    lines = (EVAL_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [Question(**json.loads(line)) for line in lines if line.strip()]


def render_pdf(doc: CorpusDocument) -> bytes:
    font = next(((main, fb) for main, fb in _FONTS if main.exists()), None)
    if font is None:
        raise SystemExit("No Unicode TrueType font found for generating the corpus PDFs.")
    pdf = FPDF()
    pdf.set_title(doc.title)
    pdf.add_font("Main", fname=str(font[0]))
    if font[1] is not None and font[1].exists():
        pdf.add_font("Fallback", fname=str(font[1]))
        pdf.set_fallback_fonts(["Fallback"])
    pdf.set_font("Main", size=11)
    for page in doc.pages:
        pdf.add_page()
        pdf.multi_cell(0, 6, page)
    return bytes(pdf.output())


def write_report(name: str, report: dict) -> Path:
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"{name}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
