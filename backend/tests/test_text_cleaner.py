"""Stage 2: conservative text cleaning."""

import pytest

from app.services.documents.pdf_extractor import PageText
from app.services.documents.text_cleaner import clean_pages, clean_text


def pages(*texts: str) -> list[PageText]:
    return [PageText(page_number=i + 1, text=t) for i, t in enumerate(texts)]


# --------------------------------------------------------------------------- #
# Unicode and control characters
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ﬁeld ﬂow", "field flow"),  # ligatures
        ("ｆｕｌｌ ｗｉｄｔｈ", "full width"),
        ("a b c　d", "a b c d"),  # compatibility spaces
        ("\U0001d465 + \U0001d466", "x + y"),  # mathematical italic letters
        ("100℃", "100°C"),
        ("café", "café"),  # composed form
    ],
)
def test_nfkc_normalisation(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


@pytest.mark.parametrize(
    "text",
    ["E = mc²", "H₂O and CO₂", "SO₄²⁻ ion", "10⁻³ m", "x² + y² = r²", "eⁱᵖ", "Fe³⁺"],
)
def test_superscripts_and_subscripts_survive(text: str) -> None:
    assert clean_text(text) == text


def test_control_characters_removed_but_text_kept() -> None:
    raw = "Ve\x00loc\x07ity\x1b is ﻿d​s/dt‮."
    assert clean_text(raw) == "Velocity is ds/dt."


def test_zwj_and_zwnj_are_preserved() -> None:
    text = "क्‍ष and र‌म"
    assert clean_text(text) == text


@pytest.mark.parametrize("sep", ["\r\n", "\r", "\x0c", "\x0b", " ", " ", "\x85"])
def test_line_separators_become_newlines(sep: str) -> None:
    assert clean_text(f"line one{sep}line two") == "line one\nline two"


# --------------------------------------------------------------------------- #
# Hyphenation and whitespace
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("conserva-\ntion of energy", "conservation of energy"),
        ("conserva-  \n  tion", "conservation"),
        ("conserva­\ntion", "conservation"),  # soft hyphen
        ("électro-\nnégativité", "électronégativité"),
    ],
)
def test_hyphenated_line_breaks_rejoined(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "x -\n2",  # subtraction across lines
        "pH-\nDependent",  # capital after hyphen
        "Fe-\n56",  # isotope
        "well-known\nfact",  # hyphen not at line end
    ],
)
def test_hyphens_not_joined_when_unsafe(raw: str) -> None:
    # Wrapped so a trailing bare number is not treated as an edge page number.
    text = f"Start.\n{raw}\nEnd."
    assert clean_text(text) == text


def test_whitespace_normalised() -> None:
    raw = "  Force   =\tmass  ×   acceleration  \n\n\n\n\nNext   paragraph\t\n"
    assert clean_text(raw) == "Force = mass × acceleration\n\nNext paragraph"


def test_single_newlines_preserved() -> None:
    raw = "Given:\nm = 2 kg\na = 3 m/s²"
    assert clean_text(raw) == raw


@pytest.mark.parametrize("raw", ["", "   ", "\n\n\t  \n", "\x00\x07", "​﻿"])
def test_empty_and_whitespace_only(raw: str) -> None:
    assert clean_text(raw) == ""


# --------------------------------------------------------------------------- #
# Page numbers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "marker", ["12", "Page 12", "page 3 of 40", "PAGE 7/40", "3 of 40", "- 12 -", "— 5 —"]
)
def test_page_number_lines_removed_at_edges(marker: str) -> None:
    assert clean_text(f"{marker}\nBody text here.\n{marker}") == "Body text here."


@pytest.mark.parametrize("marker", ["Page 12", "3 of 40", "- 12 -"])
def test_decorated_page_numbers_removed_anywhere(marker: str) -> None:
    assert clean_text(f"Intro.\n{marker}\nMore text.") == "Intro.\nMore text."


def test_bare_number_mid_page_is_kept() -> None:
    text = "Answer:\n42\nExplanation follows."
    assert clean_text(text) == text


@pytest.mark.parametrize("line", ["12 m/s", "Page twelve", "3.14", "2024 results", "Q12."])
def test_lines_with_numbers_and_text_kept(line: str) -> None:
    assert clean_text(f"Start.\n{line}") == f"Start.\n{line}"


# --------------------------------------------------------------------------- #
# Scientific content and scripts
# --------------------------------------------------------------------------- #


SCIENCE = [
    "F = ma, where a = dv/dt",
    "ΔG = ΔH − TΔS ≤ 0",
    "∫₀^∞ e^(−x²) dx = √π / 2",
    "λ = h/p; ħ = h/2π",
    "2H₂ + O₂ → 2H₂O (ΔH < 0)",
    "N₂ + 3H₂ ⇌ 2NH₃",
    "v = 3.0 × 10⁸ m/s ± 0.1%",
    "∇·E = ρ/ε₀",
    "[Cu(NH₃)₄]²⁺; pKa ≈ 4.76",
    "θ ∈ [0, π/2], α ≠ β, ∑ᵢ xᵢ",
    "T = 300 K; R = 8.314 J mol⁻¹ K⁻¹",
    "Ω, μF, Å, °C, ‰",
]


@pytest.mark.parametrize("text", SCIENCE)
def test_scientific_notation_preserved(text: str) -> None:
    assert clean_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "न्यूटन का गति का पहला नियम जड़त्व बताता है।",
        "ऊर्जा संरक्षण का नियम॥",
        "நியூட்டன் விதி",
        "قانون نيوتن",
        "牛顿第一定律",
        "Ελληνικά: ενέργεια",
    ],
)
def test_non_latin_scripts_preserved(text: str) -> None:
    import unicodedata

    assert clean_text(text) == unicodedata.normalize("NFKC", text)


# --------------------------------------------------------------------------- #
# Pages, headers and footers
# --------------------------------------------------------------------------- #


TOPICS = ["kinematics", "optics", "thermodynamics", "electrostatics", "magnetism",
          "waves", "gravitation", "fluids", "modern physics", "semiconductors"]


def body(i: int) -> str:
    # Distinct by words, not only by digits (edge detection masks digits).
    return f"Unique content about {TOPICS[i]} and its applications."


def test_clean_pages_keeps_numbering_and_empty_pages() -> None:
    result = clean_pages(pages("First page text.", "", "   \n ", "Fourth page."))

    assert [p.page_number for p in result] == [1, 2, 3, 4]
    assert [p.text for p in result] == ["First page text.", "", "", "Fourth page."]


def test_repeated_header_and_footer_removed() -> None:
    raw = [f"NCERT Physics Class 11\n{body(i)}\nChapter 3 | Page {i + 10}" for i in range(5)]

    result = clean_pages(pages(*raw))

    assert [p.text for p in result] == [body(i) for i in range(5)]


def test_header_removed_even_if_missing_on_some_pages() -> None:
    raw = [f"Running Head Title\n{body(i)}" for i in range(4)] + [body(9)]

    result = clean_pages(pages(*raw))

    assert [p.text for p in result] == [body(i) for i in range(4)] + [body(9)]


def test_no_header_removal_with_too_few_pages() -> None:
    raw = [f"Running Head Title\n{body(i)}" for i in range(2)]

    assert [p.text for p in clean_pages(pages(*raw))] == raw


def test_no_removal_below_threshold() -> None:
    raw = [f"Running Head Title\n{body(i)}" for i in range(2)] + [body(i) for i in range(2, 5)]

    assert [p.text for p in clean_pages(pages(*raw))] == raw


def test_repeated_line_mid_page_is_not_removed() -> None:
    raw = [f"{body(i)}\nRunning Head Title\nClosing note on {TOPICS[i]}." for i in range(4)]

    assert [p.text for p in clean_pages(pages(*raw))] == raw


def test_repeated_short_or_long_edge_lines_are_kept() -> None:
    long_line = "L" * 130
    raw = [f"Q.\n{body(i)}\n{long_line}" for i in range(4)]

    assert [p.text for p in clean_pages(pages(*raw))] == raw


def test_header_removal_can_be_disabled() -> None:
    raw = [f"Running Head Title\n{body(i)}" for i in range(4)]

    assert [p.text for p in clean_pages(pages(*raw), remove_repeated_edges=False)] == raw


def test_single_line_pages_are_not_both_header_and_content() -> None:
    raw = ["Same single line"] * 4

    # Every page is just one line; it counts as a header and is removed, but
    # never by a footer pass on the same line (no crash, no partial deletion).
    result = clean_pages(pages(*raw))
    assert all(p.text in ("", "Same single line") for p in result)


def test_clean_pages_is_deterministic() -> None:
    raw = pages(*[f"Header X\n{body(i)}\n{i + 1}" for i in range(6)])

    assert clean_pages(raw) == clean_pages(raw)


def test_clean_pages_does_not_mutate_input() -> None:
    raw = pages("Header\x00 text", "Second")
    before = list(raw)

    clean_pages(raw)

    assert raw == before
