"""Stage 2: deterministic, page-aware chunking."""

import random

import pytest

from app.services.documents.chunker import Chunk, TextChunker
from app.services.documents.pdf_extractor import PageText
from app.services.documents.text_cleaner import clean_pages
from tests.conftest import make_settings


def chunker(size: int = 1000, overlap: int = 150) -> TextChunker:
    return TextChunker(chunk_size=size, chunk_overlap=overlap)


def page(text: str, number: int = 1) -> PageText:
    return PageText(page_number=number, text=text)


def sentences(count: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    words = ["energy", "force", "mass", "velocity", "charge", "field", "ion", "bond",
             "entropy", "photon", "wave", "acid", "base", "orbital", "momentum"]
    out = []
    for i in range(count):
        n = rng.randint(6, 18)
        out.append(" ".join(rng.choice(words) for _ in range(n)).capitalize() + f" {i}.")
    return " ".join(out)


def rebuild(text: str, chunks: list[Chunk]) -> str:
    """Reassemble a page from the non-overlapping parts of its chunks."""
    out = chunks[0].text
    for prev, cur in zip(chunks, chunks[1:], strict=False):
        if cur.char_start >= prev.char_end:
            gap = text[prev.char_end : cur.char_start]
            assert gap.strip() == "", "only whitespace may fall between chunks"
            out += gap + cur.text
        else:
            out += cur.text[prev.char_end - cur.char_start :]
    return out


def assert_invariants(c: TextChunker, pages: list[PageText]) -> list[Chunk]:
    chunks = c.chunk_pages(pages)
    assert [ch.chunk_index for ch in chunks] == list(range(len(chunks)))
    by_page: dict[int, list[Chunk]] = {}
    for ch in chunks:
        by_page.setdefault(ch.page_number, []).append(ch)
    for p in pages:
        own = by_page.get(p.page_number, [])
        if not p.text.strip():
            assert own == []
            continue
        for ch in own:
            assert ch.text == p.text[ch.char_start : ch.char_end]
            assert ch.text and ch.text == ch.text.strip()
            assert len(ch.text) <= c.chunk_size
        for a, b in zip(own, own[1:], strict=False):
            assert b.char_start > a.char_start and b.char_end > a.char_end
            assert a.char_end - b.char_start <= c.chunk_overlap
        assert rebuild(p.text, own) == p.text.strip()
    return chunks


# --------------------------------------------------------------------------- #
# Sizes
# --------------------------------------------------------------------------- #


def test_text_shorter_than_chunk_size_is_one_chunk() -> None:
    chunks = chunker().chunk_pages([page("Short page about inertia.", 4)])

    assert chunks == [Chunk("Short page about inertia.", 4, 0, 0, 25)]


def test_text_exactly_chunk_size_is_one_chunk() -> None:
    text = ("abcd " * 200)[:999] + "z"
    assert len(text) == 1000

    chunks = assert_invariants(chunker(), [page(text)])

    assert len(chunks) == 1 and chunks[0].char_end == 1000


def test_one_over_chunk_size_splits() -> None:
    text = ("abcd " * 201)[:1001].rstrip() + "zz"
    assert len(assert_invariants(chunker(), [page(text)])) == 2


def test_long_text_is_split_within_size() -> None:
    text = sentences(200)
    chunks = assert_invariants(chunker(), [page(text)])

    assert len(chunks) > len(text) // 1000
    assert all(len(c.text) >= 500 for c in chunks[:-1])


# --------------------------------------------------------------------------- #
# Overlap
# --------------------------------------------------------------------------- #


def test_overlap_repeats_end_of_previous_chunk() -> None:
    text = sentences(60)
    chunks = assert_invariants(chunker(300, 60), [page(text)])

    for a, b in zip(chunks, chunks[1:], strict=False):
        shared = a.char_end - b.char_start
        assert 0 < shared <= 60
        assert a.text.endswith(text[b.char_start : a.char_end])


def test_overlap_starts_at_a_word_boundary() -> None:
    text = sentences(60)
    for ch in chunker(300, 60).chunk_pages([page(text)])[1:]:
        assert text[ch.char_start - 1].isspace()


def test_zero_overlap_has_no_shared_text() -> None:
    text = sentences(60)
    chunks = assert_invariants(chunker(300, 0), [page(text)])

    assert all(b.char_start >= a.char_end for a, b in zip(chunks, chunks[1:], strict=False))


def test_large_overlap_still_terminates_without_duplicates() -> None:
    text = sentences(80)
    chunks = assert_invariants(chunker(200, 199), [page(text)])

    assert len({c.text for c in chunks}) == len(chunks)
    assert len(chunks) < len(text)  # progressed in real steps


# --------------------------------------------------------------------------- #
# Boundaries
# --------------------------------------------------------------------------- #


def test_prefers_paragraph_boundary() -> None:
    para1 = "A" * 10 + " " + sentences(4)
    text = para1 + "\n\n" + sentences(10, seed=1)
    c = chunker(len(para1) + 40, 0)

    assert c.chunk_pages([page(text)])[0].text == para1


def test_prefers_sentence_boundary_over_space() -> None:
    text = sentences(40)
    for ch in assert_invariants(chunker(300, 50), [page(text)])[:-1]:
        assert ch.text.endswith(".")


def test_devanagari_danda_is_a_sentence_boundary() -> None:
    sentence = "ऊर्जा का संरक्षण होता है।"
    text = " ".join([sentence] * 40)

    for ch in assert_invariants(chunker(200, 30), [page(text)])[:-1]:
        assert ch.text.endswith("।")


def test_falls_back_to_line_then_space() -> None:
    lines = "\n".join(f"step {i} compute value without punctuation" for i in range(30))
    for ch in assert_invariants(chunker(200, 20), [page(lines)])[:-1]:
        assert lines[ch.char_end] == "\n"

    words = " ".join(["word"] * 300)
    for ch in assert_invariants(chunker(200, 20), [page(words)]):
        assert not ch.text.startswith("ord") and ch.text.split()[-1] == "word"


def test_words_are_not_split() -> None:
    text = sentences(100)
    vocabulary = set(text.split())

    for ch in assert_invariants(chunker(250, 40), [page(text)]):
        assert set(ch.text.split()) <= vocabulary


def test_long_run_without_whitespace_is_hard_cut() -> None:
    text = "x" * 2500
    chunks = assert_invariants(chunker(1000, 150), [page(text)])

    assert [(c.char_start, c.char_end) for c in chunks] == [(0, 1000), (850, 1850), (1700, 2500)]


def test_long_token_inside_prose() -> None:
    text = "Intro words here. " + "H" * 1500 + " and the conclusion follows."
    assert_invariants(chunker(1000, 150), [page(text)])


# --------------------------------------------------------------------------- #
# Pages, indices, determinism
# --------------------------------------------------------------------------- #


def test_pages_are_never_combined() -> None:
    pages = [page(sentences(30, seed=i), i + 1) for i in range(3)]
    chunks = assert_invariants(chunker(400, 50), pages)

    for ch in chunks:
        assert ch.text in pages[ch.page_number - 1].text
    assert [c.page_number for c in chunks] == sorted(c.page_number for c in chunks)
    assert {c.page_number for c in chunks} == {1, 2, 3}


def test_tiny_pages_stay_separate() -> None:
    chunks = chunker(1000, 150).chunk_pages([page("Tiny.", 1), page("Also tiny.", 2)])

    assert [(c.text, c.page_number, c.chunk_index) for c in chunks] == [
        ("Tiny.", 1, 0),
        ("Also tiny.", 2, 1),
    ]


def test_page_smaller_than_overlap() -> None:
    chunks = assert_invariants(chunker(100, 50), [page("Ten chars."), page(sentences(20), 2)])

    assert chunks[0].text == "Ten chars."


def test_empty_pages_and_documents() -> None:
    assert chunker().chunk_pages([]) == []
    assert chunker().chunk_pages([page(""), page("   \n\n ", 2)]) == []

    chunks = chunker().chunk_pages([page("", 1), page("Real text.", 2), page("", 3)])
    assert [(c.page_number, c.chunk_index) for c in chunks] == [(2, 0)]


def test_offsets_with_leading_whitespace_in_uncleaned_text() -> None:
    text = "   \n  Leading space text.  "
    (ch,) = chunker().chunk_pages([page(text)])

    assert (ch.char_start, ch.char_end, ch.text) == (6, 25, "Leading space text.")


def test_offsets_count_code_points_for_unicode() -> None:
    text = "ΔG ≤ 0 ✓ " * 50 + "न्यूटन। " * 30
    assert_invariants(chunker(120, 20), [page(text)])


def test_deterministic_across_runs() -> None:
    pages = [page(sentences(50, seed=i), i + 1) for i in range(4)]

    runs = [chunker(300, 45).chunk_pages(pages) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]


@pytest.mark.parametrize(("size", "overlap"), [(100, 0), (100, 99), (150, 30), (500, 250), (8000, 4000)])
def test_custom_sizes_keep_invariants(size: int, overlap: int) -> None:
    pages = [page(sentences(60, seed=s), s + 1) for s in range(3)]
    assert_invariants(chunker(size, overlap), pages)


@pytest.mark.parametrize("seed", range(25))
def test_randomised_text_keeps_invariants(seed: int) -> None:
    rng = random.Random(seed)
    alphabet = "abc def\n\n. ghij! k? lmn\nopq " + "x" * 5
    text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 3000)))
    size = rng.randint(20, 400)
    overlap = rng.randint(0, size - 1)

    assert_invariants(chunker(size, overlap), [page(text)])


def test_cleaned_pages_round_trip() -> None:
    raw = [page(f"Header Line\n{sentences(40, seed=i)}\n{i + 1}", i + 1) for i in range(4)]
    cleaned = clean_pages(raw)

    assert_invariants(chunker(), cleaned)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-5, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_configuration_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        TextChunker(chunk_size=size, chunk_overlap=overlap)


def test_from_settings_uses_configured_values() -> None:
    assert (chunker_from := TextChunker.from_settings(make_settings())).chunk_size == 1000
    assert chunker_from.chunk_overlap == 150

    custom = TextChunker.from_settings(make_settings(chunk_size=500, chunk_overlap=50))
    assert (custom.chunk_size, custom.chunk_overlap) == (500, 50)


def test_settings_reject_overlap_not_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        make_settings(chunk_size=500, chunk_overlap=500)


def test_long_whitespace_gap_with_large_overlap() -> None:
    text = "alpha" + " " * 40 + "beta gamma delta epsilon"
    chunks = assert_invariants(chunker(10, 9), [page(text)])

    assert chunks[0].text == "alpha"


def test_end_to_end_from_generated_pdf() -> None:
    from app.services.documents.pdf_extractor import PdfExtractor
    from tests.pdf_factory import text_pdf

    data = text_pdf([sentences(40, seed=1), "", sentences(5, seed=2)])
    extracted = PdfExtractor(max_pages=10, max_chars=100_000, timeout_seconds=30).extract(data)
    cleaned = clean_pages(extracted.pages)
    chunks = assert_invariants(chunker(), cleaned)

    assert [p.page_number for p in cleaned] == [1, 2, 3]
    assert {c.page_number for c in chunks} == {1, 3}
