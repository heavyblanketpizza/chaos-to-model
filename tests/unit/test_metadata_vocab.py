from datetime import date

import pytest

from chaos_to_model.core.metadata import (
    colophon_pages,
    is_placeholder_name,
    is_placeholder_title,
    parse_issued,
)

TODAY = date(2026, 10, 9)


@pytest.mark.parametrize(
    "title",
    [
        "Untitled",
        " 제목 없음 ",
        "제목없음",
        "무제",
        "report.hwp",
        "Microsoft Word - 계획.docx",
        "Doc1",
        "NEW.PDF",
    ],
)
def test_placeholder_titles(title: str) -> None:
    assert is_placeholder_title(title)


@pytest.mark.parametrize("title", ["Hope", "User Experience Design", "2024년도 지역문화 활성화 사업계획서"])
def test_real_titles(title: str) -> None:
    assert not is_placeholder_title(title)


@pytest.mark.parametrize(
    "name", ["Administrator", "user", "사용자", "HP", "12345", "Microsoft Office User", " 한컴 "]
)
def test_placeholder_names(name: str) -> None:
    assert is_placeholder_name(name)


@pytest.mark.parametrize(
    "name", ["Hope", "김민수", "Samuel Hopkins", "Hewlett-Packard Laboratories", "7 Eleven"]
)
def test_real_names(name: str) -> None:
    assert not is_placeholder_name(name)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2024", "2024"),
        ("2024-03", "2024-03"),
        ("2024-03-15", "2024-03-15"),
        ("2024-02-29", "2024-02-29"),
        ("2024-02-30", None),
        ("2023-02-29", None),
        ("2024-13", None),
        ("2024-00", None),
        ("0999", None),
        ("1000", "1000"),
        ("2027", "2027"),
        ("2028", None),
        ("2024/03/15", None),
        ("2024-3-15", None),
        (" 2024", None),
        ("2024-03-15T00:00:00Z", None),
        ("\uff12\uff10\uff12\uff14", None),
        ("", None),
    ],
)
def test_parse_issued(raw: str, expected: str | None) -> None:
    assert parse_issued(raw, today=TODAY) == expected


def test_colophon_pages_korean_back_matter() -> None:
    pages = [
        "제1장 서론 …",
        "본문 …",
        "지은이 김가람\n펴낸곳 가상출판\n초판 1쇄 발행 2021년 3월\nISBN 978-3-16-148410-0",
    ]
    assert colophon_pages(pages) == (3,)
