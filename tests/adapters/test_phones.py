from chaos_to_model.adapters.phones import find_phones

TEXT = "Call 010-1234-5678 or (415) 555-2671, fax +1 650 253 0000."


def spans(text: str, regions: list[str]) -> list[str]:
    return [text[start:end] for start, end in find_phones(text, regions)]


def test_national_numbers_need_their_region_and_regions_add_up_without_duplicates() -> None:
    assert spans(TEXT, []) == ["+1 650 253 0000"]
    assert spans(TEXT, ["KR"]) == ["010-1234-5678", "+1 650 253 0000"]
    assert spans(TEXT, ["US"]) == ["(415) 555-2671", "+1 650 253 0000"]
    assert spans(TEXT, ["KR", "US"]) == ["010-1234-5678", "(415) 555-2671", "+1 650 253 0000"]


def test_isbns_years_page_numbers_measurements_and_dates_are_not_phones() -> None:
    regions = ["US", "GB", "KR", "JP", "CN", "DE", "FR"]
    isbn = "ISBN 978-3-16-148410-0, published 1998, page 12 of 300, 1,234,567 copies."
    dates = "2016. 3. 17 ∼ 4. 25"  # noqa: RUF001
    for text in (isbn, "| 11.3 10.6 3.6 2 |", "| 169.8 | 164.0 |", "10~30 15~30 15~30", dates):
        assert find_phones(text, regions) == [], text


def test_a_number_written_as_its_region_writes_it_is_a_phone() -> None:
    text = "발행처 농촌진흥청 063-238-0975, 고객센터 1544-8572, Tel.061-330-1580"
    assert spans(text, ["KR"]) == ["063-238-0975", "1544-8572", "061-330-1580"]
