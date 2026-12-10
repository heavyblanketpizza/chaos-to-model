import pytest

from chaos_to_model.stages.figures.data import chart_table


def test_a_charts_rows_become_a_markdown_and_an_html_table() -> None:
    markdown, html = chart_table("Month | Apples\nJan | 12\nFeb | 30") or ("", "")
    assert markdown == "| Month | Apples |\n|---|---|\n| Jan | 12 |\n| Feb | 30 |"
    assert html == (
        "<table><thead><tr><th>Month</th><th>Apples</th></tr></thead>"
        "<tbody><tr><td>Jan</td><td>12</td></tr><tr><td>Feb</td><td>30</td></tr></tbody></table>"
    )


def test_rows_are_padded_to_the_widest_and_cells_escaped() -> None:
    markdown, html = chart_table("| Year | A&B | C |\n|---|---|---|\n2020 | 1\n2021 | 2 | <3") or ("", "")
    assert markdown == "| Year | A&B | C |\n|---|---|---|\n| 2020 | 1 |  |\n| 2021 | 2 | <3 |"
    assert "<th>A&amp;B</th>" in html
    assert "<td>&lt;3</td>" in html


@pytest.mark.parametrize("content", ["", "just words", "a | b", "a | b\n\n", "x\ny"])
def test_what_is_not_a_table_of_two_rows_and_two_columns_is_no_chart_data(content: str) -> None:
    assert chart_table(content) is None
