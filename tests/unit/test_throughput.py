import pytest

from chaos_to_model.workspace import busy_seconds


@pytest.mark.parametrize(
    ("intervals", "busy"),
    [
        pytest.param([(0.0, 10.0), (0.0, 10.0), (5.0, 10.0)], 15.0, id="overlapping units count once"),
        pytest.param([(0.0, 10.0), (10.0, 10.0)], 20.0, id="sequential units add up"),
        pytest.param([(0.0, 5.0), (100.0, 5.0)], 10.0, id="gaps are not counted"),
        pytest.param([(0.0, 10.0), (2.0, 3.0)], 10.0, id="a nested interval"),
        pytest.param([], 0.0, id="empty"),
    ],
)
def test_busy_seconds(intervals: list[tuple[float, float]], busy: float) -> None:
    assert busy_seconds(intervals) == busy
