import pytest

from chaos_to_model.stages.parse import contiguous_runs


@pytest.mark.parametrize(
    ("pages", "runs"),
    [
        ([], []),
        ([4], [(4, 4)]),
        ([1, 2, 4], [(1, 2), (4, 4)]),
        ([3, 1, 2], [(1, 3)]),
        ([1, 1, 2], [(1, 2)]),
        ([5, 7, 9, 10], [(5, 5), (7, 7), (9, 10)]),
    ],
)
def test_contiguous_runs(pages: list[int], runs: list[tuple[int, int]]) -> None:
    assert contiguous_runs(pages) == runs
