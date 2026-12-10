from chaos_to_model.synthesis.contexts import windows
from tests.factories import kept_block as kept
from tests.factories import section_info as section

CHAPTER_ONE, CHAPTER_TWO = section(1), section(5)


def test_windows_pack_greedily_within_top_level_sections() -> None:
    blocks = [
        kept("a" * 40, CHAPTER_ONE),
        kept("b" * 40, section(2, ancestors=(1,))),
        kept("c" * 40, section(2, ancestors=(1,))),
        kept("d" * 40, CHAPTER_TWO),
    ]
    packed = [[block.text for block in window] for window in windows(blocks, max_chars=90, min_chars=1)]
    assert packed == [["a" * 40, "b" * 40], ["c" * 40], ["d" * 40]]


def test_short_sections_are_never_merged_across_top_level_sections() -> None:
    blocks = [kept("a" * 10, CHAPTER_ONE), kept("d" * 10, CHAPTER_TWO)]
    assert [len(window) for window in windows(blocks, max_chars=1000, min_chars=1)] == [1, 1]


def test_a_block_longer_than_the_limit_is_a_window_alone() -> None:
    blocks = [kept("a" * 10, CHAPTER_ONE), kept("b" * 500, CHAPTER_ONE), kept("c" * 10, CHAPTER_ONE)]
    packed = [[block.text[0] for block in window] for window in windows(blocks, max_chars=100, min_chars=1)]
    assert packed == [["a"], ["b"], ["c"]]


def test_windows_shorter_than_the_minimum_are_not_passages() -> None:
    blocks = [kept("Chapter Two", CHAPTER_ONE), kept("x" * 500, CHAPTER_TWO)]
    assert [window[0].text for window in windows(blocks, max_chars=1000, min_chars=400)] == ["x" * 500]


def test_no_blocks_no_windows() -> None:
    assert windows([], max_chars=100, min_chars=1) == []
