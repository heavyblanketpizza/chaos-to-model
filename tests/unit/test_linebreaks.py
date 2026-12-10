from chaos_to_model.linebreaks import Breaks, LineEnds, breaks, line_ends, trusted

PAGE = "가공원료로 이용할 경우\r\n에는 수확 후 껍질을 벗긴다. 이 품종을 \r\n중심으로 심는다.\r\n"


def test_a_bare_line_end_between_syllables_breaks_a_word_and_a_spaced_one_ends_one() -> None:
    ends = line_ends(PAGE)
    assert ("용할경우", "에는수확") in ends.bare
    assert ("이품종을", "중심으로") in ends.spaced
    assert ends.bare_tails == frozenset({"용할경우"})


def test_a_tail_is_any_line_end_after_a_syllable_and_the_end_of_the_text() -> None:
    ends = line_ends("방법으\r\n12\r\n일반적으로 \r\n13")
    assert {"방법으", "일반적으로"[-4:]} == ends.bare_tails | ends.spaced_tails
    assert "방법으" in ends.bare_tails
    assert line_ends("마지막 쪽의 끝").bare_tails == frozenset({"막쪽의끝"})


def test_context_seen_both_bare_and_spaced_is_neither() -> None:
    ends = line_ends("가나다라\r\n마바사아 가나다라 \r\n마바사아")
    assert ends.bare == ends.spaced == frozenset()


def test_the_layer_is_compared_as_docling_and_ftfy_leave_text() -> None:
    ends = line_ends("‘신고’보\r\n다 많다")  # noqa: RUF001
    assert ("신고'보", "다많다") in ends.bare


def test_breaks_find_spaces_at_bare_line_ends_and_count_spaced_ones() -> None:
    ends = {3: line_ends(PAGE)}
    text = "가공원료로 이용할 경우 에는 수확 후 껍질을 벗긴다. 이 품종을 중심으로 심는다."
    found = breaks(text, ((3, 0),), ends)
    assert found == Breaks(bare=(text.index(" 에는"),), spaced=1)


def test_a_space_where_a_page_ends_is_found_by_what_precedes_it() -> None:
    ends = {1: line_ends("판매되는 방법으\r\n12"), 2: line_ends("로 판매한다.")}
    text = "판매되는 방법으 로 판매한다."
    assert breaks(text, ((1, 0), (2, 9)), ends).bare == (8,)
    assert breaks(text, ((1, 0), (2, 9)), {2: ends[2]}).bare == ()


def test_only_single_spaces_between_syllables_are_candidates() -> None:
    ends = {1: line_ends("경우\r\n에는 A\r\n에는")}
    assert breaks("경우  에는 A 에는", ((1, 0),), ends).bare == ()


def test_a_layer_that_never_marks_a_word_end_is_not_trusted() -> None:
    assert trusted([Breaks(bare=(1, 5), spaced=1)])
    assert not trusted([Breaks(bare=tuple(range(20)), spaced=1)])
    assert not trusted([Breaks(bare=(), spaced=4)])
    assert not trusted([])


def test_an_empty_page_has_no_line_ends() -> None:
    assert line_ends("") == LineEnds()
