from collections.abc import Sequence

from phonenumbers import Leniency, PhoneNumberMatcher

_INTERNATIONAL = "ZZ"


def find_phones(text: str, regions: Sequence[str]) -> list[tuple[int, int]]:
    spans = {
        (match.start, match.end)
        for region in (*regions, _INTERNATIONAL)
        for match in PhoneNumberMatcher(text, region, leniency=Leniency.STRICT_GROUPING)
    }
    return sorted(spans)
