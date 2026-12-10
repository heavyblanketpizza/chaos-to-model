from collections.abc import Callable, Iterable, Sequence
from datetime import date

from chaos_to_model.core.metadata import (
    MAX_CREATORS,
    MIN_YEAR,
    MetadataField,
    clean,
    name_problem,
    parse_issued,
    title_problem,
)
from chaos_to_model.stages.pii import detect
from chaos_to_model.store.rows import CreatorName


class ValueChecks:
    def __init__(self, regions: Sequence[str], today: date) -> None:
        self.problems: list[str] = []
        self._regions = regions
        self._today = today

    def fields(self, names: Iterable[MetadataField | str]) -> tuple[MetadataField, ...]:
        fields: list[MetadataField] = []
        for name in names:
            try:
                fields.append(MetadataField(name))
            except ValueError:
                self.problems.append(f"clear: {name!r} is not a field; fields are {', '.join(MetadataField)}")
        return tuple(dict.fromkeys(fields))

    def title(self, value: str | None) -> str | None:
        return self._checked("title", value, title_problem)

    def name(self, label: str, value: str | None) -> str | None:
        return self._checked(label, value, name_problem)

    def creators(self, creators: Sequence[CreatorName] | None) -> tuple[CreatorName, ...] | None:
        if creators is None:
            return None
        if len(creators) > MAX_CREATORS:
            self.problems.append(f"creators: at most {MAX_CREATORS}, got {len(creators)}")
        kept: list[CreatorName] = []
        for creator in creators:
            if (name := self.name("creators", creator.name)) is None:
                continue
            if creator.kind is None:
                self.problems.append(f"creators: {name} needs a kind: person or organization")
            elif any((other.name, other.role) == (name, creator.role) for other in kept):
                self.problems.append(f"creators: {name} is named twice as {creator.role}")
            else:
                kept.append(creator.model_copy(update={"name": name}))
        return tuple(kept)

    def issued(self, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            parsed = parse_issued(clean(value), today=self._today)
        except ValueError:
            parsed = None
        if parsed is None:
            self.problems.append(
                f"issued: {value!r} is not YYYY, YYYY-MM, or YYYY-MM-DD, a real date "
                f"with a year from {MIN_YEAR} to {self._today.year + 1}"
            )
        return parsed

    def notes(self, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        try:
            text = clean(value)
        except ValueError as error:
            self.problems.append(f"notes: {error}")
            return None
        return self._private("notes", text)

    def _checked(self, label: str, value: str | None, problem_of: Callable[[str], str | None]) -> str | None:
        if value is None:
            return None
        if (problem := problem_of(value)) is not None:
            self.problems.append(f"{label}: {problem}")
            return None
        return self._private(label, clean(value))

    def _private(self, label: str, value: str) -> str:
        if found := detect(value, self._regions):
            kinds = ", ".join(sorted({span.kind.value for span in found}))
            self.problems.append(f"{label}: holds personal data ({kinds}); leave it out")
        return value
