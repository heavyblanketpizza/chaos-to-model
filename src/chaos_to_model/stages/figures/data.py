import html
import re

_RULE = re.compile(r":?-{2,}:?")
_LEAST = 2


def chart_table(content: str) -> tuple[str, str] | None:
    rows = [
        cells for cells in map(_cells, content.splitlines()) if cells and not all(map(_RULE.fullmatch, cells))
    ]
    width = max((len(row) for row in rows), default=0)
    if len(rows) < _LEAST or width < _LEAST:
        return None
    padded = [row + [""] * (width - len(row)) for row in rows]
    lines = [f"| {' | '.join(row)} |" for row in padded]
    lines.insert(1, "|" + "|".join(["---"] * width) + "|")
    header, *body = padded
    head = "".join(f"<th>{html.escape(cell, quote=False)}</th>" for cell in header)
    cells = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell, quote=False)}</td>" for cell in row) + "</tr>"
        for row in body
    )
    return "\n".join(lines), f"<table><thead><tr>{head}</tr></thead><tbody>{cells}</tbody></table>"


def _cells(line: str) -> list[str]:
    text = line.strip()
    if not text:
        return []
    text = text.removeprefix("|").removesuffix("|")
    return [cell.strip() for cell in text.split("|")]
