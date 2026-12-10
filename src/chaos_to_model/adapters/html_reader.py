import codecs
import contextlib
import json
import re
from collections.abc import Iterator
from itertools import count

from pydantic import JsonValue, TypeAdapter, ValidationError

from chaos_to_model.adapters.metadata import HeadParser, clean_text

type PageMeta = tuple[tuple[str, str], ...]

_SNIFF_BYTES = 4096
_BOM = "\ufeff"


def _whatwg_charsets() -> dict[str, str]:
    table: list[tuple[str, tuple[str, ...]]] = [
        ("utf-8", ("utf-8", "utf8", "unicode-1-1-utf-8", "unicode11utf8", "unicode20utf8",
                   "x-unicode20utf8")),
        ("utf-16-le", ("utf-16le", "utf-16", "ucs-2", "unicode", "csunicode", "iso-10646-ucs-2",
                       "unicodefeff")),
        ("utf-16-be", ("utf-16be", "unicodefffe")),
        ("cp949", ("euc-kr", "cseuckr", "csksc56011987", "iso-ir-149", "korean", "ks_c_5601-1987",
                   "ks_c_5601-1989", "ksc5601", "ksc_5601", "windows-949")),
        ("euc_jp", ("euc-jp", "cseucpkdfmtjapanese", "x-euc-jp")),
        ("iso2022_jp", ("iso-2022-jp", "csiso2022jp")),
        ("cp932", ("shift_jis", "shift-jis", "sjis", "csshiftjis", "ms932", "ms_kanji", "windows-31j",
                   "x-sjis")),
        ("gb18030", ("gb18030", "gbk", "x-gbk", "gb2312", "gb_2312", "gb_2312-80", "csgb2312", "chinese",
                     "csiso58gb231280", "iso-ir-58")),
        ("big5hkscs", ("big5", "big5-hkscs", "cn-big5", "csbig5", "x-x-big5")),
        ("koi8_r", ("koi8-r", "koi8_r", "koi8", "koi", "cskoi8r")),
        ("koi8_u", ("koi8-u", "koi8-ru")),
        ("mac_roman", ("macintosh", "mac", "x-mac-roman", "csmacintosh")),
        ("mac_cyrillic", ("x-mac-cyrillic", "x-mac-ukrainian")),
        ("cp874", ("windows-874", "dos-874", "tis-620", "iso-8859-11", "iso8859-11", "iso885911")),
        ("cp1254", ("iso-8859-9", "iso8859-9", "iso88599", "iso_8859-9", "latin5", "l5")),
        ("iso8859_8", ("iso-8859-8-i", "csiso88598i", "logical")),
    ]  # fmt: skip
    table += [(f"cp125{n}", (f"windows-125{n}", f"cp125{n}", f"x-cp125{n}")) for n in range(9)]
    table += [
        (f"iso8859_{n}", (f"iso-8859-{n}", f"iso8859-{n}", f"iso8859{n}", f"iso_8859-{n}"))
        for n in (2, 3, 4, 5, 6, 7, 8, 10, 13, 14, 15, 16)
    ]
    return {label: codecs.lookup(codec).name for codec, labels in table for label in labels}


_CHARSETS = _whatwg_charsets()
_HEADER_CHARSET = re.compile(r"""charset\s*=\s*["']?\s*([\w.:-]+)""", re.IGNORECASE)
_META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([\w.:-]+)""", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")
_HIDDEN = frozenset({"script", "style", "noscript", "template", "svg", "title"})
_BLOCKS = frozenset({
    "address", "article", "aside", "blockquote", "body", "br", "caption", "details", "dialog", "div", "dl",
    "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "head",
    "header", "hgroup", "hr", "html", "legend", "li", "main", "menu", "nav", "ol", "option", "p", "pre",
    "section", "summary", "table", "tbody", "tfoot", "thead", "tr", "ul",
})  # fmt: skip
_WORD_ENDS = frozenset({"b", "strong", "label", "em", "span", "th", "td", "dt", "dd"})
_META_PREFIXES = ("citation_", "og:", "dc.", "book:")
_JSONLD_TYPES = frozenset({
    "Book", "CreativeWork", "Product", "Article", "Report", "ScholarlyArticle", "Person", "Organization",
})  # fmt: skip
_JSONLD_FIELDS = ("name", "author", "publisher", "datePublished", "isbn", "inLanguage")
_JSON = TypeAdapter[JsonValue](JsonValue)


def read_html(body: bytes, *, content_type: str | None) -> tuple[str | None, PageMeta, str]:
    text = _decode(body, content_type)
    media = media_type(content_type)
    if media == "application/json":
        return None, (), _pretty(text)
    if media == "text/plain":
        return None, (), text
    parser = _PageParser()
    with contextlib.suppress(AssertionError):
        parser.feed(text)
        parser.close()
    title = clean_text("".join(parser.title))
    meta = [*([("title", title)] if title else []), *_meta_tags(parser.metas), *parser.jsonld]
    lines = (" ".join(line.split()) for line in "".join(parser.pieces).split("\n"))
    return title, tuple(sorted(dict.fromkeys(meta))), "\n".join(line for line in lines if line)


def media_type(content_type: str | None) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


class _PageParser(HeadParser):
    def __init__(self) -> None:
        super().__init__()
        self.pieces: list[str] = []
        self.jsonld: list[tuple[str, str]] = []
        self._hidden = 0
        self._script: list[str] | None = None
        self._nodes = count()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        super().handle_starttag(tag, attrs)
        if tag in _HIDDEN:
            self._hidden += 1
            if tag == "script" and media_type(dict(attrs).get("type")) == "application/ld+json":
                self._script = []
        if tag in _BLOCKS:
            self.pieces.append("\n")

    def handle_endtag(self, tag: str) -> None:
        super().handle_endtag(tag)
        if tag in _HIDDEN and self._hidden:
            self._hidden -= 1
            if tag == "script" and self._script is not None:
                with contextlib.suppress(ValidationError):
                    document = _JSON.validate_json("".join(self._script))
                    self.jsonld.extend(_jsonld_fields(document, self._nodes))
                self._script = None
        elif tag in _WORD_ENDS:
            self.pieces.append(" ")
        if tag in _BLOCKS:
            self.pieces.append("\n")

    def handle_data(self, data: str) -> None:
        super().handle_data(data)
        if self._script is not None:
            self._script.append(data)
        elif not self._hidden:
            self.pieces.append(_WHITESPACE.sub(" ", data))


def _jsonld_fields(value: JsonValue, numbers: Iterator[int]) -> Iterator[tuple[str, str]]:
    if isinstance(value, list):
        for item in value:
            yield from _jsonld_fields(item, numbers)
    elif isinstance(value, dict):
        if _types(value.get("@type")) & _JSONLD_TYPES:
            number = next(numbers)
            for field in _JSONLD_FIELDS:
                yield from ((f"jsonld.{number}.{field}", text) for text in _texts(value.get(field)))
        for child in value.values():
            yield from _jsonld_fields(child, numbers)


def _types(declared: JsonValue) -> set[str]:
    names = declared if isinstance(declared, list) else [declared]
    return {name.rsplit("/", 1)[-1].rsplit(":", 1)[-1] for name in names if isinstance(name, str)}


def _texts(value: JsonValue) -> Iterator[str]:
    if isinstance(value, list):
        for item in value:
            yield from _texts(item)
    elif isinstance(value, dict):
        yield from _texts(value.get("name"))
    elif isinstance(value, str) and (cleaned := clean_text(value)):
        yield cleaned
    elif isinstance(value, int | float) and not isinstance(value, bool):
        yield str(value)


def _meta_tags(metas: list[dict[str, str]]) -> Iterator[tuple[str, str]]:
    for attributes in metas:
        for name in (attributes.get("property", ""), attributes.get("name", "")):
            key = name.strip().lower()
            if key.startswith(_META_PREFIXES) and (content := clean_text(attributes.get("content"))):
                yield key, content
                break


def _decode(body: bytes, content_type: str | None) -> str:
    header = _HEADER_CHARSET.search(content_type or "")
    meta = _META_CHARSET.search(body[:_SNIFF_BYTES])
    codec = _codec(header.group(1) if header else None) or _codec(
        meta.group(1).decode("ascii") if meta else None, meta=True
    )
    if codec is not None:
        return body.decode(codec, errors="replace").removeprefix(_BOM)
    for fallback in ("utf-8", "cp949"):
        if (text := _strict(body, fallback)) is not None:
            return text.removeprefix(_BOM)
    return body.decode("utf-8", errors="replace").removeprefix(_BOM)


def _codec(label: str | None, *, meta: bool = False) -> str | None:
    codec = _CHARSETS.get((label or "").lower())
    return "utf-8" if meta and codec in {"utf-16-le", "utf-16-be"} else codec


def _strict(body: bytes, codec: str) -> str | None:
    try:
        return codecs.getincrementaldecoder(codec)().decode(body, final=False)
    except UnicodeDecodeError:
        return None


def _pretty(text: str) -> str:
    try:
        return json.dumps(_JSON.validate_json(text), ensure_ascii=False, indent=2)
    except ValueError:
        return text
