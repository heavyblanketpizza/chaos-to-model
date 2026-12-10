from ftfy import TextFixerConfig
from ftfy import fix_text as _ftfy_fix_text

_CONFIG = TextFixerConfig(
    unescape_html=False,
    fix_encoding=True,
    fix_latin_ligatures=True,
    fix_character_width=False,
    uncurl_quotes=False,
    fix_line_breaks=True,
    fix_surrogates=True,
    remove_control_chars=True,
    normalization="NFC",
    explain=False,
)


def fix_text(text: str) -> str:
    return _ftfy_fix_text(text, _CONFIG)
