import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from chaos_to_model.config import default_config_toml
from chaos_to_model.synthesis.judge import SYSTEM
from tests.corpus import html_page, write
from tests.served import relay
from tests.synthesis import grounded

GENERATOR, JUDGE = "stub/model", "stub/judge"
LETTERS = " ".join(
    f"Letter {i} travelled {i * 11 + 20} miles before anyone read it aloud." for i in range(60)
)
LEDGER = " ".join(f"Harbor ledger entry {i + 10} lists {i * 4 + 30} crates of tea." for i in range(40))
PRESS = " ".join(f"The press in town {i} printed {i * 3 + 12} pamphlets that week." for i in range(40))
QUARANTINED = {"corrupt": 1, "empty": 1}
_KEY = 'key = "~/.config/chaos-to-model/signing-key.pem"'
SERVE = {
    "generator": '# serve = ["mlx_lm.server", "--model", "mlx-community/gemma-4-26B-A4B-it-qat-4bit"]',
    "judge": '# serve = ["mlx_lm.server", "--model", "mlx-community/Qwen4-35B-A3B-4bit"]',
}
_STARTS = "  # c2m starts and stops it"


def folder(path: Path) -> Path:
    path.mkdir(parents=True)
    html_page(path / "letters.html", "<title>On Letters</title>", f"<h1>On Letters</h1><p>{LETTERS}</p>")
    write(path / "ledger.md", f"# Harbor Notes\n\n{LEDGER}\n")
    write(path / "press.txt", f"THE PRESS\n\n{PRESS}\n")
    write(path / "empty.pdf", b"")
    write(path / "broken.pdf", b"%PDF-1.7\n" + b"\x00garbage" * 64)
    return path


def keyed(text: str, key: Path) -> str:
    assert text.count(_KEY) == 1, "[signing] key is no longer where the test expects it"
    return text.replace(_KEY, f'key = "{key}"')


def configure(
    root: Path, *, upstream: str, ports: Mapping[str, int], key: Path, text: str | None = None
) -> Path:
    text = keyed(text or default_config_toml(), key)
    for table, model in (("generator", GENERATOR), ("judge", JUDGE)):
        text, found = re.subn(
            rf'(\[{table}\][^\n]*\nbase_url = )"[^"]*"([^\n]*\nmodel = )"[^"]*"',
            rf'\g<1>"http://127.0.0.1:{ports[table]}/v1"\g<2>"{model}"',
            text,
        )
        assert found == 1, f"[{table}]'s base_url and model are no longer where the test expects them"
        example = SERVE[table] + _STARTS
        assert text.count(example) == 1, f"[{table}]'s serve example is no longer in the template"
        text = text.replace(
            example, f"serve = {json.dumps(relay(ports[table], upstream))}\nserve_timeout_s = 30.0"
        )
    root.mkdir(parents=True, exist_ok=True)
    (root / "c2m.toml").write_text(text, encoding="utf-8")
    return root


def respond(request: Mapping[str, Any]) -> dict[str, Any]:
    if request["messages"][0]["content"] != SYSTEM:
        return grounded(request)
    verdict = {"reason": "As the evidence says.", "correct": True, "supported": True}
    return {"content": json.dumps(verdict)}


def no_models() -> None: ...
