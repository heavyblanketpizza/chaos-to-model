"""Deterministic first-time-user end-to-end smoke verifier for Chaos-to-Model (`c2m`).

Exercises:
1. Linux default + `sidecar/c2m.linux.toml` parity (full and minimal `c2m.toml`) and clean Linux `doctor()`.
2. `c2m make` fast preflight rejection (non-empty dir, bogus `--profile`) without Act 1 boot animation,
   and lazy signing-key creation on empty input directories.
3. Real messy-folder `c2m make` (digital PDF with figure, Markdown, HTML with inline PNG, TXT, 0-byte,
   corrupt PDF, `.DS_Store`, `.zip`) against a local OpenAI-compatible stub server, followed by
   `c2m status`, `c2m search`, `c2m sql`, standalone `c2m verify --public-key --plain` from `/tmp`,
   PyArrow JSONL parsing on every exported `.jsonl` file, and absence of `assets/` on text-only exports.
4. Piped `c2m make | cat` (exits 0 with no settled-wait hang) and piped `c2m show -i | cat` plus
   `C2M_DECK=plain c2m show -i` (plain text, zero Signal Deck box art).
5. `sidecar/serve.sh` dry-runs (bogus arg fails before `uv sync`; Mac MLX and Linux vLLM `teacher`/`judge`
   models match `WorkspaceConfig()` and `sidecar/c2m.linux.toml`).
"""

from __future__ import annotations

import base64
import fcntl
import io
import json
import os
import pty
import re
import select
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import zipfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import pyarrow.json as paj
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdf_canvas

from chaos_to_model import metadata_ops as _metadata_ops  # preload native libs before platform check
from chaos_to_model.adapters.signing import public_key_path
from chaos_to_model.config import WorkspaceConfig, default_config_toml, load_config
from chaos_to_model.core.proxy import family_warning
from chaos_to_model.workspace import Workspace

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ALT_ENTER = "\x1b[?1049h"
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_NUM_RE = re.compile(r"\d{2,}")
_EXIT_USAGE = 2
_MAX_PREFLIGHT_S = 3.0
_PTY_COLS = 140
_PTY_ROWS = 40
_PIPE_TIMEOUT_S = 60.0
_MIN_WORD_LEN = 5
_PNG_SIZE = (160, 120)
_QUESTION_SENTENCE: Mapping[str, int] = {
    "specific fact": 0,
    "why or how": 1,
    "two or more": 2,
    "new case": 0,
    "condition were": 1,
    "mistaken reading": 2,
}
_STUB_MODEL = "stub/first-run-model"


class SmokeError(RuntimeError):
    """Raised when a first-run smoke invariant fails."""


def _check(condition: object, message: str) -> None:
    if not condition:
        raise SmokeError(message)


def _c2m_bin() -> Path:
    candidate = Path(sys.executable).parent / "c2m"
    _check(candidate.is_file(), f"expected c2m executable next to {sys.executable}")
    return candidate


def _sentences(passage: str) -> list[str]:
    found = [part.strip() for part in _SENTENCE_RE.split(passage.replace("\n\n", " ")) if part.strip()]
    return found or [passage.strip() or "Record 42."]


def _reversed(sentence: str) -> str:
    return " ".join(reversed(sentence.rstrip(".!?").split())) + "."


def _bridged_reply(message: str) -> str:
    body = message.removeprefix("Passage 1:\n\n")
    passages, task = body.split("\n\n---\n\n", 1)
    first, second = passages.split("\n\nPassage 2:\n\n", 1)
    one, two = _sentences(first)[0], _sentences(second)[0]
    if "Write two questions" in task:
        return json.dumps({"first": _reversed(one) + "?", "second": _reversed(two) + "?"})
    short = next(iter(_NUM_RE.findall(two) or _NUM_RE.findall(one)), two.split()[0])
    return json.dumps(
        {
            "question": "Which measurement do both accounts confirm?",
            "answer": f"{one} {two}",
            "short_answer": short,
            "evidence": [{"passage": 1, "quote": one}, {"passage": 2, "quote": two}],
            "rationale": f"The first states '{one}'. The second states '{two}'.",
        }
    )


def _grounded_task_reply(passage: str, task: str) -> str:  # noqa: PLR0911
    sentences = _sentences(passage)
    body = " ".join(_reversed(sentence) for sentence in sentences)
    if task.startswith("Rewrite the whole passage in your own words so that it leads"):
        return json.dumps({"rewrite": body, "answer": sentences[0]})
    if task.startswith(("Rewrite the passage", "From the passage, write")):
        frame = task.split(", write ", 1)[-1].split(".", 1)[0] if task.startswith("From") else ""
        return f"{body} {frame}".strip()
    if task.startswith("List") and "distinct questions" in task:
        return json.dumps({"questions": [_reversed(s).rstrip(".") + "?" for s in sentences[:3]]})
    if task.startswith("Does the passage state a procedure"):
        return json.dumps({"has_procedure": bool(_NUM_RE.search(passage))})
    if task.startswith("The passage states a procedure"):
        evidence = next((s for s in sentences if _NUM_RE.search(s)), sentences[0])
        final = next(iter(_NUM_RE.findall(evidence)), "42")
        return json.dumps(
            {
                "problem": _reversed(evidence).rstrip(".") + "?",
                "solution": f"{_reversed(evidence)}\nThe answer is {final}.",
                "final_answer": final,
                "evidence": [evidence],
            }
        )
    if task.startswith("Write a dialogue"):
        frame = task.split(" turns in which ", 1)[1].split(".", 1)[0]
        lines = [_reversed(s) for s in (sentences * 8)[: max(8, len(sentences))]]
        turns = [f"{('Asker', 'Knower')[idx % 2]}: {line}" for idx, line in enumerate(lines)]
        return "\n".join([*turns[:-1], f"{turns[-1]} {frame}"])
    if task.startswith("List up to"):
        words = [word.strip(".,;:") for word in passage.split()]
        named = list(dict.fromkeys(w for w in words if len(w) >= _MIN_WORD_LEN and w.isalpha()))[:4]
        return json.dumps({"entities": named})
    if task.startswith("Write one or two paragraphs"):
        first, second = task.split("explaining how ", 1)[1].split(" relate", 1)[0].split(" and ", 1)
        return f"{first} and {second}. {' '.join(_reversed(s) for s in sentences[:3])}"
    idx = next((i for marker, i in _QUESTION_SENTENCE.items() if marker in task), 0)
    evidence = sentences[min(idx, len(sentences) - 1)]
    nums = _NUM_RE.findall(evidence)
    return json.dumps(
        {
            "question": _reversed(evidence).rstrip(".") + "?",
            "answer": evidence,
            "short_answer": nums[0] if nums else None,
            "evidence": [evidence],
        }
    )


def _stub_reply(request: Mapping[str, Any]) -> str:
    raw_messages: Any = request.get("messages", ())
    if not isinstance(raw_messages, list) or not raw_messages:
        return "I do not know."
    messages = cast("list[Mapping[str, Any]]", raw_messages)
    system = str(messages[0].get("content", ""))
    user = str(messages[-1].get("content", ""))
    if not system.startswith("You write training data"):
        return "I do not know."
    if user.startswith("Passage 1:"):
        return _bridged_reply(user)
    if "\n\n---\n\n" not in user:
        return "I do not know."
    passage, task = user.removeprefix("Passage:\n\n").split("\n\n---\n\n", 1)
    return _grounded_task_reply(passage, task)


@contextmanager
def _openai_stub(models: Sequence[str]) -> Generator[str]:
    model_ids = tuple(models)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

        def _send_json(self, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json({"object": "list", "data": [{"id": m, "object": "model"} for m in model_ids]})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            content = _stub_reply(body)
            self._send_json(
                {
                    "id": "chatcmpl-smoke",
                    "object": "chat.completion",
                    "model": body.get("model", model_ids[0]),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 32, "completion_tokens": 24, "total_tokens": 56},
                }
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield f"http://{host}:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _run_cmd(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        list(argv),
        cwd=cwd,
        env=dict(env),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _drain_pty(master: int, proc: subprocess.Popen[bytes], deadline: float, argv: Sequence[str]) -> bytes:
    chunks: list[bytes] = []
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            proc.kill()
            raise SmokeError(f"command timed out: {' '.join(argv)}")
        ready, _, _ = select.select([master], [], [], min(0.05, remaining))
        if ready:
            try:
                data = os.read(master, 65536)
            except OSError:
                return b"".join(chunks)
            if not data:
                return b"".join(chunks)
            chunks.append(data)
        elif proc.poll() is not None:
            return b"".join(chunks)


def _run_in_pty(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    pipe_stdout: bool = False,
    timeout: float = _PIPE_TIMEOUT_S,
) -> tuple[int, str, str, float]:
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", _PTY_ROWS, _PTY_COLS, 0, 0))
    started = time.monotonic()
    stdout_chunks: list[bytes] = []
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(  # noqa: S603
            list(argv),
            cwd=cwd,
            env=dict(env),
            stdin=slave,
            stdout=subprocess.PIPE if pipe_stdout else slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        slave = -1
        reader = threading.Thread(
            target=lambda: stdout_chunks.append(proc.stdout.read()) if proc and proc.stdout else None,
            daemon=True,
        )
        reader.start()
        pty_bytes = _drain_pty(master, proc, started + timeout, argv)
        returncode = proc.wait(timeout=5.0)
        reader.join(timeout=5.0)
        elapsed = time.monotonic() - started
        return (
            returncode,
            b"".join(stdout_chunks).decode("utf-8", errors="replace"),
            pty_bytes.decode("utf-8", errors="replace"),
            elapsed,
        )
    finally:
        if slave >= 0:
            os.close(slave)
        os.close(master)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def _check_linux_config_and_doctor(tmp: Path) -> None:
    _ = _metadata_ops
    linux_overlay = _REPO_ROOT / "sidecar" / "c2m.linux.toml"
    full_ws = tmp / "linux_full_ws"
    full_ws.mkdir()
    (full_ws / "c2m.toml").write_text(default_config_toml(), encoding="utf-8")
    shutil.copy2(linux_overlay, full_ws / "c2m.linux.toml")
    full_cfg = load_config(full_ws / "c2m.toml", platform="linux")
    _check(full_cfg.sandbox.enabled is False, "Linux full overlay must set sandbox.enabled=False")
    _check(full_cfg.figures.enabled is False, "Linux full overlay must set figures.enabled=False")
    _check(
        "mlx-community/" not in full_cfg.decontamination.embedding.model,
        f"Linux embedding model must not be MLX: {full_cfg.decontamination.embedding.model}",
    )
    _check(
        family_warning(full_cfg.proxy.model, [full_cfg.generator.model]) is None,
        "Linux proxy student must not share generator model family",
    )

    min_ws = tmp / "linux_min_ws"
    Workspace.init(min_ws, sandbox=False)
    (min_ws / "c2m.toml").write_text("# minimal config\n", encoding="utf-8")
    shutil.copy2(linux_overlay, min_ws / "c2m.linux.toml")
    min_cfg = load_config(min_ws / "c2m.toml", platform="linux")
    _check(min_cfg.sandbox.enabled is False, "Linux minimal overlay must set sandbox.enabled=False")
    _check(min_cfg.figures.enabled is False, "Linux minimal overlay must set figures.enabled=False")
    _check(
        {"paddleocr-vl", "glm-ocr"} <= set(min_cfg.readers),
        f"Linux minimal overlay lost default readers: {sorted(min_cfg.readers)}",
    )

    models = (
        min_cfg.generator.model,
        min_cfg.readers["paddleocr-vl"].model,
        min_cfg.readers["glm-ocr"].model,
    )
    with _openai_stub(models) as url:
        doc_cfg = (
            default_config_toml()
            .replace("http://127.0.0.1:8080/v1", url)
            .replace("http://127.0.0.1:8002/v1", url)
            .replace("http://127.0.0.1:8001/v1", url)
        )
        (min_ws / "c2m.toml").write_text(doc_cfg, encoding="utf-8")
        orig_platform = sys.platform
        try:
            sys.platform = "linux"
            checks = Workspace.open(min_ws, sandbox=False).doctor()
        finally:
            sys.platform = orig_platform
    failed_required = [c for c in checks if not c.ok and not c.optional]
    _check(not failed_required, f"Linux doctor failed required checks: {failed_required}")
    sandbox_checks = [c for c in checks if c.name == "sandbox"]
    _check(
        bool(sandbox_checks) and sandbox_checks[0].optional,
        f"Linux doctor sandbox check should be optional: {sandbox_checks}",
    )
    print("[PASS] 1/5 Linux config overlays (full + minimal) and Linux doctor()")


def _check_preflight_and_lazy_keygen(tmp: Path, c2m_bin: Path) -> None:
    fresh_home = tmp / "fresh_home"
    fresh_home.mkdir()
    base_env = {
        **os.environ,
        "HOME": str(fresh_home),
        "TERM": "xterm-256color",
        "C2M_OPENING": "on",
        "C2M_DECK": "cassette",
    }
    base_env.pop("CI", None)

    nonempty = tmp / "nonempty_dir"
    nonempty.mkdir()
    (nonempty / "existing.txt").write_text("do not turn this into a workspace", encoding="utf-8")
    rc, _, pty_out, elapsed = _run_in_pty([str(c2m_bin), "make"], cwd=nonempty, env=base_env)
    _check(rc == _EXIT_USAGE, f"expected exit 2 on non-empty dir, got {rc}: {pty_out}")
    _check(elapsed < _MAX_PREFLIGHT_S, f"non-empty dir preflight took {elapsed:.2f}s (played Act 1?)")
    _check(_ALT_ENTER not in pty_out, "non-empty dir preflight entered fullscreen alt-screen")

    ws_bogus = tmp / "ws_bogus"
    ws_bogus.mkdir()
    rc, _, pty_out, elapsed = _run_in_pty(
        [str(c2m_bin), "make", "--profile", "bogus"], cwd=ws_bogus, env=base_env
    )
    _check(rc == _EXIT_USAGE, f"expected exit 2 on bogus profile, got {rc}: {pty_out}")
    _check(elapsed < _MAX_PREFLIGHT_S, f"bogus profile preflight took {elapsed:.2f}s (played Act 1?)")
    _check(_ALT_ENTER not in pty_out, "bogus profile preflight entered fullscreen alt-screen")

    empty_in = tmp / "empty_in"
    empty_in.mkdir()
    empty_ws = tmp / "empty_ws"
    empty_ws.mkdir()
    plain_env = {**base_env, "C2M_DECK": "plain", "C2M_OPENING": "off"}
    argv = [str(c2m_bin)]
    if sys.platform != "darwin":
        argv.append("--no-sandbox")
    argv.extend(["make", str(empty_in)])
    res = _run_cmd(argv, cwd=empty_ws, env=plain_env)
    _check(res.returncode == 1, f"expected exit 1 on empty input dir, got {res.returncode}: {res.stderr}")
    _check(
        "the next run goes on from here" not in res.stderr,
        f"empty-export stop should not print resumable guidance: {res.stderr}",
    )
    key_dir = fresh_home / ".config" / "chaos-to-model"
    created_keys = list(key_dir.glob("*")) if key_dir.exists() else []
    _check(not created_keys, f"empty make created signing keys in $HOME: {created_keys}")
    print("[PASS] 2/5 c2m make fast preflight (no Act 1 boot) and lazy keygen on empty dir")


def _png_bytes() -> bytes:
    img = Image.new("RGB", _PNG_SIZE, color=(42, 118, 194))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _write_pdf_with_figure(path: Path, png_raw: bytes) -> None:
    doc: Any = pdf_canvas.Canvas(str(path), pagesize=letter)
    doc.setFont("Helvetica", 11)
    y = 740
    lines = [
        "Solar Microgrid Annual Technical Report 2026",
        "Station 14 recorded 320 kilowatts peak output across 48 storage cells in July.",
        "Station 15 recorded 410 kilowatts peak output across 56 storage cells in August.",
        "Station 16 recorded 505 kilowatts peak output across 64 storage cells in September.",
        "Inverter bank 19 maintained 96 percent conversion efficiency during winter storms.",
        "Battery rack 24 delivered 880 kilowatt hours of backup capacity during grid tests.",
    ]
    for line in lines:
        doc.drawString(54, y, line)
        y -= 18
    doc.drawImage(ImageReader(io.BytesIO(png_raw)), 54, 430, width=220, height=165)
    doc.drawString(54, 412, "Figure 1: Microgrid generation profile across stations 14 to 16.")
    doc.showPage()
    doc.save()


def _build_messy_folder(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    png_raw = _png_bytes()
    _write_pdf_with_figure(folder / "solar_report.pdf", png_raw)

    md_body = " ".join(
        f"Harbor ledger entry {i + 10} lists {i * 4 + 30} crates of tea shipped on vessel {i + 1}."
        for i in range(18)
    )
    (folder / "harbor_notes.md").write_text(f"# Harbor Notes\n\n{md_body}\n", encoding="utf-8")

    b64 = base64.b64encode(png_raw).decode("ascii")
    html_body = " ".join(
        f"Letter {i + 10} travelled {i * 11 + 20} miles before the courier delivered it to post {i + 3}."
        for i in range(18)
    )
    (folder / "archive_guide.html").write_text(
        "<!doctype html><html><head><title>Archive Guide</title></head><body>"
        f"<h1>Archive Guide</h1><p>{html_body}</p>"
        f'<figure><img src="data:image/png;base64,{b64}" alt="Courier chart"/>'
        "<figcaption>Figure 1: Courier distance chart.</figcaption></figure></body></html>",
        encoding="utf-8",
    )

    txt_body = " ".join(
        f"The press in town {i + 10} printed {i * 3 + 12} pamphlets during week {i + 1}." for i in range(18)
    )
    (folder / "press_memo.txt").write_text(f"PRESS MEMO\n\n{txt_body}\n", encoding="utf-8")

    (folder / "empty_zero.txt").write_bytes(b"")
    (folder / "corrupt_broken.pdf").write_bytes(b"%PDF-1.7\n" + b"\x00corrupt" * 64)
    (folder / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    with zipfile.ZipFile(folder / "unsupported.zip", "w") as zf:
        zf.writestr("inside.txt", "zip archive should be quarantined")


def _configure_smoke_workspace(ws_root: Path, stub_url: str, key_path: Path) -> None:
    Workspace.init(ws_root, sandbox=sys.platform == "darwin")
    text = default_config_toml()
    text, swapped = re.subn(
        r'(\[generator\][^\n]*\nbase_url = )"[^"]*"([^\n]*\nmodel = )"[^"]*"',
        rf'\g<1>"{stub_url}"\g<2>"{_STUB_MODEL}"',
        text,
    )
    _check(swapped == 1, "could not rewrite [generator] in default_config_toml()")
    key_line = 'key = "~/.config/chaos-to-model/signing-key.pem"'
    _check(key_line in text, "could not find default [signing].key line")
    text = text.replace(key_line, f'key = "{key_path}"', 1)
    (ws_root / "c2m.toml").write_text(text, encoding="utf-8")


def _check_messy_folder_and_piped_cli(tmp: Path, c2m_bin: Path) -> None:
    messy_dir = tmp / "messy_downloads"
    _build_messy_folder(messy_dir)
    ws_root = tmp / "smoke_ws"
    key_path = tmp / "keys" / "signing-key.pem"

    with _openai_stub([_STUB_MODEL]) as stub_url:
        _configure_smoke_workspace(ws_root, stub_url, key_path)
        env = {
            **os.environ,
            "TERM": "xterm-256color",
            "C2M_DECK": "plain",
            "C2M_OPENING": "off",
        }
        env.pop("CI", None)
        base_cmd = [str(c2m_bin)]
        if sys.platform != "darwin":
            base_cmd.append("--no-sandbox")

        made = _run_cmd([*base_cmd, "make", str(messy_dir)], cwd=ws_root, env=env, timeout=240.0)
        _check(made.returncode == 0, f"messy-folder c2m make failed ({made.returncode}):\n{made.stderr}")
        _check("verified" in made.stdout, f"expected verified summary in stdout:\n{made.stdout}")

        exports = sorted((ws_root / "exports" / "quick").iterdir())
        _check(len(exports) == 1, f"expected 1 quick export, found {exports}")
        export_dir = exports[0]

        _check(
            not (export_dir / "assets").exists(),
            f"default text-only export must not create assets/: {export_dir / 'assets'}",
        )
        jsonl_files = sorted(export_dir.rglob("*.jsonl"))
        _check(bool(jsonl_files), f"expected exported JSONL files under {export_dir}")
        for jsonl_path in jsonl_files:
            table = paj.read_json(jsonl_path)
            _check(table.num_rows > 0, f"exported JSONL has 0 rows: {jsonl_path}")

        status = _run_cmd([*base_cmd, "status"], cwd=ws_root, env=env)
        _check(status.returncode == 0, f"c2m status failed: {status.stderr}")

        searched = _run_cmd([*base_cmd, "search", "microgrid", "-k", "3"], cwd=ws_root, env=env)
        _check(searched.returncode == 0, f"c2m search failed: {searched.stderr}")
        _check("solar_report.pdf" in searched.stdout, f"expected PDF hit in search:\n{searched.stdout}")

        queried = _run_cmd([*base_cmd, "sql", "select count(*) from current_documents"], cwd=ws_root, env=env)
        _check(queried.returncode == 0, f"c2m sql failed: {queried.stderr}")

        pub_key = public_key_path(key_path)
        verified = _run_cmd(
            [str(c2m_bin), "verify", str(export_dir), "--public-key", str(pub_key), "--plain"],
            cwd=Path("/tmp"),  # noqa: S108
            env=env,
        )
        _check(
            verified.returncode == 0 and "verified " in verified.stdout,
            f"standalone c2m verify from /tmp failed ({verified.returncode}): "
            f"{verified.stdout} {verified.stderr}",
        )
        print(
            f"[PASS] 3/5 Messy-folder c2m make, Arrow JSONL ({len(jsonl_files)} files), "
            "no text-only assets/, status/search/sql, and standalone /tmp verify"
        )

        # 4. Piped `c2m make | cat` (on 140x40 PTY stderr/stdin, piped stdout, NO --no-show)
        tty_env = {**os.environ, "TERM": "xterm-256color", "C2M_DECK": "cassette", "C2M_OPENING": "off"}
        tty_env.pop("CI", None)
        rc, piped_out, _pty_err, _elapsed = _run_in_pty(
            [*base_cmd, "make", str(messy_dir)],
            cwd=ws_root,
            env=tty_env,
            pipe_stdout=True,
            timeout=30.0,
        )
        _check(rc == 0, f"piped c2m make exited {rc}: {piped_out}")
        _check("verified" in piped_out, f"piped c2m make missing summary on stdout: {piped_out}")

        show_pipe = _run_cmd([str(c2m_bin), "show", "-i"], cwd=ws_root, env=tty_env)
        _check(show_pipe.returncode == 0, f"piped c2m show -i failed: {show_pipe.stderr}")
        _check(
            "╭─" not in show_pipe.stdout and "LIVE DECK" not in show_pipe.stdout,
            f"piped c2m show -i emitted Signal Deck box art:\n{show_pipe.stdout[:300]}",
        )

        plain_tty_env = {**tty_env, "C2M_DECK": "plain"}
        rc_plain, _, show_plain_pty, _ = _run_in_pty(
            [str(c2m_bin), "show", "-i"], cwd=ws_root, env=plain_tty_env, timeout=15.0
        )
        _check(rc_plain == 0, f"C2M_DECK=plain c2m show -i exited {rc_plain}: {show_plain_pty}")
        _check(
            "╭─" not in show_plain_pty and "LIVE DECK" not in show_plain_pty,
            f"C2M_DECK=plain c2m show -i emitted Signal Deck box art:\n{show_plain_pty[:300]}",
        )
        print("[PASS] 4/5 Piped c2m make | cat (no hang) and piped/plain c2m show -i (zero box art)")


def _check_serve_sh_dry_runs(tmp: Path) -> None:
    fake_bin = tmp / "fake_bin"
    fake_bin.mkdir()
    uv_log = tmp / "uv_calls.log"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{uv_log}"\nexit 0\n',
        encoding="utf-8",
    )
    fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IXUSR)

    serve_sh = _REPO_ROOT / "sidecar" / "serve.sh"
    base_env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}
    for key in (
        "C2M_SIDECAR_BACKEND",
        "C2M_TEACHER_MODEL",
        "C2M_JUDGE_MODEL",
        "C2M_SIDECAR_SYNCED",
    ):
        base_env.pop(key, None)

    bogus = _run_cmd(["/bin/bash", str(serve_sh), "bogus"], cwd=tmp, env=base_env)
    _check(bogus.returncode == _EXIT_USAGE, f"serve.sh bogus expected exit 2, got {bogus.returncode}")
    _check(
        not uv_log.exists() or not uv_log.read_text(encoding="utf-8").strip(),
        "serve.sh bogus invoked uv sync before validating role argument",
    )

    mac_cfg = WorkspaceConfig()
    linux_ws = tmp / "serve_linux_ws"
    linux_ws.mkdir()
    (linux_ws / "c2m.toml").write_text(default_config_toml(), encoding="utf-8")
    shutil.copy2(_REPO_ROOT / "sidecar" / "c2m.linux.toml", linux_ws / "c2m.linux.toml")
    linux_cfg = load_config(linux_ws / "c2m.toml", platform="linux")

    cases = (
        ("mlx", "teacher", mac_cfg.generator.model),
        ("mlx", "judge", mac_cfg.judge.model),
        ("vllm", "teacher", linux_cfg.generator.model),
        ("vllm", "judge", linux_cfg.judge.model),
    )
    for backend, role, expected_model in cases:
        uv_log.unlink(missing_ok=True)
        res = _run_cmd(
            ["/bin/bash", str(serve_sh), role],
            cwd=tmp,
            env={**base_env, "C2M_SIDECAR_BACKEND": backend},
        )
        _check(res.returncode == 0, f"serve.sh ({backend} {role}) exited {res.returncode}: {res.stderr}")
        logged = uv_log.read_text(encoding="utf-8")
        _check(
            expected_model in logged,
            f"serve.sh ({backend} {role}) expected {expected_model!r} in uv calls:\n{logged}",
        )
    print("[PASS] 5/5 sidecar/serve.sh dry-runs (arg validation, Mac MLX & Linux vLLM teacher/judge)")


def main() -> int:
    c2m_bin = _c2m_bin()
    with tempfile.TemporaryDirectory(prefix="c2m-first-run-") as raw_tmp:
        tmp = Path(raw_tmp)
        _check_linux_config_and_doctor(tmp)
        _check_preflight_and_lazy_keygen(tmp, c2m_bin)
        _check_messy_folder_and_piped_cli(tmp, c2m_bin)
        _check_serve_sh_dry_runs(tmp)
    print("ALL 5 FIRST-TIME-USER SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
