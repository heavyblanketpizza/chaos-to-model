from __future__ import annotations

import argparse
import http.client
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

if TYPE_CHECKING:
    from paddleocr import PaddleOCRVL

_WARM_UP_TEXT = ("데이터 합성 파이프라인", "Warm-up page 2026")
_MISSED_INK = 0.5
_RETRY_THRESHOLD = 0.15
_INK_DELTA = 48
_NEIGHBOURHOOD = 11
_SCALE = 4
_FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
_BACKENDS = ("mlx-vlm-server", "vllm-server")
_TASKS = ("chart", "table", "ocr", "seal", "formula", "spotting")


class _Server(ThreadingHTTPServer):
    def server_bind(self) -> None:
        TCPServer.server_bind(self)
        self.server_name = str(self.server_address[0])
        self.server_port = self.server_address[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="PaddleOCR-VL's page reader over HTTP: the layout-and-region pipeline the model was trained for.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8000/")
    parser.add_argument("--model", default="PaddlePaddle/PaddleOCR-VL-1.8")
    parser.add_argument(
        "--pipeline-version",
        default="",
        help="PaddleOCR-VL pipeline version (auto-detected from --model, e.g. v1.8 or v1.6)",
    )
    parser.add_argument("--vlm-timeout", type=float, default=900.0, help="seconds to wait for the model server")
    parser.add_argument(
        "--vlm-pid",
        type=int,
        default=None,
        help="PID of the model server process to watch while waiting for readiness",
    )
    parser.add_argument("--concurrency", type=int, default=1, help="a page's regions read at once")
    parser.add_argument(
        "--backend",
        choices=_BACKENDS,
        default="mlx-vlm-server" if sys.platform == "darwin" else "vllm-server",
        help="the server at --vlm-url: mlx-vlm-server (the default on macOS) or vllm-server (elsewhere)",
    )
    args = parser.parse_args()

    _wait_for(args.vlm_url, args.model, args.vlm_timeout, vlm_pid=args.vlm_pid)
    from paddleocr import PaddleOCRVL  # noqa: PLC0415

    api_url = args.vlm_url if args.backend == "mlx-vlm-server" else f"{args.vlm_url.rstrip('/')}/v1"
    version = args.pipeline_version or _pipeline_version(args.model)
    extra: dict[str, Any] = {"use_layout_deform": True} if _has_layout_deform(version) else {}
    pipeline = PaddleOCRVL(
        pipeline_version=version,
        vl_rec_backend=args.backend,
        vl_rec_server_url=api_url,
        vl_rec_api_model_name=args.model,
        vl_rec_max_concurrency=args.concurrency,
        **extra,
    )
    _read(pipeline, _warm_up_page())
    slots = threading.BoundedSemaphore(max(1, args.concurrency))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *values: object) -> None:  # noqa: A002
            del format, values

        def _reply(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") != "/v1/models":
                self._reply(404, {"error": f"no such path: {self.path}"})
                return
            self._reply(200, {"object": "list", "data": [{"id": args.model, "object": "model"}]})

        def do_POST(self) -> None:
            url = urlsplit(self.path)
            path = url.path.rstrip("/")
            task = parse_qs(url.query).get("task", [""])[0]
            if path not in {"/v1/pages", "/v1/regions"}:
                self._reply(404, {"error": f"no such path: {self.path}"})
                return
            if path == "/v1/regions" and task not in _TASKS:
                self._reply(400, {"error": f"task must be one of {list(_TASKS)}, got {task!r}"})
                return
            data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            try:
                image = Image.open(io.BytesIO(data)).convert("RGB")
            except OSError as error:
                self._reply(400, {"error": f"not an image: {error}"})
                return
            started = time.monotonic()
            try:
                with slots:
                    if path == "/v1/regions":
                        reply: dict[str, Any] = {"task": task, "content": _read_region(pipeline, image, task)}
                    else:
                        result, layout = _read_page(pipeline, image)
                        reply = {"res": result, "layout": layout}
            except (RuntimeError, OSError, ValueError, LookupError, TypeError) as error:
                traceback.print_exc(file=sys.stderr)
                self._reply(500, {"error": f"{type(error).__name__}: {error}"})
                return
            self._reply(200, {**reply, "seconds": round(time.monotonic() - started, 3)})

    print(f"page reader: {args.model} via {args.vlm_url}, at http://{args.host}:{args.port}/v1", flush=True)
    _Server((args.host, args.port), Handler).serve_forever()


def _read_page(pipeline: PaddleOCRVL, image: Image.Image) -> tuple[dict[str, Any], dict[str, Any]]:
    result = _read(pipeline, image)
    missed = _missed_ink(image, result)
    layout: dict[str, Any] = {"missed_ink": round(missed, 4), "threshold": None, "first_missed_ink": None}
    if missed > _MISSED_INK:
        retry = _read(pipeline, image, layout_threshold=_RETRY_THRESHOLD)
        retry_missed = _missed_ink(image, retry)
        if retry_missed < missed:
            layout = {"missed_ink": round(retry_missed, 4), "threshold": _RETRY_THRESHOLD, "first_missed_ink": round(missed, 4)}
            result = retry
    return result, layout


def _read_region(pipeline: PaddleOCRVL, image: Image.Image, task: str) -> str:
    blocks = _read(pipeline, image, use_layout_detection=False, prompt_label=task).get("parsing_res_list", [])
    return str(blocks[0].get("block_content") or "") if blocks else ""


def _read(pipeline: PaddleOCRVL, image: Image.Image, **options: Any) -> dict[str, Any]:
    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
    [result] = list(pipeline.predict(bgr, **options))
    return result.json["res"]


def _missed_ink(image: Image.Image, result: dict[str, Any]) -> float:
    shrunk = image.convert("L").reduce(_SCALE)
    grey = np.asarray(shrunk, dtype=np.int16)
    local = np.asarray(shrunk.filter(ImageFilter.MedianFilter(_NEIGHBOURHOOD)), dtype=np.int16)
    ink = np.abs(grey - local) > _INK_DELTA
    total = int(ink.sum())
    if total < grey.size // 1000:
        return 0.0
    covered = np.zeros_like(ink)
    for block in result.get("parsing_res_list", []):
        left, top, right, bottom = (int(value) // _SCALE for value in block["block_bbox"])
        covered[max(top, 0) : bottom + 1, max(left, 0) : right + 1] = True
    return int((ink & ~covered).sum()) / total


def _is_zombie(pid: int) -> bool:
    if sys.platform == "linux":
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return True
        fields = stat.rpartition(")")[2].split()
        return not fields or fields[0] == "Z"
    try:
        shown = subprocess.run(  # noqa: S603
            ("/bin/ps", "-o", "stat=", "-p", str(pid)),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    state = shown.stdout.strip()
    return not state or state.startswith("Z")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return not _is_zombie(pid)


def _wait_for(url: str, model: str, timeout_s: float, *, vlm_pid: int | None = None) -> None:
    parsed = urlsplit(url.rstrip("/"))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise SystemExit(f"unsupported --vlm-url {url!r}: expected http:// or https:// URL")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    models_path = f"{parsed.path}/v1/models"
    deadline = time.monotonic() + timeout_s
    while True:
        if vlm_pid is not None and not _pid_alive(vlm_pid):
            raise SystemExit(f"the model server (pid {vlm_pid}) exited before answering at {url}")
        try:
            conn = conn_cls(parsed.hostname, parsed.port, timeout=5)
            try:
                conn.request("GET", models_path)
                response = conn.getresponse()
                body = response.read()
            finally:
                conn.close()
            if response.status == 200 and any(
                entry.get("id") == model for entry in json.loads(body).get("data", [])
            ):
                return
        except (OSError, http.client.HTTPException, ValueError):
            pass
        if vlm_pid is not None and not _pid_alive(vlm_pid):
            raise SystemExit(f"the model server (pid {vlm_pid}) exited before answering at {url}")
        if time.monotonic() > deadline:
            raise SystemExit(f"the model server at {url} did not list {model} within {timeout_s:g} s")
        time.sleep(0.5)


def _warm_up_page() -> Image.Image:
    page = Image.new("RGB", (1240, 400), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(_FONT, 48) if Path(_FONT).is_file() else ImageFont.load_default(48)
    for index, line in enumerate(_WARM_UP_TEXT):
        draw.text((80, 80 + 120 * index), line, fill="black", font=font)
    return page


def _pipeline_version(model: str) -> str:
    lower = model.lower()
    for candidate in ("1.8", "1.6", "1.5"):
        if candidate in lower:
            return f"v{candidate}"
    return "v1.8"


def _has_layout_deform(version: str) -> bool:
    parts = version.lstrip("v").split(".")
    try:
        return tuple(int(part) for part in parts[:2]) >= (1, 8)
    except ValueError:
        return False


if __name__ == "__main__":
    main()
