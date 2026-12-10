import signal
import socket
import subprocess
import sys
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

RELAY = Path(__file__).with_name("relay.py")
_ANOTHER_C2M = """
import sys
import time
from pathlib import Path

from chaos_to_model.adapters.serving import served
from chaos_to_model.config import ReaderConfig

root, name, base_url, model, *serve = sys.argv[1:]
config = ReaderConfig(base_url=base_url, model=model, prompt="OCR:", license="MIT", serve=tuple(serve))
with served({name: config}, Path(root)):
    print("serving", flush=True)
    time.sleep(600)
"""


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def gone(port: int, within_s: float = 5.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        with socket.socket() as client:
            if client.connect_ex(("127.0.0.1", port)) != 0:
                return True
        time.sleep(0.05)
    return False


@contextmanager
def handled(signum: int, handler: signal.Handlers) -> Generator[None]:
    previous = signal.signal(signum, handler)
    try:
        yield
    finally:
        signal.signal(signum, previous)


def relay(port: int, upstream: str, *watched: int) -> tuple[str, ...]:
    return (sys.executable, str(RELAY), str(port), upstream.removesuffix("/v1"), *map(str, watched))


@contextmanager
def another_c2m(
    root: Path, name: str, base_url: str, model: str, serve: Sequence[str]
) -> Generator[subprocess.Popen[str]]:
    command = (sys.executable, "-c", _ANOTHER_C2M, str(root), name, base_url, model, *serve)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout is not None
        assert process.stdout.readline() == "serving\n", f"the other c2m ended with {process.wait()}"
        yield process
    finally:
        process.kill()
        process.wait()
        if process.stdout is not None:
            process.stdout.close()


def left_behind(root: Path, name: str, base_url: str, model: str, serve: Sequence[str]) -> None:
    with another_c2m(root, name, base_url, model, serve) as earlier:
        earlier.send_signal(signal.SIGKILL)
        earlier.wait()
