import errno
import socket
from collections.abc import Callable
from pathlib import Path

from pydantic import TypeAdapter

from chaos_to_model.adapters.docling import mps_available
from chaos_to_model.adapters.ocr import read_drawn
from chaos_to_model.core.model import Frozen
from chaos_to_model.pipeline.sandbox import Sandbox

_WORD = "SANDBOX"
_UNROUTED = ("192.0.2.1", 9)
_DENIED = errno.errorcode[errno.EPERM]


class Observations(Frozen):
    read_text: tuple[str, ...]
    gpu: bool
    connect: str
    list_home: str
    write_home: str


_OBSERVATIONS = TypeAdapter(Observations)


def observe() -> Observations:
    home = Path.home()
    return Observations(
        read_text=read_drawn(_WORD),
        gpu=mps_available(),
        connect=_attempt(lambda: socket.create_connection(_UNROUTED, timeout=1.0).close()),
        list_home=_attempt(lambda: list(home.iterdir())),
        write_home=_attempt(lambda: _touch(home / ".c2m-sandbox-probe")),
    )


def sandbox_check(sandbox: Sandbox) -> tuple[bool, str]:
    if not sandbox.config.enabled:
        return False, "disabled: documents are parsed unconfined"
    seen = sandbox.call(observe, decode=_OBSERVATIONS.validate_python)
    problems = [
        problem
        for failed, problem in (
            (not any(_WORD in text for text in seen.read_text), f"Apple Vision read {list(seen.read_text)}"),
            (not seen.gpu, "no Metal GPU"),
            (seen.connect != _DENIED, f"a connection out was {seen.connect}, not denied"),
            (seen.list_home != _DENIED, f"listing the home folder was {seen.list_home}, not denied"),
            (seen.write_home != _DENIED, f"writing in the home folder was {seen.write_home}, not denied"),
        )
        if failed
    ]
    if problems:
        return False, "; ".join(problems)
    return (
        True,
        "workers read with Apple Vision and the GPU; the network, the home folder and writes are denied",
    )


def _attempt(action: Callable[[], object]) -> str:
    try:
        action()
    except OSError as error:
        return errno.errorcode.get(error.errno or 0, type(error).__name__)
    except Exception as error:  # noqa: BLE001
        return type(error).__name__
    return "ok"


def _touch(path: Path) -> None:
    path.write_text("")
    path.unlink()
