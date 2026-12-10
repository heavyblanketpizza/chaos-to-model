import traceback
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from multiprocessing.connection import Connection
from typing import Annotated, Literal

from pydantic import Field, JsonValue, TypeAdapter

from chaos_to_model.core.errors import ErrorCode, UnitError
from chaos_to_model.core.model import Frozen

_MAX_MESSAGE = 10_000
_MAX_TRACEBACK = 100_000
READY = b"ready"


@dataclass(frozen=True, slots=True)
class Job:
    fn: Callable[..., object]
    args: tuple[object, ...]


class Reply(Frozen):
    status: Literal["ok", "unit_error", "error"]
    value: JsonValue = None
    code: ErrorCode | None = None
    message: Annotated[str, Field(max_length=_MAX_MESSAGE)] = ""
    traceback: Annotated[str, Field(max_length=_MAX_TRACEBACK)] = ""


class WorkerError(Exception):
    def __init__(self, message: str, traceback: str) -> None:
        super().__init__(message)
        self.traceback = traceback


def perform(job: Job) -> bytes:
    try:
        value = job.fn(*job.args)
    except UnitError as error:
        message = str(error)[:_MAX_MESSAGE]
        return Reply(status="unit_error", code=error.code, message=message).model_dump_json().encode()
    except Exception as error:  # noqa: BLE001
        message = f"{type(error).__name__}: {error}"[:_MAX_MESSAGE]
        text = traceback.format_exc()[-_MAX_TRACEBACK:]
        return Reply(status="error", message=message, traceback=text).model_dump_json().encode()
    return b'{"status":"ok","value":' + _adapter(type(value)).dump_json(value, serialize_as_any=True) + b"}"


@cache
def _adapter(kind: type) -> TypeAdapter[object]:
    return TypeAdapter(kind)


def serve(requests: Connection, replies: Connection) -> None:
    replies.send_bytes(READY)
    while True:
        try:
            job = requests.recv()
        except EOFError:
            return
        if not isinstance(job, Job):
            raise TypeError(f"expected a Job, got {type(job).__name__}")
        replies.send_bytes(perform(job))
