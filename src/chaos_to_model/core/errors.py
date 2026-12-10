from enum import StrEnum
from typing import ClassVar


class ErrorCode(StrEnum):
    SOURCE_VANISHED = "source_vanished"
    PARSE_ERROR = "parse_error"
    INVALID_OUTPUT = "invalid_output"
    MODEL_UNAVAILABLE = "model_unavailable"
    TIMEOUT = "timeout"
    CRASHED = "crashed"
    HUNG = "hung"
    INTERRUPTED = "interrupted"
    INTERNAL = "internal"

    @property
    def transient(self) -> bool:
        return self in {ErrorCode.MODEL_UNAVAILABLE, ErrorCode.TIMEOUT, ErrorCode.INTERRUPTED}


class UnitError(Exception):
    code: ClassVar[ErrorCode] = ErrorCode.INTERNAL


class SourceVanishedError(UnitError):
    code = ErrorCode.SOURCE_VANISHED


class ParseError(UnitError):
    code = ErrorCode.PARSE_ERROR


class InvalidOutputError(UnitError):
    code = ErrorCode.INVALID_OUTPUT


class ModelUnavailableError(UnitError):
    code = ErrorCode.MODEL_UNAVAILABLE


class UnitTimeoutError(UnitError):
    code = ErrorCode.TIMEOUT


class WorkerCrashedError(UnitError):
    code = ErrorCode.CRASHED


class UnitHungError(UnitError):
    code = ErrorCode.HUNG


class UnitInterruptedError(UnitError):
    code = ErrorCode.INTERRUPTED


def unit_error(code: ErrorCode, message: str) -> UnitError:
    for cls in UnitError.__subclasses__():
        if cls.code is code:
            return cls(message)
    return UnitError(message)


class ConfigError(Exception): ...


class WorkspaceError(Exception): ...


class WorkspaceLockedError(WorkspaceError): ...


class IntegrityError(Exception): ...
