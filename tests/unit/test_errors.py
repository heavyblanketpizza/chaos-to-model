import pytest

from chaos_to_model.core.errors import (
    ErrorCode,
    InvalidOutputError,
    ModelUnavailableError,
    ParseError,
    SourceVanishedError,
    UnitError,
    UnitHungError,
    UnitInterruptedError,
    UnitTimeoutError,
    WorkerCrashedError,
    unit_error,
)


def test_transient_codes() -> None:
    transient = {code for code in ErrorCode if code.transient}
    assert transient == {ErrorCode.MODEL_UNAVAILABLE, ErrorCode.TIMEOUT, ErrorCode.INTERRUPTED}


@pytest.mark.parametrize(
    "cls",
    [
        SourceVanishedError,
        ParseError,
        InvalidOutputError,
        ModelUnavailableError,
        UnitTimeoutError,
        WorkerCrashedError,
        UnitHungError,
        UnitInterruptedError,
    ],
)
def test_unit_error_by_code_round_trips_every_class(cls: type[UnitError]) -> None:
    raised = unit_error(cls.code, "again")
    assert type(raised) is cls
    assert str(raised) == "again"


def test_unit_error_without_a_class_for_its_code_is_the_base() -> None:
    assert type(unit_error(ErrorCode.INTERNAL, "plain")) is UnitError
