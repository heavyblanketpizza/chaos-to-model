import ctypes
import os
import signal
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import ClassVar

from chaos_to_model.core.digest import Digest
from chaos_to_model.core.errors import ErrorCode, UnitError, UnitInterruptedError
from chaos_to_model.core.model import Frozen
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from tests import factories


class FakeConfig(Frozen):
    variant: int = 0


class _PagesStage:
    version: ClassVar[int] = 1
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("python",)
    owns: ClassVar[tuple[str, ...]] = ("pages",)
    units: int

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        del ctx
        for index in range(self.units):
            yield Unit(key=f"unit-{index}", inputs={"index": index})

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        del ctx
        page_no = int(unit.key.removeprefix("unit-")) + 1
        return Output(
            rows={"pages": [factories.page_row(page_no=page_no, producer=key)]},
            heads=[HeadUpdate(entity="pages", key=unit.key, producer=key)],
            pages=1,
            label="fake",
        )


class CountingStage(_PagesStage):
    name: ClassVar[str] = "counting"

    def __init__(
        self, units: int, log: Path, config: FakeConfig | None = None, executor: ExecutorSpec | None = None
    ) -> None:
        self.units = units
        self.log = log
        self.config = config or FakeConfig()
        self.executor = executor or ExecutorSpec()

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        with self.log.open("a") as stream:
            stream.write(f"{unit.key}\n")
        return super().run(unit, key, ctx)


def executed(log: Path) -> list[str]:
    return log.read_text().splitlines() if log.exists() else []


class _TransientError(UnitError):
    code = ErrorCode.MODEL_UNAVAILABLE


class _PermanentError(UnitError):
    code = ErrorCode.PARSE_ERROR


class FlakyStage(CountingStage):
    name: ClassVar[str] = "flaky"

    def __init__(self, units: int, log: Path, failing: set[int], kind: str) -> None:
        super().__init__(units, log)
        self.failing = failing
        self.kind = kind

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        index = int(unit.key.removeprefix("unit-"))
        if index in self.failing:
            with self.log.open("a") as stream:
                stream.write(f"{unit.key}\n")
            if self.kind == "transient":
                raise _TransientError("server down")
            if self.kind == "permanent":
                raise _PermanentError("bad document")
            raise RuntimeError("unexpected bug")
        return super().run(unit, key, ctx)


class MixedFailureStage(CountingStage):
    name: ClassVar[str] = "mixed"

    def __init__(self, units: int, log: Path, failures: Mapping[int, str]) -> None:
        super().__init__(units, log)
        self.failures = dict(failures)

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        kind = self.failures.get(int(unit.key.removeprefix("unit-")))
        if kind == "interrupted":
            raise UnitInterruptedError("stopped mid-conversation")
        return super().run(unit, key, ctx)


class InterruptingStage(CountingStage):
    name: ClassVar[str] = "interrupting"

    def __init__(self, units: int, log: Path, at: int) -> None:
        super().__init__(units, log)
        self.at = at

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        output = super().run(unit, key, ctx)
        if unit.key == f"unit-{self.at}":
            os.kill(os.getpid(), signal.SIGINT)
        return output


class StoppingProbeStage(CountingStage):
    name: ClassVar[str] = "stopping-probe"

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        with self.log.open("a") as stream:
            stream.write(f"before={ctx.stopping()}\n")
        os.kill(os.getpid(), signal.SIGINT)
        deadline = time.monotonic() + 5
        while not ctx.stopping() and time.monotonic() < deadline:
            time.sleep(0.01)
        with self.log.open("a") as stream:
            stream.write(f"after={ctx.stopping()}\n")
        return super().run(unit, key, ctx)


class SecondStage(CountingStage):
    name: ClassVar[str] = "second"


class DoubleInterruptStage(CountingStage):
    name: ClassVar[str] = "double-interrupt"

    def __init__(self, units: int, log: Path, at: int) -> None:
        super().__init__(units, log)
        self.at = at

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        if unit.key == f"unit-{self.at}":
            os.kill(os.getpid(), signal.SIGINT)
            os.kill(os.getpid(), signal.SIGINT)
        return super().run(unit, key, ctx)


class SlowInterruptingStage(CountingStage):
    name: ClassVar[str] = "slow-interrupting"

    def __init__(self, units: int, log: Path, executor: ExecutorSpec, seconds: float = 0.3) -> None:
        super().__init__(units, log, executor=executor)
        self.seconds = seconds

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        if unit.key == "unit-0":
            time.sleep(self.seconds / 3)
            os.kill(os.getpid(), signal.SIGINT)
        else:
            time.sleep(self.seconds)
        return super().run(unit, key, ctx)


class AbortedWhileBusyStage(CountingStage):
    name: ClassVar[str] = "aborted-while-busy"

    def __init__(self, units: int, log: Path, release: threading.Event, held_s: float) -> None:
        super().__init__(units, log, executor=ExecutorSpec(kind="threads", workers=2))
        self.release = release
        self.held_s = held_s
        self.busy = threading.Event()

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        with self.log.open("a") as stream:
            stream.write(f"start {unit.key}\n")
        if unit.key == "unit-0":
            self.busy.wait(5)
            os.kill(os.getpid(), signal.SIGINT)
            deadline = time.monotonic() + 5
            while not ctx.stopping() and time.monotonic() < deadline:
                time.sleep(0.01)
            os.kill(os.getpid(), signal.SIGINT)
        else:
            self.busy.set()
            self.release.wait(self.held_s)
        return super().run(unit, key, ctx)


class SandboxedStage(_PagesStage):
    name: ClassVar[str] = "sandboxed"

    def __init__(self, units: int, workers: int = 1) -> None:
        self.units = units
        self.config = FakeConfig()
        self.executor = ExecutorSpec(kind="sandbox", workers=workers)


class CrashingStage(SandboxedStage):
    name: ClassVar[str] = "crashing"

    def __init__(self, units: int, at: int, workers: int = 1) -> None:
        super().__init__(units, workers)
        self.at = at

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        if unit.key == f"unit-{self.at}":
            ctypes.string_at(0)
        return super().run(unit, key, ctx)


class HangingStage(SandboxedStage):
    name: ClassVar[str] = "hanging"

    def __init__(self, units: int, at: int, seconds: float = 60.0) -> None:
        super().__init__(units)
        self.at = at
        self.seconds = seconds

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        if unit.key == f"unit-{self.at}":
            time.sleep(self.seconds)
        return super().run(unit, key, ctx)


class RaisingStage(SandboxedStage):
    name: ClassVar[str] = "raising"

    def __init__(self, units: int, kinds: dict[int, str]) -> None:
        super().__init__(units)
        self.kinds = kinds

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        kind = self.kinds.get(int(unit.key.removeprefix("unit-")))
        if kind == "permanent":
            raise _PermanentError("bad document")
        if kind is not None:
            raise RuntimeError("unexpected bug")
        return super().run(unit, key, ctx)


class ForgingStage(SandboxedStage):
    name: ClassVar[str] = "forging"

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        del ctx
        if unit.key == "unit-0":
            return Output(rows={"rights": [factories.rights_row()]})
        if unit.key == "unit-1":
            return Output(heads=[HeadUpdate(entity="pages", key="unit-0", producer=key)])
        return Output(rows={"sensitivity": [factories.sensitivity_row()]})
