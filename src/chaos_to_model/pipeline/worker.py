import os
import sys
import threading
import time
from collections.abc import Callable
from multiprocessing.connection import Connection


def main(
    directories: list[str],
    *,
    spawn_watchdog: bool = True,
    serve_fn: Callable[[Connection, Connection], None] | None = None,
    dup: Callable[[int], int] = os.dup,
    dup2: Callable[[int, int], int] = os.dup2,
) -> None:
    if spawn_watchdog:
        threading.Thread(target=exit_when_orphaned, args=(os.getppid(),), daemon=True).start()
    sys.path[:0] = directories
    if serve_fn is None:
        from chaos_to_model.pipeline.protocol import serve  # noqa: PLC0415

        serve_fn = serve

    requests = Connection(dup(0), writable=False)
    replies = Connection(dup(1), readable=False)
    dup2(2, 1)
    serve_fn(requests, replies)


def exit_when_orphaned(
    parent: int,
    *,
    getppid: Callable[[], int] = os.getppid,
    sleep: Callable[[float], None] = time.sleep,
    exit_fn: Callable[[int], object] = os._exit,
) -> None:
    while getppid() == parent:
        sleep(1.0)
    exit_fn(1)


if __name__ == "__main__":
    main(sys.argv[1:])
