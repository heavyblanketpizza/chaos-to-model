import os
import sys
import threading
import time
from multiprocessing.connection import Connection


def main(directories: list[str]) -> None:  # pragma: no cover
    threading.Thread(target=_exit_when_orphaned, args=(os.getppid(),), daemon=True).start()
    sys.path[:0] = directories
    from chaos_to_model.pipeline.protocol import serve  # noqa: PLC0415

    requests = Connection(os.dup(0), writable=False)
    replies = Connection(os.dup(1), readable=False)
    os.dup2(2, 1)
    serve(requests, replies)


def _exit_when_orphaned(parent: int) -> None:  # pragma: no cover
    while os.getppid() == parent:
        time.sleep(1.0)
    os._exit(1)


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1:])
