import contextlib
import fcntl
import os
from collections.abc import Generator
from pathlib import Path

from chaos_to_model.core.errors import WorkspaceLockedError


@contextlib.contextmanager
def workspace_lock(root: Path) -> Generator[None]:
    descriptor = os.open(root / ".c2m.lock", os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise WorkspaceLockedError(f"workspace {root} is locked by another c2m process") from None
        os.ftruncate(descriptor, 0)
        os.write(descriptor, f"{os.getpid()}\n".encode())
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)
