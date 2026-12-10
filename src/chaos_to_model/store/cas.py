import contextlib
import ctypes
import ctypes.util
import errno
import fcntl
import hashlib
import os
import re
import shutil
import stat
import sys
import uuid
from collections.abc import Generator
from pathlib import Path

from chaos_to_model.core.digest import Digest, is_digest, sha256_file
from chaos_to_model.core.errors import SourceVanishedError

_READ_ONLY = 0o444
_STAGED = re.compile(r"\..+\.c2m-[0-9a-f]{32}\.tmp", re.DOTALL)
_NAME_ROOM = 255 - len("..c2m-.tmp") - 32


class ObjectStore:
    def __init__(self, root: Path) -> None:
        self._objects = root / "objects" / "sha256"

    def path_of(self, digest: str) -> Path:
        if not is_digest(digest):
            raise ValueError(f"not a lowercase hex SHA-256: {digest!r}")
        return self._objects / digest[:2] / digest[2:4] / digest

    def exists(self, digest: str) -> bool:
        return self.path_of(digest).is_file()

    def put(self, src: Path, expected: str | None = None) -> Digest:
        try:
            digest = Digest(expected) if expected is not None else sha256_file(src)
        except FileNotFoundError as error:
            raise SourceVanishedError(f"{src} disappeared before it could be read") from error
        final = self.path_of(digest)
        if final.is_file():
            return digest
        final.parent.mkdir(parents=True, exist_ok=True)
        staging = final.parent / f".{digest}.{uuid.uuid4().hex}.tmp"
        try:
            _place(src, staging)
            if sha256_file(staging) != digest:
                raise SourceVanishedError(f"{src} changed while it was being stored")
            staging.chmod(_READ_ONLY)
            with contextlib.suppress(FileExistsError):
                os.link(staging, final)
        finally:
            staging.unlink(missing_ok=True)
        return digest

    def put_bytes(self, data: bytes, expected: str | None = None) -> Digest:
        digest = Digest(hashlib.sha256(data).hexdigest())
        if expected is not None and expected != digest:
            raise ValueError(f"the bytes hash to {digest}, not {expected!r}")
        final = self.path_of(digest)
        if final.is_file():
            return digest
        final.parent.mkdir(parents=True, exist_ok=True)
        staging = final.parent / f".{digest}.{uuid.uuid4().hex}.tmp"
        try:
            with staging.open("xb") as file:
                file.write(data)
            staging.chmod(_READ_ONLY)
            with contextlib.suppress(FileExistsError):
                os.link(staging, final)
        finally:
            staging.unlink(missing_ok=True)
        return digest

    def read_bytes(self, digest: str) -> bytes:
        return self.path_of(digest).read_bytes()

    def delete(self, digest: str) -> bool:
        path = self.path_of(digest)
        if not path.is_file():
            return False
        path.chmod(0o644)
        path.unlink()
        return True


def _place(src: Path, dst: Path) -> None:
    try:
        clonefile(src, dst)
    except OSError:
        try:
            shutil.copyfile(src, dst)
        except FileNotFoundError as error:
            raise SourceVanishedError(f"{src} disappeared while it was being stored") from error


def clonefile(src: Path, dst: Path) -> None:
    if sys.platform == "linux":
        _reflink(src, dst)
        return
    if sys.platform != "darwin":
        raise OSError(errno.ENOTSUP, "clonefile requires macOS or Linux")
    _raise_if_failed(_LIBC.clonefile(os.fsencode(src), os.fsencode(dst), 0), src)


def staging_path(path: Path) -> Path:
    return path.with_name(f".{_cut(path.name)}.c2m-{uuid.uuid4().hex}.tmp")


def _cut(name: str) -> str:
    kept = name[:_NAME_ROOM]
    if sys.platform == "linux":
        while len(os.fsencode(kept)) > _NAME_ROOM:
            kept = kept[:-1]
    return kept


def is_staging(name: str) -> bool:
    return _STAGED.fullmatch(name) is not None


def copy_with_attributes(src: Path, dst: Path) -> None:
    if sys.platform == "linux":
        _copy_linux(src, dst)
        return
    if sys.platform != "darwin":
        raise OSError(errno.ENOTSUP, "copyfile requires macOS or Linux")
    _raise_if_failed(
        _LIBC.copyfile(os.fsencode(src), os.fsencode(dst), None, _COPYFILE_ALL | _COPYFILE_CLONE), src
    )


def _raise_if_failed(result: int, src: Path) -> None:
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(src))


_LIBC = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_COPYFILE_ALL = 0xF
_COPYFILE_CLONE = 1 << 24


if sys.platform == "linux":
    _CHUNK = 1 << 30
    _BLOCK = 1 << 20
    _NO_RANGE = frozenset({errno.EXDEV, errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL})
    _REFUSED = frozenset(
        {
            errno.EOPNOTSUPP,
            errno.EPERM,
            errno.EACCES,
            errno.EINVAL,
            errno.ENODATA,
            errno.E2BIG,
            errno.ERANGE,
            errno.ENOSPC,
        }
    )

    def _reflink(src: Path, dst: Path) -> None:
        source = os.open(src, os.O_RDONLY)
        try:
            target = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            try:
                with _removed_on_failure(dst):
                    try:
                        fcntl.ioctl(target, fcntl.FICLONE, source)
                    except OSError as error:
                        raise OSError(error.errno, error.strerror, str(src)) from None
            finally:
                os.close(target)
        finally:
            os.close(source)

    def _copy_linux(src: Path, dst: Path) -> None:
        try:
            source = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as error:
            if error.errno != errno.ELOOP:
                raise
            _copy_link(src, dst)
            return
        try:
            found = os.fstat(source)
            if not stat.S_ISREG(found.st_mode):
                raise OSError(errno.ENOTSUP, "not a regular file or a symbolic link", str(src))
            target = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with _removed_on_failure(dst):
                    _copy_data(source, target)
                    _copy_owner(target, found)
                    _copy_xattrs(source, target)
                    os.fchmod(target, stat.S_IMODE(found.st_mode))
                    os.utime(target, ns=(found.st_atime_ns, found.st_mtime_ns))
            finally:
                os.close(target)
        finally:
            os.close(source)

    def _copy_link(src: Path, dst: Path) -> None:
        found = src.lstat()
        dst.symlink_to(src.readlink())
        with _removed_on_failure(dst):
            _copy_owner(dst, found, follow_symlinks=False)
            _copy_xattrs(src, dst, follow_symlinks=False)
            os.utime(dst, ns=(found.st_atime_ns, found.st_mtime_ns), follow_symlinks=False)

    def _copy_data(source: int, target: int) -> None:
        try:
            fcntl.ioctl(target, fcntl.FICLONE, source)
        except OSError:
            pass
        else:
            return
        copied = 0
        try:
            while sent := os.copy_file_range(source, target, _CHUNK, copied, copied):
                copied += sent
        except OSError as error:
            if error.errno not in _NO_RANGE:
                raise
        while block := os.pread(source, _BLOCK, copied):
            view = memoryview(block)
            while view:
                written = os.pwrite(target, view, copied)
                copied += written
                view = view[written:]

    def _copy_owner(dst: int | Path, found: os.stat_result, *, follow_symlinks: bool = True) -> None:
        try:
            os.chown(dst, found.st_uid, found.st_gid, follow_symlinks=follow_symlinks)
        except OSError as error:
            if error.errno not in {errno.EPERM, errno.EINVAL}:
                raise

    def _copy_xattrs(src: int | Path, dst: int | Path, *, follow_symlinks: bool = True) -> None:
        try:
            names = os.listxattr(src, follow_symlinks=follow_symlinks)
        except OSError as error:
            if error.errno not in _REFUSED:
                raise
            return
        for name in names:
            try:
                value = os.getxattr(src, name, follow_symlinks=follow_symlinks)
                os.setxattr(dst, name, value, follow_symlinks=follow_symlinks)
            except OSError as error:
                if error.errno not in _REFUSED:
                    raise

    @contextlib.contextmanager
    def _removed_on_failure(dst: Path) -> Generator[None]:
        try:
            yield
        except BaseException:
            with contextlib.suppress(OSError):
                dst.unlink()
            raise
