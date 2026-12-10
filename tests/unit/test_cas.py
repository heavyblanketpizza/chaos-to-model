import errno
import fcntl
import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from chaos_to_model.core.errors import SourceVanishedError
from chaos_to_model.store import cas
from chaos_to_model.store.cas import ObjectStore


def _source(tmp_path: Path, data: bytes = b"hello world") -> tuple[Path, str]:
    path = tmp_path / "in put.pdf"
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def test_put_layout_and_readonly(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "ws")
    src, digest = _source(tmp_path)
    assert store.put(src) == digest
    stored = store.path_of(digest)
    assert stored == tmp_path / "ws" / "objects" / "sha256" / digest[:2] / digest[2:4] / digest
    assert stored.read_bytes() == b"hello world"
    assert stat.S_IMODE(stored.stat().st_mode) == 0o444
    assert store.exists(digest)


def test_put_idempotent_and_leaves_no_temporaries(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "ws")
    src, digest = _source(tmp_path)
    assert store.put(src) == store.put(src) == digest
    leftovers = [p for p in (tmp_path / "ws").rglob("*") if p.is_file() and p.name != digest]
    assert leftovers == []


def test_put_with_expected_digest_skips_hashing_when_present(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "ws")
    src, digest = _source(tmp_path)
    store.put(src)
    src.write_bytes(b"changed after ingest")
    assert store.put(src, expected=digest) == digest


def test_copy_fallback_when_clone_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_src: Path, _dst: Path) -> None:
        raise OSError(errno.EXDEV, "cross-device")

    monkeypatch.setattr(cas, "clonefile", refuse)
    store = ObjectStore(tmp_path / "ws")
    src, digest = _source(tmp_path, os.urandom(3 * 1024 * 1024))
    assert store.put(src) == digest
    assert hashlib.sha256(store.path_of(digest).read_bytes()).hexdigest() == digest


def test_clone_is_used_on_apfs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path] = []
    real = cas.clonefile

    def spy(src: Path, dst: Path) -> None:
        calls.append(src)
        real(src, dst)

    monkeypatch.setattr(cas, "clonefile", spy)
    src, _ = _source(tmp_path)
    ObjectStore(tmp_path / "ws").put(src)
    assert calls == [src]


def test_source_mutation_detected(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "ws")
    src, _ = _source(tmp_path)
    with pytest.raises(SourceVanishedError, match="changed while"):
        store.put(src, expected="0" * 64)
    assert not store.exists("0" * 64)
    assert [p for p in (tmp_path / "ws").rglob("*") if p.is_file()] == []


def test_missing_source_is_source_vanished(tmp_path: Path) -> None:
    with pytest.raises(SourceVanishedError, match="disappeared"):
        ObjectStore(tmp_path / "ws").put(tmp_path / "nope.pdf")


def test_path_of_rejects_non_digest(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        ObjectStore(tmp_path).path_of("../../etc/passwd")


@pytest.mark.darwin
def test_copy_with_attributes_keeps_bytes_mode_times_and_xattrs(tmp_path: Path) -> None:
    src, _ = _source(tmp_path)
    subprocess.run(["xattr", "-w", "com.example.c2m-test", "red", str(src)], check=True)
    src.chmod(0o440)
    os.utime(src, ns=(1_000_000_000, 2_000_000_000))
    dst = tmp_path / ".in put.pdf.c2m-copy.tmp"
    cas.copy_with_attributes(src, dst)
    assert dst.read_bytes() == src.read_bytes()
    assert (stat.S_IMODE(dst.stat().st_mode), dst.stat().st_mtime_ns) == (0o440, 2_000_000_000)
    found = subprocess.run(
        ["xattr", "-p", "com.example.c2m-test", str(dst)], check=True, capture_output=True, text=True
    )
    assert found.stdout.strip() == "red"


def test_copy_with_attributes_never_replaces_and_reports_errors(tmp_path: Path) -> None:
    src, _ = _source(tmp_path)
    dst = tmp_path / "copy.pdf"
    dst.write_bytes(b"already here")
    with pytest.raises(FileExistsError):
        cas.copy_with_attributes(src, dst)
    assert dst.read_bytes() == b"already here"
    with pytest.raises(FileNotFoundError):
        cas.copy_with_attributes(tmp_path / "absent.pdf", tmp_path / "other.pdf")


linux = pytest.mark.skipif(sys.platform != "linux", reason="the Linux backend of the file copies")

_CLONE_REFUSALS = [errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL]
_XATTR_REFUSALS = [
    errno.EOPNOTSUPP,
    errno.EPERM,
    errno.EACCES,
    errno.EINVAL,
    errno.ENODATA,
    errno.E2BIG,
    errno.ERANGE,
    errno.ENOSPC,
]


def _refuse_clones(monkeypatch: pytest.MonkeyPatch, code: int = errno.EOPNOTSUPP) -> list[int]:
    requests: list[int] = []

    def refuse(_fd: int, request: int, _arg: int = 0) -> int:
        requests.append(request)
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(fcntl, "ioctl", refuse)
    return requests


def _fake_xattrs(
    monkeypatch: pytest.MonkeyPatch, held: dict[str, bytes], refused: dict[str, int], *, listing: int = 0
) -> dict[str, bytes]:
    given: dict[str, bytes] = {}

    def listxattr(_path: int | Path | None = None, *, follow_symlinks: bool = True) -> list[str]:
        del follow_symlinks
        if listing:
            raise OSError(listing, os.strerror(listing))
        return [*held, "user.vanished"]

    def getxattr(_path: int | Path, name: str, *, follow_symlinks: bool = True) -> bytes:
        del follow_symlinks
        if name not in held:
            raise OSError(errno.ENODATA, os.strerror(errno.ENODATA))
        return held[name]

    def setxattr(
        _path: int | Path, name: str, value: bytes, _flags: int = 0, *, follow_symlinks: bool = True
    ) -> None:
        del follow_symlinks
        if name in refused:
            raise OSError(refused[name], os.strerror(refused[name]))
        given[name] = value

    monkeypatch.setattr(os, "listxattr", listxattr)
    monkeypatch.setattr(os, "getxattr", getxattr)
    monkeypatch.setattr(os, "setxattr", setxattr)
    return given


def _copies_faithfully(tmp_path: Path, mode: int) -> None:
    src, _ = _source(tmp_path, os.urandom(2 * 1024 * 1024 + 13))
    src.chmod(mode)
    os.utime(src, ns=(1_234_567_891, 2_345_678_912))
    dst = tmp_path / ".in put.pdf.c2m-copy.tmp"
    cas.copy_with_attributes(src, dst)
    found = dst.stat()
    assert dst.read_bytes() == src.read_bytes()
    assert stat.S_IMODE(found.st_mode) == mode
    assert (found.st_atime_ns, found.st_mtime_ns) == (1_234_567_891, 2_345_678_912)


@linux
def test_linux_copy_keeps_bytes_mode_and_times(tmp_path: Path) -> None:
    _copies_faithfully(tmp_path, 0o751)


@linux
@pytest.mark.parametrize("code", _CLONE_REFUSALS, ids=errno.errorcode.get)
@pytest.mark.parametrize("answer", ["copies", "enosys", "eopnotsupp", "exdev", "zero"])
def test_linux_copy_falls_back_when_ficlone_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, answer: str
) -> None:
    assert sys.platform == "linux"
    real = os.copy_file_range
    refusals = {"enosys": errno.ENOSYS, "eopnotsupp": errno.EOPNOTSUPP, "exdev": errno.EXDEV}

    def copy_file_range(
        src: int, dst: int, count: int, offset_src: int | None, offset_dst: int | None
    ) -> int:
        if answer in refusals:
            raise OSError(refusals[answer], os.strerror(refusals[answer]))
        if answer == "zero":
            return 0
        return real(src, dst, min(count, 4093), offset_src, offset_dst)

    requests = _refuse_clones(monkeypatch, code)
    monkeypatch.setattr(os, "copy_file_range", copy_file_range)
    _copies_faithfully(tmp_path, 0o640)
    assert requests == [fcntl.FICLONE]


@linux
def test_linux_copy_falls_back_from_copy_file_range_midway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert sys.platform == "linux"
    real = os.copy_file_range
    calls: list[int | None] = []

    def copy_file_range(
        src: int, dst: int, count: int, offset_src: int | None, offset_dst: int | None
    ) -> int:
        calls.append(offset_src)
        if len(calls) > 3:
            raise OSError(errno.EXDEV, os.strerror(errno.EXDEV))
        return real(src, dst, min(count, 4093), offset_src, offset_dst)

    _refuse_clones(monkeypatch)
    monkeypatch.setattr(os, "copy_file_range", copy_file_range)
    _copies_faithfully(tmp_path, 0o600)
    assert calls == [0, 4093, 8186, 12279]


@linux
@pytest.mark.parametrize("listing", [errno.EOPNOTSUPP, 0], ids=["source", "target"])
def test_linux_copy_on_a_filesystem_without_xattrs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: int
) -> None:
    _refuse_clones(monkeypatch)
    held = {"user.xdg.tags": b"red", "security.selinux": b"system_u:object_r:container_file_t:s0"}
    given = _fake_xattrs(monkeypatch, held, dict.fromkeys(held, errno.EOPNOTSUPP), listing=listing)
    _copies_faithfully(tmp_path, 0o440)
    assert given == {}


@linux
@pytest.mark.parametrize("code", _XATTR_REFUSALS, ids=errno.errorcode.get)
def test_linux_copy_skips_each_xattr_the_target_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    held = {"user.kept": b"red", "security.refused": b"blue", "user.also-kept": b""}
    given = _fake_xattrs(monkeypatch, held, {"security.refused": code})
    _copies_faithfully(tmp_path, 0o644)
    assert given == {"user.kept": b"red", "user.also-kept": b""}


@linux
@pytest.mark.parametrize("listing", [errno.EIO, 0], ids=["listing", "setting"])
def test_linux_copy_fails_on_a_real_xattr_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: int
) -> None:
    _fake_xattrs(monkeypatch, {"user.kept": b"red"}, {"user.kept": errno.EIO}, listing=listing)
    src, _ = _source(tmp_path)
    dst = tmp_path / "copy.pdf"
    with pytest.raises(OSError, match="Input/output error"):
        cas.copy_with_attributes(src, dst)
    assert not dst.exists()


@linux
def test_linux_copy_keeps_real_xattrs(tmp_path: Path) -> None:
    assert sys.platform == "linux"
    src, _ = _source(tmp_path)
    try:
        os.setxattr(src, "user.c2m-test", b"red")
    except OSError as error:
        if error.errno != errno.EOPNOTSUPP:
            raise
        pytest.skip("this filesystem keeps no user.* attributes")
    src.chmod(0o440)
    dst = tmp_path / "copy.pdf"
    cas.copy_with_attributes(src, dst)
    assert os.getxattr(dst, "user.c2m-test") == b"red"
    assert stat.S_IMODE(dst.stat().st_mode) == 0o440


@linux
@pytest.mark.skipif(sys.platform == "linux" and os.geteuid() != 0, reason="only root may give a file away")
def test_linux_copy_keeps_the_owner_where_permitted(tmp_path: Path) -> None:
    src, _ = _source(tmp_path)
    os.chown(src, 1234, 5678)
    dst = tmp_path / "copy.pdf"
    cas.copy_with_attributes(src, dst)
    assert (dst.stat().st_uid, dst.stat().st_gid) == (1234, 5678)


@linux
def test_linux_copy_never_writes_through_a_dangling_link_and_refuses_a_fifo(tmp_path: Path) -> None:
    src, _ = _source(tmp_path)
    dangling = tmp_path / "dangling.pdf"
    dangling.symlink_to(tmp_path / "elsewhere.pdf")
    with pytest.raises(FileExistsError):
        cas.copy_with_attributes(src, dangling)
    assert not (tmp_path / "elsewhere.pdf").exists()
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(OSError, match="not a regular file") as raised:
        cas.copy_with_attributes(fifo, tmp_path / "other.pdf")
    assert raised.value.errno == errno.ENOTSUP
    assert not (tmp_path / "other.pdf").exists()


@linux
def test_linux_copy_removes_its_dst_when_the_copy_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: int | None) -> int:
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    _refuse_clones(monkeypatch)
    monkeypatch.setattr(os, "copy_file_range", broken)
    src, _ = _source(tmp_path)
    dst = tmp_path / "copy.pdf"
    with pytest.raises(OSError, match="Input/output error"):
        cas.copy_with_attributes(src, dst)
    assert not dst.exists()


@linux
def test_linux_copy_copies_a_symlink_as_the_link(tmp_path: Path) -> None:
    src = tmp_path / "link.pdf"
    src.symlink_to("missing/target.pdf")
    os.utime(src, ns=(1_000_000_001, 2_000_000_002), follow_symlinks=False)
    dst = tmp_path / ".link.pdf.c2m-copy.tmp"
    cas.copy_with_attributes(src, dst)
    assert dst.is_symlink()
    assert dst.readlink() == Path("missing/target.pdf")
    assert dst.lstat().st_mtime_ns == 2_000_000_002
    with pytest.raises(FileExistsError):
        cas.copy_with_attributes(src, dst)


@linux
def test_linux_copy_skips_xattrs_a_symlink_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    given = _fake_xattrs(monkeypatch, {"user.tag": b"red"}, {"user.tag": errno.EPERM})
    src = tmp_path / "link.pdf"
    src.symlink_to("target.pdf")
    dst = tmp_path / "copy.pdf"
    cas.copy_with_attributes(src, dst)
    assert dst.readlink() == Path("target.pdf")
    assert given == {}


@linux
def test_linux_clonefile_reflinks_or_refuses_cleanly(tmp_path: Path) -> None:
    src, _ = _source(tmp_path)
    dst = tmp_path / "clone.pdf"
    try:
        cas.clonefile(src, dst)
    except OSError:
        assert not dst.exists()
    else:
        assert dst.read_bytes() == src.read_bytes()


@linux
@pytest.mark.parametrize("code", _CLONE_REFUSALS, ids=errno.errorcode.get)
def test_linux_clonefile_refuses_and_the_store_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    assert sys.platform == "linux"
    requests = _refuse_clones(monkeypatch, code)
    src, digest = _source(tmp_path)
    dst = tmp_path / "clone.pdf"
    with pytest.raises(OSError) as raised:  # noqa: PT011
        cas.clonefile(src, dst)
    assert (raised.value.errno, raised.value.filename) == (code, str(src))
    assert requests == [fcntl.FICLONE]
    assert not dst.exists()
    store = ObjectStore(tmp_path / "ws")
    assert store.put(src) == digest
    assert store.path_of(digest).read_bytes() == b"hello world"
    assert stat.S_IMODE(store.path_of(digest).stat().st_mode) == 0o444


@linux
@pytest.mark.parametrize(
    ("name", "kept"), [("가" * 80 + ".pdf", "가" * 71), ("a" + "가" * 80 + ".pdf", "a" + "가" * 70)]
)
def test_linux_staging_names_fit_255_bytes_at_a_character_edge(tmp_path: Path, name: str, kept: str) -> None:
    path = tmp_path / name
    path.write_bytes(b"%PDF-")
    staged = cas.staging_path(path)
    assert len(os.fsencode(staged.name)) <= 255
    assert staged.name.startswith(f".{kept}.c2m-")
    assert cas.is_staging(staged.name)
    staged.write_bytes(b"%PDF-")
    assert staged.read_bytes() == b"%PDF-"


@linux
def test_linux_staging_names_cut_ascii_as_before(tmp_path: Path) -> None:
    staged = cas.staging_path(tmp_path / ("x" * 250 + ".pdf"))
    assert staged.name.startswith(f".{'x' * 213}.c2m-")
    assert len(staged.name) == 255
