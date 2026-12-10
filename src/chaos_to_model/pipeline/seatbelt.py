import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from chaos_to_model.core.errors import ConfigError

SYSTEM_READABLE = (
    "/System",
    "/usr",
    "/Library",
    "/private/var/db",
    "/dev",
    "/opt",
    "/private/etc",
    "/private/tmp",
)
_OPENMP_REGISTRY = '(regex #"^/private/tmp/__KMP_REGISTERED_LIB_")'


@dataclass(frozen=True, slots=True)
class Endpoint:
    host: str
    port: int


@dataclass(frozen=True, slots=True)
class Confinement:
    readable: tuple[Path, ...]
    scratch: Path
    caches: tuple[Path, ...]
    home: Path
    endpoints: tuple[Endpoint, ...] = ()


def profile(confinement: Confinement) -> str:
    interpreter = (Path(sys.executable), *interpreter_paths())
    own = _unique((confinement.scratch, *confinement.caches))
    reads = (
        '(literal "/")',
        *(_subpath(Path(system)) for system in SYSTEM_READABLE),
        *(_subpath(path) for path in _unique((*interpreter, *confinement.readable, *own))),
        _literal(confinement.home / ".CFUserTextEncoding"),
    )
    writes = (*(_subpath(path) for path in own), '(literal "/dev/null")', _OPENMP_REGISTRY)
    lines = [
        "(version 1)",
        "(deny default)",
        f"(allow process-exec {' '.join(_literal(path) for path in executables())})",
        "(allow process-fork)",
        "(allow signal (target self))",
        "(allow sysctl-read system-fsctl file-ioctl)",
        "(allow mach-lookup mach-register)",
        "(allow iokit-open iokit-get-properties)",
        "(allow ipc-posix-shm ipc-posix-sem)",
        "(allow file-read-metadata)",
        f"(allow file-read* {' '.join(reads)})",
        f"(allow file-write* {' '.join(writes)})",
    ]
    lines.extend(
        f'(allow network-outbound (remote ip "{endpoint.host}:{endpoint.port}"))'
        for endpoint in confinement.endpoints
    )
    return "\n".join(lines) + "\n"


def executables() -> tuple[Path, ...]:
    found = [Path(sys.executable)]
    base = getattr(sys, "_base_executable", None)
    if base:
        found.append(Path(base))
    found.append(Path(sys.base_prefix) / "Resources" / "Python.app" / "Contents" / "MacOS" / "Python")
    return tuple(path for path in _unique(found) if path.is_file())


def interpreter_paths() -> tuple[Path, ...]:
    found = [Path(sys.prefix), Path(sys.base_prefix), Path(sys.executable).parent.parent]
    found.extend(Path(entry) for entry in sys.path if entry and Path(entry).is_dir())
    return _unique(found)


def endpoint_of(base_url: str) -> Endpoint:
    parts = urlsplit(base_url)
    host = parts.hostname
    if host is None:
        raise ConfigError(f"reader URL {base_url!r} names no host")
    if host != "localhost" and not _is_address(host):
        raise ConfigError(
            f"reader URL {base_url!r}: the sandbox allows only localhost or an IP address, not a host name"
        )
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return Endpoint(host="localhost" if host in {"127.0.0.1", "::1"} else host, port=port)


def _is_address(host: str) -> bool:
    import ipaddress  # noqa: PLC0415

    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _unique(paths: Iterable[Path]) -> tuple[Path, ...]:
    return tuple(dict.fromkeys(path.resolve() for path in paths))


def _subpath(path: Path) -> str:
    return f'(subpath "{_escape(path)}")'


def _literal(path: Path) -> str:
    return f'(literal "{_escape(path)}")'


def _escape(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')
