import importlib.metadata
import re
import sys
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from email.message import Message
from pathlib import Path

from packaging.requirements import Requirement

ROOT_PACKAGE = "chaos-to-model"
EXCEPTIONS_FILE = Path(__file__).with_name("license_exceptions.toml")
_COPYLEFT = re.compile(r"\b(A?GPL|LGPL)|GNU (Affero |Lesser |Library )?General Public License", re.IGNORECASE)
_LICENSE_FIELD_LIMIT = 120


@dataclass(frozen=True, slots=True)
class Package:
    metadata: Message
    requires: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return str(self.metadata["Name"])


@dataclass(frozen=True, slots=True)
class Violation:
    package: str
    license: str
    reason: str


def license_of(package: Package) -> str:
    metadata = package.metadata
    if expression := metadata.get("License-Expression"):
        return str(expression).strip()
    text = str(metadata.get("License") or "").strip()
    if text and len(text) <= _LICENSE_FIELD_LIMIT and "\n" not in text:
        return text
    return " AND ".join(
        str(classifier).split(" :: ")[-1]
        for classifier in metadata.get_all("Classifier") or []
        if str(classifier).startswith("License ::")
    )


def audit(packages: Iterable[Package], exceptions: Mapping[str, str]) -> list[Violation]:
    violations: list[Violation] = []
    for package in packages:
        if _normalize(package.name) in {_normalize(name) for name in exceptions}:
            continue
        statement = license_of(package)
        if not statement:
            violations.append(Violation(package.name, "unknown", "no license metadata"))
        elif not _permissive_choice(statement):
            violations.append(
                Violation(package.name, statement, "GPL-family license with no permissive option")
            )
    return violations


def runtime_closure(root: str) -> list[Package]:
    seen: dict[str, Package] = {}
    followed: dict[str, set[str]] = {}
    pending: list[tuple[str, frozenset[str]]] = [(root, frozenset())]
    while pending:
        name, extras = pending.pop()
        key = _normalize(name)
        new = ({""} | set(extras)) - followed.get(key, set())
        if not new:
            continue
        if key not in seen:
            try:
                distribution = importlib.metadata.distribution(name)
            except importlib.metadata.PackageNotFoundError:
                continue
            requires = tuple(distribution.requires or ())
            seen[key] = Package(distribution.metadata, requires)  # pyright: ignore[reportArgumentType]
        followed.setdefault(key, set()).update(new)
        for raw in seen[key].requires:
            requirement = Requirement(raw)
            if requirement.marker is None or any(
                requirement.marker.evaluate({"extra": extra}) for extra in new
            ):
                pending.append((requirement.name, frozenset(requirement.extras)))
    return list(seen.values())


def load_exceptions(path: Path = EXCEPTIONS_FILE, platform: str = sys.platform) -> dict[str, str]:
    if not path.exists():
        return {}
    data = tomllib.loads(path.read_text())
    return {
        str(name): str(reason)
        for table in ("exceptions", f"exceptions-{platform}")
        for name, reason in data.get(table, {}).items()
    }


def _permissive_choice(statement: str) -> bool:
    if "(" in statement and re.search(r"\sAND\s", statement):
        return not _COPYLEFT.search(statement)
    alternatives = re.split(r"\s+OR\s+", statement.replace("(", " ").replace(")", " "))
    return any(not _COPYLEFT.search(alternative) for alternative in alternatives)


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main() -> int:
    packages = runtime_closure(ROOT_PACKAGE)
    violations = audit(packages, load_exceptions())
    for violation in violations:
        print(f"{violation.package}: {violation.license} — {violation.reason}")
    print(f"{len(packages)} runtime packages audited, {len(violations)} violations")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
