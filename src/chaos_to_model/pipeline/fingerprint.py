import importlib.metadata
import platform
from collections.abc import Mapping

from chaos_to_model.config import ReaderConfig

PACKAGES = (
    "c2pa-python",
    "chaos-to-model",
    "docling",
    "docling-core",
    "docling-ibm-models",
    "docling-parse",
    "ftfy",
    "hanzidentifier",
    "lingua-language-detector",
    "numpy",
    "ocrmac",
    "phonenumbers",
    "pillow",
    "pylance",
    "pyobjc-framework-naturallanguage",
    "pyobjc-framework-vision",
    "pypdf",
    "pypdfium2",
    "rapidocr",
    "scikit-learn",
    "tiktoken",
    "torch",
)


def collect_fingerprint(readers: Mapping[str, ReaderConfig]) -> dict[str, str]:
    fingerprint = {
        "python": platform.python_version(),
        "macos": platform.mac_ver()[0] or "none",
        "system": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
    }
    for package in PACKAGES:
        try:
            fingerprint[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            fingerprint[package] = "absent"
    for name, reader in readers.items():
        fingerprint[f"reader:{name}"] = f"{reader.model}@{reader.revision or 'unpinned'}"
    return fingerprint
