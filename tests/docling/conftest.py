import pytest

from chaos_to_model.adapters.docling import DoclingAdapter
from chaos_to_model.config import ParseConfig


@pytest.fixture(scope="module")
def adapter() -> DoclingAdapter:
    return DoclingAdapter(ParseConfig())
