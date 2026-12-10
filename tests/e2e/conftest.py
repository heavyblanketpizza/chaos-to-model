from collections.abc import Generator

import pytest

from tests.corpus import SCAN_TEXT
from tests.stub_pages import PagesStub, reading, stub_pages
from tests.stub_vlm import StubServer, stub_vlm


@pytest.fixture(scope="module")
def server() -> Generator[StubServer]:
    with stub_vlm({"stub/glm": "Zebras quietly graze at dawn."}) as running:
        yield running


@pytest.fixture(scope="module")
def pages() -> Generator[PagesStub]:
    with stub_pages(reading(SCAN_TEXT)) as running:
        yield running
