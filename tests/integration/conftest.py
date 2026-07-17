from collections.abc import Iterator

import pytest

from tests.integration.mock_openai_server import MockOpenAIServer


@pytest.fixture
def mock_server() -> Iterator[MockOpenAIServer]:
    server = MockOpenAIServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()
