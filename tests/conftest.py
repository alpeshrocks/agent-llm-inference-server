import pytest

from agentserve.chat import ChatFormat
from agentserve.tokenizer import BPETokenizer


@pytest.fixture(scope="session")
def chat() -> ChatFormat:
    return ChatFormat(BPETokenizer.load())
