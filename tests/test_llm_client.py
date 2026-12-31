"""Tests for ChatOpenAI client reuse."""

import asyncio
from types import SimpleNamespace

import bu_agent_sdk.llm.openai.chat as chat_module
from bu_agent_sdk.llm.messages import UserMessage
from bu_agent_sdk.llm.openai.chat import ChatOpenAI


class _FakeCompletions:
    async def create(self, **kwargs):
        return SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=None),
                    finish_reason="stop",
                )
            ],
        )


class _FakeClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.chat = SimpleNamespace(completions=_FakeCompletions())


def _patch_client(monkeypatch):
    created: list[_FakeClient] = []

    def factory(**kwargs):
        client = _FakeClient(**kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(chat_module, "AsyncOpenAI", factory)
    return created


def test_chatopenai_reuses_client_across_invocations(monkeypatch):
    created = _patch_client(monkeypatch)
    llm = ChatOpenAI(model="gpt-4o", api_key="test")

    async def scenario() -> None:
        await llm.ainvoke([UserMessage(content="one")])
        await llm.ainvoke([UserMessage(content="two")])
        await llm.ainvoke([UserMessage(content="three")])

    asyncio.run(scenario())

    assert len(created) == 1
    assert llm.get_client() is created[0]


def test_chatopenai_rebuilds_client_for_new_event_loop(monkeypatch):
    created = _patch_client(monkeypatch)
    llm = ChatOpenAI(model="gpt-4o", api_key="test")

    async def scenario() -> None:
        await llm.ainvoke([UserMessage(content="hi")])

    asyncio.run(scenario())
    asyncio.run(scenario())

    assert len(created) == 2
    assert llm.get_client() is created[1]


def test_chatopenai_adopts_loop_after_prewarm(monkeypatch):
    created = _patch_client(monkeypatch)
    llm = ChatOpenAI(model="gpt-4o", api_key="test")

    # Warm-up outside an event loop (e.g. from a worker thread).
    warmed = llm.get_client()
    assert llm._client_loop is None

    async def scenario() -> None:
        await llm.ainvoke([UserMessage(content="hi")])
        assert llm.get_client() is warmed

    asyncio.run(scenario())

    assert len(created) == 1
