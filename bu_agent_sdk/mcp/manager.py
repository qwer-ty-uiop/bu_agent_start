"""Connect to MCP servers, wrap remote tools as local Agent tools, and clean up."""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from bu_agent_sdk.llm.base import ToolDefinition
from bu_agent_sdk.mcp.client import (
    McpError,
    McpToolSpec,
    StreamableHttpClient,
)
from bu_agent_sdk.mcp.config import McpServerConfig
from bu_agent_sdk.tools import Tool

MAX_TOOL_NAME_LENGTH = 64
_UNSAFE_TOOL_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")


@dataclass
class McpServerState:
    """Connection and discovery state for one configured MCP server."""

    config: McpServerConfig
    client: StreamableHttpClient | None = field(default=None, repr=False)
    tools: list[McpToolSpec] = field(default_factory=list)
    connected: bool = False


def _sanitize_tool_name(raw: str) -> str:
    """Fit a tool name into OpenAI's [A-Za-z0-9_-]{1,64} constraint."""
    cleaned = _UNSAFE_TOOL_NAME_CHARS.sub("_", raw)
    if not cleaned:
        cleaned = "mcp_tool"
    if len(cleaned) > MAX_TOOL_NAME_LENGTH:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        cleaned = cleaned[: MAX_TOOL_NAME_LENGTH - 9].rstrip("_") + "_" + digest
    return cleaned


def _allocate_tool_name(server: str, tool: str, used: set[str]) -> str:
    raw = f"mcp__{server}__{tool}"
    candidate = _sanitize_tool_name(raw)
    if candidate in used:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        candidate = _sanitize_tool_name(f"{raw}_{digest}")
        counter = 2
        while candidate in used:
            candidate = _sanitize_tool_name(f"{raw}_{digest}_{counter}")
            counter += 1
    used.add(candidate)
    return candidate


def _make_mcp_tool(
    *,
    server: str,
    client: StreamableHttpClient,
    spec: McpToolSpec,
    registered_name: str,
) -> Tool:
    """Build a Tool instance backed by an MCP tools/call request."""

    async def _invoke(**arguments: Any) -> str:
        return await client.call_tool(spec.name, arguments)

    _invoke.__name__ = registered_name
    base_description = spec.description.strip()
    source_note = f"Provided by MCP server '{server}' (remote tool '{spec.name}')."
    description = f"{base_description}\n\n{source_note}" if base_description else source_note

    # Remote tool results can be large and are re-fetchable; keep only recent
    # outputs in the LLM context while preserving the assistant's tool calls.
    wrapper = Tool(
        func=_invoke,
        description=description,
        name=registered_name,
        ephemeral=3,
    )
    # Use the server-provided schema verbatim. strict=False keeps optional
    # properties optional (OpenAI strict mode would require every property).
    wrapper._definition = ToolDefinition(
        name=registered_name,
        description=description,
        parameters=spec.input_schema,
        strict=False,
    )
    return wrapper


class McpManager:
    """Owns MCP connections for one program run."""

    def __init__(self, servers: list[McpServerConfig] | None = None):
        self._servers = list(servers or [])
        self._states: list[McpServerState] = []
        self._tools: list[Tool] = []
        self.errors: list[str] = []
        self._connected = False

    @property
    def tools(self) -> list[Tool]:
        """Tools discovered from all connected servers (stable config order)."""
        return list(self._tools)

    def summary(self) -> str:
        """Short description of connected servers, e.g. ``demo (3 tools)``."""
        parts = [
            f"{state.config.name} ({len(state.tools)} tools)"
            for state in self._states
            if state.connected
        ]
        return ", ".join(parts)

    async def connect(self) -> None:
        """Connect every server concurrently; failures are isolated per server."""
        if self._connected:
            return
        self._connected = True
        # Register every state/client before awaiting so cancellation during
        # startup can still close all opened clients in aclose().
        self._states = []
        for cfg in self._servers:
            state = McpServerState(config=cfg)
            state.client = StreamableHttpClient(
                cfg.name,
                cfg.url,
                headers=cfg.headers,
                timeout=cfg.timeout,
            )
            self._states.append(state)
        try:
            await asyncio.gather(*(self._connect_one(state) for state in self._states))
        except BaseException:
            await self.aclose()
            raise

        used_names: set[str] = set()
        tools: list[Tool] = []
        for state in self._states:
            if not state.connected or state.client is None:
                continue
            for spec in state.tools:
                registered = _allocate_tool_name(state.config.name, spec.name, used_names)
                tools.append(
                    _make_mcp_tool(
                        server=state.config.name,
                        client=state.client,
                        spec=spec,
                        registered_name=registered,
                    )
                )
        self._tools = tools

    async def _connect_one(self, state: McpServerState) -> None:
        config = state.config
        client = state.client
        if client is None:
            return
        try:
            await client.connect()
            specs = await client.list_tools()
        except McpError as exc:
            self.errors.append(str(exc))
            await self._discard(state)
            return
        except Exception as exc:  # noqa: BLE001 - isolate unexpected server issues
            self.errors.append(
                f"MCP server '{config.name}' failed to initialize: "
                f"{type(exc).__name__}: {exc}"
            )
            await self._discard(state)
            return
        except BaseException:
            await self._discard(state)
            raise
        state.tools = specs
        state.connected = True

    async def _discard(self, state: McpServerState) -> None:
        """Close a state's client after a failed/cancelled connect.

        The reference is detached only after closing finishes, so a second
        cancellation during ``aclose()`` leaves the client reachable for the
        outer ``aclose()`` to retry.
        """
        state.connected = False
        client = state.client
        if client is None:
            return
        await client.aclose()
        if state.client is client:
            state.client = None

    async def aclose(self) -> None:
        """Terminate MCP sessions and release HTTP connections (best effort)."""
        clients = [state.client for state in self._states if state.client is not None]
        if clients:
            await asyncio.gather(
                *(client.aclose() for client in clients), return_exceptions=True
            )
        for state in self._states:
            state.client = None
            state.connected = False
        self._connected = False
