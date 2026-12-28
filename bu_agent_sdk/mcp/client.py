"""Minimal MCP client over the Streamable HTTP transport.

Implements the subset needed for tool calling using the MCP Streamable HTTP
specification (2025-03-26):

- JSON-RPC 2.0 over HTTP POST to a single endpoint
- initialize / notifications/initialized handshake
- Mcp-Session-Id and MCP-Protocol-Version headers
- responses as application/json or text/event-stream (SSE)
- tools/list with cursor pagination and tools/call
- best-effort session termination with HTTP DELETE

Only httpx (already a project dependency) is required; no MCP SDK is needed.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger("bu_agent_sdk.mcp")

REQUESTED_PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2025-06-18", "2025-11-25")
CLIENT_INFO = {"name": "bu-agent-cli", "version": "0.1.0"}

MAX_TOOL_PAGES = 100
MAX_TOOLS_PER_SERVER = 500
MAX_TOOL_RESULT_CHARS = 12000
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_CLOSE_TIMEOUT = 3.0
_RESERVED_HEADERS = {"content-type", "accept", "mcp-session-id", "mcp-protocol-version"}
_NO_MATCH = object()


class McpError(Exception):
    """Base class for MCP client errors."""


class McpConnectionError(McpError):
    """Connection, HTTP transport, authentication or endpoint failure."""


class McpTimeoutError(McpError):
    """A request to an MCP server exceeded its timeout."""


class McpProtocolError(McpError):
    """The server sent a malformed or unexpected protocol message."""


class McpRpcError(McpError):
    """The server returned a JSON-RPC error object."""

    def __init__(self, code: int, message: str):
        self.code = code
        self.message = message
        super().__init__(f"MCP error {code}: {message}")


class McpToolError(McpError):
    """A tool call completed with isError=true."""


@dataclass(frozen=True)
class McpToolSpec:
    """Tool metadata discovered from an MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any]


def _format_rpc_error(error: Any) -> tuple[int, str]:
    if isinstance(error, dict):
        raw_code = error.get("code")
        code = raw_code if isinstance(raw_code, int) else -32000
        message = str(error.get("message") or "unknown error")
        data = error.get("data")
        if data is not None:
            extra = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
            if len(extra) > 200:
                extra = extra[:200] + "..."
            message = f"{message} ({extra})"
        return code, message
    return -32000, str(error)


def _truncate_result(text: str, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    head_len = int(limit * 0.6)
    tail_len = limit - head_len
    return (
        text[:head_len]
        + f"\n... [truncated: {omitted} chars omitted from middle] ...\n"
        + text[-tail_len:]
    )


def format_call_result(result: dict[str, Any]) -> str:
    """Convert an MCP tools/call result into text for the model."""
    parts: list[str] = []
    content = result.get("content")
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            kind = block.get("type")
            if kind == "text":
                text = block.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
            elif kind in ("image", "audio"):
                data = block.get("data") or ""
                mime = block.get("mimeType") or "application/octet-stream"
                parts.append(f"[{kind}: {mime}, {len(data)} base64 chars]")
            elif kind == "resource":
                resource = block.get("resource")
                if not isinstance(resource, dict):
                    parts.append(json.dumps(block, ensure_ascii=False))
                    continue
                uri = resource.get("uri", "unknown")
                mime = resource.get("mimeType") or ""
                if isinstance(resource.get("text"), str):
                    label = f"resource {uri}" + (f" ({mime})" if mime else "")
                    parts.append(f"[{label}]\n{resource['text']}")
                elif isinstance(resource.get("blob"), str):
                    label = mime or "binary"
                    parts.append(
                        f"[resource {uri}: {label}, {len(resource['blob'])} base64 chars]"
                    )
                else:
                    parts.append(f"[resource {uri}: empty]")
            elif kind == "resource_link":
                label = block.get("name") or block.get("uri") or "resource"
                details = ", ".join(
                    str(item)
                    for item in (block.get("uri"), block.get("mimeType"))
                    if item
                )
                description = block.get("description")
                line = f"[resource link: {label}"
                if details:
                    line += f" ({details})"
                if description:
                    line += f" - {description}"
                parts.append(line + "]")
            else:
                parts.append(json.dumps(block, ensure_ascii=False))

    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False, indent=2))

    text = "\n".join(part for part in parts if part)
    if not text.strip():
        text = "(no output)"
    return _truncate_result(text)


class StreamableHttpClient:
    """One MCP session connected to a Streamable HTTP endpoint."""

    def __init__(
        self,
        name: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ):
        self.name = name
        self.url = url
        self._custom_headers = dict(headers or {})
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._request_id = 0
        self._closed = False
        self.session_id: str | None = None
        self.protocol_version = REQUESTED_PROTOCOL_VERSION
        self.initialized = False
        self.server_info: dict[str, Any] = {}
        self.instructions: str | None = None

    # ------------------------------------------------------------------ lifecycle

    async def connect(self) -> None:
        """Perform the initialize handshake and the initialized notification."""
        if self._closed:
            raise McpConnectionError(f"MCP server '{self.name}' client is closed.")
        self.session_id = None
        self.initialized = False
        result = await self._request(
            "initialize",
            {
                "protocolVersion": REQUESTED_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": dict(CLIENT_INFO),
            },
            operation="initialize",
            use_session=False,
        )
        if not isinstance(result, dict):
            raise McpProtocolError(
                f"MCP server '{self.name}' returned an invalid initialize result."
            )
        version = result.get("protocolVersion")
        if not isinstance(version, str) or version not in SUPPORTED_PROTOCOL_VERSIONS:
            raise McpProtocolError(
                f"MCP server '{self.name}' selected unsupported protocol version "
                f"{version!r}; supported: {', '.join(SUPPORTED_PROTOCOL_VERSIONS)}."
            )
        self.protocol_version = version
        info = result.get("serverInfo")
        self.server_info = info if isinstance(info, dict) else {}
        instructions = result.get("instructions")
        self.instructions = instructions if isinstance(instructions, str) else None
        self.initialized = True
        await self._notify("notifications/initialized")

    async def list_tools(self) -> list[McpToolSpec]:
        """Fetch every tool from tools/list, following nextCursor pagination."""
        tools: list[McpToolSpec] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(MAX_TOOL_PAGES):
            params: dict[str, Any] = {}
            if cursor is not None:
                params["cursor"] = cursor
            result = await self._request("tools/list", params, operation="tools/list")
            if not isinstance(result, dict):
                raise McpProtocolError(
                    f"MCP server '{self.name}' returned an invalid tools/list result."
                )
            raw_tools = result.get("tools")
            if not isinstance(raw_tools, list):
                raise McpProtocolError(
                    f"MCP server '{self.name}' tools/list result is missing the 'tools' array."
                )
            for item in raw_tools:
                spec = self._parse_tool_spec(item)
                if spec is not None:
                    tools.append(spec)
                if len(tools) >= MAX_TOOLS_PER_SERVER:
                    logger.warning(
                        "MCP server '%s' exposes more than %d tools; extra tools ignored.",
                        self.name,
                        MAX_TOOLS_PER_SERVER,
                    )
                    return tools
            next_cursor = result.get("nextCursor")
            if next_cursor is None or next_cursor == "":
                return tools
            if not isinstance(next_cursor, str):
                raise McpProtocolError(
                    f"MCP server '{self.name}' returned a non-string nextCursor."
                )
            if next_cursor in seen_cursors:
                raise McpProtocolError(
                    f"MCP server '{self.name}' repeated a tools/list cursor."
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        raise McpProtocolError(
            f"MCP server '{self.name}' tools/list pagination exceeded {MAX_TOOL_PAGES} pages."
        )

    async def call_tool(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> str:
        """Call an MCP tool and return formatted text, raising McpToolError on isError."""
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise McpProtocolError(
                f"Arguments for MCP tool '{tool_name}' must be an object."
            )
        result = await self._request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
            operation=f"tools/call '{tool_name}'",
        )
        if not isinstance(result, dict):
            raise McpProtocolError(
                f"MCP server '{self.name}' returned an invalid tools/call result "
                f"for '{tool_name}'."
            )
        text = format_call_result(result)
        if result.get("isError") is True:
            raise McpToolError(
                f"MCP tool '{self.name}/{tool_name}' returned an error:\n{text}"
            )
        return text

    async def aclose(self) -> None:
        """Terminate the session (best effort) and release HTTP resources."""
        if self._closed:
            return
        self._closed = True
        client = self._client
        self._client = None
        if client is None:
            return
        if self.session_id:
            try:
                headers = self._build_headers(use_session=True)
                await asyncio.wait_for(
                    client.delete(self.url, headers=headers),
                    timeout=min(self.timeout, _CLOSE_TIMEOUT),
                )
            except Exception:
                # Session termination is best effort; the server may also drop it.
                pass
        try:
            await client.aclose()
        except Exception:
            pass
        self.session_id = None
        self.initialized = False

    # ------------------------------------------------------------------ internals

    def _parse_tool_spec(self, item: Any) -> McpToolSpec | None:
        if not isinstance(item, dict):
            logger.warning("MCP server '%s' returned a non-object tool entry; ignored.", self.name)
            return None
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            logger.warning("MCP server '%s' returned a tool without a name; ignored.", self.name)
            return None
        description = item.get("description")
        if not isinstance(description, str):
            description = ""
        raw_schema = item.get("inputSchema")
        if isinstance(raw_schema, dict):
            schema = json.loads(json.dumps(raw_schema))  # deep copy via JSON
            if schema.get("type") != "object":
                if "properties" in schema or "required" in schema:
                    schema["type"] = "object"
                else:
                    schema = {"type": "object", "properties": {}}
        else:
            schema = {"type": "object", "properties": {}}
        return McpToolSpec(name=name, description=description, input_schema=schema)

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._closed:
            raise McpConnectionError(f"MCP server '{self.name}' client is closed.")
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=min(self.timeout, 10.0)),
                follow_redirects=False,
                headers={"User-Agent": "bu-agent-cli/0.1.0"},
            )
        return self._client

    def _build_headers(self, *, use_session: bool) -> dict[str, str]:
        headers = {
            key: value
            for key, value in self._custom_headers.items()
            if key.lower() not in _RESERVED_HEADERS
        }
        if use_session and self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if use_session and self.initialized:
            headers["MCP-Protocol-Version"] = self.protocol_version
        return headers

    def _request_headers(self, *, use_session: bool) -> dict[str, str]:
        headers = self._build_headers(use_session=use_session)
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json, text/event-stream"
        return headers

    async def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        operation: str | None = None,
        timeout: float | None = None,
        use_session: bool = True,
    ) -> Any:
        if self._closed:
            raise McpConnectionError(f"MCP server '{self.name}' client is closed.")
        self._request_id += 1
        request_id = self._request_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            payload["params"] = params
        return await self._post(
            payload,
            expect_response=True,
            operation=operation or method,
            timeout=timeout,
            use_session=use_session,
        )

    async def _notify(
        self, method: str, params: dict[str, Any] | None = None
    ) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        await self._post(payload, expect_response=False, operation=method)

    async def _post(
        self,
        payload: dict[str, Any],
        *,
        expect_response: bool,
        operation: str,
        timeout: float | None = None,
        use_session: bool = True,
    ) -> Any:
        effective_timeout = self.timeout if timeout is None else timeout
        client = self._ensure_client()
        headers = self._request_headers(use_session=use_session)
        try:
            return await asyncio.wait_for(
                self._post_once(
                    client,
                    payload,
                    headers,
                    expect_response=expect_response,
                    timeout=effective_timeout,
                    operation=operation,
                ),
                timeout=effective_timeout,
            )
        except McpError:
            raise
        except (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException):
            raise McpTimeoutError(
                f"MCP server '{self.name}' timed out after {effective_timeout:g}s "
                f"during {operation}."
            ) from None
        except httpx.HTTPError as exc:
            raise McpConnectionError(
                f"MCP server '{self.name}' request failed during {operation}: "
                f"{type(exc).__name__}: {exc}"
            ) from None

    async def _post_once(
        self,
        client: httpx.AsyncClient,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        expect_response: bool,
        timeout: float,
        operation: str,
    ) -> Any:
        async with client.stream(
            "POST",
            self.url,
            json=payload,
            headers=headers,
            timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
        ) as response:
            session_id = response.headers.get("mcp-session-id")
            if session_id:
                self.session_id = session_id
            content_type = (
                response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            )
            if response.status_code >= 400:
                snippet = await self._read_snippet(response)
                raise self._http_error(response.status_code, snippet, operation)
            if response.status_code >= 300:
                raise McpConnectionError(
                    f"MCP server '{self.name}' returned HTTP {response.status_code} "
                    f"redirect during {operation}; point the configured URL at the final endpoint."
                )

            if not expect_response:
                raw = await self._read_limited_body(response, operation)
                if raw and content_type == "application/json":
                    try:
                        message = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        return None
                    if isinstance(message, dict) and "error" in message:
                        code, message_text = _format_rpc_error(message["error"])
                        raise McpRpcError(code, message_text)
                return None

            request_id = payload.get("id")
            if content_type == "text/event-stream":
                return await self._read_sse_response(response, request_id, operation)

            raw = await self._read_limited_body(response, operation)
            if not raw:
                raise McpProtocolError(
                    f"MCP server '{self.name}' returned an empty response "
                    f"during {operation} (HTTP {response.status_code})."
                )
            try:
                message = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise McpProtocolError(
                    f"MCP server '{self.name}' returned invalid JSON during {operation}: {exc}"
                ) from None
            outcome = await self._consume_message(message, request_id, operation)
            if outcome is _NO_MATCH:
                raise McpProtocolError(
                    f"MCP server '{self.name}' response does not match request "
                    f"id {request_id} during {operation}."
                )
            return outcome

    async def _read_limited_body(
        self, response: httpx.Response, operation: str
    ) -> bytes:
        """Read a JSON response body, refusing bodies above MAX_RESPONSE_BYTES."""
        declared = response.headers.get("content-length")
        if declared:
            try:
                if int(declared) > MAX_RESPONSE_BYTES:
                    raise McpProtocolError(
                        f"MCP server '{self.name}' response exceeded "
                        f"{MAX_RESPONSE_BYTES} bytes during {operation}."
                    )
            except ValueError:
                pass
        buffer = bytearray()
        async for chunk in response.aiter_bytes():
            buffer.extend(chunk)
            if len(buffer) > MAX_RESPONSE_BYTES:
                raise McpProtocolError(
                    f"MCP server '{self.name}' response exceeded "
                    f"{MAX_RESPONSE_BYTES} bytes during {operation}."
                )
        return bytes(buffer)

    async def _iter_sse_lines(
        self, response: httpx.Response, operation: str
    ) -> AsyncIterator[str]:
        """Yield decoded SSE lines, accepting LF, CRLF and bare CR line endings."""
        buffer = bytearray()
        received = 0
        scan_from = 0
        async for chunk in response.aiter_bytes():
            received += len(chunk)
            if received > MAX_RESPONSE_BYTES:
                raise McpProtocolError(
                    f"MCP server '{self.name}' SSE response exceeded "
                    f"{MAX_RESPONSE_BYTES} bytes during {operation}."
                )
            buffer.extend(chunk)
            while True:
                lf = buffer.find(b"\n", scan_from)
                cr = buffer.find(b"\r", scan_from)
                if cr == -1:
                    terminator = lf
                elif lf == -1:
                    terminator = cr
                else:
                    terminator = min(lf, cr)
                if terminator == -1:
                    scan_from = len(buffer)
                    break
                if buffer[terminator] == 13:
                    if terminator + 1 >= len(buffer):
                        # A CR may be the first half of a CRLF split across chunks.
                        scan_from = terminator
                        break
                    if buffer[terminator + 1] == 10:
                        end = terminator + 2
                    else:
                        end = terminator + 1
                else:
                    end = terminator + 1
                line = bytes(buffer[:terminator])
                del buffer[:end]
                scan_from = 0
                yield line.decode("utf-8", "replace")
        if buffer:
            raw = bytes(buffer)
            if raw.endswith(b"\r"):
                raw = raw[:-1]
            yield raw.decode("utf-8", "replace")

    async def _read_sse_response(
        self, response: httpx.Response, request_id: Any, operation: str
    ) -> Any:
        data_lines: list[str] = []

        async def handle_line(line: str) -> Any:
            if line == "":
                if data_lines:
                    event_text = "\n".join(data_lines)
                    data_lines.clear()
                    return await self._dispatch_sse_event(event_text, request_id, operation)
                return _NO_MATCH
            if line.startswith(":"):
                return _NO_MATCH
            field, separator, value = line.partition(":")
            if field != "data":
                return _NO_MATCH
            if separator and value.startswith(" "):
                value = value[1:]
            data_lines.append(value)
            return _NO_MATCH

        async for line in self._iter_sse_lines(response, operation):
            outcome = await handle_line(line)
            if outcome is not _NO_MATCH:
                return outcome
        if data_lines:
            event_text = "\n".join(data_lines)
            data_lines.clear()
            outcome = await self._dispatch_sse_event(event_text, request_id, operation)
            if outcome is not _NO_MATCH:
                return outcome
        raise McpProtocolError(
            f"MCP server '{self.name}' closed the SSE stream without a response "
            f"for {operation}."
        )

    async def _dispatch_sse_event(
        self, event_text: str, request_id: Any, operation: str
    ) -> Any:
        try:
            message = json.loads(event_text)
        except json.JSONDecodeError as exc:
            raise McpProtocolError(
                f"MCP server '{self.name}' sent an invalid SSE JSON event "
                f"during {operation}: {exc}"
            ) from None
        return await self._consume_message(message, request_id, operation)

    async def _consume_message(
        self, message: Any, request_id: Any, operation: str
    ) -> Any:
        if isinstance(message, list):
            for item in message:
                if isinstance(item, dict):
                    outcome = await self._consume_message(item, request_id, operation)
                    if outcome is not _NO_MATCH:
                        return outcome
            return _NO_MATCH
        if not isinstance(message, dict):
            raise McpProtocolError(
                f"MCP server '{self.name}' sent a non-object message during {operation}."
            )
        if (
            "method" in message
            and "id" in message
            and "result" not in message
            and "error" not in message
        ):
            await self._reject_server_request(message["id"])
            return _NO_MATCH
        if message.get("id") != request_id:
            return _NO_MATCH
        if "error" in message:
            code, message_text = _format_rpc_error(message["error"])
            raise McpRpcError(code, message_text)
        if "result" in message:
            return message["result"]
        raise McpProtocolError(
            f"MCP server '{self.name}' sent a response without result or error "
            f"during {operation}."
        )

    async def _reject_server_request(self, request_id: Any) -> None:
        """Answer server-initiated JSON-RPC requests with Method not found."""
        try:
            await self._post(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": -32601,
                        "message": "Method not found: client does not support server requests",
                    },
                },
                expect_response=False,
                operation="reject server request",
            )
        except Exception:
            pass

    async def _read_snippet(
        self, response: httpx.Response, limit: int = 2048
    ) -> str:
        buffer = bytearray()
        try:
            async for chunk in response.aiter_bytes():
                buffer.extend(chunk)
                if len(buffer) >= limit:
                    break
        except Exception:
            pass
        text = bytes(buffer[:limit]).decode("utf-8", "replace")
        return " ".join(text.split())

    def _http_error(self, status: int, snippet: str, operation: str) -> McpError:
        if status in (401, 403):
            return McpConnectionError(
                f"MCP server '{self.name}' rejected authentication (HTTP {status}) "
                f"during {operation}; check the configured headers and environment variables."
            )
        if status == 404 and self.session_id:
            return McpConnectionError(
                f"MCP server '{self.name}' returned HTTP 404 during {operation}; "
                "the MCP session may have expired or the endpoint may have changed."
            )
        if status == 406:
            return McpConnectionError(
                f"MCP server '{self.name}' rejected the client's Accept header "
                f"(HTTP 406) during {operation}."
            )
        detail = f": {snippet[:200]}" if snippet else ""
        return McpConnectionError(
            f"MCP server '{self.name}' returned HTTP {status} during {operation}{detail}"
        )
