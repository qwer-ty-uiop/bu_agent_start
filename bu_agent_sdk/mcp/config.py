"""Configuration for Streamable HTTP MCP servers.

Config file format (JSON):

    {
      "mcpServers": {
        "microsoft-learn": {
          "url": "https://learn.microsoft.com/api/mcp",
          "timeout": 30
        },
        "remote-with-auth": {
          "url": "https://your-mcp-server.example.com/mcp",
          "headers": {"Authorization": "Bearer ${MCP_TOKEN}"}
        }
      }
    }

Header values and URLs may reference environment variables with `${NAME}`.
Secrets are expanded at runtime and never logged or echoed in errors.
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

DEFAULT_TIMEOUT = 30.0
DEFAULT_CONFIG_FILENAME = "mcp_servers.json"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_HEADER_NAME_PATTERN = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_SUPPORTED_TYPES = {"streamable-http", "http"}


class McpConfigError(ValueError):
    """Raised when the MCP config file cannot be read or is structurally invalid."""


@dataclass
class McpServerConfig:
    """Validated configuration for one MCP server."""

    name: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = DEFAULT_TIMEOUT

    def safe_url(self) -> str:
        """Return the URL with credentials and query parameters removed for display."""
        parts = urlsplit(self.url)
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = host
        if parts.port is not None:
            netloc = f"{host}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


@dataclass
class McpConfig:
    """Result of loading a config file: valid servers plus non-fatal warnings."""

    servers: list[McpServerConfig] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    path: Path | None = None


def _expand_env(text: str, *, server: str, field_name: str) -> tuple[str | None, str | None]:
    """Expand ${VAR} placeholders; return (expanded, error). Error names the var only."""
    missing: list[str] = []

    def replace(match: re.Match[str]) -> str:
        var = match.group(1)
        value = os.environ.get(var)
        if not value:
            missing.append(var)
            return ""
        return value

    expanded = _ENV_PATTERN.sub(replace, text)
    if missing:
        names = ", ".join(sorted(set(missing)))
        return (
            None,
            f"MCP server '{server}': environment variable(s) {names} referenced by "
            f"{field_name} are not set; server skipped.",
        )
    return expanded, None


def _validate_headers(
    raw_headers: Any, *, server: str
) -> tuple[dict[str, str], list[str]]:
    headers: dict[str, str] = {}
    warnings: list[str] = []
    if raw_headers is None:
        return headers, warnings
    if not isinstance(raw_headers, dict):
        return {}, [f"MCP server '{server}': 'headers' must be an object; ignored."]

    for raw_name, raw_value in raw_headers.items():
        if not isinstance(raw_name, str) or not _HEADER_NAME_PATTERN.match(raw_name):
            return {}, [f"MCP server '{server}': invalid header name in 'headers'; server skipped."]
        if not isinstance(raw_value, str):
            return {}, [
                f"MCP server '{server}': header '{raw_name}' must be a string; server skipped."
            ]
        if raw_name.lower() in {"content-type", "accept", "mcp-session-id", "mcp-protocol-version"}:
            warnings.append(
                f"MCP server '{server}': header '{raw_name}' is managed by the client and "
                "will be ignored."
            )
            continue
        value, error = _expand_env(raw_value, server=server, field_name=f"header '{raw_name}'")
        if error:
            return {}, [error]
        assert value is not None
        if "\r" in value or "\n" in value:
            return {}, [
                f"MCP server '{server}': header '{raw_name}' contains a line break; server skipped."
            ]
        headers[raw_name] = value
    return headers, warnings


def _parse_server(name: str, entry: Any) -> tuple[McpServerConfig | None, list[str]]:
    warnings: list[str] = []
    if not isinstance(name, str) or not name.strip():
        return None, ["MCP config contains an empty server name; entry skipped."]
    name = name.strip()
    if not isinstance(entry, dict):
        return None, [f"MCP server '{name}': entry must be an object; server skipped."]

    if entry.get("enabled") is False:
        return None, []

    transport = entry.get("type", entry.get("transport", "streamable-http"))
    if not isinstance(transport, str) or transport.lower() not in _SUPPORTED_TYPES:
        return None, [
            f"MCP server '{name}': unsupported transport {transport!r}; only "
            "Streamable HTTP URLs are supported, server skipped."
        ]

    raw_url = entry.get("url")
    if not isinstance(raw_url, str) or not raw_url.strip():
        return None, [f"MCP server '{name}': missing 'url'; server skipped."]
    url, error = _expand_env(raw_url.strip(), server=name, field_name="url")
    if error:
        return None, [error]
    assert url is not None
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        return None, [
            f"MCP server '{name}': 'url' must be an http:// or https:// URL; server skipped."
        ]
    if parts.username or parts.password or parts.query or parts.fragment:
        warnings.append(
            f"MCP server '{name}': URL contains credentials, query parameters or a fragment; "
            "keep secrets in 'headers' via ${ENV_VAR} instead."
        )

    raw_timeout = entry.get("timeout", DEFAULT_TIMEOUT)
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
        warnings.append(
            f"MCP server '{name}': invalid timeout {raw_timeout!r}; using {DEFAULT_TIMEOUT:g}s."
        )
        timeout = DEFAULT_TIMEOUT
    elif raw_timeout <= 0 or raw_timeout > 3600:
        warnings.append(
            f"MCP server '{name}': timeout must be between 0 and 3600 seconds; "
            f"using {DEFAULT_TIMEOUT:g}s."
        )
        timeout = DEFAULT_TIMEOUT
    else:
        timeout = float(raw_timeout)

    headers, header_warnings = _validate_headers(entry.get("headers"), server=name)
    warnings.extend(header_warnings)
    if header_warnings and not headers and entry.get("headers") is not None:
        # Header validation errors return an empty dict; treat as skip only if the
        # error message mentions "skipped".
        if any(w.rstrip().endswith("server skipped.") for w in header_warnings):
            return None, warnings

    return (
        McpServerConfig(name=name, url=url, headers=headers, timeout=timeout),
        warnings,
    )


def load_mcp_config(path: Path | str) -> McpConfig:
    """Load and validate an MCP config file.

    Raises:
        McpConfigError: when the file is missing, unreadable, invalid JSON, or
            lacks an ``mcpServers`` object. Invalid individual servers are reported
            in ``McpConfig.warnings`` and skipped so other servers still work.
    """
    config_path = Path(path)
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise McpConfigError(f"MCP config file not found: {config_path}") from None
    except OSError as exc:
        raise McpConfigError(f"Cannot read MCP config file {config_path}: {exc}") from None
    except UnicodeDecodeError as exc:
        raise McpConfigError(f"MCP config file {config_path} is not valid UTF-8: {exc}") from None

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise McpConfigError(f"Invalid JSON in MCP config file {config_path}: {exc}") from None
    if not isinstance(data, dict):
        raise McpConfigError(
            f"Invalid MCP config file {config_path}: top-level value must be an object."
        )

    servers_raw = data.get("mcpServers")
    if servers_raw is None:
        servers_raw = data.get("servers")
    if servers_raw is None:
        raise McpConfigError(
            f"Invalid MCP config file {config_path}: missing 'mcpServers' object."
        )
    if not isinstance(servers_raw, dict):
        raise McpConfigError(
            f"Invalid MCP config file {config_path}: 'mcpServers' must be an object."
        )

    result = McpConfig(path=config_path)
    for name, entry in servers_raw.items():
        if not isinstance(name, str):
            result.warnings.append("MCP config contains a non-string server name; entry skipped.")
            continue
        server, warnings = _parse_server(name, entry)
        result.warnings.extend(warnings)
        if server is not None:
            result.servers.append(server)
    return result
