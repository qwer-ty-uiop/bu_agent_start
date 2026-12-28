## MCP tools
- Tools named `mcp__<server>__<tool>` come from external MCP servers connected over Streamable HTTP. Use them like any other tool when the task needs that service, and base your next step on their returned content.
- If an MCP tool reports a timeout, connection failure, or tool error, explain the problem or fall back to local tools; do not retry in a loop.
