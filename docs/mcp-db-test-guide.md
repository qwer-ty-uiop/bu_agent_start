# 数据库 MCP 服务测试案例

本文记录使用仓库自带的只读数据库 MCP 服务（`servers/db_mcp_server.py`）完成一次端到端测试的完整流程：创建 SQLite 示例库 → 启动 MCP 服务 → 启动 Agent → 在对话中调用 MCP 工具查询数据。

相关文件：

| 文件 | 说明 |
| --- | --- |
| `mcp_servers.json` | 已提交到仓库，默认指向本地数据库 MCP 服务 `http://127.0.0.1:8765/mcp` |
| `servers/db_mcp_server.py` | 只读数据库 MCP 服务（Streamable HTTP + SQLAlchemy） |
| `data/app.db` | 测试用 SQLite 数据库（运行时生成，已加入 `.gitignore`，无需提交） |

## 前置条件

- 在项目根目录操作：`F:\codeRepository\bu_agent_start`
- Python 3.10 及以上，且已安装项目核心依赖（见 README「快速开始」）
- 安装数据库 MCP 服务依赖：

```powershell
python -m pip install "sqlalchemy>=2.0"
```

> 如果当前 `python` 命令指向的版本没有项目依赖，可将下文的 `python` 替换为 `py -3.11`。

## 步骤 1：创建测试数据库

在 PowerShell 中执行：

```powershell
New-Item -ItemType Directory -Force .\data | Out-Null
@'
import sqlite3

c = sqlite3.connect("data/app.db")
c.executescript(
    "CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT);"
    "CREATE TABLE IF NOT EXISTS orders(id INTEGER PRIMARY KEY, user_id INTEGER, amount REAL);"
    "INSERT INTO users(name) VALUES ('Alice'), ('Bob');"
    "INSERT INTO orders(user_id, amount) VALUES (1, 99.5), (1, 20.0), (2, 15.0);"
)
c.commit()
c.close()
'@ | python -
```

执行后生成 `data/app.db`，包含：

- `users`：`Alice`(id=1)、`Bob`(id=2)
- `orders`：`user_id=1, amount=99.5`、`user_id=1, amount=20.0`、`user_id=2, amount=15.0`

## 步骤 2：启动 MCP 服务（终端 A）

新开一个 PowerShell 终端，保持运行：

```powershell
cd F:\codeRepository\bu_agent_start
python servers/db_mcp_server.py --database-url sqlite:///./data/app.db
```

预期输出：

```text
bu-agent-db-mcp 0.1.0 listening on http://127.0.0.1:8765/mcp
Database: sqlite:///./data/app.db
Tools: list_tables, describe_table, query (read-only)
Read-only: enforced by database session (sqlite)
Query timeout: 10s (sqlite)
```

该终端不要关闭；需要停止服务时按 `Ctrl+C`。

## 步骤 3：启动 Agent（终端 B）

再开一个 PowerShell 终端：

```powershell
cd F:\codeRepository\bu_agent_start
python main.py --root-dir ./workspace
```

`mcp_servers.json` 已指向本地数据库服务，无需额外参数。启动后的欢迎面板应包含：

```text
MCP: db (3 tools)
```

同时工具列表中会出现：

- `mcp__db__list_tables`
- `mcp__db__describe_table`
- `mcp__db__query`

## 步骤 4：在对话中验证

输入示例：

```text
先看看数据库里有哪些表，再统计每个用户的订单数和总金额。
```

预期 Agent 依次调用 `mcp__db__list_tables`、`mcp__db__describe_table`、`mcp__db__query`，得到结果：

| 用户 | 订单数 | 总金额 |
| --- | --- | --- |
| Alice | 2 | 119.5 |
| Bob | 1 | 15.0 |

也可以直接指定工具名测试，例如：

```text
用 mcp__db__query 查询 users 和 orders，按金额从高到低返回用户名和金额。
```

预期返回：

```json
{"columns": ["name", "amount"], "rows": [["Alice", 99.5], ["Alice", 20.0], ["Bob", 15.0]], "row_count": 3, "truncated": false, "truncated_reason": null}
```

## 可选：不启动 Agent，单独验证 MCP 服务

在服务运行期间，另开终端执行以下命令，可直接验证连接、工具发现与一次查询：

```powershell
@'
import asyncio
from bu_agent_sdk.mcp import load_mcp_config, McpManager


async def main():
    config = load_mcp_config("mcp_servers.json")
    manager = McpManager(config.servers)
    await manager.connect()
    print("errors:", manager.errors)
    print("summary:", manager.summary())
    print("tools:", [tool.name for tool in manager.tools])
    tool = next(t for t in manager.tools if t.name.endswith("query"))
    result = await tool.execute(
        sql="SELECT name, amount FROM users JOIN orders ON users.id = orders.user_id ORDER BY amount DESC"
    )
    print("result:", result)
    await manager.aclose()


asyncio.run(main())
'@ | python -
```

预期输出包含：

```text
errors: []
summary: db (3 tools)
tools: ['mcp__db__list_tables', 'mcp__db__describe_table', 'mcp__db__query']
```

## 常见问题

| 现象 | 处理方式 |
| --- | --- |
| 欢迎面板没有 `MCP: db ...` | 确认终端 A 仍在运行；确认 8765 端口未被占用；确认 `mcp_servers.json` 中的 URL 为 `http://127.0.0.1:8765/mcp` |
| 启动服务提示缺少 SQLAlchemy | 执行 `python -m pip install "sqlalchemy>=2.0"` |
| 启动服务提示无法连接数据库 | 确认 `data` 目录与 `data/app.db` 已创建，或改用绝对路径 `sqlite:///F:/codeRepository/bu_agent_start/data/app.db` |
| 提示端口被占用 | 服务端换端口：`--port 8766`，并同步修改 `mcp_servers.json` 中 URL 的端口 |
| 查询被拒绝 | `query` 只允许单条只读 `SELECT` / `WITH ... SELECT`，写操作、DDL、多语句会被拒绝 |

## 清理测试产物

```powershell
# 停止终端 A 的服务（Ctrl+C）后，可删除测试数据库
Remove-Item .\data\app.db
```

`workspace/` 与 `data/` 下的运行时产物无需提交到 Git。

## 附：测试公网示例 MCP 服务

无需本地服务，直接使用示例配置启动 Agent：

```powershell
python main.py --root-dir ./workspace --mcp-config .\mcp_servers.example.json
```

示例包含 `microsoft-learn`、`deepwiki`、`context7` 等公开 Streamable HTTP MCP 服务，需要可用的外网连接。
