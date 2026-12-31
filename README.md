# BU Agent CLI

BU Agent CLI 是一个用 Python 编写的命令行编程助手。你可以用自然语言描述任务，让模型搜索项目、阅读和修改文件、执行命令，并用待办列表跟踪进度。

## 快速开始

在项目根目录打开 PowerShell，使用 Python 3.10 或更高版本。新环境可用以下命令安装依赖。

```powershell
python -m pip install pydantic openai httpx prompt-toolkit rich python-dotenv anyio
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

也可以改为可编辑安装，一次装好核心依赖并启用 `bu-agent` 命令（见「开发与测试」）：

```powershell
python -m pip install -e .
```

可选依赖（按需安装）：

- 安装 `charset-normalizer` 可启用统计编码检测，用于读取非 UTF-8 文本与命令输出；未安装时自动回退到固定候选编码。

```powershell
python -m pip install "charset-normalizer>=3.0.0"
```

- 运行自带的只读数据库 MCP 服务（`servers/db_mcp_server.py`）需要 SQLAlchemy；仅启动 Agent 主程序时不需要。

```powershell
python -m pip install "sqlalchemy>=2.0"
```

在本地 `.env` 中配置支持工具调用的 OpenAI 兼容服务。请勿分享或提交真实密钥。

```dotenv
API_KEY=请替换为你的密钥
LLM_MODEL=GLM-4.7
LLM_BASE_URL=https://open.bigmodel.cn/api/coding/paas/v4
```

启动并指定一个独立的练习目录。目录不存在时程序会自动创建，省略 `--root-dir` 时使用当前目录。

```powershell
python main.py --root-dir ./workspace
python main.py --skill project-analysis   # 启动时预加载指定 Skill
python main.py --root-dir ./workspace --mcp-config .\mcp_servers.json  # 指定 MCP 配置文件
python main.py --session <id>             # 恢复指定的历史会话
python main.py --sessions-dir ./my-sessions  # 指定会话保存目录（默认跟随工作区）
python main.py --context-window 200000    # 覆盖模型上下文窗口（默认查价格表后回退 128000）
python main.py --temperature 0.2 --max-tokens 4096  # 覆盖采样参数
```

可以输入“在 hello.txt 中写入你好，然后重新读取文件并告诉我内容”，或输入 `/project-analysis 整理项目结构并生成报告`。输入 `exit` 或 `quit` 退出。可用 `--model` 临时指定模型。

常用环境变量：

| 变量 | 作用 |
| --- | --- |
| `API_KEY` | OpenAI 兼容服务的密钥（必填） |
| `LLM_MODEL` / `LLM_BASE_URL` | 模型名与接口地址，默认 `GLM-4.7` 与 `https://open.bigmodel.cn/api/coding/paas/v4` |
| `LLM_CONTEXT_WINDOW` | 显式指定上下文窗口（token）；未设置时查询价格表，查不到则回退 128000 并打印一次告警 |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | 采样温度（默认 0.2）与单次最大输出 token（默认 4096） |
| `BU_AGENT_CALCULATE_COST` | 设为 `false` 关闭费用估算（兼容旧变量 `bu_agent_sdk_CALCULATE_COST`） |
| `MCP_CONFIG` | MCP 配置文件路径，覆盖默认的 `mcp_servers.json` |

## 历史会话保存与加载

每轮对话结束后自动保存为工作区 `.sessions/<id>.json`（默认跟随 `--root-dir`，可用 `--sessions-dir` 覆盖；已加入 `.gitignore`，勿提交个人会话记录），包含会话标识、名称、创建/更新时间、消息历史与待办列表；System Prompt 不落盘，恢复时按当前配置重新生成，消息中的密钥等敏感内容在写入前做脱敏。恢复时按 `tool_call` / `tool_result` 配对校验并剔除未完成的调用块，避免重复执行已完成的操作。

| 命令 / 参数 | 作用 |
| --- | --- |
| `/sessions` | 列出已保存会话（id、名称、消息数、更新时间），`*` 标记当前会话 |
| `/new [name]` | 新建并切换到会话（未给名称时用首条消息自动生成） |
| `/open <id>` | 恢复指定会话的消息与待办 |
| `/rename <name>` | 重命名当前会话 |
| `/delete <id>` | 删除指定会话（不可删除当前会话） |
| `/fork [label]` | 复制当前会话上下文创建临时会话并切换过去（多开，不影响主会话） |
| `/temps` | 列出临时会话（id、标签、消息数、运行状态、来源） |
| `/switch <main\|id>` | 切换活跃会话（`main` 或临时会话 id/唯一前缀） |
| `/close [id]` | 关闭临时会话并丢弃其上下文（关闭当前临时会话后切回来源会话） |
| `/usage` | 显示当前会话累计 Token 用量 |
| `/todos` | 显示待办进度 |
| `--session <id>` | 启动时直接恢复指定会话 |
| `--sessions-dir <path>` | 指定会话保存目录（默认 `<工作区>/.sessions`） |

待办列表按会话隔离并随会话一起保存/恢复；切换会话会清空当前内存中的待办并加载目标会话的待办。

**临时会话（多开）**　`/fork [label]` 会把当前活跃会话的上下文深拷贝到一个新的临时 Agent：消息历史、待办与界面输出各自独立，Token 用量单独统计，主会话的历史与持久化文件不会被修改。临时会话只存在于内存中，不写入 `.sessions`，可用 `/fork` 多次创建（默认最多同时保留 8 个），也可以从临时会话继续 fork；每个会话有独立的后台任务，切换后原会话的任务可继续运行，`Ctrl+C` 只中断当前活跃会话。关闭临时会话（`/close`）会取消其任务、终止它的后台 bash 会话并清理待办；退出 CLI 时所有临时会话自动丢弃。临时会话与主会话共享同一工作区文件系统与 MCP 连接，文件写入不是隔离的；`/new`、`/open`、`/rename`（正式会话）、`/delete`、`/sessions` 只作用于主会话，需先 `/switch main`（临时会话的 `/rename` 只修改标签）。TUI 状态栏会显示当前会话标识（`[main]` 或 `[tmp t-xxxx · label]`）。

**交互反馈**　每轮结束后显示本轮与累计 Token 用量、待办进度；运行中按 `Ctrl+C` 可中断当前任务（已完成的部分会保留并写入会话，便于继续），按 `Ctrl+D` 或输入 `exit` 退出。

**折叠显示**　交互界面使用全屏 TUI，启动时显示 Welcome 面板与工作区/模型/工具信息。模型思考与工具调用默认折叠为单行摘要，避免输出刷屏。工具调用分两级折叠：第一次展开只显示运行细节（`Args` 参数），返回结果仍保持折叠为一行 `Result` 摘要，再次点击/按 `Enter` 才展开结果正文；收起工具块后结果会自动恢复折叠。用鼠标点击摘要行或展开后的内容即可展开或收起；也可以用 `Shift+↑` / `Shift+↓` 在可折叠块、已展开工具块的结果摘要与底部输入框之间切换聚焦（会自动滚动到选中目标）：选中目标时按 `Enter` 展开或收起，选中输入框时输入并 `Enter` 发送（开始输入会自动把光标移回输入框）；普通 `↑` / `↓` 用于切换已提交的历史输入（按 `Enter` 发送后自动记入历史）；在 Windows 10 的 ConPTY 终端（如 VS Code 集成终端）中鼠标滚轮会被终端转换成 `↑` / `↓` 方向键，无法与真实方向键区分，此时 `↑` / `↓`（以及滚轮）用于滚动页面，历史输入改用 `Ctrl+P` / `Ctrl+N`（底部提示栏会按当前终端显示对应按键）。内容超出屏幕后可用鼠标滚轮、`PageUp` / `PageDown` 翻页（滚轮只滚动页面，不会切换选中块或输入焦点），输入框为空时 `Home` / `End`（或任意时刻 `Ctrl+Home` / `Ctrl+End`）跳到顶部/底部；滚动查看历史时不会自动跟随新输出，也不会再自动选中新出现的块（即使当前内容还没超出一屏，向上滚轮也会立即暂停跟随与自动选中），回到底部或发送新消息后恢复自动跟随。`Ctrl+C` 在输入框有内容时先清空输入，输入为空时中断正在运行的任务。非 TTY 环境（如管道输入）自动回退为逐行输入模式，并输出折叠后的纯文本摘要。

**使用范围**　文件工具（`read`/`write`/`edit`/`delete`/`move`/`glob_search`/`grep`）只做路径范围检查，把操作限制在工作区目录内；这不是操作系统级安全边界。命令工具 `bash` 以当前用户权限执行任意命令，不受该路径检查约束。工具结果可能发送至模型服务。请在隔离的测试环境中使用，避免接触敏感文件。

## 一轮对话如何运行

命令行将用户请求交给 Agent。模型根据任务和工具说明选择下一步操作。Agent 执行工具，把结果加入对话，再请求模型。这个过程称为 Agent Loop，一轮任务可能包含多次模型调用。

## 上下文管理

- **工具结果保留**：`glob_search`、`grep`、`bash`、`bash_poll` 以及 MCP 工具的结果标记为 `ephemeral`，每个工具只保留最近若干条输出，并受全局字符预算约束，超出的旧结果折叠为带工具名、原始大小与开头预览的占位符；完全相同的长工具结果只保留最新一份，旧副本折叠为重复标记。`read` 等作为编辑依据的工具结果默认保留原文，但重复读取同一内容时也会折叠旧副本。若配置了 `ephemeral_storage_path`，完整输出会先落盘再折叠。
- **压缩输入清理**：生成摘要前会折叠重复的长工具结果、把超长工具结果截断为「开头 + 结尾 + 省略标记」，并在预估输入接近上下文窗口时从最旧的完整轮次开始丢弃；如果模型仍返回上下文超限错误，会继续丢弃最旧轮次并重试。
- **长对话压缩**：当 token 用量达到模型上下文窗口的 80% 时自动压缩历史。摘要采用交接式提示词，聚焦当前进度与关键决策、约束与用户偏好、下一步、关键路径/命令/错误等引用，并明确要求合并更新旧摘要、不复制原始工具输出、不跨章节重复事实。摘要消息带有固定前缀（`SUMMARY_PREFIX`），用于识别和去重，后续压缩会合并更新而不是保留多份旧摘要。压缩后保留 System Prompt，并额外保留近期若干轮对话（默认约 20000 tokens，可用 `CompactionConfig.retained_context_tokens` 调整），避免精确请求和近期工具结果被摘要丢失；上下文窗口优先取 `--context-window` / `LLM_CONTEXT_WINDOW`，其次查询模型价格表（`max_input_tokens` 或 `max_tokens`），都取不到时回退 128000 并打印一次告警。

## 内置工具

| 工具 | 用途 |
| --- | --- |
| `glob_search`、`grep` | 按文件名模式查找文件、按正则表达式搜索内容 |
| `read`、`write`、`edit`、`delete`、`move` | 读取、写入、替换、删除或移动文件 |
| `bash`、`bash_poll` | 调用系统 Shell 执行命令，轮询或取消后台会话 |
| `skill_load` | 按需加载 Skill 的 `SKILL.md` 或附属资源，超长内容按行分页续读 |
| `subagent` | 把独立子任务委派给隔离子代理，返回最终报告 |
| `todo_read`、`todo_write` | 查看和更新待办事项 |
| `done` | 标记任务完成 |

工具采用统一的分页与状态反馈：被截断的结果会附带总数与续查 `offset`，读取失败的文件会列出原因，不会静默跳过。

- `read`：`offset`（从 1 开始）与 `limit`（默认 200，上限 500）分段读取，建议先用 `grep`/`glob_search` 定位。
- `write`：`mode` 可选 `create`（默认，拒绝覆盖已有文件）、`overwrite`（全量重写）、`replace`（配合 `old_string` 按指定文本局部替换，可加 `replace_all`）。
- `edit`：`old_string` 默认要求唯一匹配，多处匹配时给出行号并提示扩大上下文或传 `replace_all=True`；成功后返回简短 diff。
- `glob_search` / `grep`：支持 `limit`、`offset` 分页；`grep` 另支持 `context_lines`、`case_sensitive`，并展示命中位置附近的文本窗口。
- `delete` / `move`：删除单个文件，或在沙盒内移动/重命名文件；不处理目录，目标已存在时 `move` 默认拒绝（可传 `overwrite=True`）。
- `bash`：分别返回退出码、STDOUT、STDERR，支持 `timeout`、`yield_time` 与 `max_output_chars`，输出头尾保留并自动检测编码；超过 `yield_time` 仍在运行的命令转入后台并返回 `session_id`。
- `bash_poll`：按 `session_id` 获取后台命令的新输出与状态，传 `cancel=True` 终止进程。
- `skill_load`：按技能名加载 `SKILL.md`（省略 `resource`），或传相对路径读取 `templates/`、`references/` 等附属资源；路径限制在该技能目录内。正文超过 12000 字符时按行返回首批内容并给出下一 `offset` 续读提示（`offset` 从 1 开始）；单行本身超过一页时用 `char_offset` 在该行内继续，直到整行读完。无需依赖 `read`，沙盒外的内置 Skill 也能完整读取。
- `subagent`：`prompt` 传入完整自包含的子任务说明，可选 `description` 作为任务标签、`mode="general"`（默认，可读写文件/执行命令）或 `mode="explore"`（只读：`read`/`glob_search`/`grep`/`skill_load`）、`max_steps`（默认 40，上限 200）。子代理拥有独立消息历史、独立 todo 与独立 bash 后台会话，共享同一工作区，不能递归调用 `subagent`；结束后只把最终报告返回给父代理（超长时保留头尾并截断为 12000 字符）。父代理在子代理执行期间会阻塞其他工具调用，避免并发写冲突。
- `todo_read` / `todo_write` / `done`：待办项需包含 `content`、`status`（`pending`/`in_progress`/`completed`，最多一项进行中）、`activeForm`，非法数据整批拒绝；`done` 汇总已完成与仍待处理的事项。

### 性能要点

- **搜索遍历**：`glob_search` / `grep` 使用 `os.scandir` 遍历并在下探前剪枝 `.git`、`__pycache__`；遍历结果自带相对路径，匹配与输出阶段不再为每个文件创建 `Path` 对象或调用 `relative_to()`（这是此前 glob/grep 的主要 Python 开销之一）。符号链接（文件和目录）不会被跟随，避免读取工作区外的目标。
- **grep 执行**：小文件读取与匹配通过共享线程池并发；无正则元字符的查询走字面量子串快速路径；正则查询先做整文件预过滤再逐行匹配；二进制文件在读取前用 64KB 采样快速拒绝，避免昂贵的编码检测。线程池同时最多保留有界数量的在途任务（按输入顺序取回结果），大仓库不会一次性提交全部文件。扫描阶段只返回轻量的命中行号与匹配列区间，最终只为 `offset`/`limit` 选中的那一页生成片段文本，页码之外的命中只计数不格式化；片段直接复用匹配区间，不再对命中行二次执行正则搜索（仿 Codex 的按需计算/只物化 Top-N 结果）。
- **read 执行**：纯 LF 的 UTF-8 文件按 `offset` 从较近的一端切片，不构造整份行列表；CRLF / 特殊分隔符文件保持 `splitlines()` 语义；小文件同步读取，大文件放到线程池执行；`read_text_safe` 直接接受字符串路径并 `open()`，避免逐文件构造 `Path`。
- **edit 执行**：用 `str.count` 统计匹配次数、只计算需要展示的行号；diff 仅比较改动附近的一小段并修正 hunk 行号，不再对整份大文件做序列比较；LF 文件跳过换行归一化与多趟换行统计的快速路径。
- **工具框架**：`@tool` 在构造时缓存函数签名与类型注解，每次调用不再重复执行 `inspect.signature` / `get_type_hints`；文件与搜索类阻塞操作通过 `asyncio.to_thread` 执行，使同一轮的多个工具调用可以并发运行。
- **并发写安全**：同一轮的多个工具调用仍会并发执行，但按工具声明区分共享/独占：`read`、`glob_search`、`grep`、`skill_load`、`todo_read` 只读，可彼此并行；`write`、`edit`、`delete`、`move`、`bash` 和 MCP 工具默认独占执行，独占期间不运行其他工具，因此并发编辑同一文件不会丢更新。门控按 Agent 实例隔离，子代理使用自己的门控，不会与父代理互相阻塞；门控只在当前进程内生效，不锁文件或目录，不影响其他进程或客户端。

## Skill 系统

采用 Codex 式的**三阶段渐进加载**：启动时只把各 Skill 的 `name` 与 `description` 注入 System Prompt；模型判断任务匹配后通过 `skill_load` 读取完整 `SKILL.md`；需要模板或参考资料时再按需读取对应附属文件。

```text
skills/
├── project-analysis/
│   ├── SKILL.md                  # YAML frontmatter + 流程正文
│   └── templates/report.md
└── code-review-checklist/
    ├── SKILL.md
    └── references/checklist.md
```

`SKILL.md` 的 frontmatter 示例：

```markdown
---
name: project-analysis
description: Organize a project's structure: entry points, dependencies, and key modules into a report.
metadata:
  short-description: Analyze project structure and generate a report
---
```

- `name`、`description` 必填；`description` 应写明「做什么、何时适用」，便于模型准确选择。新增符合约定的 Skill 目录后重启即可使用，无需改核心代码。
- 格式错误、重名或资源缺失只会跳过该 Skill 并打印警告，不影响其他 Skill。
- 三种使用方式：模型根据任务自主选择、启动时 `--skill <name>` 预加载、交互中输入 `/<name> [任务描述]` 直接指定（技能名直接作为命令，无需额外前缀）。
- 运行时同时扫描项目内置 `skills/` 与 `--root-dir` 下的 `skills/`。

## MCP 接入（Streamable HTTP）

`bu_agent_sdk/mcp/` 实现了一个基于 `httpx` 的 Streamable HTTP MCP 客户端，不需要额外依赖。启动时读取配置文件，连接每个 MCP 服务，自动拉取 `tools/list` 并注册为 Agent 工具；模型可以像使用本地工具一样调用它们，调用结果会进入 Agent Loop 供模型继续处理。

### 配置

默认读取项目根目录的 `mcp_servers.json`（已提交到仓库，内置指向本地只读数据库服务的配置；如需接入其他服务可参考 `mcp_servers.example.json`，**不要写入真实密钥**，认证头用 `${ENV_VAR}` 占位）；可通过 `--mcp-config <路径>` 或环境变量 `MCP_CONFIG` 指定其他路径。示例：

```json
{
  "mcpServers": {
    "microsoft-learn": {
      "type": "streamable-http",
      "url": "https://learn.microsoft.com/api/mcp",
      "timeout": 30
    },
    "deepwiki": {
      "type": "streamable-http",
      "url": "https://mcp.deepwiki.com/mcp",
      "timeout": 30
    },
    "context7": {
      "type": "streamable-http",
      "url": "https://mcp.context7.com/mcp",
      "timeout": 30
    },
    "remote-with-auth": {
      "type": "streamable-http",
      "url": "https://your-mcp-server.example.com/mcp",
      "headers": {
        "Authorization": "Bearer ${MCP_TOKEN}"
      },
      "timeout": 30,
      "enabled": false
    }
  }
}
```

- `url` 必填，支持 `http://` 与 `https://`；`type` 默认 `streamable-http`（也接受 `http`）。
- `headers` 用于认证或其他自定义请求头，值支持 `${ENV_VAR}` 占位符，启动时从环境变量展开。**不要把真实密钥写进配置文件**；缺少环境变量时只跳过该服务并提示变量名，不输出变量值。错误信息和日志也不会打印请求头。
- `timeout` 是单次 HTTP 请求的超时秒数（默认 30）；`enabled: false` 可暂时禁用一个服务。
- 单个服务配置错误、连接失败、认证失败或超时只会跳过该服务，其他 MCP 服务与本地工具仍可正常使用。

示例中的 `microsoft-learn`、`deepwiki`、`context7` 都是无需认证的公开 Streamable HTTP MCP 服务；`remote-with-auth` 默认禁用，用来演示如何通过环境变量注入认证头（设置 `$env:MCP_TOKEN="..."` 后把 `enabled` 改为 `true` 即可启用）。

### 启动与验证

仓库自带的 `mcp_servers.json` 已指向本地数据库服务（`http://127.0.0.1:8765/mcp`）。先按下一节启动数据库服务，再另开终端运行 Agent：

```powershell
python main.py --root-dir ./workspace
```

如果想试用示例中的公开 MCP 服务，可复制 `mcp_servers.example.json` 为 `mcp_servers.json` 或通过 `--mcp-config` 指定示例文件。

启动时客户端会并发连接配置中的服务并拉取工具列表。欢迎面板会显示类似 `MCP: microsoft-learn (3 tools), deepwiki (3 tools), context7 (2 tools)` 的摘要，模型即可调用 `mcp__microsoft-learn__microsoft_docs_search`、`mcp__deepwiki__ask_wiki_question`、`mcp__context7__query-docs` 等工具。例如输入：

```text
用微软文档工具查一下 Model Context Protocol 的接入方式。
```

### 数据库 MCP 服务（自带）

`servers/db_mcp_server.py` 是一个可直接运行的只读数据库 MCP Server（Streamable HTTP），基于 SQLAlchemy 适配不同数据库：同一套代码可用于 SQLite、PostgreSQL、MySQL/MariaDB、SQL Server、Oracle 等 SQLAlchemy 支持的数据库，只需安装对应驱动并换 `DATABASE_URL`。提供三个工具：

| 工具 | 作用 |
| --- | --- |
| `list_tables` | 列出表、视图（可选 `schema`） |
| `describe_table` | 查看表的列、类型、可空、默认值、主键、外键、索引 |
| `query` | 执行单条只读标准 SQL（`SELECT` 或 `WITH ... SELECT`），支持 `:name` 命名参数与 `limit`（默认 100，最大 500） |

```powershell
# 安装依赖（SQLAlchemy 只在数据库服务这里需要；SQLite 驱动为 Python 内置）
python -m pip install "sqlalchemy>=2.0"
# 其他数据库再装各自驱动，例如：
#   PostgreSQL: python -m pip install "psycopg[binary]"   -> postgresql+psycopg://user:pass@host:5432/dbname
#   MySQL:      python -m pip install pymysql             -> mysql+pymysql://user:pass@host:3306/dbname

# 可选：创建一个带示例表的 SQLite 数据库用于测试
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

# 启动服务（也可用环境变量 DATABASE_URL）；默认监听 http://127.0.0.1:8765/mcp
python servers/db_mcp_server.py --database-url sqlite:///./data/app.db
```

在 `mcp_servers.json` 中加入该服务后正常启动 Agent（完整的本地测试流程见 [`docs/mcp-db-test-guide.md`](docs/mcp-db-test-guide.md)）：

```json
{
  "mcpServers": {
    "db": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:8765/mcp",
      "timeout": 30
    }
  }
}
```

欢迎面板会显示 `MCP: db (3 tools)`，模型可用 `mcp__db__list_tables`、`mcp__db__describe_table`、`mcp__db__query`。例如可以说：“先看看数据库里有哪些表，再帮我统计每个用户的订单数和总金额。”

- **只读限制**：`query` 只接受单条标准 SQL（`SELECT` 或 `WITH ... SELECT`），不识别数据库方言扩展：按标准 SQL 词法校验（字符串内用 `''` 转义引号、反斜杠按普通字符处理、不把 `#` 当注释），并拒绝 MySQL 风格的 `/*! ... */` 可执行注释；常见的写操作、DDL、多语句、`SELECT ... INTO` 等会在发送前被拒绝。真正的安全边界在数据库会话层：SQLite 设置 `PRAGMA query_only=ON`，PostgreSQL 设置会话只读事务，MySQL/MariaDB 设置 `SET SESSION TRANSACTION READ ONLY`，每次请求结束回滚；没有会话级只读开关的方言（如 SQL Server、Oracle）启动时会提示改用只有 `SELECT` 权限的账号。
- **结果与错误**：`query` 逐行读取结果，超过 200 KB 预算立即停止取行；返回 `columns`、`rows`、`row_count`、`truncated` 和 `truncated_reason`（因结果大小停止为 `"size"`，已满行数 `limit` 且还有更多行为 `"limit"`）；单个字段超过 4096 字符会截断并标注。数据库报错作为工具错误返回给模型，密码在错误信息中脱敏。
- **资源限制**：最多 8 个查询并发（超出时提示服务繁忙）；SQLite、PostgreSQL、MySQL/MariaDB 上 `query`、`list_tables`、`describe_table` 均受约 10 秒超时保护（SQLite 用进度回调中断，PostgreSQL/MySQL 用语句超时），其他方言没有可移植的超时开关，启动时会打印警告。
- **安全建议**：请使用只有 `SELECT` 权限的数据库账号（纵深防御）；该服务无鉴权，默认只监听 `127.0.0.1`，不要把端口直接暴露到公网。

### 行为说明

- **工具发现与命名**：连接后调用 `tools/list`（支持 `nextCursor` 分页），将注册名统一为 `mcp__<server>__<tool>`（清理非法字符并限制在 64 字符内，冲突时追加哈希）；工具描述注明来源，参数 Schema 原样使用服务端 `inputSchema`，并设置 `strict=False` 以保留可选参数。
- **调用与结果**：模型调用工具时发起 `tools/call`，把 `content` 中的文本、资源链接、内嵌资源转为文字（图片/音频/二进制资源给出类型与大小说明，无 `content` 时回退 `structuredContent`），超过 12000 字符时保留头尾并标注省略量；单个 HTTP 响应体（JSON 或 SSE）超过 2 MB 会中止读取并按协议错误处理；`isError: true` 作为工具错误返回给模型，使其能根据错误信息调整。
- **错误处理**：启动时并发连接各服务，每个服务独立捕获连接失败、超时和协议错误；工具调用超时或服务不可用时，错误会作为 `ToolMessage(is_error=True)` 回到模型，其他工具继续可用。不会自动重试工具调用，避免重复执行有副作用的操作。
- **资源释放**：程序退出时对带 `Mcp-Session-Id` 的会话发送 `DELETE` 终止（best effort），并关闭 HTTP 客户端；在 `main.py` 的 `finally` 中执行。
- **协议范围**：覆盖工具调用所需的 Streamable HTTP 子集（POST JSON-RPC、JSON 或 SSE 响应、会话与协议版本请求头、`tools/list`、`tools/call`、`DELETE`）。暂不包含 GET 服务端主动流、客户端主动 `ping` 探活、sampling/elicitation、resources/prompts 以及 `tools/list_changed` 动态刷新。

## 开发与测试

可编辑安装核心依赖与开发工具，并启用 `bu-agent` 命令：

```powershell
python -m pip install -e ".[dev]"
```

运行单元测试与静态检查（测试覆盖会话配对校验/脱敏、沙盒路径检查、只读 SQL 校验、上下文压缩阈值与告警、bash 后台会话等）：

```powershell
pytest
ruff check .
```

按需安装可选依赖：

```powershell
python -m pip install -e ".[encoding,mcp-db]"   # 编码检测 + 数据库 MCP 服务
python -m pip install -e ".[observability]"      # Laminar (lmnr) 追踪；未安装时追踪装饰器为空操作
```

- 默认模型与接口地址集中定义在 `bu_agent_sdk/config.py`，System Prompt 与 MCP 提示词位于 `prompts/`，便于修改而无需改动代码。
- `LLM_CONTEXT_WINDOW` 未设置且模型不在价格表时，压缩服务会回退 128000 并打印一次告警；建议为自定义模型显式配置该值。

## 源码导读

| 路径 | 职责 |
| --- | --- |
| `main.py` | 解析启动参数，创建模型、工作区和 Agent |
| `prompts/` | System Prompt 与 MCP 提示词 |
| `bu_agent_sdk/config.py` | 默认模型名与接口地址 |
| `tests/` | pytest 单元测试 |
| `cli/app.py` | 接收终端输入，展示执行事件，管理当前会话与临时会话命令 |
| `cli/session_manager.py` | 临时会话（fork）运行时注册、切换、关闭与资源清理 |
| `cli/tui.py` | 全屏折叠 TUI、视口滚动与选中光标 |
| `bu_agent_sdk/agent/service.py` | 协调模型请求、工具执行和上下文管理（含 `Agent.fork()`） |
| `tools/__init__.py` | 汇总注册工具 |
| `tools/subagent.py` | 子代理工具、工具集裁剪与独立上下文创建 |
| `tools/sandbox.py` | 管理工作目录和路径检查 |
| `tools/common.py` | 编码检测、截断控制与唯一匹配替换内核 |
| `bu_agent_sdk/llm/` | 封装模型接口和消息格式 |
| `bu_agent_sdk/tools/` | 提供工具装饰器和依赖注入 |
| `bu_agent_sdk/skills/` | 发现 Skill、渲染目录摘要、按需加载正文与资源 |
| `bu_agent_sdk/mcp/` | 读取 MCP 配置、Streamable HTTP 客户端、工具发现与注册 |
| `bu_agent_sdk/sessions/` | 会话 JSON 存储、消息序列化/脱敏、工具调用配对校验 |
| `servers/db_mcp_server.py` | 只读数据库 MCP Server（Streamable HTTP + SQLAlchemy） |
| `mcp_servers.example.json` | MCP 配置示例（公开服务 + 环境变量认证占位符） |
