# BU Agent CLI

BU Agent CLI 是一个用 Python 编写的命令行编程助手。你可以用自然语言描述任务，让模型搜索项目、阅读和修改文件、执行命令，并用待办列表跟踪进度。

## 快速开始

在项目根目录打开 PowerShell，使用 Python 3.10 或更高版本。新环境可用以下命令安装依赖。

```powershell
python -m pip install pydantic openai httpx prompt-toolkit rich python-dotenv anyio
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

可选：安装 `charset-normalizer` 可启用统计编码检测，用于读取非 UTF-8 文本与命令输出；未安装时自动回退到固定候选编码。

```powershell
python -m pip install "charset-normalizer>=3.0.0"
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
```

可以输入“在 hello.txt 中写入你好，然后重新读取文件并告诉我内容”，或输入 `/project-analysis 整理项目结构并生成报告`。输入 `exit` 或 `quit` 退出。可用 `--model` 临时指定模型。

**使用范围**　文件工具有基本的路径检查。命令工具以当前用户权限执行，工作目录无法隔离系统访问。工具结果可能发送至模型服务。请在隔离的测试环境中使用，避免接触敏感文件。

## 一轮对话如何运行

命令行将用户请求交给 Agent。模型根据任务和工具说明选择下一步操作。Agent 执行工具，把结果加入对话，再请求模型。这个过程称为 Agent Loop，一轮任务可能包含多次模型调用。

## 内置工具

| 工具 | 用途 |
| --- | --- |
| `glob_search`、`grep` | 按文件名模式查找文件、按正则表达式搜索内容 |
| `read`、`write`、`edit`、`delete`、`move` | 读取、写入、替换、删除或移动文件 |
| `bash`、`bash_poll` | 调用系统 Shell 执行命令，轮询或取消后台会话 |
| `skill_load` | 按需加载 Skill 的 `SKILL.md` 或附属资源，超长内容按行分页续读 |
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
- `skill_load`：按技能名加载 `SKILL.md`（省略 `resource`），或传相对路径读取 `templates/`、`references/` 等附属资源；路径限制在该技能目录内。正文超过 12000 字符时按行返回首批内容并给出下一 `offset` 续读提示（`offset` 从 1 开始），无需依赖 `read`，沙盒外的内置 Skill 也能完整读取。
- `todo_read` / `todo_write` / `done`：待办项需包含 `content`、`status`（`pending`/`in_progress`/`completed`，最多一项进行中）、`activeForm`，非法数据整批拒绝；`done` 汇总已完成与仍待处理的事项。

### 性能要点

- **搜索遍历**：`glob_search` / `grep` 使用 `os.scandir` 遍历并在下探前剪枝 `.git`、`__pycache__`；遍历结果自带相对路径，匹配与输出阶段不再为每个文件创建 `Path` 对象或调用 `relative_to()`（这是此前 glob/grep 的主要 Python 开销之一）。
- **grep 执行**：小文件读取与匹配通过共享线程池并发；无正则元字符的查询走字面量子串快速路径；正则查询先做整文件预过滤再逐行匹配；二进制文件在读取前用 64KB 采样快速拒绝，避免昂贵的编码检测。扫描阶段只返回轻量的命中行号与匹配列区间，最终只为 `offset`/`limit` 选中的那一页生成片段文本，页码之外的命中只计数不格式化；片段直接复用匹配区间，不再对命中行二次执行正则搜索（仿 Codex 的按需计算/只物化 Top-N 结果）。
- **read 执行**：纯 LF 的 UTF-8 文件按 `offset` 从较近的一端切片，不构造整份行列表；CRLF / 特殊分隔符文件保持 `splitlines()` 语义；小文件同步读取，大文件放到线程池执行；`read_text_safe` 直接接受字符串路径并 `open()`，避免逐文件构造 `Path`。
- **edit 执行**：用 `str.count` 统计匹配次数、只计算需要展示的行号；diff 仅比较改动附近的一小段并修正 hunk 行号，不再对整份大文件做序列比较；LF 文件跳过换行归一化与多趟换行统计的快速路径。
- **工具框架**：`@tool` 在构造时缓存函数签名与类型注解，每次调用不再重复执行 `inspect.signature` / `get_type_hints`；文件与搜索类阻塞操作通过 `asyncio.to_thread` 执行，使同一轮的多个工具调用可以并发运行。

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

## 源码导读

| 路径 | 职责 |
| --- | --- |
| `main.py` | 解析启动参数，创建模型、工作区和 Agent |
| `cli/app.py` | 接收终端输入，展示执行事件 |
| `tools/__init__.py` | 汇总注册工具 |
| `tools/sandbox.py` | 管理工作目录和路径检查 |
| `tools/common.py` | 编码检测、截断控制与唯一匹配替换内核 |
| `bu_agent_sdk/agent/service.py` | 协调模型请求、工具执行和上下文管理 |
| `bu_agent_sdk/llm/` | 封装模型接口和消息格式 |
| `bu_agent_sdk/tools/` | 提供工具装饰器和依赖注入 |
| `bu_agent_sdk/skills/` | 发现 Skill、渲染目录摘要、按需加载正文与资源 |
