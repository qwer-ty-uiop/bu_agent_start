# BU Agent CLI

BU Agent CLI 是一个用 Python 编写的命令行编程助手。你可以用自然语言描述任务，让模型搜索项目、阅读和修改文件、执行命令，并用待办列表跟踪进度。

## 快速开始

在项目根目录打开 PowerShell，使用 Python 3.10 或更高版本。新环境可用以下命令安装依赖。

```powershell
python -m pip install pydantic openai httpx prompt-toolkit rich python-dotenv anyio
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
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
```

可以输入“在 hello.txt 中写入你好，然后重新读取文件并告诉我内容”。输入 `exit` 或 `quit` 退出。可用 `--model` 临时指定模型。

**使用范围**　文件工具有基本的路径检查。命令工具以当前用户权限执行，工作目录无法隔离系统访问。工具结果可能发送至模型服务。请在隔离的测试环境中使用，避免接触敏感文件。

## 一轮对话如何运行

命令行将用户请求交给 Agent。模型根据任务和工具说明选择下一步操作。Agent 执行工具，把结果加入对话，再请求模型。这个过程称为 Agent Loop，一轮任务可能包含多次模型调用。

## 内置工具

| 工具 | 用途 |
| --- | --- |
| `glob_search`、`grep` | 按文件名模式查找文件、按正则表达式搜索内容 |
| `read`、`write`、`edit` | 读取、写入文件或替换文本 |
| `bash` | 调用系统 Shell 执行命令 |
| `todo_read`、`todo_write` | 查看和更新待办事项 |
| `done` | 标记任务完成 |

## 源码导读

| 路径 | 职责 |
| --- | --- |
| `main.py` | 解析启动参数，创建模型、工作区和 Agent |
| `cli/app.py` | 接收终端输入，展示执行事件 |
| `tools/__init__.py` | 汇总注册工具 |
| `tools/sandbox.py` | 管理工作目录和路径检查 |
| `bu_agent_sdk/agent/service.py` | 协调模型请求、工具执行和上下文管理 |
| `bu_agent_sdk/llm/` | 封装模型接口和消息格式 |
| `bu_agent_sdk/tools/` | 提供工具装饰器和依赖注入 |
