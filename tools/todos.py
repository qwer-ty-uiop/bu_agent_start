"""Todo management tools."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError

from bu_agent_sdk.tools import Depends, tool
from tools.sandbox import SandboxContext, get_sandbox_context

VALID_STATUSES = ("pending", "in_progress", "completed")
STATUS_MARKS = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}

# Conversation-scoped todo storage
_todos: dict[str, list[dict]] = {}


def _todo_key(ctx: SandboxContext) -> str:
    """Use the stable conversation id when attached, else the ephemeral session id."""
    return ctx.conversation_id or ctx.session_id


def export_todos(ctx: SandboxContext) -> list[dict]:
    """Return a copy of the current conversation's todos for persistence."""
    return [dict(item) for item in _todos.get(_todo_key(ctx), []) if isinstance(item, dict)]


def import_todos(ctx: SandboxContext, todos: list[dict]) -> None:
    """Restore validated todo items for a conversation, replacing any existing list."""
    validated: list[dict] = []
    for item in todos:
        if not isinstance(item, dict):
            continue
        try:
            validated.append(TodoItem.model_validate(item).model_dump())
        except ValidationError:
            continue
    if validated:
        _todos[_todo_key(ctx)] = validated
    else:
        _todos.pop(_todo_key(ctx), None)


def clear_todos(ctx: SandboxContext) -> None:
    """Drop the in-memory todos for a conversation (e.g. before switching)."""
    _todos.pop(_todo_key(ctx), None)


class TodoItem(BaseModel):
    content: str = Field(min_length=1)
    status: Literal["pending", "in_progress", "completed"]
    activeForm: str = Field(min_length=1)


def _summarize(todos: list[dict]) -> str:
    stats = {status: 0 for status in VALID_STATUSES}
    for item in todos:
        if isinstance(item, dict) and item.get("status") in stats:
            stats[item["status"]] += 1
    return (
        f"{stats['pending']} pending, {stats['in_progress']} in progress, "
        f"{stats['completed']} completed"
    )


@tool("Read current todo list with progress summary", supports_parallel=True)
async def todo_read(
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
) -> str:
    """Get the current todo list.

    Args:
        ctx: Sandbox context injected by the framework.
    """
    todos = _todos.get(_todo_key(ctx), [])
    if not todos:
        return "Todo list is empty"
    lines = [
        f"{i}. {STATUS_MARKS.get(t.get('status'), '[?]')} {t.get('content', '<missing content>')}"
        if isinstance(t, dict)
        else f"{i}. [?] <invalid item>"
        for i, t in enumerate(todos, 1)
    ]
    return "\n".join(lines) + f"\nProgress: {_summarize(todos)}"


@tool("Validate and update the todo list")
async def todo_write(
    todos: list[TodoItem],
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
) -> str:
    """Set the todo list after validating every item.

    Args:
        todos: List of items; each requires content, status (pending/in_progress/completed), and activeForm.
        ctx: Sandbox context injected by the framework.
    """
    validated: list[dict] = []
    errors: list[str] = []
    for index, item in enumerate(todos, 1):
        try:
            validated.append(TodoItem.model_validate(item).model_dump())
        except ValidationError as exc:
            detail = "; ".join(
                f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            )
            errors.append(f"Item {index}: {detail}")
    if errors:
        return "Invalid todo list; nothing was saved:\n" + "\n".join(errors)

    in_progress = [
        index for index, item in enumerate(validated, 1) if item["status"] == "in_progress"
    ]
    if len(in_progress) > 1:
        return (
            f"Invalid todo list: {len(in_progress)} items are in_progress "
            f"(items {', '.join(str(i) for i in in_progress)}); "
            "at most one item may be in_progress at a time."
        )

    _todos[_todo_key(ctx)] = validated
    return f"Updated todos: {_summarize(validated)}"


@tool("Signal task completion with a summary of finished and pending todos")
async def done(
    message: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
) -> str:
    """Call this when the task is finished.

    Args:
        message: Short summary of what was accomplished.
        ctx: Sandbox context injected by the framework.
    """
    todos = _todos.get(_todo_key(ctx), [])
    completed = [
        t.get("content", "")
        for t in todos
        if isinstance(t, dict) and t.get("status") == "completed"
    ]
    unfinished = [
        t for t in todos if isinstance(t, dict) and t.get("status") != "completed"
    ]
    lines = [f"TASK COMPLETE: {message}", f"Todo status: {_summarize(todos)}"]
    if completed:
        lines.append("Completed:\n" + "\n".join(f"  - {item}" for item in completed))
    if unfinished:
        lines.append(
            "Still pending:\n"
            + "\n".join(
                f"  - {STATUS_MARKS.get(t.get('status'), '[?]')} {t.get('content', '<missing content>')}"
                for t in unfinished
            )
        )
        lines.append(
            f"... [warning: {len(unfinished)} item(s) are not completed; "
            "finish them or report them explicitly to the user]"
        )
    return "\n".join(lines)
