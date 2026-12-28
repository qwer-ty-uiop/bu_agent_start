"""Sandbox path confinement for filesystem tools.

The sandbox is a path-confinement convention for file tools: every path is
resolved and checked against ``root_dir``. It is not an OS-level security
boundary (the ``bash`` tool runs with the current user's permissions).
"""

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class SecurityError(Exception):
    """Raised when a path escapes the sandbox."""

    pass


@dataclass
class SandboxContext:
    """Sandboxed filesystem context. All file operations are restricted to root_dir."""

    root_dir: Path  # 沙盒的根目录（边界）
    working_dir: Path  # 当前工作目录（在root_dir内）
    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    # Stable conversation id used to isolate persisted state (todos, history).
    # Defaults to session_id when no session is attached.
    conversation_id: str = ""
    # Background bash sessions owned by this context (managed by tools.bash).
    bash_sessions: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def create(cls, root_dir: Path | str | None = None) -> "SandboxContext":
        """Create a new sandbox context, defaulting to current directory."""
        session_id = str(uuid.uuid4())[:8]
        if root_dir is None:
            root = Path.cwd().resolve()
        else:
            root = Path(root_dir).resolve()
        if not root.exists():
            root.mkdir(parents=True, exist_ok=True)
        return cls(root_dir=root, working_dir=root, session_id=session_id)

    def resolve_path(self, path: str | Path) -> Path:
        """Resolve a path and ensure it stays inside the sandbox root."""
        path_obj = Path(path)
        if path_obj.is_absolute():
            resolved = path_obj.resolve()
        else:
            resolved = (self.working_dir / path_obj).resolve()

        # ``Path.is_relative_to`` compares path components (case-insensitively
        # on Windows), so sibling directories sharing a name prefix such as
        # ``/tmp/ws2`` are correctly rejected for a root of ``/tmp/ws``.
        root = self.root_dir.resolve()
        if not resolved.is_relative_to(root):
            raise SecurityError(
                f"Path escapes sandbox: {path} -> {resolved} (root: {self.root_dir})"
            )
        return resolved


def get_sandbox_context() -> SandboxContext:
    """Dependency injection marker. Override this in the agent."""
    raise RuntimeError("get_sandbox_context() must be overridden via dependency_overrides")
