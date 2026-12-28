"""Tests for SandboxContext path confinement."""

from pathlib import Path

import pytest

from tools.sandbox import SandboxContext, SecurityError


def test_resolve_relative_inside_root(tmp_path: Path):
    ctx = SandboxContext.create(tmp_path)
    assert ctx.resolve_path("sub/../notes.txt") == (tmp_path / "notes.txt").resolve()


def test_resolve_absolute_inside_root(tmp_path: Path):
    ctx = SandboxContext.create(tmp_path)
    target = tmp_path / "dir" / "file.txt"
    assert ctx.resolve_path(target) == target.resolve()


def test_reject_parent_escape(tmp_path: Path):
    ctx = SandboxContext.create(tmp_path / "ws")
    with pytest.raises(SecurityError):
        ctx.resolve_path("../outside.txt")


def test_reject_sibling_with_shared_prefix(tmp_path: Path):
    root = tmp_path / "ws"
    sibling = tmp_path / "ws-evil"
    root.mkdir()
    sibling.mkdir()
    ctx = SandboxContext.create(root)
    with pytest.raises(SecurityError):
        ctx.resolve_path(sibling / "secret.txt")


def test_root_itself_is_allowed(tmp_path: Path):
    ctx = SandboxContext.create(tmp_path)
    assert ctx.resolve_path(".") == tmp_path.resolve()
