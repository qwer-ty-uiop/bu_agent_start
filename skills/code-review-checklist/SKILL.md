---
name: code-review-checklist
description: Review code changes or files for correctness, safety, and maintainability issues when the user asks for a code review or pre-commit check; not for writing new features.
metadata:
  short-description: Review code against a shared checklist
---

# Code Review Checklist

Find concrete, actionable issues ordered by severity.

## Workflow

1. Determine the review scope: use `bash` with `git status --short` and `git diff` for changes, or the files named by the user.
2. Read `references/checklist.md` with `skill_load(name="code-review-checklist", resource="references/checklist.md")` before examining the code.
3. For each checklist item, inspect only the relevant files with `read` and `grep`; do not guess from filenames.
4. Report findings first, ordered by severity, each with `path:line`, the problem, and a concrete fix. If no issues are found, state that explicitly and mention residual risks or testing gaps.
5. Keep the summary brief. Do not edit files unless the user explicitly asks for fixes.

## Constraints

- Distinguish confirmed bugs from speculative concerns.
- Focus on behavior, safety, and maintainability rather than mechanical style opinions.
- Respect the sandbox boundary when inspecting paths.
