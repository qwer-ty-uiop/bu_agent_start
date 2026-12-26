---
name: project-analysis
description: Organize a project's structure: entry points, dependencies, and key modules into a written report when the user asks to understand or document a codebase; not for small single-file edits.
metadata:
  short-description: Analyze project structure and generate a report
---

# Project Analysis

Produce a concise, accurate project report in the workspace.

## Workflow

1. Use `glob_search` to map top-level files and directories before reading anything large.
2. Read `README.md`, the project manifest (`pyproject.toml` or equivalent), and the main entry point to identify purpose, setup, and dependencies.
3. Use `grep` on imports or key symbols to locate core modules, then read only the relevant line ranges with `read`.
4. Read `templates/report.md` with `skill_load(name="project-analysis", resource="templates/report.md")`.
5. Write the report with `write` to the user-specified path (default: `PROJECT_REPORT.md`), filling every section from evidence you actually inspected.
6. Verify the file exists, then call `done` with a short summary.

## Constraints

- Do not infer behavior from filenames alone; cite the paths you actually read.
- Mark unknowns as "not determined" instead of guessing.
- All paths are relative to `working_dir` and must stay inside the sandbox.
- Reuse the template structure rather than inventing a new layout.
