# Review Checklist

## Correctness
- Are error paths handled explicitly rather than swallowed (`except: pass`)?
- Are boundary values (empty input, pagination offset beyond total, zero length) handled?
- Do return values match what callers and the model expect?

## Security and Isolation
- Are all file paths resolved and checked against the sandbox boundary?
- Could user-controlled strings reach `shell=True` or become path traversal?
- Are secrets or credentials kept out of logs, config examples, and saved sessions?

## Data and Encoding
- Are non-UTF-8 files or command outputs decoded safely without silent corruption?
- Are file encodings and line endings preserved when rewriting existing files?

## Reliability and Resources
- Are long-running processes bounded by timeout and cancellable?
- Are subprocesses, threads, and network connections cleaned up on exit?
- Are tool failures reported in a way that lets the agent recover?

## Maintainability
- Is there duplicated logic that should share one implementation?
- Do tool descriptions and prompts match the actual behavior?
