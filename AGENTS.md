# Agent execution

- Use the supplied working directory and instructions. Avoid repeating environment
  checks, rereading instructions already in context, or probing for installed
  tools unless the task or a failure calls for it.
- Combine related inspections when practical.
- In VS Code Agent Host on macOS with the restricted `vscode-workspace` sandbox
  (minimal filesystem access and a workspace-write checkout), request elevated
  execution on the first attempt for repository Git commands and `uv run`.
  Git needs the user configuration and Xcode cache; uv needs its cache and
  managed Python installation outside the worktree. Keep ordinary file searches,
  reads, and edits sandboxed and separate from elevated commands.

# Python

## Project management

- Dependencies are managed through `uv`.
- Always run the Python interpreter and Python tools via `uv run …`.

## Coding style

- Run `ruff` for linting and formatting code. Use the `ruff` VS Code extension and language server if available.
- Run `ty` for type checking. Use the `ty` VS Code extension and language server if available.
- Always run `ruff` and `ty` and fix surfacing errors and warnings before returning code to the user.

## Validation

After code changes, run the following checks, including the offline test suite:

```sh
uv run ruff check
uv run ruff format --check
uv run ty check
uv run pytest -m "not network"
```
