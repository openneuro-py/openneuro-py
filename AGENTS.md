# Agent execution

When using VS Code Agent Host on macOS with the restricted
`vscode-workspace` sandbox, request elevated execution directly
for Git commands and `uv run`. The sandbox blocks access to
Git configuration, Xcode caches, and uv-managed resources.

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
