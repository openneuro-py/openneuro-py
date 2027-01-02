# Agent execution

In the restricted VS Code Agent Host sandbox on macOS, request elevated
execution directly for Git and `uv run --locked` (Git config, Xcode and uv caches).
In linked worktrees, set `LEFTHOOK_NO_AUTO_INSTALL=1` to avoid rewriting
shared hooks when running Lefthook or committing.

## Development

- Run Python and its tools via `uv run --locked`. Use `uv add` or `uv remove` for
  dependency changes and commit the updated lockfile. Support Python 3.11+.
- Add regression tests for bug fixes. Keep the Python API, CLI help and
  documentation consistent when changing behavior.
- Keep tests offline by default. Mark external calls `network` and tests
  requiring credentials both `network` and `restricted`. Ignore saved logins;
  only restricted tests may use `OPENNEURO_API_KEY`. Never log credentials.

## Validation

Run these checks after changes and fix any failures:

```sh
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked ty check
uv run --locked pytest -m "not network"
```

For TOML changes, run `uv run --locked tombi lint` and
`uv run --locked tombi format --check`. For workflows, the Actions lockfile
or Dependabot, run `uv run --locked arbitre --shellcheck=` (CI also runs
ShellCheck). After changing action references, run `gh actions-lock` and
`gh actions-lock --verify`, then review and commit `.github/workflows/actions.lock`.
