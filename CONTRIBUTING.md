# Contributing to openneuro-py

## Set up your development environment

Install [uv](https://docs.astral.sh/uv/), then clone the repository and
install the locked dependencies:

```shell
git clone https://github.com/openneuro-py/openneuro-py.git
cd openneuro-py
uv sync --locked
uv run openneuro-py --help
```

To enable the optional [Lefthook](https://lefthook.dev) pre-commit hooks,
run `uv run lefthook install`.

## Run the tests

For a quick check without contacting OpenNeuro or NEMAR, run the offline
tests. These include mocks and local HTTP servers.

```shell
uv run pytest -m "not network"
```

For tests without the `network` marker, `pytest-socket` and a DNS fixture
limit `socket.connect()` and `getaddrinfo()` to loopback hosts
(`localhost`, `127.0.0.0/8`, and `::1`). Mark tests that contact
external services with `@pytest.mark.network`. If they need credentials,
also add `@pytest.mark.restricted`.

Run `uv run pytest` for the full suite, or run just the tests that contact
external services:

```shell
uv run pytest -m network
```

All tests ignore your saved login. Only the restricted dataset test uses
your `OPENNEURO_API_KEY` environment variable. It skips if the key is unset
or blank and requires access to `ds006412` otherwise.

CI runs `uv run pytest -m "network and not restricted"` without credentials.
Only pushes to `main` or tags and manual workflow runs include the
`uv run pytest -m restricted` step. That step alone maps the
`OPENNEURO_TEST_TOKEN` GitHub Actions secret to `OPENNEURO_API_KEY`.

## Check your changes

```shell
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked ty check
```

Use `uv run ruff format` to apply formatting changes.

For workflow, Actions lockfile or Dependabot changes, Lefthook runs
[Arbitre](https://arbitre.jdx.dev/) using the version installed by
`uv sync --locked`. To run it without the hook:

```shell
uv run --locked arbitre --shellcheck=
```

CI also checks embedded shell scripts with ShellCheck. If you have ShellCheck
on your PATH, omit `--shellcheck=` to run the same checks locally.

Use exact version tags for actions and keep external reusable workflows
pinned to full commit SHAs. After changing action references, regenerate
and verify the lockfile with GitHub's [actions-lock extension](https://github.com/github/gh-actions-lock):

```shell
gh extension install github/gh-actions-lock  # once
gh actions-lock
gh actions-lock --verify
```

Review the resolved commits and commit `.github/workflows/actions.lock`
alongside the workflow changes.

## Build the package

Run `uv build` to create the source distribution and wheel in `dist/`.
