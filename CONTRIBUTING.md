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

Run `uv run pytest` for the full suite, or run just the tests that contact
external services:

```shell
uv run pytest -m network
```

All tests ignore your saved login. Only the restricted dataset test uses
your `OPENNEURO_API_KEY` environment variable. It skips if the key is unset
or blank and requires access to `ds006412` otherwise.

CI runs `uv run pytest -m "network and not restricted"` without credentials.
Only the separate `uv run pytest -m restricted` step maps the existing
`OPENNEURO_TEST_TOKEN` GitHub Actions secret to `OPENNEURO_API_KEY`.

## Check your changes

```shell
uv run ruff check
uv run ruff format --check
uv run ty check
```

Use `uv run ruff format` to apply formatting changes.

## Build the package

Run `uv build` to create the source distribution and wheel in `dist/`.
