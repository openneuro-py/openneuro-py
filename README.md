# openneuro-py

Download entire [OpenNeuro](https://openneuro.org) datasets or just the files
you need with a single command. No DataLad, git-annex, or AWS CLI required.

```shell
# Full dataset: about 2.46 GB at revision 1.0.1
uvx openneuro-py download --dataset=ds000246
```

Only interested in one participant's anatomical data?

```shell
# Anatomical scan and metadata: about 11 MB at revision 1.0.1
uvx openneuro-py download --dataset=ds000246 --include=sub-0001/anat
```

Once the download finishes, your data is ready to use. No additional retrieval
steps necessary.

![openneuro-py in action](https://raw.githubusercontent.com/openneuro-py/openneuro-py/main/openneuro-py.gif)

## Using the command line

`uvx` comes with [uv](https://docs.astral.sh/uv/). You don't need to install
`openneuro-py` separately. If you've [installed it for Python](#using-python),
omit `uvx` when running the commands in that environment.

```shell
uvx openneuro-py --help
uvx openneuro-py download --help
```

### Choose a revision and destination

By default, you get the latest published snapshot in a directory named
after the dataset (here, `ds000246/`). Use `--tag` to pin a specific revision
and `--target-dir` to choose where to save it. For example, to download the
photos from the MEG session:

```shell
uvx openneuro-py download --dataset=ds000246 --tag=1.0.1 \
    --target-dir=data/ds000246-1.0.1 --include='sub-0001/meg/*.jpg'
```

Use a separate directory for each revision. If `openneuro-py` detects a
different revision in the target directory, it stops rather than mixing them.

### Select files and directories

To get MEG recording descriptions and channel tables for participants but
not for empty-room recordings:

```shell
uvx openneuro-py download --dataset=ds000246 \
    --include='*_meg.json' --include='*_channels.tsv' --exclude=sub-emptyroom
```

Repeat `--include` to combine selections. Each pattern must match at least one
file. `--exclude` removes matches from the selection (or from the whole dataset
if you omit `--include`). You can repeat it too.

Quote wildcards so your shell doesn't expand them against local files.
A pattern like `'*.json'` matches filenames at any depth. Use `'/*.json'` for
the dataset root only, or `'sub-0001/**/*.json'` to search within one
participant's directory.

### What comes with a subset?

Even if you exclude them, `openneuro-py` keeps essential BIDS metadata when
available:

- At the dataset root: `dataset_description.json`, participant and sample
  tables and their JSON dictionaries, README, LICENSE, `CITATION.cff`,
  `CHANGES` and `.bidsignore`.
- For the selected participants and sessions: `*_sessions.tsv`,
  `*_scans.tsv` and their JSON dictionaries.

These tables are unchanged, so they may list files you didn't download.
Include recording-specific sidecars such as `*_meg.json` explicitly if your
other patterns don't cover them.

### Resume a download and check files

Run the same command again. `openneuro-py` skips files that pass verification
and resumes partial files where possible. If the server doesn't support
resuming, it restarts that file.

If an existing file has the expected size but the wrong checksum,
`openneuro-py` downloads a temporary copy and replaces the original only
after the copy passes verification. If the download or verification fails,
the original stays in place. Allow enough disk space for both copies.

For new, resumed and existing files, `openneuro-py` uses checksums from the
OpenNeuro snapshot: MD5 or SHA-256 from git-annex keys, or Git blob SHA-1 for
regular Git files. If no checksum is available, it warns you and checks only
the size, if known. An existing file of the expected size is then skipped,
even if its contents differ. Without a checksum or size, the file can't be
verified.

### When does openneuro-py contact NEMAR?

[NEMAR](https://nemar.org) is a UC San Diego archive that mirrors public
EEG, MEG and iEEG datasets from OpenNeuro.

By default, if any selected file of **at least 1 GiB** lacks a usable
OpenNeuro checksum, `openneuro-py` asks NEMAR for missing checksums for that
revision. OpenNeuro checksums take precedence, and the files still come from
OpenNeuro. To skip this lookup, use `--no-nemar-checksums` (in Python,
`verify_hash=True`).

Use `--nemar-checksums` to prefer NEMAR checksums for matching files at the
same revision, regardless of size. Files without a match still use OpenNeuro
checksums when available.

To download the files themselves from NEMAR, use `--source=nemar`. Only the
most recently mirrored snapshot is available. `--tag` still refers to the
OpenNeuro revision. Some metadata, including the dataset DOI, differs.

### Access a private dataset

In OpenNeuro, go to **My Account → Obtain an API Key**. Run
`uvx openneuro-py login` and paste the key at the prompt. You can then
download datasets you have access to with the same commands as above.

## Using Python

Install `openneuro-py` in your project or environment (Python 3.11 or newer)
using one of the following commands:

```shell
uv add openneuro-py
# or
conda install -c conda-forge openneuro-py
# or
pip install openneuro-py
```

For interactive progress displays in Jupyter, IPython or VS Code notebooks,
install `ipywidgets` in the same environment.

```python
import openneuro as on

on.download(
    dataset="ds000246",
    tag="1.0.1",
    target_dir="data/ds000246-1.0.1",
    include=["sub-0001/anat"],
)
```

### Logging

To show only warnings and errors, set the log level before downloading:

```python
import logging

logging.getLogger("openneuro").setLevel(logging.WARNING)
```

The `openneuro` logger doesn't propagate messages to the root logger. To
redirect messages, clear its default handler with
`logging.getLogger("openneuro").handlers.clear()` and attach your own.

## Development

Clone the repository and set up the development environment with uv:

```shell
git clone https://github.com/openneuro-py/openneuro-py.git
cd openneuro-py
uv sync --locked
uv run openneuro-py --help
```

To enable the optional [Lefthook](https://lefthook.dev) pre-commit hooks,
run `uv run lefthook install`.

Run the full test suite with `uv run pytest`, or select tests by network use:

```shell
# Offline tests, including mocks and local HTTP servers
uv run pytest -m "not network"

# Tests that contact external services
uv run pytest -m network
```

The restricted dataset test skips unless `OPENNEURO_TEST_TOKEN` is set.

Build the package with `uv build`.
