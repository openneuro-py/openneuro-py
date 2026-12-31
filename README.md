# openneuro-py

A Python client for accessing [OpenNeuro](https://openneuro.org)
datasets.

![openneuro-py in action](https://raw.githubusercontent.com/hoechenberger/openneuro-py/main/openneuro-py.gif)

## Run without installation (uvx)

You can run `openneuro-py` directly without installing it using `uvx`:

```shell
# Download a dataset without installing the package
uvx openneuro-py@latest download --dataset=ds000246

# Get help
uvx openneuro-py@latest --help
```

## Installation into a Python project

Choose one of the following methods:

```shell
# via uv (recommended):
uv add openneuro-py

# via conda:
conda install -c conda-forge openneuro-py

# via pip:
pip install openneuro-py
```

### Optional: Jupyter and IPython support

For enhanced support in Jupyter Lab, Jupyter Notebook, IPython interactive
sessions, and VS Code's interactive Jupyter interface, install `ipywidgets`:

```shell
# via uv:
uv add ipywidgets

# via conda:
conda install -c conda-forge ipywidgets

# via pip:
pip install ipywidgets
```

## Basic usage – command line interface

> **Note:** If you're using `uvx` instead of installing the package, prefix all commands below with `uvx` and
> invoke `openneuro-py@latest` to use the latest released version.
> For example, `openneuro-py --help` becomes `uvx openneuro-py@latest --help`.

### Getting help

```shell
openneuro-py --help
openneuro-py download --help
openneuro-py login --help
```

### Download an entire dataset

```shell
openneuro-py download --dataset=ds000246
```

### Specify a target directory

To store the downloaded files in a specific directory, use the
`--target-dir` switch. The directory will be created if it doesn't exist
already.

```shell
openneuro-py download --dataset=ds000246 \
                      --target-dir=data/bids
```

### Continue an interrupted download

Run the same command again. `openneuro-py` skips files that pass verification
and resumes partial downloads where possible. If the server doesn't support
resuming, the download starts over for that file.

### Replace a file that fails verification

If an existing file has the expected size but the wrong checksum,
`openneuro-py` downloads a new copy to a temporary location. It replaces the
original only after the new copy passes the enabled checks. If the download
or verification fails, the original stays in place. You'll need enough free
disk space for the extra copy.

## Advanced usage – command line interface

### Exclude a directory from the download

```shell
openneuro-py download --dataset=ds000246 \
                      --exclude=sub-emptyroom
```

### Download only a single file

```shell
openneuro-py download --dataset=ds000246 \
                      --include=sub-0001/meg/sub-0001_coordsystem.json
```

Even with `--include` or `--exclude`, downloads retain essential BIDS metadata
when present:

- At the dataset root: `dataset_description.json`, `participants.tsv`,
  `participants.json`, `samples.tsv`, `samples.json`, `README` and `LICENSE`
  (also with `.md`, `.rst` or `.txt` extensions), `CITATION.cff`, `CHANGES`
  and `.bidsignore`.
- For the subjects and sessions selected by your filters: `*_sessions.tsv`,
  `*_scans.tsv` and their JSON dictionaries. At the dataset root, this includes
  `sessions.json`, `scans.json` and matching `ses-<label>_scans.json` files.

For example, selecting `sub-01/ses-01/meg` also downloads
`sub-01/sub-01_sessions.tsv` and `sub-01/ses-01/sub-01_ses-01_scans.tsv`,
but not the scans table for `ses-02`. Tables are downloaded unchanged, so they
may list files you didn't select. Use your own patterns for recording sidecars
such as `*_channels.tsv` and `*_meg.json`.

### Download or exclude multiple files

`--include` and `--exclude` can be passed multiple times:

```shell
openneuro-py download --dataset=ds000246 \
                      --include=sub-0001/meg/sub-0001_coordsystem.json \
                      --include=sub-0001/meg/sub-0001_acq-LPA_photo.jpg
```

### Use an API token to log in

To download private datasets, you will need an API key that grants you access
permissions. Go to OpenNeuro.org, My Account → Obtain an API Key. Copy the key,
and run:

```shell
openneuro-py login
```

Paste the API key and press return.

### Download from the NEMAR mirror

[NEMAR](https://nemar.org) is a partner archive at UC San Diego that mirrors
the EEG, MEG, and iEEG datasets published on OpenNeuro. NEMAR publishes a
checksum for each file in its manifest, which `openneuro-py` verifies as it
downloads.

```shell
openneuro-py download --dataset=ds004840 --source=nemar
```

To make it the default for every command, set the `OPENNEURO_SOURCE`
environment variable:

```shell
export OPENNEURO_SOURCE=nemar
```

### Integrity checking for OpenNeuro downloads

`openneuro-py` checks files against the selected OpenNeuro snapshot, including
existing files and resumed downloads. It reads MD5 or SHA-256 from git-annex
keys and uses Git blob SHA-1 for regular Git files. This works even for
multipart uploads and requires no Git or git-annex installation.

By default (`verify_hash="auto"`), if a selected file of at least 1 GiB lacks a
usable snapshot checksum, `openneuro-py` asks NEMAR for missing checksums.
Snapshot checksums take precedence in this mode. If neither source supplies
a usable checksum, the downloader looks for a single-part S3 MD5 `ETag`
on the download response. It only sends a separate HEAD request when it
needs that fallback to check an existing file of the expected size.
Multipart ETags are not file hashes. Without a usable hash, verification
is limited to the size check when enabled and the size is known.

```shell
# Prefer NEMAR checksums regardless of size (verify_hash="nemar"):
openneuro-py download --dataset=ds000246 --nemar-checksums

# Use only the selected source (verify_hash=True):
openneuro-py download --dataset=ds000246 --no-nemar-checksums
```

With `--nemar-checksums`, files still come from OpenNeuro, but each file is
checked against NEMAR's checksum **instead of** OpenNeuro's when available.
Only matching paths at the same revision qualify, excluding the rewritten
`dataset_description.json`. If NEMAR is unavailable or coverage is incomplete,
the downloader reports this and uses OpenNeuro verification for uncovered
files. A checksum mismatch never triggers a switch to another checksum.

Use `--no-verify-hash` (`verify_hash=False`) to disable hashing.

### Differences when downloading from NEMAR

A few things work differently when downloading from NEMAR:

- **Only MEEG datasets are mirrored.** Anything else — and anything NEMAR has
  not mirrored yet — is unavailable, and `openneuro-py` will tell you to use
  `--source=openneuro` instead.
- **`--tag` always means the OpenNeuro revision**, never NEMAR's own version
  number (the two do not correspond). NEMAR keeps only the single snapshot it
  most recently mirrored, so requesting any other revision fails with a message
  naming the one it does have.
- **Restricted datasets are not available**, since NEMAR serves only public
  data and does not use your OpenNeuro API token.
- **A couple of metadata files differ.** NEMAR points `DatasetDOI` at its own
  identifier (recording the OpenNeuro one under `SourceDatasets`), adds a
  `.bidsignore`, and stores the README as `README.md`. The data files
  themselves are unchanged.

### See also: `nemar-py`

The NEMAR team maintains [`nemar-py`](https://github.com/nemarOrg/nemar-py), a
dedicated client for `data.nemar.org`. If NEMAR is your primary archive rather
than a mirror of OpenNeuro, it is the better tool: it addresses datasets by
NEMAR ID (`nm…`/`on…`) and NEMAR version, so it can reach NEMAR-native datasets
that were never on OpenNeuro, and older NEMAR releases that `openneuro-py` does
not expose. It also offers BIDS-entity filters (`--subject`, `--task`,
`--datatype`, …) and optional DataLad/git-annex and S3 backends.

`--source=nemar` here is for the other direction: staying in OpenNeuro's
namespace — OpenNeuro dataset IDs and OpenNeuro revisions, with the `include`
and `exclude` patterns you already use — while the bytes happen to come from
NEMAR.

## Basic usage – Python interface

```python
import openneuro as on

on.download(dataset="ds000246", target_dir="data/bids")
```

To download from the NEMAR mirror instead, pass `source`:

```python
on.download(dataset="ds004840", target_dir="data/bids", source="nemar")
```

### Status messages

From Python, the status messages go through the `logging` module (the command
line interface prints them as before), so you can quieten or redirect them
like any other library's:

```python
import logging

logging.getLogger("openneuro").setLevel(logging.WARNING)  # only problems
```

The logger does not propagate to the root logger, so to render the messages
yourself, attach your own handler to it (and drop ours with
`logging.getLogger("openneuro").handlers.clear()`).

## Development

This project uses [uv](https://docs.astral.sh/uv/) for dependency management and building.

Pre-commit hooks are run through [lefthook](https://lefthook.dev).

### Setup development environment

```shell
# Clone the repository
git clone https://github.com/hoechenberger/openneuro-py.git
cd openneuro-py

# Install dependencies and create virtual environment
uv sync --locked

# Optional: Install pre-commit hooks
uv run lefthook install

# Run the CLI during development
uv run openneuro-py --help
```

### Running tests

`uv run pytest` runs the full suite. Use the `network` marker to select tests
that contact external services such as OpenNeuro and NEMAR:

```shell
# Run offline tests, including mocks and local HTTP servers
uv run pytest -m "not network"

# Run only tests that contact external services
uv run pytest -m network
```

The restricted dataset test skips unless `OPENNEURO_TEST_TOKEN` is set.

### Building

```shell
# Build the package
uv build
```
