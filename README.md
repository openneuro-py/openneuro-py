# openneuro-py

Download entire [OpenNeuro](https://openneuro.org) datasets or just the files
you need with a single command. No DataLad, git-annex, or AWS CLI required.

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed,
you can download an entire dataset directly from your terminal:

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

### Choose where to save your data

By default, `openneuro-py` creates a directory named after the dataset
(here, `ds000246/`). Use `--target-dir` to save the files elsewhere:

```shell
uvx openneuro-py download --dataset=ds000246 --target-dir=my-data
```

### Download a specific version

By default, you get the latest published version. Use `--tag` to download
a particular revision:

```shell
uvx openneuro-py download --dataset=ds000246 --tag=1.0.1
```

Use a separate directory for each revision. If `openneuro-py` detects a
different revision in the target directory, it stops rather than mixing them.

### Select files and directories

Use `--include` to download just the photos from one participant's MEG session:

```shell
uvx openneuro-py download --dataset=ds000246 --include='sub-0001/meg/*.jpg'
```

Use `--exclude` to download everything except the empty-room recordings:

```shell
uvx openneuro-py download --dataset=ds000246 --exclude=sub-emptyroom
```

You can combine both options and repeat either one. For example, to get
MEG recording descriptions and channel tables for participants only:

```shell
uvx openneuro-py download --dataset=ds000246 \
    --include='*_meg.json' --include='*_channels.tsv' --exclude=sub-emptyroom
```

Each `--include` pattern must match at least one file. Quote wildcards so
your shell doesn't expand them against local files. For example, `'*.json'`
matches JSON files at any depth, while `'/*.json'` matches only those at the
dataset root.

`openneuro-py` automatically includes essential BIDS metadata for your
selection, even if your filters exclude it.

<details>
<summary>Which metadata files are included?</summary>

- At the dataset root: `dataset_description.json`, participant and sample
  tables and their JSON dictionaries, README, LICENSE, `CITATION.cff`,
  `CHANGES` and `.bidsignore`.
- For the selected participants and sessions: `*_sessions.tsv`,
  `*_scans.tsv` and their JSON dictionaries.

These tables are unchanged, so they may list files you didn't download.
Include recording-specific sidecars such as `*_meg.json` explicitly if your
other patterns don't cover them.

</details>

### Resume an interrupted download

Run the same command again. `openneuro-py` resumes partial downloads where
possible and skips files that pass verification.

By default, `openneuro-py` checks new and existing files against their
checksums and re-downloads files that don't match. If no checksum is
available, it warns you and checks the file size when known.

### Access a private dataset

In OpenNeuro, go to **My Account → Obtain an API Key**. Then run:

```shell
uvx openneuro-py login
```

Paste the key at the prompt. You can now use the same commands as above
for private datasets you have access to.

### Hide progress bars

Use `--no-progress` to hide the bars while keeping status messages, warnings,
and the download summary:

```shell
uvx openneuro-py download --dataset=ds000246 --no-progress
```

### Get help

```shell
uvx openneuro-py --help
uvx openneuro-py download --help
```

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

Pass `progress=False` to `on.download()` to hide progress bars, including in
notebooks. This doesn't change logging.

### List files before downloading

`on.list_files()` fetches only snapshot metadata and returns dataset-relative
paths. Pin the same revision in both calls so you download from the snapshot
you inspected.

`include` expects glob patterns, not literal paths. Use `wcmatch.glob.escape()`
to match brackets and backslashes literally, and prefix each pattern with
`/` to match from the dataset root:

```python
from wcmatch import glob

import openneuro as on

tag = "1.0.1"
paths = on.list_files(dataset="ds000246", tag=tag)
photos = [
    "/" + glob.escape(path)
    for path in paths
    if path.startswith("sub-0001/meg/") and path.endswith(".jpg")
]
if photos:
    on.download(dataset="ds000246", tag=tag, include=photos)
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

## Alternative download source: NEMAR

[NEMAR](https://nemar.org) is a UC San Diego archive that mirrors public
EEG, MEG and iEEG datasets from OpenNeuro. To download from NEMAR instead:

```shell
uvx openneuro-py download --dataset=ds004840 --source=nemar
```

Only the most recently mirrored snapshot is available. `--tag` still refers
to the OpenNeuro revision. Some metadata, including the dataset DOI, differs.

When downloading from OpenNeuro, `openneuro-py` asks NEMAR for missing
checksums if any selected file of at least 1 GiB lacks a usable checksum.
To skip this lookup, use `--no-nemar-checksums` (in Python, `verify_hash=True`).
To prefer NEMAR's checksums when available, use `--nemar-checksums`.
Neither option changes where the files come from.

## Contributing

To report a problem, [open an issue](https://github.com/openneuro-py/openneuro-py/issues).
See the [contributing guide](https://github.com/openneuro-py/openneuro-py/blob/main/CONTRIBUTING.md)
for setup and testing instructions.
