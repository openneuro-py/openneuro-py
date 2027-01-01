from typing import Annotated, Literal, Never

import typer

import openneuro
import openneuro._console
from openneuro._config import Source
from openneuro._download import _is_valid_metadata_timeout, download, login
from openneuro._errors import UserError, UserInputError

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


def _fail(message: str) -> Never:
    if message:  # A failed batch has already printed its summary.
        typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1) from None


@app.command(name="download")
def download_cli(
    dataset: Annotated[
        str, typer.Option(help="The OpenNeuro dataset identifier.", show_default=False)
    ],
    tag: Annotated[
        str | None,
        typer.Option(help="The tag (version) of the dataset.", show_default=False),
    ] = None,
    target_dir: Annotated[
        str | None,
        typer.Option(help="The directory to download to.", show_default=False),
    ] = None,
    include: Annotated[
        list[str] | None,
        typer.Option(
            help="Include a file or directory plus essential BIDS metadata. "
            "Can be passed multiple times.",
            show_default=False,
        ),
    ] = None,
    exclude: Annotated[
        list[str] | None,
        typer.Option(
            help="Exclude the specified file or directory, except for essential "
            "BIDS metadata (including scans and sessions tables). "
            "Can be passed multiple times.",
            show_default=False,
        ),
    ] = None,
    verify_hash: Annotated[
        bool,
        typer.Option(
            help="Whether to check the hash of each downloaded file.",
        ),
    ] = True,
    nemar_checksums: Annotated[
        bool | None,
        typer.Option(
            "--nemar-checksums/--no-nemar-checksums",
            help="Prefer NEMAR checksums for OpenNeuro downloads, falling back "
            "to OpenNeuro verification where unavailable. By default NEMAR "
            "only fills gaps if a selected file of at least 1 GiB lacks a "
            "snapshot checksum. --no-nemar-checksums skips the lookup. "
            "Ignored when --source=nemar.",
        ),
    ] = None,
    verify_size: Annotated[
        bool,
        typer.Option(help="Whether to check the size of each downloaded file."),
    ] = True,
    max_retries: Annotated[
        int,
        typer.Option(
            min=0,
            help=(
                "How many times to retry a request that failed transiently "
                "(timeouts, connection errors, server errors, rate limiting) "
                "before giving up."
            ),
        ),
    ] = 5,
    max_concurrent_downloads: Annotated[
        int,
        typer.Option(
            min=1,
            help="The maximum number of downloads to run in parallel.",
        ),
    ] = 5,
    metadata_timeout: Annotated[
        float,
        typer.Option(
            help="Timeout in seconds for metadata queries.",
        ),
    ] = 15.0,
    source: Annotated[
        Source | None,
        typer.Option(
            help="Where to fetch the data from: OpenNeuro itself, or the NEMAR "
            "mirror (https://nemar.org), which carries the EEG, MEG, and iEEG "
            "datasets published on OpenNeuro. --tag always refers to an "
            "OpenNeuro revision either way. Defaults to the OPENNEURO_SOURCE "
            "environment variable, or 'openneuro'.",
            show_default=False,
        ),
    ] = None,
    no_progress: Annotated[
        bool,
        typer.Option(
            "--no-progress",
            help="Hide progress bars but keep status messages and warnings.",
        ),
    ] = False,
) -> None:
    """Download datasets from OpenNeuro."""
    if not _is_valid_metadata_timeout(metadata_timeout):
        raise typer.BadParameter(
            "Must be positive and finite.", param_hint="--metadata-timeout"
        )
    if nemar_checksums and not verify_hash:
        raise typer.BadParameter(
            "--nemar-checksums cannot be combined with --no-verify-hash: the "
            "first asks for NEMAR verification, the second for none."
        )
    # --no-verify-hash means no hashing at all; otherwise --nemar-checksums
    # decides how hard we look: unset consults NEMAR only when it can help.
    verify: bool | Literal["auto", "nemar"]
    if not verify_hash:
        verify = False
    elif nemar_checksums is None:
        verify = "auto"
    elif nemar_checksums:
        verify = "nemar"
    else:
        verify = True
    try:
        download(
            dataset=dataset,
            tag=tag,
            target_dir=target_dir,
            include=include,
            exclude=exclude,
            verify_hash=verify,
            verify_size=verify_size,
            max_retries=max_retries,
            max_concurrent_downloads=max_concurrent_downloads,
            metadata_timeout=metadata_timeout,
            source=source,
            progress=not no_progress,
        )
    except UserError as exc:
        _fail(exc.cli_message)
    except (
        UserInputError,
        FileExistsError,
        NotADirectoryError,
        IsADirectoryError,
        PermissionError,
    ) as exc:
        _fail(str(exc) or type(exc).__name__)


@app.command(name="login")
def login_cli() -> None:
    """Login to OpenNeuro and store an access token."""
    try:
        login()
    except OSError as exc:
        _fail(f"Could not save the OpenNeuro configuration: {exc}")


def show_version_callback(show_version: bool) -> None:
    if show_version:
        typer.echo(f"This is openneuro-py {openneuro.__version__}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            help="Show the version of openneuro-py.",
            callback=show_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Access OpenNeuro datasets."""
    # Runs before every subcommand, so this is the one place that has to
    # declare we are a terminal application rather than a library (gh-141).
    # Restored on close so an in-process invocation (CliRunner, an embedding
    # app) doesn't leave later openneuro.download() calls in CLI mode.
    was_cli = openneuro._console._RUNNING_FROM_CLI
    openneuro._console._RUNNING_FROM_CLI = True
    ctx.call_on_close(lambda: setattr(openneuro._console, "_RUNNING_FROM_CLI", was_cli))
