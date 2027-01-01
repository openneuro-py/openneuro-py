"""Select download files from resolved metadata, without local or remote I/O."""

from collections.abc import Iterable, Sequence
from difflib import get_close_matches

from openneuro import _glob
from openneuro._errors import UserError
from openneuro._models import DatasetFile

_ESSENTIAL_FILES = {
    "dataset_description.json",
    "participants.tsv",
    "participants.json",
    "samples.tsv",
    "samples.json",
    "README",
    "README.md",
    "README.rst",
    "README.txt",
    "LICENSE",
    "LICENSE.md",
    "LICENSE.rst",
    "LICENSE.txt",
    "CITATION.cff",
    "CHANGES",
    ".bidsignore",
}


def _summary_files(*, selected: set[str], available: set[str]) -> set[str]:
    """Find scans and sessions tables and their dictionaries for a BIDS subset."""
    # Only raw, top-level subject directories count, not e.g. derivatives/sub-01.
    tables = set()
    for path in selected:
        subject, sep, rest = path.partition("/")
        if not sep or not subject.startswith("sub-"):
            continue
        tables.add(f"{subject}/{subject}_sessions.tsv")
        session, sep, _ = rest.partition("/")
        if sep and session.startswith("ses-"):
            tables.add(f"{subject}/{session}/{subject}_{session}_scans.tsv")
        else:
            tables.add(f"{subject}/{subject}_scans.tsv")

    # A column dictionary can be shared across sessions or the entire dataset.
    # Don't fetch one if the corresponding table doesn't exist.
    summaries = tables & available
    dictionaries = set()
    for table in summaries:
        dictionaries.add(table.removesuffix(".tsv") + ".json")
        if table.endswith("_sessions.tsv"):
            dictionaries.add("sessions.json")
        else:
            parts = table.split("/")
            subject = parts[0]
            dictionaries.add(f"{subject}/{subject}_scans.json")
            dictionaries.add("scans.json")
            if len(parts) == 3:  # sub-<label>/ses-<label>/..._scans.tsv
                dictionaries.add(f"{parts[1]}_scans.json")
    return summaries | (dictionaries & available)


def _patterns(value: Iterable[str] | None) -> list[str]:
    """Treat a single string as one pattern, not an iterable of characters."""
    if isinstance(value, str):
        return [value]
    return [] if value is None else list(value)


def _unmatched_include(pattern: str, filenames: list[str]) -> RuntimeError:
    """Suggest similar filenames for literal paths only."""
    has_glob = any(c in pattern for c in "*?[")
    maybe = [] if has_glob else get_close_matches(pattern, filenames)
    cli_message = f"No files matched --include {pattern!r}."
    if maybe:
        extra = "Perhaps you mean one of these paths:\n- " + "\n- ".join(maybe) + "\n"
        cli_message += " Did you mean " + " or ".join(map(repr, maybe)) + "?"
    else:
        extra = "There were no similar filenames found in the metadata. "
    return UserError(
        f"Could not find path in the dataset:\n- {pattern}\n{extra}"
        "Please check your includes.",
        cli_message=cli_message,
    )


def select_files(
    files: Sequence[DatasetFile],
    *,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
) -> list[DatasetFile]:
    """Return original file records in metadata order, including required BIDS files.

    Each include must match the unfiltered snapshot. Only files remaining after
    exclusions determine which subject and session summaries to restore.
    """
    include = _patterns(include)
    exclude = _patterns(exclude)
    filenames = [f.filename for f in files]

    if include:
        keep: set[str] = set()
        for pattern, matches in _glob.glob_filter(filenames, include).items():
            if not matches:
                raise _unmatched_include(pattern, filenames)
            keep.update(matches)
    else:
        keep = {f for f in filenames if not _glob.is_dotfile(f)}

    if exclude:
        for matches in _glob.glob_filter(filenames, exclude).values():
            keep.difference_update(matches)

    if include or exclude:
        keep |= _summary_files(selected=keep, available=set(filenames))
    keep |= _ESSENTIAL_FILES
    return [f for f in files if f.filename in keep]
