"""Test download selection against resolved snapshots."""

import pytest

from openneuro._models import DatasetFile, Snapshot
from openneuro._planning import select_files
from tests.utils import load_json


@pytest.mark.parametrize(
    ("dataset", "include", "expected_files"),
    load_json("expected_files_test_cases.json"),
)
def test_selected_files(dataset: str, include: list[str], expected_files: list[str]):
    """Match the expected paths in snapshot order, including required metadata."""
    snapshot = Snapshot.model_validate(load_json(f"mock_metadata_{dataset}.json"))
    selected = select_files(snapshot.files, include=include)
    assert [f.filename for f in selected] == expected_files


@pytest.mark.parametrize(
    ("dataset", "include", "expected_num_files"),
    load_json("expected_file_count_test_cases.json"),
)
def test_file_count(dataset: str, include: list[str], expected_num_files: int):
    """Count all selected files, including required metadata."""
    snapshot = Snapshot.model_validate(load_json(f"mock_metadata_{dataset}.json"))
    assert len(select_files(snapshot.files, include=include)) == expected_num_files


def _selected_files(names: set[str], **kwargs) -> set[str]:
    """Select paths from a synthetic snapshot."""
    files = [DatasetFile(filename=n, id=n) for n in names]
    return {f.filename for f in select_files(files, **kwargs)}


def test_pattern_inputs():
    """Strings are single patterns and one-shot iterables are consumed once."""
    names = {"a.txt", "b.txt", "dir/.hidden", ".hidden"}
    assert _selected_files(names, include="**/.*", exclude="/.hidden") == {
        "dir/.hidden"
    }
    assert _selected_files(
        names, include=iter(["*.txt", "a.txt"]), exclude=iter(["b.txt", "missing"])
    ) == {"a.txt"}


@pytest.mark.parametrize(
    ("pattern", "extra"),
    [
        ("file.tx", "Perhaps you mean one of these paths:\n- file.txt\n"),
        ("file.tx?z", "There were no similar filenames found in the metadata. "),
    ],
)
def test_unmatched_include(pattern: str, extra: str):
    """Even after a match, report missing paths and suggest only literal fixes."""
    with pytest.raises(RuntimeError) as exc:
        _selected_files({"file.txt"}, include=["*.txt", pattern])
    assert str(exc.value) == (
        f"Could not find path in the dataset:\n- {pattern}\n{extra}"
        "Please check your includes."
    )


def test_essential_dataset_files():
    """Root metadata survives both filters, including hidden .bidsignore (gh-327)."""
    essential = {
        "dataset_description.json",
        "participants.tsv",
        "participants.json",
        "samples.tsv",
        "samples.json",
        "CITATION.cff",
        "CHANGES",
        ".bidsignore",
        "README",
        "README.md",
        "README.rst",
        "README.txt",
        "LICENSE",
        "LICENSE.md",
        "LICENSE.rst",
        "LICENSE.txt",
    }
    data = "sub-01/anat/sub-01_T1w.nii.gz"
    names = essential | {data, "code/LICENSE", ".hidden", "README.pdf"}
    assert _selected_files(names) == names - {".hidden"}
    assert _selected_files(names, include=[data]) == essential | {data}
    assert _selected_files(names, exclude=["*", "**/.*"]) == essential


@pytest.mark.parametrize("root_dictionary", ["scans.json", "ses-a_scans.json"])
def test_selected_session_metadata(root_dictionary: str):
    """Restore only the structural metadata of the remaining session (gh-49)."""
    run = "sub-01/ses-a/meg/sub-01_ses-a_task-rest_run-01"
    selected = {f"{run}_meg.fif", f"{run}_channels.tsv"}
    summaries = {
        "sessions.json",
        "sub-01/sub-01_sessions.tsv",
        "sub-01/sub-01_sessions.json",
        root_dictionary,
        "sub-01/sub-01_scans.json",
        "sub-01/ses-a/sub-01_ses-a_scans.tsv",
        "sub-01/ses-a/sub-01_ses-a_scans.json",
    }
    unrelated = {
        "ses-b_scans.json",
        "sub-01/ses-a/meg/sub-01_ses-a_task-rest_run-02_channels.tsv",
        "sub-01/ses-a/sub-01_ses-a_task-rest_meg.json",
        "sub-01/ses-b/meg/sub-01_ses-b_task-rest_run-01_meg.fif",
        "sub-01/ses-b/sub-01_ses-b_scans.tsv",
        "sub-02/sub-02_sessions.tsv",
    }
    actual = _selected_files(
        selected | summaries | unrelated,
        include=["sub-01/ses-*/meg/*run-01*"],
        exclude=["sub-01/ses-b", "*.json", "*_scans.tsv", "*_sessions.tsv"],
    )
    assert actual == selected | summaries


def test_selected_subject_metadata():
    """Sessionless scans belong only to raw files in the subject directory."""
    data = "sub-01/anat/sub-01_T1w.nii.gz"
    summaries = {"scans.json", "sub-01/sub-01_scans.tsv", "sub-01/sub-01_scans.json"}
    names = summaries | {
        data,
        f"derivatives/pipeline/{data}",
        "sessions.json",
        "participants.tsv",
        "sub-02/sub-02_scans.tsv",
    }
    assert _selected_files(names, include=[data]) == summaries | {
        data,
        "participants.tsv",
    }
    assert _selected_files(names, include=["derivatives"]) == {
        f"derivatives/pipeline/{data}",
        "participants.tsv",
    }
    assert _selected_files(names, include=["participants.tsv"]) == {"participants.tsv"}
