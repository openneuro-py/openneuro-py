"""Test downloading and authentication."""

import asyncio
import copy
import hashlib
import io
import json
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import niquests
import pytest
from niquests.cookies import RequestsCookieJar, get_cookie_header
from rich.progress import Progress, TaskID

import openneuro
import openneuro._config
from openneuro import _download, _http
from openneuro._download import (
    _download_file,
    _format_size,
    _retrieve_and_write_to_disk,
    download,
)
from openneuro._models import DatasetFile, Snapshot
from tests.utils import load_json

dataset_id_aws = "ds000246"
tag_aws = "1.0.0"
include_aws = "sub-0001/anat"
exclude_aws: list[str] = []

dataset_id_on = "ds000117"
tag_on = None
include_on = "sub-16/ses-meg"
exclude_on = "*.fif"  # save GBs of downloads

invalid_tag = "abcdefg"


@pytest.mark.network
@pytest.mark.parametrize(
    ("dataset_id", "tag", "include", "exclude"),
    [
        # errors on this one as of 2026/01/19
        pytest.param(
            dataset_id_aws,
            tag_aws,
            include_aws,
            exclude_aws,
            id="aws-ds000246",
            marks=pytest.mark.flaky(reruns=5, reruns_delay=5),
        ),
        pytest.param(dataset_id_on, tag_on, include_on, exclude_on, id="on-ds000117"),
    ],
)
def test_download(tmp_path: Path, dataset_id, tag, include, exclude):
    """Test downloading some files."""
    download(
        dataset=dataset_id,
        tag=tag,
        target_dir=tmp_path,
        include=include,
        exclude=exclude,
    )


@pytest.mark.network
def test_download_invalid_tag(
    tmp_path: Path, dataset_id=dataset_id_on, invalid_tag=invalid_tag
):
    """Test handling of a non-existent tag."""
    with pytest.raises(RuntimeError, match="snapshot.*does not exist"):
        download(dataset=dataset_id, tag=invalid_tag, target_dir=tmp_path)


@pytest.mark.network
@pytest.mark.flaky(reruns=5, reruns_delay=5)
def test_resume_download(tmp_path: Path):
    """Test resuming of a dataset download."""
    dataset = "ds000246"
    tag = "1.0.1"
    include = ["CHANGES"]
    download(dataset=dataset, tag=tag, target_dir=tmp_path, include=include)

    # Download some more files
    include = ["sub-0001/meg/*.jpg"]
    download(dataset=dataset, tag=tag, target_dir=tmp_path, include=include)

    # Download from a different revision / tag
    new_tag = "00001"
    include = ["CHANGES"]
    with pytest.raises(FileExistsError, match=f"revision {tag} exists"):
        download(dataset=dataset, tag=new_tag, target_dir=tmp_path, include=include)

    # Try to "resume" from a different dataset
    new_dataset = "ds000117"
    with pytest.raises(RuntimeError, match="existing dataset.*appears to be different"):
        download(dataset=new_dataset, target_dir=tmp_path, include=include)

    # Remove "DatasetDOI" from JSON
    json_path = tmp_path / "dataset_description.json"
    with json_path.open("r", encoding="utf-8") as f:
        dataset_json = json.load(f)

    del dataset_json["DatasetDOI"]
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(dataset_json, f)

    with pytest.raises(RuntimeError, match=r'does not contain "DatasetDOI"'):
        download(dataset=dataset, target_dir=tmp_path)

    # We should be able to resume a download even if "dataset_description.json"
    # is missing
    json_path.unlink()
    include = ["sub-0001/meg/sub-0001_coordsystem.json"]
    download(dataset=dataset, tag=tag, target_dir=tmp_path, include=include)


@pytest.mark.network
def test_ds000248(tmp_path: Path):
    """Test a dataset for that we ship default excludes."""
    dataset = "ds000248"
    download(dataset=dataset, include=["participants.tsv"], target_dir=tmp_path)


@pytest.mark.network
def test_doi_handling(tmp_path: Path):
    """Test that we can handle DOIs that start with 'doi:`."""
    dataset = "ds000248"
    download(dataset=dataset, include=["participants.tsv"], target_dir=tmp_path)

    # Now inject a `doi:` prefix into the DOI
    dataset_description_path = tmp_path / "dataset_description.json"
    dataset_description_text = dataset_description_path.read_text(encoding="utf-8")
    dataset_description = json.loads(dataset_description_text)
    # Make sure we can dumps to get the same thing back (if they change their
    # indent 4->8 for example, we might try to resume our download of the file
    # and things will break in a challenging way)
    dataset_description_rt = json.dumps(dataset_description, indent=4)
    assert dataset_description_text == dataset_description_rt
    # Ensure the dataset doesn't already have the problematic prefix, then add
    assert not dataset_description["DatasetDOI"].startswith("doi:")
    dataset_description["DatasetDOI"] = "doi:" + dataset_description["DatasetDOI"]
    dataset_description_path.write_text(
        data=json.dumps(dataset_description, indent=4), encoding="utf-8"
    )

    # Try to download again
    download(dataset=dataset, include=["participants.tsv"], target_dir=tmp_path)


@pytest.mark.network
def test_restricted_dataset(tmp_path: Path, openneuro_token: str):
    """Test downloading a restricted dataset."""
    with patch.object(openneuro._config, "CONFIG_PATH", tmp_path / ".openneuro"):
        with patch("getpass.getpass", lambda _: openneuro_token):
            openneuro._config.init_config()

        # This is a restricted dataset that is only available if the API token
        # was used correctly.
        download(dataset="ds006412", include="README.txt", target_dir=tmp_path)

    assert (tmp_path / "README.txt").exists()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://openneuro.org/crn/datasets/ds1/objects/abc?filename=README", True),
        ("https://openneuro.org/crn/graphql", True),
        ("https://s3.amazonaws.com/openneuro.org/ds1/README?versionId=x", False),
        ("https://example.com/openneuro.org", False),
    ],
)
def test_auth_cookie_is_scoped_to_openneuro(tmp_path: Path, url: str, expected: bool):
    """The API token must go to openneuro.org and nowhere else.

    Restricted datasets 403 on the file requests unless the token rides along
    (gh-367), but a file's `urls` may be a pre-signed S3 link, and OpenNeuro is
    free to start redirecting elsewhere -- so the jar is domain-scoped rather
    than a plain dict, which cookielib would happily send to any host.
    """
    with patch.object(openneuro._config, "CONFIG_PATH", tmp_path / ".openneuro"):
        with patch("getpass.getpass", lambda _: "s3cr3t"):
            openneuro._config.init_config()
        jar = _download._auth_cookies()

    header = get_cookie_header(jar, niquests.Request("GET", url).prepare())
    assert header == ("accessToken=s3cr3t" if expected else None)


def test_auth_cookie_empty_without_login(tmp_path: Path):
    """Anonymous use must stay anonymous rather than raise."""
    with patch.object(openneuro._config, "CONFIG_PATH", tmp_path / ".openneuro"):
        assert list(_download._auth_cookies()) == []


@pytest.mark.parametrize(
    ("dataset", "include", "expected_files"),
    load_json("expected_files_test_cases.json"),
)
def test_download_file_list_generation(
    dataset: str, include: list[str], expected_files: list[str], tmp_path: Path
):
    """Test that download generates the correct list of files.

    This test verifies the file filtering logic by mocking the
    metadata retrieval and checking that the correct files are
    selected based on include/exclude patterns.

    Test cases are loaded from `expected_files_test_cases.json`
    which contains an array of test case tuples. Each tuple has
    the structure:
    [dataset_id, include_patterns, expected_file_list]

    Where:
    - dataset_id: OpenNeuro dataset identifier (e.g., "ds000117")
    - include_patterns: List of glob patterns to include files
      (e.g., ["*.tsv"], ["sub-01"], ["sub-01/**"])
    - expected_file_list: Complete list of files that should be
      selected, including dataset metadata files

    The test uses `mock_metadata_ds000117.json` which contains
    mock OpenNeuro metadata for dataset ds000117. This file
    simulates the API response with file listings including
    filenames, URLs, and sizes for realistic testing without
    requiring actual API calls. Having a mock
    metadata makes it easy to control which files should be
    selected with different include patterns. The `mock_metadata_ds000117.json`
    file was built manually using the following directory structure:

    |ds000117/
    |--- CHANGES
    |--- README
    |--- dataset_description.json
    |--- participants.json
    |--- participants.tsv
    |--- derivatives/
    |------ freesurfer/
    |--------- sub-01/
    |------------ ses-mri/
    |--------------- anat/
    |------------------ label/
    |--------------------- .lh.BA.thresh.annot.f3h5wZ
    |--------------------- lh.BA.annot
    |--------------------- lh.BA.thresh.annot
    |--------------------- lh.aparc.DKTatlas40.annot
    |--------------------- lh.aparc.a2009s.annot
    |--------------------- lh.aparc.annot
    |--------------------- rh.BA.annot
    |--------------------- rh.BA.thresh.annot
    |--------------------- rh.aparc.DKTatlas40.annot
    |--------------------- rh.aparc.a2009s.annot
    |--------------------- rh.aparc.annot
    |------------------ mri/
    |--------------------- T1.mgz
    |--------------------- aseg.mgz
    |------------------ surf/
    |--------------------- lh.pial
    |--------------------- lh.sphere.reg
    |--------------------- lh.white
    |--------------------- rh.pial
    |--------------------- rh.sphere.reg
    |--------------------- rh.white
    |--------- sub-02/
    |------------ ses-mri/
    |--------------- anat/
    |------------------ label/
    |--------------------- lh.BA.annot
    |--------------------- lh.BA.thresh.annot
    |--------------------- lh.aparc.DKTatlas40.annot
    |--------------------- lh.aparc.a2009s.annot
    |--------------------- lh.aparc.annot
    |--------------------- rh.BA.annot
    |--------------------- rh.BA.thresh.annot
    |--------------------- rh.aparc.DKTatlas40.annot
    |--------------------- rh.aparc.a2009s.annot
    |--------------------- rh.aparc.annot
    |------------------ mri/
    |--------------------- T1.mgz
    |--------------------- aseg.mgz
    |------------------ surf/
    |--------------------- lh.pial
    |--------------------- lh.sphere.reg
    |--------------------- lh.white
    |--------------------- rh.pial
    |--------------------- rh.sphere.reg
    |--------------------- rh.white
    |--- sub-01/
    |------ ses-meg/
    |--------- sub-01_ses-meg_scans.tsv
    |--------- sub-01_ses-meg_task-facerecognition_channels.tsv
    |--------- sub-01_ses-meg_task-facerecognition_meg.json
    |--------- beh/
    |------------ sub-01_ses-meg_task-facerecognition_events.tsv
    |--------- meg/
    |------------ sub-01_ses-meg_coordsystem.json
    |------------ sub-01_ses-meg_headshape.pos
    |------------ sub-01_ses-meg_task-facerecognition_run-01_events.tsv
    |------------ sub-01_ses-meg_task-facerecognition_run-01_meg.fif
    |------------ sub-01_ses-meg_task-facerecognition_run-02_events.tsv
    |------------ sub-01_ses-meg_task-facerecognition_run-02_meg.fif
    |------ ses-mri/
    |--------- anat/
    |------------ sub-01_ses-mri_acq-mprage_T1w.json
    |------------ sub-01_ses-mri_acq-mprage_T1w.nii.gz
    |------------ sub-01_ses-mri_run-1_echo-1_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-1_echo-2_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-1_echo-3_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-1_echo-4_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-1_echo-5_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-1_echo-6_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-1_echo-7_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-2_echo-1_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-2_echo-2_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-2_echo-3_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-2_echo-4_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-2_echo-5_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-2_echo-6_FLASH.nii.gz
    |------------ sub-01_ses-mri_run-2_echo-7_FLASH.nii.gz
    |--------- dwi/
    |------------ sub-01_ses-mri_dwi.bval
    |------------ sub-01_ses-mri_dwi.bvec
    |------------ sub-01_ses-mri_dwi.json
    |------------ sub-01_ses-mri_dwi.nii.gz
    |--------- fmap/
    |------------ sub-01_ses-mri_magnitude1.json
    |------------ sub-01_ses-mri_magnitude1.nii
    |------------ sub-01_ses-mri_magnitude2.json
    |------------ sub-01_ses-mri_magnitude2.nii
    |------------ sub-01_ses-mri_phasediff.json
    |------------ sub-01_ses-mri_phasediff.nii
    |--------- func/
    |------------ sub-01_ses-mri_task-facerecognition_run-01_bold.json
    |------------ sub-01_ses-mri_task-facerecognition_run-01_bold.nii.gz
    |------------ sub-01_ses-mri_task-facerecognition_run-01_events.tsv
    |------------ sub-01_ses-mri_task-facerecognition_run-02_bold.json
    |------------ sub-01_ses-mri_task-facerecognition_run-02_bold.nii.gz
    |------------ sub-01_ses-mri_task-facerecognition_run-02_events.tsv
    |--- sub-02/
    |------ ses-meg/
    |--------- sub-02_ses-meg_scans.tsv
    |--------- sub-02_ses-meg_task-facerecognition_channels.tsv
    |--------- sub-02_ses-meg_task-facerecognition_meg.json
    |--------- beh/
    |------------ sub-02_ses-meg_task-facerecognition_events.tsv
    |--------- meg/
    |------------ sub-02_ses-meg_coordsystem.json
    |------------ sub-02_ses-meg_headshape.pos
    |------------ sub-02_ses-meg_task-facerecognition_run-01_events.tsv
    |------------ sub-02_ses-meg_task-facerecognition_run-01_meg.fif
    |------------ sub-02_ses-meg_task-facerecognition_run-02_events.tsv
    |------------ sub-02_ses-meg_task-facerecognition_run-02_meg.fif
    |------ ses-mri/
    |--------- anat/
    |------------ sub-02_ses-mri_acq-mprage_T1w.json
    |------------ sub-02_ses-mri_acq-mprage_T1w.nii.gz
    |------------ sub-02_ses-mri_run-1_echo-1_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-1_echo-2_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-1_echo-3_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-1_echo-4_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-1_echo-5_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-1_echo-6_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-1_echo-7_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-2_echo-1_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-2_echo-2_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-2_echo-3_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-2_echo-4_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-2_echo-5_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-2_echo-6_FLASH.nii.gz
    |------------ sub-02_ses-mri_run-2_echo-7_FLASH.nii.gz
    |--------- dwi/
    |------------ sub-02_ses-mri_dwi.bval
    |------------ sub-02_ses-mri_dwi.bvec
    |------------ sub-02_ses-mri_dwi.json
    |------------ sub-02_ses-mri_dwi.nii.gz
    |--------- fmap/
    |------------ sub-02_ses-mri_magnitude1.json
    |------------ sub-02_ses-mri_magnitude1.nii
    |------------ sub-02_ses-mri_magnitude2.json
    |------------ sub-02_ses-mri_magnitude2.nii
    |------------ sub-02_ses-mri_phasediff.json
    |------------ sub-02_ses-mri_phasediff.nii
    |--------- func/
    |------------ sub-02_ses-mri_task-facerecognition_run-01_bold.json
    |------------ sub-02_ses-mri_task-facerecognition_run-01_bold.nii.gz
    |------------ sub-02_ses-mri_task-facerecognition_run-01_events.tsv
    |------------ sub-02_ses-mri_task-facerecognition_run-02_bold.json
    |------------ sub-02_ses-mri_task-facerecognition_run-02_bold.nii.gz
    |------------ sub-02_ses-mri_task-facerecognition_run-02_events.tsv
    |--- sub-emptyroom/
    |------ ses-20090409/
    |--------- sub-emptyroom_ses-20090409_scans.tsv
    |--------- meg/
    |------------ sub-emptyroom_ses-20090409_task-noise_meg.fif

    To add more test cases:
    1. Open `src/openneuro/tests/data/expected_files_test_cases.json`
    2. Add new test case as: ["dataset", ["pattern1", "pattern2"],
      ["file1", "file2", ...]]
    3. Include dataset metadata files (CHANGES, README, etc.)
    4. Ensure all expected files match the include patterns
    5. Validate JSON syntax and file paths are correct
    """
    MOCK_METADATA = Snapshot.model_validate(load_json(f"mock_metadata_{dataset}.json"))

    def mock_get_download_metadata(*args, **kwargs):
        return copy.deepcopy(MOCK_METADATA)

    def mock_get_local_tag(*args, **kwargs):
        return None

    async def _download_files_spy(*, files, **kwargs):
        """Spy on _download_files to capture the call arguments."""
        return None

    with (
        patch.object(
            _download, "_get_download_metadata", side_effect=mock_get_download_metadata
        ) as mock_get_download_metadata,
        patch.object(
            _download, "_get_local_tag", side_effect=mock_get_local_tag
        ) as mock_get_local_tag,
        patch.object(
            _download, "_download_files", side_effect=_download_files_spy
        ) as _download_files_spy,
    ):
        # Run the function with an include pattern
        _download.download(
            dataset=dataset,
            target_dir=Path(tmp_path),
            include=include,
        )

        files_arg = _download_files_spy.call_args[1]["files"]
        files_arg = [file.filename for file in files_arg]
        assert len(files_arg) == len(expected_files), (
            f"Expected {len(expected_files)} files, got {len(files_arg)}"
        )
        for file in files_arg:
            assert file in expected_files, f"File {file} not found in expected files"


@pytest.mark.parametrize(
    ("dataset", "include", "expected_num_files"),
    load_json("expected_file_count_test_cases.json"),
)
def test_download_file_count(
    dataset: str, include: list[str], expected_num_files: int, tmp_path: Path
):
    """Test that download generates the correct number of files.

    This test verifies the file filtering logic by mocking
    the metadata retrieval and checking that the correct
    number of files are selected based on include patterns.

    Test cases are loaded from `expected_file_count_test_cases.json`
    which contains an array of test case tuples. Each tuple has
    the structure:
    [dataset_id, include_patterns, expected_file_count]

    Where:
    - dataset_id: OpenNeuro dataset identifier (e.g., "ds000117")
    - include_patterns: List of glob patterns to include files
      (e.g., ["*"], ["sub-01"], ["sub-01/**/*.tsv"])
    - expected_file_count: Integer count of files that should
      be selected by the include patterns

    To add more test cases:
    1. Open `src/openneuro/tests/data/expected_file_count_test_cases.json`
    2. Add new test case as: ["dataset", ["pattern1", "pattern2"],
      count_number]
    3. Count should include dataset metadata files in total
    4. Verify count matches actual files selected by patterns
    5. Ensure JSON syntax is valid and numbers are integers

    """
    MOCK_METADATA = Snapshot.model_validate(load_json(f"mock_metadata_{dataset}.json"))

    def mock_get_download_metadata(*args, **kwargs):
        return copy.deepcopy(MOCK_METADATA)

    def mock_get_local_tag(*args, **kwargs):
        return None

    async def _download_files_spy(*, files, **kwargs):
        """Spy on _download_files to capture the call arguments."""
        return None

    with (
        patch.object(
            _download,
            "_get_download_metadata",
            side_effect=mock_get_download_metadata,
        ),
        patch.object(_download, "_get_local_tag", side_effect=mock_get_local_tag),
        patch.object(
            _download, "_download_files", side_effect=_download_files_spy
        ) as _download_files_spy,
    ):
        # Run the function with an include pattern
        _download.download(
            dataset=dataset,
            tag="1.1.0",
            target_dir=tmp_path,
            include=include,
        )

        files_arg = _download_files_spy.call_args[1]["files"]
        files_arg = [file.filename for file in files_arg]
        assert len(files_arg) == expected_num_files, (
            f"Expected {expected_num_files} files, got {len(files_arg)}"
        )


def _selected_files(tmp_path: Path, names: set[str], **kwargs) -> set[str]:
    """Run download against a synthetic snapshot without transferring files."""
    snapshot = Snapshot(
        id="ds000000:1.0.0",
        files=[DatasetFile(filename=n, urls=["http://x"], size=1, id=n) for n in names],
    )

    with (
        patch.object(_download, "_get_download_metadata", return_value=snapshot),
        patch.object(_download, "_get_local_tag", return_value=None),
        patch.object(_download, "_download_files", return_value=None) as spy,
    ):
        download(dataset="ds000000", target_dir=tmp_path / "out", **kwargs)
    return {f.filename for f in spy.call_args.kwargs["files"]}


def test_essential_dataset_files(tmp_path: Path):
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
    assert _selected_files(tmp_path, names) == names - {".hidden"}
    assert _selected_files(tmp_path, names, include=[data]) == essential | {data}
    assert _selected_files(tmp_path, names, exclude=["*", "**/.*"]) == essential


@pytest.mark.parametrize("root_dictionary", ["scans.json", "ses-a_scans.json"])
def test_selected_session_metadata(tmp_path: Path, root_dictionary: str):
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
        tmp_path,
        selected | summaries | unrelated,
        include=["sub-01/ses-*/meg/*run-01*"],
        exclude=["sub-01/ses-b", "*.json", "*_scans.tsv", "*_sessions.tsv"],
    )
    assert actual == selected | summaries


def test_selected_subject_metadata(tmp_path: Path):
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
    assert _selected_files(tmp_path, names, include=[data]) == summaries | {
        data,
        "participants.tsv",
    }
    assert _selected_files(tmp_path, names, include=["derivatives"]) == {
        f"derivatives/pipeline/{data}",
        "participants.tsv",
    }
    assert _selected_files(tmp_path, names, include=["participants.tsv"]) == {
        "participants.tsv"
    }


def _mock_response(
    *chunks: bytes | Exception,
    status: int = 200,
    etag: str | None = None,
    content_range: str | None = None,
) -> AsyncMock:
    """Stream chunks in order, raising any supplied exception mid-response."""
    headers = {}
    if etag is not None:
        headers["etag"] = etag
    if content_range is not None:
        headers["Content-Range"] = content_range
    response = AsyncMock(status_code=status, ok=status < 400, headers=headers)

    async def iter_content(chunk_size=-1, decode_unicode=False):
        async def gen():
            for chunk in chunks:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

        return gen()

    response.iter_content = iter_content
    return response


def _make_dataset_client(
    *,
    bodies: dict[str, bytes],
    get_status: dict[str, int] | None = None,
    etag: str | None = None,
):
    """Fake `niquests.AsyncSession` serving a whole dataset, keyed by filename.

    `bodies` maps a filename to the bytes its GET yields; `get_status` overrides
    the GET status code for a filename; `etag` is reported by HEAD and GET.
    """
    get_status = get_status or {}

    quoted_etag = f'"{etag}"' if etag else None

    async def head(url, *, headers=None, timeout=None):
        return _mock_response(etag=quoted_etag)

    async def get(url, *, headers=None, timeout=None, stream=None, hooks=None):
        name = next((name for name in bodies if url.endswith(name)), "")
        return _mock_response(
            bodies.get(name, b""), status=get_status.get(name, 200), etag=quoted_etag
        )

    client = AsyncMock()
    client.head = AsyncMock(wraps=head)
    client.get = AsyncMock(wraps=get)
    # A real jar, not an AsyncMock child: the auth cookie is merged into the
    # session's jar, and awaiting is not part of that API.
    client.cookies = RequestsCookieJar()
    return client


def _requested_ranges(client):
    """Return one entry per GET, including None for full downloads."""
    return [call.kwargs["headers"].get("Range") for call in client.get.await_args_list]


def _run_download_files(tmp_path: Path, client, files, **kwargs):
    """Drive the real `_download_files` against a fake session."""
    stats = _download._DownloadStats()
    with patch.object(_download.niquests, "AsyncSession") as session:
        session.return_value.__aenter__.return_value = client
        failures = asyncio.run(
            _download._download_files(
                target_dir=tmp_path,
                files=files,
                verify_hash=kwargs.pop("verify_hash", False),
                verify_size=kwargs.pop("verify_size", True),
                max_retries=kwargs.pop("max_retries", 1),
                retry_backoff=0.0,
                max_concurrent_downloads=3,
                query_str="query {}",
                stats=stats,
                dataset_id=kwargs.pop("dataset_id", "ds000000"),
                **kwargs,
            )
        )
    return failures, stats


_MD5 = hashlib.md5(b"hello").hexdigest()
_SHA256 = hashlib.sha256(b"hello").hexdigest()
_BLOB = hashlib.sha1(b"blob 5\0hello").hexdigest()
_EMPTY_BLOB = hashlib.sha1(b"blob 0\0").hexdigest()


def _snapshot_file(key, *, annexed, size=5, tag=None):
    raw = {
        "id": "ds000246:1.0.1",
        "files": [
            dict(
                filename="file",
                urls=["https://example.org/file"],
                id=key,
                annexed=annexed,
                directory=False,
                size=size,
            )
        ],
    }
    data = {"snapshot": raw} if tag else {"dataset": {"latestSnapshot": raw}}
    with (
        patch.object(_download, "_check_snapshot_exists"),
        patch.object(_download, "_retry_request", return_value={"data": data}) as query,
    ):
        snapshot = _download._get_openneuro_metadata(
            dataset_id="ds000246", tag=tag, max_retries=0
        )
    fields = query.call_args.args[0].split()
    assert "annexed" in fields and "directory" in fields
    return snapshot.files[0]


@pytest.mark.parametrize(
    ("key", "flags", "size", "expected"),
    [
        (f"MD5-s5--{_MD5}", {"annexed": True}, 5, (_MD5, "md5")),
        (f"SHA256E-s5--{_SHA256}", {"annexed": True}, None, (_SHA256, "sha256")),
        (f"MD5E-s6--{_MD5}", {"annexed": True}, 5, None),
        (f"MD5-s5--{_MD5}.txt", {"annexed": True}, 5, None),
        (f"MD5E-s5--{_MD5}.", {"annexed": True}, 5, None),
        (f"MD5E-s5--{_MD5}.txt/x", {"annexed": True}, 5, None),
        (f"MD5E-s5--{_MD5}a", {"annexed": True}, 5, None),
        (f"MD5E-s5--{_MD5[1:]}z", {"annexed": True}, 5, None),
        (f"SHA256E-s5--{_MD5}", {"annexed": True}, 5, None),
        (f"SHA1E-s5--{_BLOB}", {"annexed": True}, 5, None),
        (f"MD5E-s5--{_MD5}", {"annexed": False}, 5, None),
        (f"MD5E-s5--{_MD5}", {}, 5, None),
        (_BLOB, {"annexed": True}, 5, None),
        (_BLOB, {}, 5, None),
        (_BLOB, {"annexed": False, "directory": None}, 5, None),
        (_BLOB, {"annexed": False, "directory": True}, 5, None),
        (_BLOB, {"annexed": False}, None, None),
        (_BLOB, {"annexed": False}, 0, None),  # Ordinary symlink
        (_EMPTY_BLOB, {"annexed": False}, 0, (_EMPTY_BLOB, "git")),
        (_EMPTY_BLOB, {"annexed": False}, 5, None),
        ("0" * 40, {"annexed": False}, 5, None),
        ("z" * 40, {"annexed": False}, 5, None),
        ("ds000246:" + _BLOB, {"annexed": False}, 5, None),
    ],
)
def test_snapshot_checksum_shapes(key, flags, size, expected):
    """Only unambiguous file IDs yield native checksums."""
    flags = {"directory": False, **flags}
    file = DatasetFile(filename="file", id=key, size=size, **flags)
    assert file.checksum is None  # The shared model never interprets IDs.
    assert _download._openneuro_checksum(file) == expected


@pytest.mark.parametrize(
    ("key", "algorithm", "etag"),
    [
        (f"MD5E-s5--{_MD5}.meg4", "md5", "0" * 32 + "-2"),
        (f"SHA256E-s5--{_SHA256}.nii.gz", "sha256", None),
        (_BLOB, "git", hashlib.md5(b"HELLO").hexdigest()),
    ],
)
@pytest.mark.parametrize("body", [b"hello", b"HELLO"])
def test_snapshot_verification(tmp_path, key, algorithm, etag, body):
    """A snapshot hash takes priority even over a plausible but wrong ETag."""
    file = _snapshot_file(key, annexed=algorithm != "git", tag="1.0.1")
    assert file.checksum_algorithm == algorithm
    client = _make_dataset_client(bodies={"file": body}, etag=etag)
    failures, _ = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=0
    )
    client.head.assert_not_awaited()
    client.get.assert_awaited_once()
    if body == b"hello":
        assert not failures
    else:
        assert "Hash mismatch" in failures[0][1].reason
        assert not (tmp_path / "file").exists()


@pytest.mark.parametrize(
    "key", [f"MD5E-s5--{_MD5}.meg4", f"SHA256E-s5--{_SHA256}.nii.gz", _BLOB]
)
@pytest.mark.parametrize("existing", [b"hello", b"HELLO", b"he", b"HE"])
def test_snapshot_local_bytes(tmp_path, existing, key):
    """Verify local bytes both before skipping and when appending a range."""
    file = _snapshot_file(key, annexed=key != _BLOB)
    target = tmp_path / "file"
    target.write_bytes(existing)
    client = _make_dataset_client(bodies={"file": b"hello"})
    client.head.return_value = MagicMock(status_code=503, headers={})
    if len(existing) == 2:
        client.get.return_value = _mock_response(
            b"llo", status=206, content_range="bytes 2-4/5"
        )
    failures, stats = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=0
    )
    client.head.assert_not_awaited()
    if existing == b"hello":
        client.get.assert_not_awaited()
    else:
        assert _requested_ranges(client) == ["bytes=2-" if len(existing) == 2 else None]
    if existing == b"HE":
        assert "Hash mismatch" in failures[0][1].reason
        assert not target.exists()
    else:
        assert not failures
        assert target.read_bytes() == b"hello"
        assert stats.n_bytes == {b"hello": 0, b"HELLO": 5, b"he": 3}[existing]


@pytest.mark.parametrize(
    "size, existing",
    [(None, b"old"), (5, b"too long"), (5, b"wrong")],
    ids=["unknown-size", "oversized", "hash-mismatch"],
)
@pytest.mark.parametrize(
    "status, chunks, reason",
    [
        (404, (), "HTTP 404"),
        (200, (b"he", niquests.ReadTimeout()), "Request timed out"),
        (200, (b'{"error":"busy"}',), "JSON error response"),
        (200, (b"other",), "Hash mismatch"),
    ],
    ids=["404", "timeout", "json", "bad-hash"],
)
def test_failed_replacement_preserves_file(
    tmp_path, size, existing, status, chunks, reason
):
    """Keep the original until the replacement has passed verification."""
    file = _snapshot_file(f"MD5E-s5--{_MD5}", annexed=True, size=size)
    target = tmp_path / "file"
    target.write_bytes(existing)
    client = _make_dataset_client(bodies={})
    client.get.return_value = _mock_response(*chunks, status=status)
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path, client, [file], verify_hash=True, max_retries=0
        )
    assert len(failures) == 1
    assert reason in failures[0][1].reason
    assert progress.tasks[0].completed == 0
    client.head.assert_not_awaited()
    client.get.assert_awaited_once()
    assert stats.n_files == 0
    assert target.read_bytes() == existing
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("size", [None, 0])
def test_empty_replacement(tmp_path, size):
    """Only replace with an empty file when metadata confirms it is empty."""
    file = _snapshot_file("unknown", annexed=True, size=size)
    target = tmp_path / "file"
    target.write_bytes(b"old")
    client = _make_dataset_client(bodies={"file": b""})
    failures, _ = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=0
    )
    if size is None:
        assert "Empty response" in failures[0][1].reason
        assert target.read_bytes() == b"old"
    else:
        assert not failures
        assert target.read_bytes() == b""


def test_repeat_empty_download_without_metadata(tmp_path):
    """An empty response can safely replace an already empty file."""
    file = _snapshot_file("unknown", annexed=True, size=None)
    client = _make_dataset_client(bodies={"file": b""})
    for _ in range(2):
        failures, _ = _run_download_files(
            tmp_path, client, [file], verify_hash=True, max_retries=0
        )
        assert not failures
        assert (tmp_path / "file").read_bytes() == b""
    client.head.assert_not_awaited()
    assert client.get.await_count == 2


def test_resume_replacement(tmp_path):
    """Resume the new bytes, not the original, after a short replacement GET."""
    file = _snapshot_file(_BLOB, annexed=False)
    target = tmp_path / "file"
    target.write_bytes(b"wrong")
    client = _make_dataset_client(bodies={})

    async def get(url, *, headers, **kwargs):
        assert target.read_bytes() == b"wrong"
        if headers.get("Range") == "bytes=2-":
            return _mock_response(b"llo", status=206, content_range="bytes 2-4/5")
        return _mock_response(b"he")

    client.get.side_effect = get
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path, client, [file], verify_hash=True
        )
    assert not failures
    assert client.get.await_count == 2
    assert progress.tasks[0].completed == 5
    assert (stats.n_files, stats.n_bytes) == (1, 5)
    assert target.read_bytes() == b"hello"
    assert list(tmp_path.iterdir()) == [target]


def test_existing_file_verification_is_bounded(tmp_path):
    """Limit local reads independently of the three GET slots in this test."""
    file = _snapshot_file(_BLOB, annexed=False)
    files = [file.model_copy(update={"filename": str(i)}) for i in range(12)]
    for item in files:
        (tmp_path / item.filename).write_bytes(b"hello")

    active = peak = 0
    lock = threading.Lock()
    full = threading.Event()
    file_digest = hashlib.file_digest

    def counted_digest(stream, digest):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 4:
                full.set()
        try:
            # Keep tiny files open until four readers have actually entered.
            assert full.wait(timeout=5)
            return file_digest(stream, digest)
        finally:
            with lock:
                active -= 1

    client = _make_dataset_client(bodies={})
    with patch.object(hashlib, "file_digest", counted_digest):
        failures, stats = _run_download_files(tmp_path, client, files, verify_hash=True)
    assert not failures
    assert stats.n_files == 0
    assert peak == 4


def test_local_hash_cancellation_waits_for_close(tmp_path):
    """Cancellation must not return control to cleanup with an open reader."""
    path = tmp_path / "file"
    path.write_bytes(b"hello")
    release = threading.Event()
    file_digest = hashlib.file_digest

    async def run():
        loop = asyncio.get_running_loop()
        opened = loop.create_future()

        def blocked_digest(stream, digest):
            loop.call_soon_threadsafe(opened.set_result, stream)
            assert release.wait(timeout=5)
            return file_digest(stream, digest)

        with patch.object(hashlib, "file_digest", blocked_digest):
            task = asyncio.create_task(
                _download._hash_local_file_async(path, "md5", size=5)
            )
            try:
                stream = await asyncio.wait_for(opened, timeout=5)
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert stream.closed

    asyncio.run(run())


@pytest.mark.parametrize("etag", [_MD5, "z" * 32, _MD5 + "-2", None])
def test_snapshot_fallback(tmp_path, etag):
    """Only a single-part MD5 can catch corruption without a usable ID."""
    file = _snapshot_file("unknown", annexed=True)
    client = _make_dataset_client(bodies={"file": b"HELLO"}, etag=etag)
    failures, _ = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=0
    )
    assert bool(failures) == (etag == _MD5)
    client.head.assert_not_awaited()
    client.get.assert_awaited_once()


@pytest.mark.parametrize("existing", [b"hello", b"wrong"])
@pytest.mark.parametrize("retry_probe", [False, True])
def test_existing_etag_fallback(tmp_path, existing, retry_probe):
    """Only probe when an ETag can decide whether to skip the file."""
    file = _snapshot_file("unknown", annexed=True)
    target = tmp_path / "file"
    target.write_bytes(existing)
    client = _make_dataset_client(bodies={"file": b"hello"}, etag=_MD5)
    if retry_probe:
        client.head.side_effect = [
            niquests.ReadTimeout(),
            MagicMock(status_code=200, ok=True, headers={"etag": _MD5}),
        ]
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, _ = _run_download_files(tmp_path, client, [file], verify_hash=True)
    assert not failures
    assert progress.tasks[0].completed == 5
    assert client.head.await_count == 1 + retry_probe
    assert client.get.await_count == int(existing != b"hello")
    assert target.read_bytes() == b"hello"


@pytest.mark.parametrize("key", [_BLOB, "unknown"])
def test_snapshot_verification_disabled(tmp_path, key):
    """Disabled verification ignores both the snapshot and the ETag."""
    file = _snapshot_file(key, annexed=False)
    client = _make_dataset_client(bodies={"file": b"HELLO"}, etag=_MD5)
    with patch.object(_download, "_make_hasher") as hasher:
        for _ in range(2):
            failures, _ = _run_download_files(
                tmp_path, client, [file], verify_hash=False
            )
            assert not failures
    client.head.assert_not_awaited()
    client.get.assert_awaited_once()
    hasher.assert_not_called()


def test_download_files_collects_failures(tmp_path: Path):
    """Terminal failures are collected while the other files still finish.

    Exercises the real `_download_files` machinery (gh-309), unlike
    `test_partial_download_failure`, which stubs out `_download_file`.
    """
    names = ["ok1.bin", "gone.bin", "short.bin", "ok2.bin", "nourl.bin"]
    files = [
        DatasetFile(
            filename=n,
            # `nourl.bin` has no URLs at all, so it fails before any request.
            urls=None if n == "nourl.bin" else [f"https://example.com/{n}"],
            size=100,
            id=n,
        )
        for n in names
    ]
    failures, stats = _run_download_files(
        tmp_path,
        _make_dataset_client(
            bodies={n: b"x" * 100 for n in names} | {"short.bin": b"x" * 150},
            get_status={"gone.bin": 404},
        ),
        files,
    )

    reasons = {path: exc.reason for path, exc in failures}
    assert set(reasons) == {"gone.bin", "short.bin", "nourl.bin"}
    assert "HTTP 404" in reasons["gone.bin"]
    assert "Size mismatch" in reasons["short.bin"]
    assert "No download URLs" in reasons["nourl.bin"]

    # The healthy files completed despite their neighbours failing.
    for name in ("ok1.bin", "ok2.bin"):
        assert (tmp_path / name).read_bytes() == b"x" * 100
    assert stats.n_files == 2
    assert stats.n_bytes == 200


def test_unexpected_exception_keeps_its_type(tmp_path: Path):
    """A non-_DownloadError escaping a task is reported with its type.

    These are bugs rather than download failures, and a bare message says very
    little without the exception class that produced it.
    """
    name = "boom.bin"
    files = [
        DatasetFile(
            filename=name, urls=[f"https://example.com/{name}"], size=1, id=name
        )
    ]

    async def explode(**kwargs):
        raise KeyError("urls")

    with patch.object(_download, "_download_file", side_effect=explode):
        failures, _ = _run_download_files(
            tmp_path, _make_dataset_client(bodies={}), files
        )

    assert [path for path, _ in failures] == [name]
    assert failures[0][1].reason == "KeyError: 'urls'"


def test_all_files_missing_urls(tmp_path: Path):
    """Every file failing before any request still returns a clean summary."""
    names = ["a.bin", "b.bin"]
    files = [DatasetFile(filename=n, urls=None, size=100, id=n) for n in names]

    failures, stats = _run_download_files(
        tmp_path, _make_dataset_client(bodies={}), files
    )

    assert [path for path, _ in failures] == names
    assert all("No download URLs" in exc.reason for _, exc in failures)
    assert stats.n_files == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "bad", ["../x", "a/../../x", "/etc/passwd", "C:\\x", "C:x", "\\foo", "\\\\s\\s", ""]
)
def test_validated_outfile(tmp_path: Path, bad: str):
    """Remote metadata must not be able to write outside the target directory."""
    kwargs = dict(target_dir=tmp_path, dataset_id="ds000000")
    with pytest.raises(RuntimeError, match="open an issue"):
        _download._validated_outfile(bad, **kwargs)
    assert _download._validated_outfile("sub/dir/f", **kwargs) == tmp_path / "sub/dir/f"


def test_download_files_rejects_escaping_paths(tmp_path: Path):
    """The pipeline itself must refuse a bad name before writing anything."""
    target_dir = tmp_path / "ds000000"
    target_dir.mkdir()
    files = [
        DatasetFile(filename="../x", urls=["https://example.com/x"], size=1, id="x")
    ]

    with pytest.raises(RuntimeError, match="open an issue"):
        _run_download_files(target_dir, _make_dataset_client(bodies={}), files)

    assert list(tmp_path.iterdir()) == [target_dir]
    assert not list(target_dir.iterdir())


def test_download_files_accepts_nested_paths(tmp_path: Path):
    """The usual dataset layout keeps working, parent directories included."""
    name = "sub/dir/file.txt"
    files = [
        DatasetFile(filename=name, urls=[f"https://example.com/{name}"], size=4, id="x")
    ]

    failures, _ = _run_download_files(
        tmp_path, _make_dataset_client(bodies={name: b"abcd"}), files
    )

    assert not failures
    assert (tmp_path / name).read_bytes() == b"abcd"


@pytest.mark.parametrize("extra_bytes", [0, 10])
def test_json_error_body_is_never_silently_accepted(tmp_path: Path, extra_bytes: int):
    """An error blob must not be mistaken for the file on a later attempt.

    The server sometimes returns `{"error": ...}` instead of the data. That is
    retryable, but if the blob is left on disk and its size happens to match the
    declared size, the next attempt sees a complete file and skips -- reporting
    success while the blob stays on disk. There is no hash to catch it when the
    etag is not an MD5 (e.g. multipart S3 uploads).
    """
    blob = b'{"error": "an unknown error occurred accessing this file"}'
    name = "tiny.json"
    files = [
        DatasetFile(
            filename=name,
            urls=[f"https://example.com/{name}"],
            size=len(blob) + extra_bytes,
            id=name,
        )
    ]
    failures, stats = _run_download_files(
        tmp_path,
        _make_dataset_client(bodies={name: blob}),  # no etag
        files,
        verify_hash=True,
    )

    assert len(failures) == 1
    assert "JSON error response" in failures[0][1].reason
    assert not (tmp_path / name).exists()
    assert stats.n_files == 0


def test_terminal_failure_reported_immediately(tmp_path: Path):
    """Terminal failures are announced as they happen, not only at the end.

    The end-of-run summary can be hours away on a large dataset, and a 404 has
    no retries to report, so it would otherwise be silent (gh-309).
    """
    names = ["gone.bin", "ok.bin"]
    files = [
        DatasetFile(filename=n, urls=[f"https://example.com/{n}"], size=100, id=n)
        for n in names
    ]
    said: list[str] = []

    def record(msg: str, **kwargs: object) -> None:
        said.append(msg)

    with patch.object(_download, "cprint", side_effect=record):
        failures, _ = _run_download_files(
            tmp_path,
            _make_dataset_client(
                bodies={n: b"x" * 100 for n in names}, get_status={"gone.bin": 404}
            ),
            files,
        )

    assert len(failures) == 1
    # Announced by _download_file, i.e. before _download_files even returns.
    assert any("gone.bin" in msg and "HTTP 404" in msg for msg in said)
    assert not any("ok.bin" in msg for msg in said)


@pytest.mark.parametrize(
    ("first_body", "retry_etag", "retry_body", "success"),
    [
        (b"wrong", None, b"hello", True),
        (b"wrong", None, b"wrong", False),
        (b"wrong", "0" * 32 + "-2", b"wrong", False),
        (b"wrong", hashlib.md5(b"fresh").hexdigest(), b"fresh", True),
        (b'{"error":"busy"}', hashlib.md5(b"fresh").hexdigest(), b"fresh", True),
        (b"too long", hashlib.md5(b"fresh").hexdigest(), b"fresh", True),
        (b"", hashlib.md5(b"fresh").hexdigest(), b"fresh", True),
    ],
)
def test_hash_mismatch_retry(
    tmp_path: Path, first_body, retry_etag, retry_body, success
):
    """Refresh the ETag after discarding bytes, retaining the last usable MD5."""
    target = tmp_path / "test.bin"
    file = DatasetFile(
        filename=target.name, urls=["https://example.org/test.bin"], size=5, id="test"
    )
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [
        _mock_response(first_body, etag=f'"{_MD5}"'),
        _mock_response(retry_body, etag=f'"{retry_etag}"' if retry_etag else None),
    ]
    failures, stats = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=1
    )

    client.head.assert_not_awaited()
    assert client.get.await_count == 2
    assert "Range" not in client.get.await_args.kwargs["headers"]
    if success:
        assert not failures
        assert target.read_bytes() == retry_body
        assert (stats.n_files, stats.n_bytes) == (1, 5)
    else:
        assert len(failures) == 1
        assert "Hash mismatch" in failures[0][1].reason
        assert not target.exists()


@pytest.mark.parametrize(
    "existing, body",
    [(None, b"hello"), (b"he", b"hello"), (b"wrong", b"hello"), (b"wrong", b"other")],
)
@pytest.mark.parametrize("timeout", [False, True])
def test_json_error_etag_does_not_replace_file_etag(tmp_path, existing, body, timeout):
    """An error's MD5 is neither a file checksum nor a reason to forget one."""
    file = _snapshot_file("unknown", annexed=True)
    target = tmp_path / "file"
    if existing is not None:
        target.write_bytes(existing)
    client = _make_dataset_client(bodies={}, etag=_MD5)
    error = b'{"error":"busy"}'
    ending = niquests.ReadTimeout() if timeout else b""
    client.get.side_effect = [
        _mock_response(error, ending, etag=hashlib.md5(error).hexdigest()),
        _mock_response(body),
    ]
    failures, _ = _run_download_files(tmp_path, client, [file], verify_hash=True)
    assert client.get.await_count == 2
    if body != b"hello":
        # Only a complete local file had a HEAD probe supplying the true MD5.
        assert f"expected {_MD5}" in failures[0][1].reason
        assert target.read_bytes() == existing
    else:
        assert not failures
        assert target.read_bytes() == body


@pytest.mark.parametrize("existing", [None, b"original content"])
@pytest.mark.parametrize("max_retries", [0, 1])
def test_interrupted_json_error_matches_size(tmp_path, existing, max_retries):
    """Even a matching size and ETag must not make an error body a valid file."""
    error = b'{"error":"busy"}'
    body = b"x" * len(error)
    file = _snapshot_file("unknown", annexed=True, size=len(error))
    target = tmp_path / "file"
    if existing is not None:
        target.write_bytes(existing)
    client = _make_dataset_client(bodies={}, etag=hashlib.md5(body).hexdigest())
    client.get.side_effect = [
        _mock_response(
            error[:5],
            error[5:],
            niquests.ReadTimeout(),
            etag=hashlib.md5(error).hexdigest(),
        ),
        _mock_response(body),
    ]
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path, client, [file], verify_hash=True, max_retries=max_retries
        )
    assert client.get.await_count == 1 + max_retries
    if max_retries:
        assert not failures
        assert target.read_bytes() == body
        assert stats.n_bytes == progress.tasks[0].completed == len(body)
    else:
        assert "JSON error response" in failures[0][1].reason
        assert (target.read_bytes() if target.exists() else None) == existing
        assert stats.n_bytes == progress.tasks[0].completed == 0


def test_overall_progress_not_double_counted_on_retry(tmp_path: Path):
    """Discarding a bad file on retry must uncount the bytes it contributed.

    A hash mismatch is retried (gh-309), and each attempt re-downloads the whole
    file; without a rollback the overall bar counted every attempt.
    """
    name = "bad.bin"
    files = [
        DatasetFile(
            filename=name, urls=[f"https://example.com/{name}"], size=100, id=name
        )
    ]
    max_retries = 2
    seen: list[float] = []

    class _RecordingProgress(Progress):
        def update(self, task_id, **kwargs):
            super().update(task_id, **kwargs)
            for task in self.tasks:
                if task.id == task_id and task.description == "Overall":
                    seen.append(task.completed)

    # An ETag that cannot match the body, so every attempt mismatches.
    client = _make_dataset_client(bodies={name: b"x" * 100}, etag="0" * 32)
    with patch.object(
        _download, "_make_progress", lambda: _RecordingProgress(disable=True)
    ):
        failures, _ = _run_download_files(
            tmp_path,
            client,
            files,
            verify_hash=True,
            max_retries=max_retries,
        )

    assert len(failures) == 1
    assert "Hash mismatch" in failures[0][1].reason
    client.head.assert_not_awaited()
    assert client.get.await_count == max_retries + 1
    assert f"{max_retries} retries" in failures[0][1].reason
    # Every attempt streams the full file, but the bar must never run past it.
    assert max(seen) == 100
    assert seen[-1] == 0
    assert not (tmp_path / name).exists()


def test_partial_download_failure(tmp_path: Path) -> None:
    """A single file failure must not abort other downloads."""
    metadata = Snapshot.model_validate(load_json("mock_metadata_ds000117.json"))
    fail_filename = "participants.tsv"
    attempted: list[str] = []

    async def patched_download_file(*, remote_path: str, **kwargs):
        attempted.append(remote_path)
        if remote_path == fail_filename:
            raise _download._DownloadError(reason="Size mismatch.", hint="")

    with (
        patch.object(_download, "_get_download_metadata", return_value=metadata),
        patch.object(_download, "_get_local_tag", return_value=None),
        patch.object(_download, "_download_file", side_effect=patched_download_file),
    ):
        with pytest.raises(RuntimeError, match="Failed to download 1 file"):
            download(dataset="ds000117", tag="1.1.0", target_dir=tmp_path)

    assert fail_filename in attempted
    assert len(attempted) > 1


# -- Glob matching tests --


@pytest.mark.parametrize(
    ("filenames", "patterns", "expected"),
    [
        # Leading / anchors to root
        (
            ["participants.tsv", "README", "sub-01/ses-meg/file.tsv"],
            ["/*.tsv"],
            {"/*.tsv": {"participants.tsv"}},
        ),
        # * does not cross /
        (
            ["sub-01/file.tsv", "sub-01/ses-meg/file.tsv"],
            ["sub-01/*.tsv"],
            {"sub-01/*.tsv": {"sub-01/file.tsv"}},
        ),
        # ** crosses /
        (
            ["sub-01/ses-meg/file.tsv", "sub-01/a/b/c/file.tsv", "sub-02/file.tsv"],
            ["sub-01/**/*.tsv"],
            {"sub-01/**/*.tsv": {"sub-01/ses-meg/file.tsv", "sub-01/a/b/c/file.tsv"}},
        ),
        # Bare pattern without / expands as directory prefix
        (
            ["sub-01/file.tsv", "sub-01/ses-meg/file.tsv", "sub-010/file.tsv"],
            ["sub-01"],
            {"sub-01": {"sub-01/file.tsv", "sub-01/ses-meg/file.tsv"}},
        ),
        # Bare wildcard pattern expands as directory prefix
        (
            [
                "sub-01/file.tsv",
                "sub-02/file.tsv",
                "sub-010/file.tsv",
                "participants.tsv",
            ],
            ["sub-0?"],
            {
                "sub-0?": {
                    "sub-01/file.tsv",
                    "sub-02/file.tsv",
                },
            },
        ),
        # ** at end
        (
            ["sub-01/anything/here", "sub-02/other"],
            ["sub-01/**"],
            {"sub-01/**": {"sub-01/anything/here"}},
        ),
        # **/*.tsv matches .tsv files at any depth
        (
            ["participants.tsv", "sub-01/file.tsv", "sub-01/ses-meg/file.tsv"],
            ["**/*.tsv"],
            {
                "**/*.tsv": {
                    "participants.tsv",
                    "sub-01/file.tsv",
                    "sub-01/ses-meg/file.tsv",
                }
            },
        ),
        # * alone matches everything via directory expansion
        (
            ["participants.tsv", "sub-01/file.tsv"],
            ["*"],
            {"*": {"participants.tsv", "sub-01/file.tsv"}},
        ),
        # Combined include/exclude scenario
        (
            ["sub-01/a.tsv", "sub-01/b.nii", "sub-02/a.tsv"],
            ["sub-01/**/*.tsv"],
            {"sub-01/**/*.tsv": {"sub-01/a.tsv"}},
        ),
        # No match returns empty set
        (
            ["sub-01/file.tsv"],
            ["sub-99"],
            {"sub-99": set()},
        ),
        # MATCHBASE: bare *.ext matches at any depth (gitignore semantics)
        (
            [
                "sub-01/meg/run.fif",
                "sub-01/ses-meg/meg/run.fif",
                "root.fif",
            ],
            ["*.fif"],
            {
                "*.fif": {
                    "sub-01/meg/run.fif",
                    "sub-01/ses-meg/meg/run.fif",
                    "root.fif",
                }
            },
        ),
        # *.tsv matches at any depth via MATCHBASE
        (
            ["participants.tsv", "sub-01/file.tsv", "sub-01/ses-meg/file.tsv"],
            ["*.tsv"],
            {
                "*.tsv": {
                    "participants.tsv",
                    "sub-01/file.tsv",
                    "sub-01/ses-meg/file.tsv",
                }
            },
        ),
        # Directory path with / expands via /**
        (
            [
                "sub-0001/anat/T1w.nii",
                "sub-0001/anat/bold.json",
                "sub-0001/func/run.nii",
            ],
            ["sub-0001/anat"],
            {
                "sub-0001/anat": {
                    "sub-0001/anat/T1w.nii",
                    "sub-0001/anat/bold.json",
                }
            },
        ),
        # Trailing slash pattern
        (
            ["sub-01/file.tsv", "sub-01/ses-meg/file.tsv"],
            ["sub-01/"],
            {"sub-01/": {"sub-01/file.tsv", "sub-01/ses-meg/file.tsv"}},
        ),
        # Anchored pattern with / disables MATCHBASE
        (
            ["participants.tsv", "sub-01/file.tsv"],
            ["/*.tsv"],
            {"/*.tsv": {"participants.tsv"}},
        ),
    ],
)
def test_glob_filter(
    filenames: list[str],
    patterns: list[str],
    expected: dict[str, set[str]],
):
    """Test _glob.glob_filter against various patterns."""
    from openneuro._glob import glob_filter

    result = glob_filter(filenames, patterns)
    assert result == expected


# -- _safe_query tests --


@pytest.fixture
def _no_token():
    """Stub out get_token so _safe_query skips authentication."""
    with patch("openneuro._download.get_token", side_effect=ValueError):
        yield


@pytest.fixture
def _mock_gql_response(request):
    """Patch niquests.Session to return a mock response from _safe_query.

    Use `@pytest.mark.parametrize("_mock_gql_response", [...], indirect=True)`
    to set `status_code` and, optionally, `json_data` or `json_error`.
    """
    params = request.param
    mock_response = MagicMock()
    mock_response.status_code = params["status_code"]
    mock_response.headers = params.get("headers", {})
    if "json_error" in params:
        mock_response.json.side_effect = params["json_error"]
    else:
        mock_response.json.return_value = params.get("json_data")

    mock_client = MagicMock()
    mock_client.post.return_value = mock_response
    mock_client.__enter__ = MagicMock(return_value=mock_client)
    mock_client.__exit__ = MagicMock(return_value=False)

    with patch("openneuro._download.niquests.Session", return_value=mock_client):
        yield mock_client


@pytest.mark.parametrize(
    "_mock_gql_response",
    [{"status_code": 200, "json_data": {"data": {"dataset": {}}}}],
    indirect=True,
)
@pytest.mark.usefixtures("_no_token")
def test_safe_query_posts_json_payload(_mock_gql_response):
    """Test that _safe_query sends a correct JSON POST to the GraphQL endpoint."""
    result, retry_reason = _download._safe_query("query { test }")

    assert result == {"data": {"dataset": {}}}
    assert retry_reason is None
    _mock_gql_response.post.assert_called_once_with(
        _download.gql_url,
        json={"query": "query { test }"},
        timeout=None,
        headers=_download.user_agent_header,
        cookies={},
        stream=True,
    )


@pytest.mark.parametrize(
    ("_mock_gql_response", "expected"),
    [
        pytest.param(
            {"status_code": 502},
            _http.RetryReason(reason="HTTP 502"),
            id="502",
        ),
        pytest.param(
            {"status_code": 429, "headers": {"Retry-After": "7"}},
            _http.RetryReason(
                reason="Rate limited (HTTP 429)", retry_after=7.0, throttled=True
            ),
            id="429",
        ),
    ],
    indirect=["_mock_gql_response"],
)
@pytest.mark.usefixtures("_no_token", "_mock_gql_response")
def test_safe_query_retries_on_retryable_status(expected: _http.RetryReason):
    """_safe_query reports why a retryable HTTP status is worth retrying."""
    result, retry_reason = _download._safe_query("query { test }")

    assert result is None
    assert retry_reason == expected


@pytest.mark.parametrize("source", ["openneuro", "nemar"])
def test_truncated_metadata_responses(source, _no_token):
    """Keep a truncated 429's headers and retry a truncated 200's body."""
    from openneuro import _nemar

    replies = iter([(429, True), (200, True), (200, False)])

    class Handler(BaseHTTPRequestHandler):
        """Serve the same sequence for GraphQL POSTs and NEMAR GETs."""

        def do_GET(self):
            """Truncate the first two responses."""
            status, truncate = next(replies)
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = b'{"data": {}}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if status == 429:
                self.send_header("Retry-After", "4")
            self.end_headers()
            self.wfile.write(body[:2] if truncate else body)

        do_POST = do_GET

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/"
        kwargs = dict(what="testing", timeout=2, max_retries=2, retry_backoff=0.5)
        try:
            with patch.object(_http.time, "sleep") as sleep:
                if source == "nemar":
                    result = _nemar._get_json(url, **kwargs)
                else:
                    with patch.object(_download, "gql_url", url):
                        result = _download._retry_request("query {}", **kwargs)
        finally:
            server.shutdown()
            thread.join()
    assert result == {"data": {}}
    assert [call.args[0] for call in sleep.call_args_list] == [4.0, 1.0]


def test_retry_request_honours_retry_after():
    """GraphQL retries wait as long as `Retry-After` asks, if that is longer."""
    rate_limited = _http.RetryReason(
        reason="Rate limited (HTTP 429)", retry_after=5.0, throttled=True
    )
    with (
        patch.object(
            _download,
            "_safe_query",
            side_effect=[(None, rate_limited), ({"data": {}}, None)],
        ),
        patch.object(_http.time, "sleep") as sleep,
    ):
        result = _download._retry_request(
            "query {}", what="testing", timeout=1.0, max_retries=1, retry_backoff=0.5
        )

    assert result == {"data": {}}
    sleep.assert_called_once_with(5.0)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("3", 3.0, id="seconds"),
        pytest.param(" 1.5 ", 1.5, id="fractional"),
        pytest.param("-4", 0.0, id="negative"),
        pytest.param("100000", _http.MAX_RETRY_AFTER, id="capped"),
        pytest.param("Thu, 01 Jan 1970 00:00:30 GMT", 20.0, id="http-date"),
        pytest.param("Thu, 01 Jan 1970 00:00:00 GMT", 0.0, id="past-date"),
        pytest.param("soon", None, id="garbage"),
        pytest.param("nan", None, id="nan"),
        pytest.param(None, None, id="missing"),
    ],
)
def test_parse_retry_after(value: str | None, expected: float | None):
    """`Retry-After` accepts seconds or an HTTP-date, clamped to a sane range."""
    assert _http.parse_retry_after(value, now=10.0) == expected


@pytest.mark.parametrize(
    "_mock_gql_response",
    [{"status_code": 401, "json_error": json.JSONDecodeError("", "", 0)}],
    indirect=True,
)
@pytest.mark.usefixtures("_no_token", "_mock_gql_response")
def test_safe_query_raises_on_non_retryable_non_json():
    """_safe_query raises RuntimeError for non-retryable non-JSON responses."""
    with pytest.raises(RuntimeError, match="HTTP 401"):
        _download._safe_query("query { test }")


def _make_fake_client(
    *,
    file_content: bytes,
    fail_head_n_times: int = 0,
    fail_head_status_code: int | None = None,
    fail_head_headers: dict[str, str] | None = None,
):
    """Serve the same file at any URL, optionally failing initial HEADs."""
    head_call_count = 0
    etag = f'"{hashlib.md5(file_content).hexdigest()}"'

    async def head(url, *, headers=None, timeout=None):
        nonlocal head_call_count
        head_call_count += 1
        if head_call_count <= fail_head_n_times:
            if fail_head_status_code is None:
                raise niquests.ReadTimeout("simulated timeout")
            return MagicMock(
                url=url,
                status_code=fail_head_status_code,
                ok=fail_head_status_code < 400,
                headers=fail_head_headers or {},
            )
        return _mock_response(etag=etag)

    async def get(url, *, headers=None, timeout=None, stream=None, hooks=None):
        return _mock_response(file_content, etag=etag)

    client = AsyncMock()
    client.head = head
    client.get = get
    # A real jar, not an AsyncMock child: the auth cookie is merged into the
    # session's jar, and awaiting is not part of that API.
    client.cookies = RequestsCookieJar()
    return client


def test_negative_max_retries(tmp_path: Path):
    """Reject negative retry counts before making any metadata requests."""
    with patch.object(_download, "_get_download_metadata") as metadata:
        with pytest.raises(ValueError, match="max_retries must be at least 0"):
            download(dataset="ds000117", target_dir=tmp_path, max_retries=-1)
    metadata.assert_not_called()


def test_negative_max_retries_cli():
    """The CLI should reject --max-retries < 0."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    with patch("openneuro._cli.download") as mock_download:
        result = CliRunner().invoke(
            app, ["download", "--dataset=ds000117", "--max-retries=-1"]
        )
    assert result.exit_code == 2
    mock_download.assert_not_called()


def test_max_concurrent_downloads_validation(tmp_path: Path):
    """max_concurrent_downloads must be at least 1."""
    with pytest.raises(ValueError, match="max_concurrent_downloads must be at least 1"):
        download(dataset="ds000117", target_dir=tmp_path, max_concurrent_downloads=0)


def test_max_concurrent_downloads_cli_validation():
    """The CLI should reject --max-concurrent-downloads < 1."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["download", "--dataset=ds000117", "--max-concurrent-downloads=0"],
    )
    assert result.exit_code == 2


def test_multiple_include_options_cli():
    """The CLI should honor multiple --include (and --exclude) options."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    with patch("openneuro._cli.download") as mock_download:
        result = runner.invoke(
            app,
            [
                "download",
                "--dataset=ds000117",
                "--include=sub-0001",
                "--include=sub-0002",
                "--exclude=*.fif",
                "--exclude=*.json",
            ],
        )

    assert result.exit_code == 0
    mock_download.assert_called_once()
    _, kwargs = mock_download.call_args
    assert kwargs["include"] == ["sub-0001", "sub-0002"]
    assert kwargs["exclude"] == ["*.fif", "*.json"]


@contextmanager
def _progress_and_task() -> Iterator[tuple[Progress, TaskID]]:
    """Yield a disabled ``rich`` progress and an "overall" task (no output)."""
    with Progress(disable=True) as progress:
        yield progress, progress.add_task("overall", total=None)


def _run_download_file(
    tmp_path: Path,
    mock_client: AsyncMock,
    *,
    semaphore: asyncio.Semaphore | None = None,
    head_semaphore: asyncio.Semaphore | None = None,
    remote_file_size: int | None = 5,
    retry_backoff: float = 0.0,
    cooldown: _download._HostCooldown | None = None,
) -> _download._DownloadStats:
    """Run `_download_file` with a mocked client; return the download stats."""
    if semaphore is None:
        semaphore = asyncio.Semaphore(2)
    if head_semaphore is None:
        head_semaphore = asyncio.Semaphore(_download._MAX_CONCURRENT_HEAD_REQUESTS)
    stats = _download._DownloadStats()

    async def run():
        with _progress_and_task() as (progress, overall_task):
            await _download_file(
                client=mock_client,
                url="https://example.com/test.txt",
                remote_file_size=remote_file_size,
                outfile=tmp_path / "test.txt",
                remote_path="test.txt",
                verify_hash=True,
                verify_size=False,
                max_retries=3,
                retry_backoff=retry_backoff,
                semaphore=semaphore,
                head_semaphore=head_semaphore,
                verification_semaphore=asyncio.Semaphore(1),
                cooldown=cooldown or _download._HostCooldown(),
                query_str="test query",
                progress=progress,
                overall_task=overall_task,
                stats=stats,
            )

    asyncio.run(run())
    return stats


def test_semaphore_not_leaked_on_retry(tmp_path: Path):
    """Semaphore value must be preserved after retries.

    Regression test: the old recursive _retry_download() would call
    semaphore.release() explicitly, then the enclosing `async with
    semaphore:` would release again on exit — inflating the counter
    on every retry.
    """
    semaphore = asyncio.Semaphore(2)
    head_semaphore = asyncio.Semaphore(_download._MAX_CONCURRENT_HEAD_REQUESTS)
    mock_client = _make_fake_client(file_content=b"hello", fail_head_n_times=1)
    (tmp_path / "test.txt").write_bytes(b"wrong")

    _run_download_file(
        tmp_path,
        mock_client,
        semaphore=semaphore,
        head_semaphore=head_semaphore,
    )

    assert semaphore._value == 2, (
        f"Semaphore leaked: expected value 2, got {semaphore._value}"
    )
    assert head_semaphore._value == _download._MAX_CONCURRENT_HEAD_REQUESTS, (
        f"HEAD semaphore leaked: expected value "
        f"{_download._MAX_CONCURRENT_HEAD_REQUESTS}, "
        f"got {head_semaphore._value}"
    )


@pytest.mark.parametrize(
    "method, error, reason",
    [
        ("head", niquests.ReadTimeout(), "Request timed out"),
        ("get", niquests.ConnectionError(), "Could not connect (DNS or network error)"),
    ],
)
def test_download_network_error_reason(tmp_path, capsys, method, error, reason):
    """Report the network error both when retrying and when giving up."""
    client = _make_fake_client(file_content=b"hello")
    setattr(client, method, AsyncMock(side_effect=error))
    if method == "head":
        (tmp_path / "test.txt").write_bytes(b"hello")
    with pytest.raises(_download._DownloadError) as exc:
        _run_download_file(tmp_path, client)
    assert exc.value.reason == f"{reason} (failed after 3 retries)"
    assert f"{reason} while downloading test.txt" in " ".join(
        capsys.readouterr().err.split()
    )


def test_head_retryable_status_code(tmp_path: Path):
    """A retryable HEAD status code (e.g. 503) should be retried."""
    (tmp_path / "test.txt").write_bytes(b"wrong")
    mock_client = _make_fake_client(
        file_content=b"hello",
        fail_head_n_times=1,
        fail_head_status_code=503,
    )

    _run_download_file(tmp_path, mock_client)

    assert (tmp_path / "test.txt").read_bytes() == b"hello"


def test_rate_limit_honours_retry_after(tmp_path: Path):
    """A 429 is retried after waiting as long as its `Retry-After` asks."""
    (tmp_path / "test.txt").write_bytes(b"hello")
    mock_client = _make_fake_client(
        file_content=b"hello",
        fail_head_n_times=1,
        fail_head_status_code=429,
        fail_head_headers={"Retry-After": "3"},
    )
    delays: list[float] = []
    clock = [0.0]

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)
        clock[0] += delay

    with (
        patch.object(_download.asyncio, "sleep", fake_sleep),
        patch.object(_download.time, "monotonic", lambda: clock[0]),
    ):
        _run_download_file(tmp_path, mock_client)

    assert (tmp_path / "test.txt").read_bytes() == b"hello"
    assert delays == [3.0]


@pytest.mark.parametrize("scheme, port", [("http", 80), ("https", 443)])
def test_cooldown_key_uses_effective_port(scheme: str, port: int):
    """Explicit default ports share a cooldown; other ports are independent."""
    key = _download._cooldown_key(f"{scheme}://EXAMPLE.org/file")
    assert key == _download._cooldown_key(f"{scheme}://example.org:{port}/other")
    assert key != _download._cooldown_key(f"{scheme}://example.org:8080/file")


def test_host_pause_follows_retry_after_not_own_backoff(tmp_path: Path):
    """Other downloads pause as long as the server asked, not this file's backoff."""
    (tmp_path / "test.txt").write_bytes(b"hello")
    mock_client = _make_fake_client(
        file_content=b"hello",
        fail_head_n_times=1,
        fail_head_status_code=503,
        fail_head_headers={"Retry-After": "1"},
    )
    cooldown = _download._HostCooldown()
    pauses: list[float] = []

    with (
        patch.object(cooldown, "extend", lambda url, seconds: pauses.append(seconds)),
        patch.object(_download.asyncio, "sleep", AsyncMock()),
    ):
        _run_download_file(tmp_path, mock_client, retry_backoff=10.0, cooldown=cooldown)

    assert pauses == [1.0]


@pytest.mark.parametrize("phase", ["head", "s3-probe", "get"])
@pytest.mark.parametrize(
    "max_retries",
    [
        pytest.param(1, id="retried"),
        # The rate-limited file gives up, but must still pause the others.
        pytest.param(0, id="out-of-retries"),
    ],
)
def test_rate_limit_pauses_all_downloads_from_host(
    tmp_path: Path, max_retries: int, phase: str
):
    """After a 429, no download may hit that host until `Retry-After` elapses."""
    retry_after = 0.3
    client = _make_fake_client(file_content=b"hello")
    limited = AsyncMock(
        url="https://example.com/file_0.txt",
        status_code=429,
        ok=False,
        headers={"Retry-After": str(retry_after)},
    )

    # Give another file a chance to start while the 429 is being closed.
    async def close():
        await asyncio.sleep(0)
        if max_retries == 0:
            # A cleanup failure must not replace the original HTTP error.
            raise niquests.ConnectionError()

    limited.close.side_effect = close
    head, get = client.head, client.get
    request_times: list[float] = []

    async def timed_head(url, **kwargs):
        request_times.append(time.monotonic())
        if len(request_times) == 1:
            if phase == "head":
                return limited
            if phase == "s3-probe":
                return MagicMock(status_code=403)
        return await head(url, **kwargs)

    async def throttled_get(url, **kwargs):
        if phase == "get":
            request_times.append(time.monotonic())
        if phase != "head" and url == limited.url:
            if not limited.close.await_count:
                return limited
            if "Range" in kwargs["headers"]:
                # Retry the probe without a second HEAD.
                request_times.append(time.monotonic())
        return await get(url, **kwargs)

    client.head = timed_head
    client.get = throttled_get
    files = [
        DatasetFile(
            filename=f"file_{i}.txt",
            urls=[f"https://example.com/file_{i}.txt"],
            size=5,
            id=f"id_{i}",
        )
        for i in range(3)
    ]

    if phase != "get":
        for file in files:
            (tmp_path / file.filename).write_bytes(b"hello")
    failures, _ = _run_download_files(
        tmp_path, client, files, verify_hash=True, max_retries=max_retries
    )

    assert len(failures) == (1 if max_retries == 0 else 0)
    if failures:
        assert failures[0][1].reason == "Rate limited (HTTP 429)"
    if phase != "head":
        limited.close.assert_awaited_once()
    first, *rest = request_times
    # The other two files, plus the rate-limited retry if there is one.
    assert len(rest) == 2 + max_retries
    # Allow for timer granularity, but well above a no-wait retry.
    assert min(rest) - first >= retry_after * 0.9


@pytest.mark.parametrize(
    "head_status, count_head, body, expected_calls",
    [
        pytest.param(200, True, b"hello", ["HEAD", "GET", "GET"], id="head"),
        pytest.param(
            403, False, b"hello", ["HEAD", "bytes=0-0", "GET", "GET"], id="s3-probe"
        ),
        pytest.param(
            403,
            True,
            b"hello",
            ["HEAD", "bytes=0-0", "bytes=0-0", "GET", "GET"],
            id="limited-range-probe",
        ),
        pytest.param(
            403,
            False,
            b"",
            ["HEAD", "bytes=0-0", "GET", "GET"],
            id="limited-empty-probe",
        ),
    ],
)
def test_rate_limited_get_reuses_probe(
    tmp_path: Path, head_status, count_head, body, expected_calls
):
    """With one request per window, retry only the step that was throttled."""
    (tmp_path / "test.txt").write_bytes(b"x" * len(body))
    client = _make_fake_client(file_content=body)
    original_get = client.get
    calls = []
    available = True
    clock = 0.0

    async def request(url, *, headers, **kwargs):
        nonlocal available
        is_head = not kwargs.get("stream")
        calls.append("HEAD" if is_head else headers.get("Range", "GET"))
        if not is_head or count_head:
            if not available:
                return AsyncMock(status_code=429, url=url, headers={"Retry-After": "1"})
            available = False
        if is_head and head_status == 403:
            return MagicMock(status_code=403)
        if "Range" in headers and not body:
            return AsyncMock(status_code=416, ok=False)
        if is_head or "Range" in headers:
            return AsyncMock(status_code=200, ok=True, headers={"etag": _MD5})
        return await original_get(url, headers=headers, **kwargs)

    async def wait(seconds):
        nonlocal available, clock
        assert seconds == 1
        clock += seconds
        available = True

    client.head = client.get = request
    with (
        patch.object(_download.asyncio, "sleep", wait),
        patch("time.monotonic", lambda: clock),
    ):
        _run_download_file(tmp_path, client, remote_file_size=len(body))

    assert calls == expected_calls
    assert (tmp_path / "test.txt").read_bytes() == body


def test_head_non_retryable_status_code(tmp_path: Path):
    """A non-retryable HEAD status code (e.g. 404) should raise _DownloadError."""
    (tmp_path / "test.txt").write_bytes(b"hello")
    mock_client = _make_fake_client(
        file_content=b"hello",
        fail_head_n_times=99,
        fail_head_status_code=404,
    )

    with pytest.raises(
        _download._DownloadError, match="HEAD request failed with HTTP 404"
    ):
        _run_download_file(tmp_path, mock_client)


@pytest.mark.parametrize(
    ("file_content", "expected_ranges"),
    [
        pytest.param(b"hello", ["bytes=0-0", None], id="nonempty"),
        # S3 answers a ranged GET of an empty object with HTTP 416.
        pytest.param(b"", ["bytes=0-0", None], id="empty"),
    ],
)
def test_head_403_falls_back_to_ranged_get(
    tmp_path: Path, file_content: bytes, expected_ranges: list[str | None]
):
    """A HEAD refused with 403 should fall back to a ranged GET (gh-385)."""
    (tmp_path / "test.txt").write_bytes(b"x" * len(file_content))
    mock_client = _make_fake_client(
        file_content=file_content,
        fail_head_n_times=99,
        fail_head_status_code=403,
    )
    get = mock_client.get
    ranges = []

    async def spy_get(url, *, headers=None, timeout=None, stream=None, hooks=None):
        range_ = (headers or {}).get("Range")
        ranges.append(range_)
        if range_ is not None and not file_content:
            resp = AsyncMock()
            resp.status_code = 416
            resp.ok = False
            resp.headers = {}
            return resp
        return await get(url, headers=headers, timeout=timeout, stream=stream)

    mock_client.get = spy_get

    _run_download_file(tmp_path, mock_client, remote_file_size=len(file_content))

    assert (tmp_path / "test.txt").read_bytes() == file_content
    assert ranges == expected_ranges


@pytest.mark.parametrize("resume", [False, True], ids=["s3-probe", "resume"])
def test_fallback_get_respects_host_cooldown(tmp_path: Path, resume: bool):
    """Another file can trigger a cooldown while a request is in flight."""
    target = tmp_path / "test.txt"
    target.write_bytes(b"he" if resume else b"")
    body = b"hello" if resume else b""
    client = _make_fake_client(file_content=body)
    cooldown = _download._HostCooldown()
    clock = 0.0
    get_times = []
    original_get = client.get

    async def sleep(delay):
        nonlocal clock
        clock += delay

    async def head(url, **kwargs):
        if not resume:
            cooldown.extend(url, 3)
            return MagicMock(status_code=403)
        return MagicMock(status_code=200, ok=True, headers={})

    async def get(url, *, headers, hooks, **kwargs):
        await hooks["pre_request"][0](niquests.Request("GET", url).prepare())
        get_times.append(clock)
        if "Range" in headers:
            cooldown.extend(url, 5)
            return AsyncMock(status_code=416, ok=False, headers={})
        return await original_get(url, headers=headers, **kwargs)

    client.head = head
    client.get = get
    with (
        patch.object(_download.time, "monotonic", lambda: clock),
        patch.object(_download.asyncio, "sleep", sleep),
    ):
        _run_download_file(
            tmp_path, client, remote_file_size=len(body), cooldown=cooldown
        )

    assert get_times == ([0, 5] if resume else [3, 8])
    assert target.read_bytes() == body


@pytest.mark.parametrize(
    ("status", "content_range", "expected_ranges"),
    [
        (206, "bytes 2-4/5", ["bytes=2-"]),
        (206, "bytes 2-4/*", ["bytes=2-"]),
        (200, None, ["bytes=2-"]),
        (206, None, ["bytes=2-", None]),
        (206, "invalid", ["bytes=2-", None]),
        (206, "bytes 1-4/5", ["bytes=2-", None]),
        (206, "bytes 3-4/5", ["bytes=2-", None]),
        (206, "bytes 2-3/5", ["bytes=2-", None]),
        (206, "bytes 2-4/6", ["bytes=2-", None]),
        (416, "bytes */5", ["bytes=2-", None]),
    ],
)
@pytest.mark.parametrize("verify", [True, False])
def test_resume_range_response(
    tmp_path, status, content_range, expected_ranges, verify
):
    """Append only a matching range; otherwise fall back without a retry."""
    target = tmp_path / "test.txt"
    target.write_bytes(b"he")
    body = b"hello"
    client = _make_dataset_client(
        bodies={target.name: body}, etag=hashlib.md5(body).hexdigest()
    )
    file = DatasetFile(
        filename=target.name,
        urls=["https://example.org/test.txt"],
        size=len(body),
        id="test",
    )
    ranges = []
    first = _mock_response(
        body if status == 200 else body[2:],
        status=status,
        content_range=content_range,
        etag=_MD5,
    )
    full_get = client.get

    async def get(url, *, headers, **kwargs):
        ranges.append(headers.get("Range"))
        if len(ranges) == 1:
            return first
        assert target.read_bytes() == b"he"
        return await full_get(url, headers=headers, **kwargs)

    client.get = get
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path,
            client,
            [file],
            verify_hash=verify,
            verify_size=verify,
            max_retries=0,
        )

    assert not failures
    assert ranges == expected_ranges
    first.close.assert_awaited_once()
    assert target.read_bytes() == body
    assert stats.n_bytes == (3 if status == 206 and len(ranges) == 1 else 5)
    assert progress.tasks[0].completed == len(body)


@pytest.mark.parametrize("prefix", [b"", b"he"])
@pytest.mark.parametrize("ending", [b"o", b"X"])
def test_resume_after_premature_eof(tmp_path: Path, prefix: bytes, ending: bytes):
    """Keep the first GET's full-file ETag when the resumed GET omits it."""
    file = DatasetFile(
        filename="file", urls=["https://example.org/file"], size=5, id="test"
    )
    target = tmp_path / file.filename
    if prefix:
        target.write_bytes(prefix)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [
        _mock_response(
            b"hell"[len(prefix) :],
            status=206 if prefix else 200,
            content_range="bytes 2-4/5" if prefix else None,
            etag=_MD5,
        ),
        _mock_response(ending, status=206, content_range="bytes 4-4/5"),
    ]

    failures, stats = _run_download_files(tmp_path, client, [file], verify_hash=True)

    client.head.assert_not_awaited()
    assert _requested_ranges(client) == ["bytes=2-" if prefix else None, "bytes=4-"]
    if ending == b"o":
        assert not failures
        assert (stats.n_files, stats.n_bytes) == (1, 5 - len(prefix))
        assert target.read_bytes() == b"hello"
    else:
        assert "Hash mismatch" in failures[0][1].reason
        assert not target.exists()


def test_empty_placeholder_keeps_retry_bytes(tmp_path):
    """An empty first attempt must not turn a retry into a staged replacement."""
    file = _snapshot_file(_BLOB, annexed=False)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [
        _mock_response(niquests.ReadTimeout()),
        _mock_response(b"he", niquests.ReadTimeout()),
        _mock_response(b"llo", status=206, content_range="bytes 2-4/5"),
    ]
    failures, _ = _run_download_files(tmp_path, client, [file], verify_hash=True)
    assert "Request timed out" in failures[0][1].reason
    assert (tmp_path / "file").read_bytes() == b"he"

    failures, stats = _run_download_files(tmp_path, client, [file], verify_hash=True)
    assert not failures
    assert _requested_ranges(client) == [None, None, "bytes=2-"]
    assert stats.n_bytes == 3
    assert (tmp_path / "file").read_bytes() == b"hello"


@pytest.mark.parametrize("prefix", [b"", b"he"])
def test_resume_after_get_timeout(tmp_path: Path, prefix: bytes):
    """Count a partial file only once, even if the first GET times out."""
    target = tmp_path / "test.txt"
    target.write_bytes(prefix)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [niquests.ReadTimeout(), _mock_response(b"hello")]
    file = DatasetFile(
        filename=target.name, urls=["https://example.org/test.txt"], size=5, id="test"
    )
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, _ = _run_download_files(tmp_path, client, [file])

    assert not failures
    client.head.assert_not_awaited()
    assert _requested_ranges(client) == ["bytes=2-" if prefix else None] * 2
    assert target.read_bytes() == b"hello"
    assert progress.tasks[0].completed == 5


def test_resume_full_get_fallback_fails(tmp_path: Path):
    """Keep the partial file intact if the full GET fallback is unusable too."""
    target = tmp_path / "test.txt"
    target.write_bytes(b"he")
    client = _make_dataset_client(bodies={target.name: b"bad"})
    response = _mock_response(b"bad", status=206, content_range="bytes 0-2/5")
    client.get.return_value = response
    file = DatasetFile(
        filename=target.name, urls=["https://example.org/test.txt"], size=5, id="test"
    )
    failures, _ = _run_download_files(tmp_path, client, [file], max_retries=0)
    assert len(failures) == 1
    assert "Content-Range" in failures[0][1].reason
    assert target.read_bytes() == b"he"
    assert _requested_ranges(client) == ["bytes=2-", None]
    assert response.close.await_count == 2


@pytest.mark.parametrize(
    "ending",
    [b'occurred accessing this file"}', niquests.ReadTimeout(), b""],
    ids=["complete", "timeout", "short-eof"],
)
def test_resume_ignores_json_error_prefix(tmp_path: Path, ending: bytes | Exception):
    """A rejected restart must contribute neither bytes nor an ETag."""
    body = b"0123456789" * 10
    target = tmp_path / "test.txt"
    target.write_bytes(body[:90])
    file = DatasetFile(
        filename=target.name, urls=["https://example.org/test.txt"], size=100, id="test"
    )
    client = _make_dataset_client(bodies={})
    prefix = b'{"error": "an unknown error '
    error = prefix + b'occurred accessing this file"}'
    client.get.side_effect = [
        _mock_response(prefix, ending, etag=hashlib.md5(error).hexdigest()),
        _mock_response(body[90:], status=206, content_range="bytes 90-99/100"),
    ]
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, _ = _run_download_files(tmp_path, client, [file], verify_hash=True)

    assert not failures
    assert target.read_bytes() == body
    assert _requested_ranges(client) == ["bytes=90-", "bytes=90-"]
    assert progress.tasks[0].completed == len(body)


def test_rejected_restart_keeps_previous_etag(tmp_path):
    """Discarding a restart's ETag must not disable verification of the retry."""
    file = _snapshot_file("unknown", annexed=True)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [
        _mock_response(b"he", etag=_MD5),
        _mock_response(b'{"er', etag=hashlib.md5(b"heXXX").hexdigest()),
        _mock_response(b"XXX", status=206, content_range="bytes 2-4/5"),
    ]
    failures, _ = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=2
    )
    assert client.get.await_count == 3
    assert len(failures) == 1
    assert f"expected {_MD5}" in failures[0][1].reason
    assert not (tmp_path / "file").exists()


@pytest.mark.parametrize("restart", [False, True])
def test_json_file_without_size_verification(tmp_path: Path, restart: bool):
    """The same checksummed file must work for both fresh and restarted GETs."""
    body = b'{"error": 0.0123}'
    target = tmp_path / "test.json"
    if restart:
        target.write_bytes(body[:5])
    file = DatasetFile(
        filename=target.name,
        urls=["https://example.org/test.json"],
        size=len(body),
        id="test",
    )
    client = _make_dataset_client(
        bodies={target.name: body}, etag=hashlib.md5(body).hexdigest()
    )
    failures, _ = _run_download_files(
        tmp_path, client, [file], verify_size=False, verify_hash=True, max_retries=0
    )
    assert not failures
    assert target.read_bytes() == body


@pytest.mark.parametrize("timeout", [True, False])
def test_restart_without_data_preserves_partial_file(tmp_path: Path, timeout: bool):
    """A full response with no usable bytes must not truncate the partial file."""
    target = tmp_path / "test.txt"
    target.write_bytes(b"he")
    file = DatasetFile(
        filename=target.name, urls=["https://example.org/test.txt"], size=5, id="test"
    )
    client = _make_dataset_client(bodies={target.name: b"hello"})
    response = _mock_response(b"")
    if timeout:
        response.iter_content = AsyncMock(side_effect=niquests.ReadTimeout())
    client.get = AsyncMock(return_value=response)
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, _ = _run_download_files(tmp_path, client, [file], max_retries=0)

    assert len(failures) == 1
    assert target.read_bytes() == b"he"
    assert progress.tasks[0].completed == 2
    response.close.assert_awaited_once()


@pytest.mark.parametrize(
    "offset, resume_at", [(70, 0), (199, 0), (200, 200), (270, 270)]
)
def test_resume_after_interrupted_full_retry(
    tmp_path: Path, offset: int, resume_at: int
):
    """After a rejected range, resume only once a new prefix has been written."""
    body = b"0123456789" * 30
    target = tmp_path / "test.txt"
    target.write_bytes(body[:90])
    file = DatasetFile(
        filename=target.name,
        urls=["https://example.org/test.txt"],
        size=len(body),
        id="test",
    )
    client = _make_dataset_client(bodies={target.name: body})

    client.get.side_effect = [
        _mock_response(b"", status=416),
        niquests.ReadTimeout(),
        _mock_response(body[:50], body[50:offset], niquests.ReadTimeout()),
        _mock_response(
            body[resume_at:],
            status=206 if resume_at else 200,
            content_range=f"bytes {resume_at}-299/300" if resume_at else None,
        ),
    ]
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(tmp_path, client, [file], max_retries=3)

    final_range = f"bytes={resume_at}-" if resume_at else None
    assert _requested_ranges(client) == ["bytes=90-", None, None, final_range]
    assert not failures
    assert target.read_bytes() == body
    # The full restart replaced the original 90 bytes, even if it took two GETs.
    assert stats.n_bytes == len(body)
    assert progress.tasks[0].completed == len(body)


def test_retrieve_and_write_to_disk_none_size(tmp_path: Path):
    """verify_size=True with remote_file_size=None must not crash."""
    outfile = tmp_path / "test.txt"
    content = b"hello world"

    with _progress_and_task() as (progress, overall_task):
        asyncio.run(
            _retrieve_and_write_to_disk(
                response=_mock_response(content),
                resume=_download._ResumeState(),
                outfile=outfile,
                remote_path="test.txt",
                mode="wb",
                desc="test",
                local_file_size=0,
                remote_file_size=None,
                remote_file_hash=None,
                verify_hash=False,
                verify_size=True,
                progress=progress,
                overall_task=overall_task,
            )
        )
    assert outfile.read_bytes() == content


# -- download summary stats (gh-322) --


@pytest.mark.parametrize(
    ("num_bytes", "expected"),
    [
        (0, "0 B"),
        (512, "512 B"),
        (1023, "1023 B"),
        (1024, "1.0 kB"),
        (1536, "1.5 kB"),
        (1048576, "1.0 MB"),
    ],
)
def test_format_size(num_bytes: int, expected: str):
    """`_format_size` renders human-readable, space-separated sizes."""
    assert _format_size(num_bytes) == expected


@pytest.mark.parametrize(
    ("stream", "expected"),
    [
        # `encoding` is None here, and `.lower()` on it used to raise at import.
        (io.StringIO(), False),
        (MagicMock(encoding="UTF-8"), True),
        (MagicMock(encoding="ascii"), False),
    ],
)
def test_probe_unicode(stream: object, expected: bool):
    """The probe tolerates streams that report no usable encoding."""
    with patch.object(sys, "stderr", stream):
        assert _download._probe_unicode() is expected


def test_download_file_updates_stats(tmp_path: Path):
    """Downloaded files are tallied; already-present files are not (gh-322)."""
    content = b"hello"
    client = _make_fake_client(file_content=content)

    # First run downloads the file: one file, len(content) bytes.
    stats = _run_download_file(tmp_path, client, remote_file_size=len(content))
    assert (stats.n_files, stats.n_bytes) == (1, len(content))

    # Second run finds a matching local file and downloads nothing.
    stats = _run_download_file(tmp_path, client, remote_file_size=len(content))
    assert (stats.n_files, stats.n_bytes) == (0, 0)


# -- local HTTP integration tests --


@pytest.mark.parametrize("backend_host", ["127.0.0.1", "localhost"])
def test_redirect_cooldown_does_not_block_other_hosts(
    tmp_path: Path, backend_host: str
):
    """Direct and redirected requests must pause only at the throttled host."""
    times = {}
    delay = 0.5

    async def run():
        async def serve(reader, writer):
            request = await reader.readuntil(b"\r\n\r\n")
            method, path, _ = request.decode().split(" ", 2)
            status, headers, body = "200 OK", "", b"hello"
            if method == "HEAD":
                body = b""
            elif path.startswith("/redirect"):
                status, body = "302 Found", b""
                headers = f"Location: {backend}{path.removeprefix('/redirect')}\r\n"
            elif path == "/limited":
                status, body = "429 Too Many Requests", b""
                headers = f"Retry-After: {delay}\r\n"
            times[method, path] = time.monotonic()
            writer.write(
                f"HTTP/1.1 {status}\r\n{headers}Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
            writer.close()

        front = await asyncio.start_server(serve, "127.0.0.1", 0)
        back = await asyncio.start_server(serve, "127.0.0.1", 0)
        frontend = f"http://127.0.0.1:{front.sockets[0].getsockname()[1]}"
        backend = f"http://{backend_host}:{back.sockets[0].getsockname()[1]}"
        cooldown = _download._HostCooldown()
        # Only one network slot: a sleeping redirect must give it up for /other.
        semaphore = asyncio.Semaphore(1)
        async with front, back, niquests.AsyncSession() as client:
            with _progress_and_task() as (progress, task):

                async def fetch(url):
                    name = url.rsplit("/", 1)[-1]
                    await _download_file(
                        client=client,
                        url=url,
                        remote_file_size=5,
                        outfile=tmp_path / name,
                        remote_path=name,
                        verify_hash=False,
                        verify_size=True,
                        max_retries=0,
                        retry_backoff=0.5,
                        semaphore=semaphore,
                        head_semaphore=semaphore,
                        verification_semaphore=asyncio.Semaphore(1),
                        cooldown=cooldown,
                        query_str="test",
                        progress=progress,
                        overall_task=task,
                        stats=_download._DownloadStats(),
                    )

                with pytest.raises(_download._DownloadError, match="429"):
                    await fetch(frontend + "/redirect/limited")
                await asyncio.gather(
                    # The peer may spell the redirect target differently.
                    fetch(backend.replace("localhost", "LOCALHOST") + "/direct"),
                    fetch(frontend + "/redirect/indirect"),
                    fetch(frontend + "/other"),
                )

    asyncio.run(run())
    start = times["GET", "/limited"]
    assert times["GET", "/direct"] - start >= delay * 0.9
    assert times["GET", "/indirect"] - start >= delay * 0.9
    assert times["GET", "/other"] < times["GET", "/indirect"]
    assert times["GET", "/other"] < times["GET", "/direct"]


async def _serve_counting_http(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    conn_stats: dict[str, int],
    body: bytes,
) -> None:
    """Minimal keep-alive HTTP/1.1 handler that tracks open connections."""
    conn_stats["open"] += 1
    conn_stats["peak"] = max(conn_stats["peak"], conn_stats["open"])
    try:
        while True:
            request = await reader.readuntil(b"\r\n\r\n")
            method = request.split(b" ", 1)[0].decode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body))
            if method == "GET":
                writer.write(body)
            await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionResetError):
        pass  # Client closed the connection.
    finally:
        conn_stats["open"] -= 1
        writer.close()


def test_resume_ignored_range_http(tmp_path: Path):
    """A server like NEMAR serving the full body needs no second GET."""
    body = b"hello"
    target = tmp_path / "test.txt"
    target.write_bytes(body[:2])
    stats = _download._DownloadStats()

    async def run():
        counts = {"open": 0, "peak": 0}
        server = await asyncio.start_server(
            lambda reader, writer: _serve_counting_http(reader, writer, counts, body),
            "127.0.0.1",
            0,
        )
        async with server:
            port = server.sockets[0].getsockname()[1]
            file = DatasetFile(
                filename=target.name,
                id="test",
                size=len(body),
                urls=[f"http://127.0.0.1:{port}/test.txt"],
                checksum=hashlib.sha256(body).hexdigest(),
                checksum_algorithm="sha256",
            )
            return await _download._download_files(
                target_dir=tmp_path,
                files=[file],
                verify_hash=True,
                verify_size=True,
                max_retries=0,
                retry_backoff=0.0,
                max_concurrent_downloads=1,
                query_str="test",
                stats=stats,
                dataset_id="ds000000",
            )

    assert not asyncio.run(run())
    assert target.read_bytes() == body
    assert stats.n_bytes == len(body)


def test_connections_bounded_by_pool_not_file_count(tmp_path: Path):
    """Open connections must stay bounded by the pool size, not the file count.

    Regression test for gh-317: a per-file `niquests.AsyncSession` meant every
    dispatched task held an open connection while waiting for a download
    slot, so connection count grew with the number of files in the dataset.
    """
    max_concurrent_downloads = 3
    connection_bound = (
        max_concurrent_downloads + _download._MAX_CONCURRENT_HEAD_REQUESTS
    )
    n_files = 3 * connection_bound  # Enough that per-file clients would exceed it.
    body = b"0123456789"
    conn_stats = {"open": 0, "peak": 0}

    async def run() -> None:
        server = await asyncio.start_server(
            lambda r, w: _serve_counting_http(r, w, conn_stats, body),
            "127.0.0.1",
            0,
        )
        port = server.sockets[0].getsockname()[1]
        files = [
            DatasetFile(
                filename=f"file_{i}.txt",
                urls=[f"http://127.0.0.1:{port}/file_{i}.txt"],
                size=len(body),
                id=f"id_{i}",
            )
            for i in range(n_files)
        ]
        async with server:
            await _download._download_files(
                target_dir=tmp_path,
                files=files,
                verify_hash=False,
                verify_size=True,
                max_retries=0,
                retry_backoff=0.0,
                max_concurrent_downloads=max_concurrent_downloads,
                query_str="test",
                stats=_download._DownloadStats(),
                dataset_id="ds000000",
            )

    asyncio.run(run())

    assert conn_stats["peak"] <= connection_bound, (
        f"Peak connections ({conn_stats['peak']}) exceeded the pool bound "
        f"({connection_bound}) for {n_files} files"
    )
    for i in range(n_files):
        assert (tmp_path / f"file_{i}.txt").read_bytes() == body


def test_size_mismatch_uses_remote_path(tmp_path: Path):
    """Error message must contain remote_path, not the local outfile path."""
    remote_path = "sub-01/meg/file.fif"
    with pytest.raises(_download._RetryableError, match=remote_path) as exc_info:
        with _progress_and_task() as (progress, overall_task):
            asyncio.run(
                _retrieve_and_write_to_disk(
                    response=_mock_response(b"hello"),
                    resume=_download._ResumeState(),
                    outfile=tmp_path / "test.txt",
                    remote_path=remote_path,
                    mode="wb",
                    desc="test",
                    local_file_size=0,
                    remote_file_size=999_999,  # intentional mismatch
                    remote_file_hash=None,
                    verify_hash=False,
                    verify_size=True,
                    progress=progress,
                    overall_task=overall_task,
                )
            )
    assert str(tmp_path) not in str(exc_info.value)


# -- blocking coroutine execution, incl. when a loop is already running (gh-329) --


@pytest.mark.parametrize("loop_already_running", [False, True])
def test_run_coroutine_blocking(loop_already_running: bool):
    """Block until the coroutine finishes and surface its errors (gh-329).

    Covers both the plain `asyncio.run` path and the worker-thread path used
    when a loop is already running (e.g. in Jupyter), where the old
    fire-and-forget `loop.create_task` returned early -- leaving the download
    stats empty and swallowing failures.
    """
    ran: list[bool] = []

    async def _ok() -> None:
        await asyncio.sleep(0)
        ran.append(True)

    async def _boom() -> None:
        raise ValueError("boom")

    def _run(coro) -> None:
        if not loop_already_running:
            _download._run_coroutine_blocking(coro)
            return

        async def _driver() -> None:
            _download._run_coroutine_blocking(coro)

        asyncio.run(_driver())

    _run(_ok())
    assert ran == [True]  # returned only after the coroutine completed

    with pytest.raises(ValueError, match="boom"):
        _run(_boom())


# -- NEMAR mirror (gh: source= support) --


@pytest.mark.network
@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_download_from_nemar(tmp_path: Path):
    """Download from NEMAR, and confirm it matches what OpenNeuro serves.

    NEMAR is a mirror, so the data files must be byte-identical. Only
    `dataset_description.json` may differ: NEMAR rewrites `DatasetDOI` to its
    own identifier and records the OpenNeuro one under `SourceDatasets`.
    """
    dataset = "ds004840"
    include = ["sub-01/ses-01/eeg/*preMusicTherapy*"]
    nemar_dir, openneuro_dir = tmp_path / "nemar", tmp_path / "openneuro"

    download(dataset=dataset, source="nemar", target_dir=nemar_dir, include=include)
    download(
        dataset=dataset, source="openneuro", target_dir=openneuro_dir, include=include
    )

    def contents(root: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(root)): p.read_bytes()
            for p in root.rglob("*")
            if p.is_file()
        }

    from_nemar, from_openneuro = contents(nemar_dir), contents(openneuro_dir)
    data_files = [
        name
        for name in set(from_nemar) & set(from_openneuro)
        if name != "dataset_description.json"
    ]
    assert data_files  # guard against comparing nothing at all
    for name in data_files:
        assert from_nemar[name] == from_openneuro[name], name

    # NEMAR stores the README with an extension; it must still arrive, since
    # the essential BIDS files are downloaded regardless of `include`.
    assert "README.md" in from_nemar
    assert "README" in from_openneuro

    # Both directories must report the same OpenNeuro revision, so that one can
    # be topped up from the other.
    assert _download._get_local_tag(
        dataset_id=dataset, dataset_dir=nemar_dir
    ) == _download._get_local_tag(dataset_id=dataset, dataset_dir=openneuro_dir)


@pytest.mark.network
@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_download_from_nemar_verifies_checksums(tmp_path: Path):
    """A corrupted file is detected by its checksum and re-downloaded.

    Each file is truncated-in-place to the *same* length as the original, so
    only the manifest checksum (not the size check) can catch the damage. Both
    of NEMAR's algorithms are exercised: `sha256` for S3-backed data files and
    the git blob hash for small git-stored ones.
    """
    kwargs = dict(
        dataset="ds004840",
        source="nemar",
        target_dir=tmp_path,
        include=["sub-01/ses-01/eeg/*preMusicTherapy*"],
    )
    download(**kwargs)

    corrupted = {
        # sha256, served from S3
        tmp_path / "sub-01/ses-01/eeg/sub-01_ses-01_task-preMusicTherapy_eeg.edf",
        # git blob hash, served from raw.githubusercontent.com
        tmp_path / ".bidsignore",
    }
    original = {path: path.read_bytes() for path in corrupted}
    for path, content in original.items():
        path.write_bytes(bytes(len(content)))

    download(**kwargs)

    for path, content in original.items():
        assert path.read_bytes() == content, path


def test_source_cli_option():
    """The CLI should forward --source to download()."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    with patch("openneuro._cli.download") as mock_download:
        result = runner.invoke(
            app, ["download", "--dataset=ds004840", "--source=nemar"]
        )

    assert result.exit_code == 0
    assert mock_download.call_args.kwargs["source"] == "nemar"


def test_source_cli_option_defaults_to_none():
    """Without --source the CLI defers to download()'s own resolution."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    with patch("openneuro._cli.download") as mock_download:
        result = runner.invoke(app, ["download", "--dataset=ds004840"])

    assert result.exit_code == 0
    assert mock_download.call_args.kwargs["source"] is None


def test_source_cli_option_rejects_unknown():
    """An unknown --source is refused by the CLI parser."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["download", "--dataset=ds004840", "--source=s3"])
    assert result.exit_code == 2


def test_download_uses_source_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """OPENNEURO_SOURCE selects the source when none is passed explicitly."""
    monkeypatch.setenv("OPENNEURO_SOURCE", "nemar")
    snapshot = Snapshot(id="ds004840:1.0.1", files=[])

    with patch.object(
        _download, "_get_download_metadata", return_value=snapshot
    ) as mock_metadata:
        download(dataset="ds004840", target_dir=tmp_path)

    assert mock_metadata.call_args.kwargs["source"] == "nemar"


# -- verify_hash="auto": consult NEMAR only when it can help --


@pytest.mark.parametrize(
    ("verify_hash", "source", "sizes", "expected"),
    [
        # These files have no snapshot checksum, so size determines the lookup.
        ("auto", "openneuro", [_download._MULTIPART_THRESHOLD], True),
        ("auto", "openneuro", [_download._MULTIPART_THRESHOLD - 1], False),
        ("auto", "openneuro", [10, 20], False),
        # Boundary: exactly at the threshold counts, and an unknown size does not.
        ("auto", "openneuro", [None], False),
        # "nemar" always asks, "True"/False never do.
        ("nemar", "openneuro", [10], True),
        (True, "openneuro", [_download._MULTIPART_THRESHOLD], False),
        (False, "openneuro", [_download._MULTIPART_THRESHOLD], False),
        # A NEMAR download already carries checksums, so never ask again.
        ("auto", "nemar", [_download._MULTIPART_THRESHOLD], False),
        ("nemar", "nemar", [_download._MULTIPART_THRESHOLD], False),
    ],
)
def test_nemar_checksums_are_requested_only_when_useful(
    tmp_path: Path, verify_hash, source, sizes, expected
):
    """`auto` must pay for the extra request exactly when it buys something."""
    files = [
        DatasetFile(
            filename=f"sub-01/f{i}.bin",
            urls=[f"https://example.com/{i}"],
            size=size,
            id=str(i),
        )
        for i, size in enumerate(sizes)
    ]
    snapshot = Snapshot(id="ds000246:1.0.1", files=files)

    with (
        patch.object(_download, "_get_download_metadata", return_value=snapshot),
        patch.object(_download, "_get_local_tag", return_value=None),
        patch.object(_download, "_download_files", return_value=[]),
        patch.object(
            _download, "_apply_nemar_checksums", side_effect=lambda f, **kw: f
        ) as mock_apply,
    ):
        download(
            dataset="ds000246",
            tag="1.0.1",
            target_dir=tmp_path,
            verify_hash=verify_hash,
            source=source,
        )

    assert mock_apply.called is expected


@pytest.mark.parametrize(
    ("verify", "other_size", "lookup_expected", "readme_checksum"),
    [
        ("auto", 5, False, None),
        ("auto", _download._MULTIPART_THRESHOLD, True, None),
        ("nemar", 5, True, None),
        ("nemar", 5, True, ("bad", "md5")),
        ("nemar", 5, True, ("z" * 64, "sha256")),
        (True, 5, False, None),
        (False, 5, False, None),
    ],
)
def test_snapshot_checksum_priority(
    tmp_path, verify, other_size, lookup_expected, readme_checksum, capsys
):
    """Only explicit NEMAR verification replaces covered snapshot checksums."""
    size = _download._MULTIPART_THRESHOLD
    native = _snapshot_file(f"MD5E-s{size}--{_MD5}", annexed=True, size=size)
    other = DatasetFile(id="unknown", filename="other", size=other_size)
    uncovered = _snapshot_file(_BLOB, annexed=False)
    uncovered.filename = "README"
    snapshot = Snapshot(id="ds000246:1.0.1", files=[native, other, uncovered])
    manifest = {"file": ("0" * 32, "md5"), "other": (_SHA256, "sha256")}
    if readme_checksum:
        manifest["README"] = readme_checksum
    with (
        patch.object(_download, "_get_download_metadata", return_value=snapshot),
        patch.object(_download, "_download_files", return_value=[]) as transfer,
        patch.object(
            _download._nemar, "get_checksums", return_value=manifest
        ) as lookup,
    ):
        download(
            dataset="ds000246",
            target_dir=tmp_path,
            source="openneuro",
            verify_hash=verify,
        )
    assert lookup.called is lookup_expected
    assert transfer.call_args.kwargs["verify_hash"] is bool(verify)
    first, second, third = transfer.call_args.kwargs["files"]
    assert first.checksum == ("0" * 32 if verify == "nemar" else _MD5)
    assert second.checksum == (_SHA256 if lookup_expected else None)
    assert third.checksum == _BLOB
    assert native.checksum == _MD5  # Don't mutate the original snapshot.
    if verify == "nemar":
        output = " ".join(capsys.readouterr().err.split())
        assert "Using NEMAR checksums for 2 of 3 files" in output
        assert "Falling back to OpenNeuro verification" in output


@pytest.mark.parametrize("body", [b"hello", b"other"])
@pytest.mark.parametrize("prefer_nemar", [False, True])
def test_checksum_selection_on_retry(tmp_path, body, prefer_nemar):
    """Retries never switch to a different checksum, even if it matches."""
    native = _snapshot_file(_BLOB, annexed=False)
    digest = hashlib.sha256(b"other").hexdigest()
    manifest = {"file": (digest, "sha256")}
    with patch.object(_download._nemar, "get_checksums", return_value=manifest):
        files = _download._apply_nemar_checksums(
            [native],
            dataset_id="ds000246",
            tag="1.0.1",
            max_retries=0,
            retry_backoff=0,
            metadata_timeout=1,
            prefer_nemar=prefer_nemar,
        )
    client = _make_dataset_client(
        bodies={"file": body}, etag=hashlib.md5(body).hexdigest()
    )
    failures, _ = _run_download_files(
        tmp_path, client, files, verify_hash=True, max_retries=1
    )
    client.head.assert_not_awaited()
    if body == (b"other" if prefer_nemar else b"hello"):
        assert not failures
        assert (tmp_path / "file").read_bytes() == body
    else:
        assert client.get.await_count == 2
        assert f"expected {digest if prefer_nemar else _BLOB}" in failures[0][1].reason
        assert not (tmp_path / "file").exists()


def test_auto_ignores_the_size_of_excluded_files(tmp_path: Path):
    """A huge file the user excluded must not trigger a NEMAR request."""
    snapshot = Snapshot(
        id="ds000246:1.0.1",
        files=[
            DatasetFile(
                filename="sub-01/huge.bin",
                urls=["https://example.com/huge"],
                size=_download._MULTIPART_THRESHOLD * 4,
                id="huge",
            ),
            DatasetFile(
                filename="sub-02/small.bin",
                urls=["https://example.com/small"],
                size=10,
                id="small",
            ),
        ],
    )
    with (
        patch.object(_download, "_get_download_metadata", return_value=snapshot),
        patch.object(_download, "_get_local_tag", return_value=None),
        patch.object(_download, "_download_files", return_value=[]),
        patch.object(
            _download, "_apply_nemar_checksums", side_effect=lambda f, **kw: f
        ) as mock_apply,
    ):
        download(
            dataset="ds000246",
            tag="1.0.1",
            target_dir=tmp_path,
            include=["sub-02"],
            verify_hash="auto",
        )

    assert not mock_apply.called


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], "auto"),
        (["--nemar-checksums"], "nemar"),
        (["--no-nemar-checksums"], True),
        (["--no-verify-hash"], False),
        (["--no-verify-hash", "--no-nemar-checksums"], False),
    ],
)
def test_verify_hash_cli_mapping(argv, expected):
    """The CLI flags map onto download()'s verify_hash values."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    with patch("openneuro._cli.download") as mock_download:
        result = runner.invoke(app, ["download", "--dataset=ds000246", *argv])

    assert result.exit_code == 0, result.output
    assert mock_download.call_args.kwargs["verify_hash"] == expected


def test_nemar_checksums_conflicts_with_no_verify_hash():
    """Asking for NEMAR checksums and no verification at once is refused."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["download", "--dataset=ds000246", "--no-verify-hash", "--nemar-checksums"],
    )
    assert result.exit_code == 2
