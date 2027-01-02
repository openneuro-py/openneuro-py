"""Offline tests for the public snapshot file listing."""

from unittest.mock import Mock, patch

import pytest

import openneuro
from openneuro import _config, _download, _metadata, _nemar
from openneuro._models import DatasetFile, Snapshot


def test_list_files_latest(monkeypatch, tmp_path):
    """List paths in metadata order, without local state or transfers."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config" / "config.json")
    monkeypatch.delenv("OPENNEURO_SOURCE", raising=False)
    snapshot = {
        "id": "ds000246:1.0.1",
        "files": [
            {"id": "1", "filename": "sub-01", "directory": True},
            {
                "id": "2",
                "filename": "sub-01/anat/scan.nii.gz",
                "directory": False,
                "urls": ["https://example.org/scan?secret=token"],
            },
            {"id": "3", "filename": ".hidden"},
            {"id": "4", "filename": "README", "urls": []},
        ],
    }
    response = Mock(status_code=200)
    response.json.return_value = {"data": {"dataset": {"latestSnapshot": snapshot}}}
    with (
        patch.object(_metadata, "request_metadata", return_value=(response, None)),
        patch.object(_download, "_get_local_tag") as local_tag,
        patch.object(_download, "_download_files") as transfer,
    ):
        paths = openneuro.list_files(dataset="ds000246")

    assert paths == ["sub-01/anat/scan.nii.gz", ".hidden", "README"]
    local_tag.assert_not_called()
    transfer.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_list_files_pinned(monkeypatch):
    """Use the configured mirror and forward the OpenNeuro tag and options."""
    monkeypatch.setenv("OPENNEURO_SOURCE", "nemar")
    snapshot = Snapshot(id="ds000246:1.0.1", files=[])
    with patch.object(_nemar, "get_metadata", return_value=snapshot) as lookup:
        assert (
            openneuro.list_files(
                dataset="ds000246", tag="1.0.1", max_retries=0, metadata_timeout=2.5
            )
            == []
        )
    lookup.assert_called_once_with(
        dataset_id="ds000246",
        tag="1.0.1",
        max_retries=0,
        retry_backoff=0.5,
        metadata_timeout=2.5,
    )


def test_list_files_defaults(monkeypatch):
    """An explicit source overrides the environment without changing defaults."""
    monkeypatch.setenv("OPENNEURO_SOURCE", "nemar")
    snapshot = Snapshot(id="ds000246:1.0.1", files=[])
    with patch.object(_metadata, "get_snapshot", return_value=snapshot) as lookup:
        openneuro.list_files(dataset="ds000246", source="openneuro")
    lookup.assert_called_once_with(
        dataset_id="ds000246",
        tag=None,
        source="openneuro",
        max_retries=5,
        metadata_timeout=15.0,
    )


def test_list_files_metadata_error():
    """Propagate metadata failures instead of returning an empty listing."""
    with (
        patch.object(_metadata, "get_snapshot", side_effect=RuntimeError("missing")),
        pytest.raises(RuntimeError, match="missing"),
    ):
        openneuro.list_files(dataset="ds000246", source="openneuro")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_retries": -1}, "max_retries"),
        ({"metadata_timeout": 0}, "metadata_timeout"),
        ({"metadata_timeout": float("inf")}, "metadata_timeout"),
        ({"metadata_timeout": float("nan")}, "metadata_timeout"),
        ({"source": "unknown"}, "source"),
    ],
)
def test_list_files_invalid_options(options, message):
    """Reject invalid settings before querying the source."""
    with (
        patch.object(_metadata, "get_snapshot") as lookup,
        pytest.raises(ValueError, match=message),
    ):
        openneuro.list_files(dataset="ds000246", **options)
    lookup.assert_not_called()


@pytest.mark.parametrize("filename", ["../escape", "/absolute", "C:escape", ""])
def test_list_files_invalid_path(filename):
    """Do not return paths that escape the dataset."""
    file = DatasetFile(id="1", filename=filename)
    snapshot = Snapshot(id="ds000246:1.0.1", files=[file])
    with (
        patch.object(_metadata, "get_snapshot", return_value=snapshot),
        pytest.raises(RuntimeError, match="unusable path"),
    ):
        openneuro.list_files(dataset="ds000246", source="openneuro")
