from contextlib import contextmanager
import logging
from pathlib import Path

import pytest

import clustering as cl
import data_loader as dl


class FakeConfig:
    def resolve_path(self, path):
        return path


class DummyProgress:
    def add_task(self, *args, **kwargs):
        return 1

    def update(self, *args, **kwargs):
        pass


class DummyLive:
    def update(self, *args, **kwargs):
        pass


@contextmanager
def null_progress(*args, **kwargs):
    yield DummyProgress(), DummyLive(), None


class FakeUprootFile:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __getitem__(self, key):
        return object()


def make_loader():
    loader = object.__new__(dl.DataLoader)
    loader.config = FakeConfig()
    loader.log = logging.getLogger("test-data-loader")
    return loader


def test_collect_valid_file_names_returns_sorted_paths(monkeypatch, tmp_path):
    for filename in ["file_b.root", "ignore.txt", "file_a.root"]:
        (tmp_path / filename).write_text("")

    monkeypatch.setattr(dl.gui, "live_progress", null_progress)
    monkeypatch.setattr(dl.uproot, "open", lambda path: FakeUprootFile())

    reco_file_names, info_file_names, photon_file_names = make_loader().collect_valid_file_names(
        str(tmp_path),
        startswith="file_",
        endswith=".root",
        limit=10,
        data_type_str="test data",
    )

    assert reco_file_names == [str(tmp_path / "file_a.root"), str(tmp_path / "file_b.root")]
    assert info_file_names == []
    assert photon_file_names == []


def test_collect_valid_file_names_rejects_missing_directory():
    missing_dir = Path("/tmp/definitely_missing_trigger_test_dir")

    with pytest.raises(FileNotFoundError, match="directory does not exist"):
        make_loader().collect_valid_file_names(
            str(missing_dir),
            startswith="file_",
            endswith=".root",
            data_type_str="test data",
        )


def test_accumulate_results_rejects_empty_result_list():
    with pytest.raises(ValueError, match="No valid input files"):
        make_loader().accumulate_results([], load_photon_info=False)


def test_all_empty_clusters_fail_with_data_type_message():
    with pytest.raises(ValueError, match="empty stream"):
        cl.group_compute_cluster_features([[], []], per_event=True, data_type_str="empty stream")
