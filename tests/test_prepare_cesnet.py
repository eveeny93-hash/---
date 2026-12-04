import numpy as np
import pandas as pd
from types import SimpleNamespace

from prepare_cesnet import convert_frame, recover_incomplete_train_index_cache


def make_frame():
    frame = pd.DataFrame(
        {
            "APP": ["b", "a"],
            "PACKETS": [3, 4],
            "PACKETS_REV": [2, 1],
            "__date": ["2022-01-01", "2022-01-01"],
        }
    )
    for packet_index in range(1, 31):
        frame[f"IPT_{packet_index}"] = 1.0
        frame[f"DIR_{packet_index}"] = 1
        frame[f"SIZE_{packet_index}"] = 100
    return frame


def test_convert_frame_per_date_preserves_date_and_order():
    converted, time_basis = convert_frame(make_frame(), day_index=1)

    assert converted["label"].tolist() == ["b", "a"]
    assert converted["date"].tolist() == ["2022-01-01", "2022-01-01"]
    assert converted["start_time"].is_monotonic_increasing
    assert converted["flow_total_packets"].tolist() == [5, 5]
    assert converted["size_1"].tolist() == [100, 100]
    assert time_basis.startswith("DataZoo calendar date")


def test_convert_frame_date_is_derived_from_time_first():
    frame = make_frame().drop(columns="__date")
    frame["TIME_FIRST"] = pd.to_datetime(["2022-01-02", "2022-01-01"], utc=True)

    converted, _ = convert_frame(frame)

    assert converted["date"].tolist() == ["2022-01-01", "2022-01-02"]
    assert np.all(np.diff(converted["start_time"].to_numpy()) >= 0)


def test_recover_incomplete_train_index_cache_removes_only_target_fold(tmp_path):
    cache_parent = tmp_path / "train-data" / "config_hash"
    incomplete = cache_parent / "fold_0"
    complete = cache_parent / "fold_1"
    incomplete.mkdir(parents=True)
    complete.mkdir(parents=True)
    (incomplete / "train_data_params.yaml").write_text("params", encoding="utf-8")
    (complete / "train_data_params.yaml").write_text("params", encoding="utf-8")
    (complete / "train_indices.npz").write_bytes(b"valid-cache-placeholder")
    dataset_config = SimpleNamespace(_get_train_data_path=lambda: str(incomplete))

    assert recover_incomplete_train_index_cache(dataset_config) is True
    assert not incomplete.exists()
    assert complete.exists()
    assert recover_incomplete_train_index_cache(
        SimpleNamespace(_get_train_data_path=lambda: str(complete))
    ) is False
