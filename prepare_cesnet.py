#!/usr/bin/env python3
"""Export a reproducible, time-ordered sample from the official CESNET DataZoo."""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import requests

SEED = 42
SAMPLE_SIZE = 50_000
POSITIVE_LABEL = "google-www"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recover_incomplete_train_index_cache(dataset_config):
    cache_path = os.path.abspath(dataset_config._get_train_data_path())
    params_path = os.path.join(cache_path, "train_data_params.yaml")
    indices_path = os.path.join(cache_path, "train_indices.npz")
    if os.path.isfile(params_path) and not os.path.isfile(indices_path):
        shutil.rmtree(cache_path)
        return True
    return False


def convert_frame(frame, day_index=None):
    """Convert a DataZoo flattened-PPI dataframe to compare_models.py columns."""
    if "APP" not in frame.columns:
        raise ValueError("DataZoo dataframe has no APP label column")

    if "TIME_FIRST" in frame.columns:
        start_time = pd.to_datetime(frame["TIME_FIRST"], utc=True).astype("int64")
        time_basis = "TIME_FIRST"
    elif day_index is not None:
        start_time = day_index * 1_000_000_000 + np.arange(len(frame), dtype=np.int64)
        time_basis = "DataZoo calendar date + export order within the day"
    else:
        start_time = np.arange(len(frame), dtype=np.int64)
        time_basis = "DataZoo chronological row order (TLS22 has no TIME_FIRST field)"

    output = pd.DataFrame({"start_time": start_time, "label": frame["APP"].astype(str)})
    if "__date" in frame.columns:
        output["date"] = frame["__date"].astype(str).to_numpy()
    elif "TIME_FIRST" in frame.columns:
        output["date"] = (
            pd.to_datetime(frame["TIME_FIRST"], utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        )
    packet_count_columns = ["PACKETS", "PACKETS_REV"]
    missing_packet_counts = [
        column for column in packet_count_columns if column not in frame.columns
    ]
    if missing_packet_counts:
        raise ValueError(
            f"DataZoo dataframe is missing total packet counts: {missing_packet_counts}"
        )
    output["flow_total_packets"] = (
        pd.to_numeric(frame["PACKETS"], errors="coerce").fillna(0)
        + pd.to_numeric(frame["PACKETS_REV"], errors="coerce").fillna(0)
    ).to_numpy()
    for source_column, output_column in (
        ("QUIC_SNI", "sni"),
        ("TLS_SNI", "sni"),
        ("DST_ASN", "dst_asn"),
        ("SRC_ASN", "src_asn"),
        ("CLIENT_IP", "client_id"),
        ("CLIENT_ID", "client_id"),
        ("SRC_IP", "client_id"),
        ("IP_SRC", "client_id"),
    ):
        if source_column in frame.columns and output_column not in output.columns:
            output[output_column] = frame[source_column].fillna("").astype(str).to_numpy()

    for packet_index in range(1, 31):
        required = (f"IPT_{packet_index}", f"DIR_{packet_index}", f"SIZE_{packet_index}")
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"DataZoo dataframe is missing PPI columns: {missing}")
        direction = pd.to_numeric(frame[f"DIR_{packet_index}"], errors="coerce").fillna(0)
        size = pd.to_numeric(frame[f"SIZE_{packet_index}"], errors="coerce").fillna(0)
        output[f"size_{packet_index}"] = direction.to_numpy() * size.to_numpy()
        output[f"iat_{packet_index}"] = (
            pd.to_numeric(frame[f"IPT_{packet_index}"], errors="coerce").fillna(0).to_numpy()
        )

    output = output.sort_values("start_time", kind="stable").reset_index(drop=True)
    return output, time_basis


def export_dataset(
    dataset_name,
    data_root,
    output_path,
    size,
    sample_size,
    positive,
    download_retries,
    seed=SEED,
    per_date=False,
):
    from cesnet_datazoo.config import AppSelection, DataLoaderOrder, DatasetConfig
    from cesnet_datazoo.datasets import CESNET_QUIC22, CESNET_TLS22

    dataset_types = {"CESNET-TLS22": CESNET_TLS22, "CESNET-QUIC22": CESNET_QUIC22}
    dataset_dir = os.path.join(data_root, dataset_name)
    for attempt in range(download_retries):
        try:
            dataset = dataset_types[dataset_name](dataset_dir, size=size)
            break
        except (
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
        ):
            if attempt + 1 == download_retries:
                raise
            delay = min(30, 2**attempt)
            print(
                f"Dataset download interrupted; DataZoo will resume the partial file "
                f"after {delay}s (retry {attempt + 1}/{download_retries - 1}).",
                flush=True,
            )
            time.sleep(delay)

    def make_config(dates, size_limit, period_name):
        return DatasetConfig(
            dataset=dataset,
            apps_selection=AppSelection.ALL_KNOWN,
            train_period_name=period_name,
            train_dates=dates,
            need_val_set=False,
            need_test_set=False,
            train_size=size_limit,
            return_other_fields=True,
            disable_label_encoding=True,
            use_packet_histograms=False,
            use_tcp_features=False,
            train_workers=0,
            train_dataloader_order=DataLoaderOrder.SEQUENTIAL,
            min_train_samples_per_app=0,
            random_state=seed,
        )

    if per_date:
        dates = list(dataset.available_dates)
        if not dates:
            raise ValueError(f"No dates are available for {dataset_name}")
        quota, remainder = divmod(sample_size, len(dates))
        pieces = []
        time_basis = "DataZoo calendar date + export order within the day"
        for day_index, date in enumerate(dates):
            day_quota = quota + (day_index < remainder)
            if day_quota == 0:
                continue
            config = make_config([date], day_quota, f"day-{date}")
            if recover_incomplete_train_index_cache(config):
                print(
                    f"Removed incomplete DataZoo train-index cache for {date}; rebuilding.",
                    flush=True,
                )
            dataset.set_dataset_config_and_initialize(config)
            frame = dataset.get_train_df(flatten_ppi=True).copy()
            frame["__date"] = str(date)
            converted_day, _ = convert_frame(frame, day_index=day_index)
            pieces.append(converted_day)
            print(f"  {date}: {len(converted_day):,} flows", flush=True)
        converted = (
            pd.concat(pieces, ignore_index=True)
            .sort_values("start_time", kind="stable")
            .reset_index(drop=True)
        )
    else:
        config = make_config(dataset.available_dates, sample_size, "all-available-dates")
        if recover_incomplete_train_index_cache(config):
            print("Removed incomplete DataZoo train-index cache; rebuilding.", flush=True)
        dataset.set_dataset_config_and_initialize(config)
        frame = dataset.get_train_df(flatten_ppi=True)
        converted, time_basis = convert_frame(frame)
    service_map = pd.read_csv(dataset.servicemap_path).set_index("Tag")
    converted["service_name"] = converted["label"].map(service_map["Service"]).fillna("")
    converted["service_category"] = (
        converted["label"].map(service_map["Service Category"]).fillna("")
    )

    labels = set(converted["label"])
    if positive not in labels:
        raise ValueError(
            f"Positive label {positive!r} is absent from {dataset_name} sample. "
            f"Available labels: {', '.join(sorted(labels))}"
        )

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    converted.to_parquet(output_path, index=False)
    manifest_path = os.path.splitext(output_path)[0] + "_manifest.json"
    package_versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "cesnet-datazoo", "pyarrow"):
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = None
    manifest = {
        "dataset": dataset_name,
        "dataset_size": size,
        "sample_size_requested": sample_size,
        "sample_size_exported": len(converted),
        "positive_label": positive,
        "service_categories": sorted(
            category for category in converted["service_category"].unique() if category
        ),
        "labels": sorted(labels),
        "label_counts": {
            str(label): int(count)
            for label, count in converted["label"].value_counts().sort_index().items()
        },
        "time_order_basis": time_basis,
        "seed": seed,
        "per_date": per_date,
        "dates": (
            {
                "first": str(converted["date"].min()),
                "last": str(converted["date"].max()),
                "n_dates": int(converted["date"].nunique()),
                "date_counts": {
                    str(key): int(value)
                    for key, value in converted["date"].value_counts().sort_index().items()
                },
            }
            if "date" in converted.columns
            else None
        ),
        "source": "https://github.com/CESNET/cesnet-datazoo",
        "dataset_citation": dataset.metadata.cite,
        "data_file": output_path,
        "data_sha256": sha256_file(output_path),
        "package_versions": package_versions,
        "group_fields_available": [
            field
            for field in ("client_id", "src_asn", "dst_asn", "sni")
            if field in converted.columns
        ],
        "independent_flows": "not verified; run compare_models.py group overlap audit",
        "analysis_split": "compare_models.py sorts by start_time and uses expanding walk-forward folds",
    }
    with open(manifest_path, "w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, ensure_ascii=False, indent=2)
    print(f"Exported {len(converted):,} real flows: {output_path}")
    print(f"Manifest: {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("CESNET-TLS22", "CESNET-QUIC22"))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--size", default="XS", choices=("XS", "S", "M", "L"))
    parser.add_argument("--samples", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--positive", default=POSITIVE_LABEL)
    parser.add_argument("--out", default=None)
    parser.add_argument("--download-retries", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED, help="seed of the DataZoo sample")
    parser.add_argument(
        "--per-date",
        action="store_true",
        help="sample an equal quota per date and export a verified date column",
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.download_retries < 1:
        parser.error("--download-retries must be positive")
    output_path = args.out or os.path.join(
        "data",
        f"{args.dataset.lower()}_{args.size.lower()}"
        f"_n{args.samples}_seed{args.seed}{'_perdate' if args.per_date else ''}.parquet",
    )
    export_dataset(
        args.dataset,
        args.data_root,
        output_path,
        args.size,
        args.samples,
        args.positive,
        args.download_retries,
        seed=args.seed,
        per_date=args.per_date,
    )


if __name__ == "__main__":
    main()
