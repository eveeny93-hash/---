#!/usr/bin/env python3
"""Summarize pooled run results across seeds without mixing independent runs."""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", nargs="+", help="result directories searched recursively")
    parser.add_argument("--out", default="seed_summary.csv")
    args = parser.parse_args()

    frames = []
    for directory in args.dirs:
        for path in sorted(
            glob.glob(os.path.join(directory, "**", "pooled_results.csv"), recursive=True)
        ):
            frame = pd.read_csv(path)
            frame["source"] = os.path.relpath(os.path.dirname(path))
            frames.append(frame)
    if not frames:
        parser.error("pooled_results.csv not found; run compare_models.py first")
    data = pd.concat(frames, ignore_index=True)
    required = {
        "seed",
        "model",
        "n_pkts",
        "max_train",
        "gain_theory",
        "gain_ref",
        "gain_correction",
        "gain_theory_ci_low",
        "gain_correction_ci_low",
        "gain_correction_ci_high",
    }
    missing = required - set(data.columns)
    if missing:
        parser.error(f"pooled_results.csv is missing columns: {', '.join(sorted(missing))}")

    data["theory_ci_above_zero"] = data["gain_theory_ci_low"] > 0
    data["correction_ci_excludes_zero"] = (data["gain_correction_ci_low"] > 0) | (
        data["gain_correction_ci_high"] < 0
    )
    data["correction_positive"] = data["gain_correction"] > 0
    for column in ("gain_theory", "gain_ref", "gain_star", "gain_correction"):
        if column in data:
            data[column] *= 100

    keys = [
        column
        for column in (
            "source",
            "positive_labels",
            "positive_category",
            "model",
            "n_pkts",
            "max_train",
        )
        if column in data.columns
    ]
    summary = data.groupby(keys, as_index=False, dropna=False).agg(
        n_seeds=("seed", "nunique"),
        gain_theory_mean=("gain_theory", "mean"),
        gain_theory_sd=("gain_theory", "std"),
        gain_theory_min=("gain_theory", "min"),
        gain_theory_max=("gain_theory", "max"),
        theory_ci_above_zero_seeds=("theory_ci_above_zero", "sum"),
        gain_ref_mean=("gain_ref", "mean"),
        gain_ref_sd=("gain_ref", "std"),
        correction_pp_mean=("gain_correction", "mean"),
        correction_pp_sd=("gain_correction", "std"),
        correction_positive_seeds=("correction_positive", "sum"),
        correction_ci_excludes_zero_seeds=("correction_ci_excludes_zero", "sum"),
    )
    summary["correction_distinguishable"] = (
        summary["correction_pp_mean"].abs() > 2 * summary["correction_pp_sd"].fillna(np.inf)
    ) & (summary["correction_ci_excludes_zero_seeds"] > summary["n_seeds"] / 2)
    summary.to_csv(args.out, index=False)
    print(summary.round(2).to_string(index=False))
    print(f"\nWrote: {args.out}")


if __name__ == "__main__":
    main()
