#!/usr/bin/env python3
"""Build article tables and figures exclusively from experiment CSV outputs."""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TABLE_SOURCES = {
    "model_gains": "all_results.csv",
    "correction_by_seed": "pooled_results.csv",
    "learning_curve": "pooled_results.csv",
    "cost_sensitivity": "cost_sensitivity.csv",
    "window_comparison": "table_windows.csv",
    "metadata_baselines": "metadata_baselines.csv",
    "delay_cost": "all_results.csv",
    "rho_sensitivity": "rho_sensitivity.csv",
    "three_action": "three_action_grid.csv",
    "fold_boundaries": "fold_boundaries.csv",
    "weekly_holdout": "weekly_holdout.csv",
}


def load_sources(directories, filename):
    frames = []
    for directory in directories:
        root = Path(directory)
        for path in sorted(root.rglob(filename)):
            try:
                frame = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                continue
            if frame.empty:
                continue
            relative_source = str(path.parent.relative_to(root)) or "."
            frame["source"] = f"{root.name}/{relative_source}"
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def group_keys(frame):
    return [
        column
        for column in (
            "source",
            "positive_labels",
            "positive_category",
            "model",
            "n_pkts",
            "max_train",
            "seed",
        )
        if column in frame.columns
    ]


def model_gains(frame):
    if frame.empty or "gain_theory_relative" not in frame.columns:
        return pd.DataFrame()
    keys = [
        column
        for column in ("source", "positive_labels", "model", "n_pkts", "max_train")
        if column in frame.columns
    ]
    aggregations = {
        "gain_theory_mean": ("gain_theory_relative", "mean"),
        "gain_theory_sd": ("gain_theory_relative", "std"),
    }
    if "fold" in frame.columns:
        aggregations["n_folds"] = ("fold", "nunique")
    if "seed" in frame.columns:
        aggregations["n_seeds"] = ("seed", "nunique")
    if "gain_theory_relative_ci_low" in frame.columns:
        aggregations["gain_ci_low_mean"] = ("gain_theory_relative_ci_low", "mean")
        aggregations["gain_ci_high_mean"] = ("gain_theory_relative_ci_high", "mean")
    return frame.groupby(keys, as_index=False, dropna=False).agg(**aggregations)


def correction_by_seed(frame):
    if frame.empty or "gain_correction" not in frame:
        return pd.DataFrame()
    frame = frame.copy()
    frame["correction_pp"] = frame["gain_correction"] * 100
    frame["correction_ci_excludes_zero"] = (frame["gain_correction_ci_low"] > 0) | (
        frame["gain_correction_ci_high"] < 0
    )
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
        if column in frame.columns
    ]
    return frame.groupby(keys, as_index=False, dropna=False).agg(
        n_seeds=("seed", "nunique"),
        correction_pp_mean=("correction_pp", "mean"),
        correction_pp_sd=("correction_pp", "std"),
        correction_ci_excludes_zero_seeds=("correction_ci_excludes_zero", "sum"),
    )


def learning_curve(frame):
    if frame.empty or "max_train" not in frame:
        return pd.DataFrame()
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
        if column in frame.columns
    ]
    values = [
        column
        for column in ("gain_theory", "gain_ref", "gain_star", "gain_correction")
        if column in frame.columns
    ]
    if not values:
        return pd.DataFrame()
    grouped = frame.groupby(keys, as_index=False, dropna=False)[values].agg(["mean", "std"])
    grouped.columns = [
        (
            "_".join(str(item) for item in column if item).rstrip("_")
            if isinstance(column, tuple)
            else column
        )
        for column in grouped.columns
    ]
    return grouped


def fold_boundary_table(frame):
    """Min/max TIME_FIRST of every part of every fold (reviewer remark 4)."""
    if frame.empty or not {"fold", "part"}.issubset(frame.columns):
        return pd.DataFrame()
    keys = [column for column in ("source", "positive_labels", "fold", "part") if column in frame.columns]
    order = {name: index for index, name in enumerate(("train", "tune", "calibration", "threshold", "test"))}
    grouped = frame.groupby(keys, as_index=False, dropna=False).agg(
        n=("n", "sum"),
        time_first=("time_first", "min"),
        time_last=("time_last", "max"),
    )
    grouped["_order"] = grouped["part"].map(order).fillna(99)
    grouped = grouped.sort_values(keys[:1] + ["fold", "_order"] if "source" in grouped else ["fold", "_order"])
    return grouped.drop(columns="_order")


def weekly_holdout_table(frame):
    """Strict week-to-week holdout results (reviewer remark 3)."""
    if frame.empty or "train_week" not in frame.columns:
        return pd.DataFrame()
    keys = [
        column
        for column in ("positive_labels", "train_week", "test_week", "window", "model")
        if column in frame.columns
    ]
    frame = frame.copy()
    frame["saving_theory"] = 1 - frame["cost_tau_theory"] / frame["cost_pass_all"].replace(0, np.nan)
    frame["saving_reference"] = 1 - frame["cost_tau_reference"] / frame["cost_pass_all"].replace(0, np.nan)
    frame["saving_star"] = 1 - frame["cost_tau_star"] / frame["cost_pass_all"].replace(0, np.nan)
    frame["correction_pp"] = (frame["saving_theory"] - frame["saving_reference"]) * 100
    aggregations = {
        "n_seeds": ("seed", "nunique"),
        "n_test": ("n_test", "mean"),
        "pos_test": ("pos_test", "mean"),
        "rho_avg": ("rho_avg", "mean"),
        "tau_theory": ("tau_theory", "mean"),
        "pr_auc_mean": ("pr_auc", "mean"),
        "pr_auc_sd": ("pr_auc", "std"),
        "saving_theory_mean": ("saving_theory", "mean"),
        "saving_theory_sd": ("saving_theory", "std"),
        "saving_reference_mean": ("saving_reference", "mean"),
        "saving_star_mean": ("saving_star", "mean"),
        "correction_pp_mean": ("correction_pp", "mean"),
        "correction_pp_sd": ("correction_pp", "std"),
    }
    if "gain_tau_star_relative_ci_low" in frame.columns:
        aggregations["gain_ci_low_mean"] = ("gain_tau_star_relative_ci_low", "mean")
        aggregations["gain_ci_high_mean"] = ("gain_tau_star_relative_ci_high", "mean")
    return frame.groupby(keys, as_index=False, dropna=False).agg(**aggregations)


def export_table(frame, name, output):
    csv_path = output / f"{name}.csv"
    md_path = output / f"{name}.md"
    tex_path = output / f"{name}.tex"
    frame.to_csv(csv_path, index=False)
    columns = [str(column) for column in frame.columns]
    markdown_rows = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in frame.itertuples(index=False, name=None):
        cells = ["" if pd.isna(value) else str(value).replace("|", "\\|") for value in values]
        markdown_rows.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(markdown_rows) + "\n", encoding="utf-8")
    tex_path.write_text(
        frame.to_latex(index=False, escape=True, float_format=lambda value: f"{value:.4f}"),
        encoding="utf-8",
    )


def slug(value):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_") or "all"


def save_figure(figure, output, stem):
    for extension in ("png", "svg"):
        figure.savefig(output / f"{stem}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_groups(frame):
    if frame.empty:
        return [("all", frame)]
    keys = [column for column in ("source", "positive_labels") if column in frame.columns]
    if not keys:
        return [("all", frame)]
    groups = []
    for key, part in frame.groupby(keys, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        groups.append(("_".join(slug(value) for value in values), part))
    return groups


def model_groups(frame):
    keys = ["model"]
    if "max_train" in frame.columns and frame["max_train"].nunique(dropna=False) > 1:
        keys.append("max_train")
    for key, part in frame.groupby(keys, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        label = " / ".join(str(value) for value in values)
        yield label, part


def plot_threshold(frame, output, suffix):
    if frame.empty or not {"threshold", "test_cost", "model"}.issubset(frame.columns):
        return
    figure, axis = plt.subplots(figsize=(8, 5))
    for model, part in model_groups(frame):
        curve = part.groupby("threshold", as_index=False)["test_cost"].mean()
        axis.plot(curve["threshold"], curve["test_cost"], label=model)
    axis.set(xlabel="Blocking threshold", ylabel="Test-set cost", title="Test cost by threshold")
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small")
    save_figure(figure, output, f"threshold_cost_curve_{suffix}")


def plot_sensitivity(frame, output, suffix):
    if frame.empty or not {"cost_ratio_fp_fn", "gain_tau_star_relative", "model"}.issubset(
        frame.columns
    ):
        return
    figure, axis = plt.subplots(figsize=(8, 5))
    for model, part in model_groups(frame):
        curve = (
            part.groupby("cost_ratio_fp_fn", as_index=False)
            .agg(
                gain=("gain_tau_star_relative", "mean"),
                low=("gain_tau_star_relative_ci_low", "mean"),
                high=("gain_tau_star_relative_ci_high", "mean"),
            )
            .sort_values("cost_ratio_fp_fn")
        )
        axis.plot(curve["cost_ratio_fp_fn"], curve["gain"], marker="o", label=model)
        axis.fill_between(curve["cost_ratio_fp_fn"], curve["low"], curve["high"], alpha=0.15)
    axis.set(xlabel="False-block / false-pass cost ratio", ylabel="Relative saving vs pass-all")
    axis.set_xscale("log")
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small")
    save_figure(figure, output, f"cost_sensitivity_{suffix}")


def plot_windows(frame, output, suffix):
    if frame.empty or not {"n_pkts", "gain_relative", "model"}.issubset(frame.columns):
        return
    figure, axis = plt.subplots(figsize=(8, 5))
    for model, part in model_groups(frame):
        curve = part.groupby("n_pkts", as_index=False)["gain_relative"].mean().sort_values("n_pkts")
        axis.plot(curve["n_pkts"], curve["gain_relative"], marker="o", label=model)
    axis.set(xlabel="Decision window (packets)", ylabel="Relative saving vs pass-all")
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small")
    save_figure(figure, output, f"window_comparison_{suffix}")


def plot_reliability(frame, output, suffix):
    required = {"bin", "mean_probability", "observed_positive_rate", "count", "model"}
    if frame.empty or not required.issubset(frame.columns):
        return
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    for model, part in model_groups(frame):
        rows = []
        for bin_id, values in part.groupby("bin"):
            weights = values["count"].to_numpy(dtype=float)
            rows.append(
                (
                    np.average(values["mean_probability"], weights=weights),
                    np.average(values["observed_positive_rate"], weights=weights),
                )
            )
        if rows:
            x, y = zip(*rows)
            axis.plot(x, y, marker="o", label=model)
    axis.set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small")
    save_figure(figure, output, f"reliability_{suffix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", nargs="+", help="one or more compare_models.py result directories")
    parser.add_argument("--out", default="article_tables")
    args = parser.parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    sources = {name: load_sources(args.dirs, filename) for name, filename in TABLE_SOURCES.items()}
    tables = {
        "table_2_model_gains": model_gains(sources["model_gains"]),
        "table_3_correction_by_seed": correction_by_seed(sources["correction_by_seed"]),
        "table_4_learning_curve": learning_curve(sources["learning_curve"]),
        "table_5_cost_sensitivity": sources["cost_sensitivity"],
        "table_6_window_comparison": sources["window_comparison"],
        "table_7_metadata_baselines": sources["metadata_baselines"],
        "table_8_delay_cost": sources["delay_cost"],
        "table_9_rho_sensitivity": sources["rho_sensitivity"],
        "table_10_three_action": sources["three_action"],
        "table_11_fold_boundaries": fold_boundary_table(sources["fold_boundaries"]),
        "table_12_weekly_holdout": weekly_holdout_table(sources["weekly_holdout"]),
    }
    for name, frame in tables.items():
        if not frame.empty:
            export_table(frame, name, output)

    plot_sources = {
        "threshold": load_sources(args.dirs, "threshold_cost_curve.csv"),
        "sensitivity": sources["cost_sensitivity"],
        "windows": sources["window_comparison"],
        "reliability": load_sources(args.dirs, "reliability_bins.csv"),
    }
    for plot_data in plot_groups(plot_sources["threshold"]):
        suffix, frame = plot_data
        plot_threshold(frame, output, suffix)
    for plot_data in plot_groups(plot_sources["sensitivity"]):
        suffix, frame = plot_data
        plot_sensitivity(frame, output, suffix)
    for plot_data in plot_groups(plot_sources["windows"]):
        suffix, frame = plot_data
        plot_windows(frame, output, suffix)
    for plot_data in plot_groups(plot_sources["reliability"]):
        suffix, frame = plot_data
        plot_reliability(frame, output, suffix)
    print(f"Wrote article tables and figures to {output.resolve()}")


if __name__ == "__main__":
    main()
