import pandas as pd

import make_tables


def test_make_tables_exports_article_formats_and_figures(tmp_path, monkeypatch):
    results = tmp_path / "results" / "target"
    results.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "positive_labels": "target",
                "model": "Random Forest",
                "n_pkts": 10,
                "max_train": 100,
                "seed": 42,
                "gain_theory_relative": 0.1,
                "gain_theory_relative_ci_low": 0.02,
                "gain_theory_relative_ci_high": 0.2,
                "gain_tau_star_relative": 0.12,
                "gain_correction": 0.04,
                "gain_correction_ci_low": 0.01,
                "gain_correction_ci_high": 0.08,
                "latency_median_ms": 0.1,
                "breakeven_delay_cost_per_ms": 0.02,
            }
        ]
    ).to_csv(results / "all_results.csv", index=False)
    pd.DataFrame(
        [
            {
                "positive_labels": "target",
                "model": "Random Forest",
                "n_pkts": 10,
                "max_train": 100,
                "seed": 42,
                "gain_theory": 0.1,
                "gain_ref": 0.06,
                "gain_star": 0.12,
                "gain_correction": 0.04,
                "gain_correction_ci_low": 0.01,
                "gain_correction_ci_high": 0.08,
            },
            {
                "positive_labels": "target",
                "model": "Random Forest",
                "n_pkts": 10,
                "max_train": 100,
                "seed": 43,
                "gain_theory": 0.12,
                "gain_ref": 0.04,
                "gain_star": 0.13,
                "gain_correction": 0.08,
                "gain_correction_ci_low": 0.03,
                "gain_correction_ci_high": 0.12,
            },
        ]
    ).to_csv(results / "pooled_results.csv", index=False)
    pd.DataFrame(
        [
            {
                "positive_labels": "target",
                "model": "Random Forest",
                "n_pkts": 10,
                "cost_ratio_fp_fn": 20,
                "gain_tau_star_relative": 0.1,
                "gain_tau_star_relative_ci_low": 0.02,
                "gain_tau_star_relative_ci_high": 0.2,
            }
        ]
    ).to_csv(results / "cost_sensitivity.csv", index=False)
    pd.DataFrame(
        [
            {
                "positive_labels": "target",
                "model": "Random Forest",
                "n_pkts": 10,
                "gain_relative": 0.1,
            }
        ]
    ).to_csv(results / "table_windows.csv", index=False)
    pd.DataFrame([{"model": "SNI-only", "available": False}]).to_csv(
        results / "metadata_baselines.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "positive_labels": "target",
                "model": "Random Forest",
                "rho_variant": "mean",
                "cost_realized": 10,
            }
        ]
    ).to_csv(results / "rho_sensitivity.csv", index=False)
    pd.DataFrame(
        [{"positive_labels": "target", "model": "Random Forest", "cost_three_action": 10}]
    ).to_csv(results / "three_action_grid.csv", index=False)
    pd.DataFrame(
        [{"positive_labels": "target", "model": "Random Forest", "threshold": 0.5, "test_cost": 10}]
    ).to_csv(results / "threshold_cost_curve.csv", index=False)
    pd.DataFrame(
        [
            {
                "positive_labels": "target",
                "model": "Random Forest",
                "bin": 0,
                "mean_probability": 0.1,
                "observed_positive_rate": 0.12,
                "count": 10,
            }
        ]
    ).to_csv(results / "reliability_bins.csv", index=False)

    output = tmp_path / "tables"
    monkeypatch.setattr(
        "sys.argv", ["make_tables.py", str(tmp_path / "results"), "--out", str(output)]
    )
    make_tables.main()

    for table_id in range(2, 11):
        stem = f"table_{table_id}_"
        assert any(
            path.name.startswith(stem) and path.suffix == ".csv" for path in output.iterdir()
        )
        assert any(path.name.startswith(stem) and path.suffix == ".md" for path in output.iterdir())
        assert any(
            path.name.startswith(stem) and path.suffix == ".tex" for path in output.iterdir()
        )
    correction = pd.read_csv(output / "table_3_correction_by_seed.csv")
    assert correction.loc[0, "n_seeds"] == 2
    assert correction.loc[0, "correction_pp_mean"] == 6
    assert correction.loc[0, "correction_pp_sd"] > 2.8
    assert len(list(output.glob("*.png"))) == 4
    assert len(list(output.glob("*.svg"))) == 4
