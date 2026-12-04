import pandas as pd

import aggregate_seeds


def test_aggregate_seeds_groups_by_task_model_window_and_train_size(tmp_path, monkeypatch):
    result_dir = tmp_path / "run"
    result_dir.mkdir()
    pooled = pd.DataFrame(
        [
            {
                "seed": 42,
                "model": "Random Forest",
                "n_pkts": 10,
                "max_train": 100,
                "positive_labels": "target",
                "positive_category": "",
                "gain_theory": 0.1,
                "gain_ref": 0.05,
                "gain_star": 0.12,
                "gain_correction": 0.05,
                "gain_theory_ci_low": 0.02,
                "gain_correction_ci_low": 0.01,
                "gain_correction_ci_high": 0.08,
            },
            {
                "seed": 43,
                "model": "Random Forest",
                "n_pkts": 10,
                "max_train": 100,
                "positive_labels": "target",
                "positive_category": "",
                "gain_theory": 0.3,
                "gain_ref": 0.1,
                "gain_star": 0.32,
                "gain_correction": 0.2,
                "gain_theory_ci_low": 0.04,
                "gain_correction_ci_low": 0.1,
                "gain_correction_ci_high": 0.3,
            },
        ]
    )
    pooled.to_csv(result_dir / "pooled_results.csv", index=False)
    output = tmp_path / "summary.csv"
    monkeypatch.setattr("sys.argv", ["aggregate_seeds.py", str(result_dir), "--out", str(output)])

    aggregate_seeds.main()

    summary = pd.read_csv(output)
    assert len(summary) == 1
    assert summary.loc[0, "n_seeds"] == 2
    assert summary.loc[0, "gain_theory_mean"] == 20
    assert summary.loc[0, "correction_pp_mean"] == 12.5
    assert summary.loc[0, "correction_ci_excludes_zero_seeds"] == 2
