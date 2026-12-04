from types import SimpleNamespace

import numpy as np
import pandas as pd

from compare_models import (
    best_threshold,
    cost,
    cost_realized,
    fit_length_rho_model,
    group_overlap_rows,
    load,
    missing_probability_files,
    pooled_bootstrap,
    temporal_folds,
    window_features,
)


def test_cost_includes_false_positive_false_negative_and_rho_penalty():
    y = np.array([1, 1, 0, 0])
    prediction = np.array([1, 0, 1, 0])

    assert cost(y, prediction, c_fp=20, c_fn=1, rho_avg=0.5) == 21.5


def test_best_threshold_minimizes_cost_on_candidate_grid():
    probabilities = np.array([0.1, 0.9, 0.2, 0.8])
    labels = np.array([0, 1, 0, 1])

    threshold = best_threshold(probabilities, labels, c_fp=20, c_fn=1)

    assert np.array_equal((probabilities >= threshold).astype(int), labels)
    assert cost(labels, (probabilities >= threshold).astype(int), 20, 1) == 0


def test_temporal_folds_are_ordered_non_overlapping_and_test_is_last():
    folds = temporal_folds(1000, 3)
    for parts in folds:
        ranges = [(part.start, part.stop) for part in parts]
        assert all(start < stop for start, stop in ranges)
        assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
        assert parts[-1].stop > parts[-2].stop
    assert folds[-1][-1].stop == 1000
    assert all(left[-1].stop == right[-1].start for left, right in zip(folds, folds[1:]))


def test_temporal_folds_keep_calendar_groups_whole():
    calendar_groups = np.repeat(np.arange(14), 10)

    folds = temporal_folds(len(calendar_groups), 3, calendar_groups)

    for parts in folds:
        for left, right in zip(parts, parts[1:]):
            assert calendar_groups[left.stop - 1] != calendar_groups[right.start]
    assert all(left[-1].stop == right[-1].start for left, right in zip(folds, folds[1:]))


def test_window_features_respect_packet_window_and_wait_limit():
    sizes = np.array([[100.0, -200.0, 300.0], [0.0, 50.0, 60.0]])
    intervals = np.array([[0.0, 10.0, 10.0], [0.0, 1.0, 1.0]])

    features, decision_time, packet_count = window_features(sizes, intervals, 3, 15)

    assert packet_count.tolist() == [2, 0]
    assert decision_time.tolist() == [10.0, 0.0]
    assert features[0, 0] == 2
    assert features[0, 1:3].tolist() == [1, 1]
    assert features[1, 0] == 0


def test_pooled_bootstrap_reports_paired_gains_and_correction_interval():
    losses = {
        "pass_all": np.ones(8),
        "theory": np.full(8, 0.25),
        "ref": np.full(8, 0.5),
        "star": np.full(8, 0.2),
    }

    result = pooled_bootstrap(losses, n_bootstrap=100, seed=7)

    assert result["gain_theory"] == 0.75
    assert result["gain_ref"] == 0.5
    assert result["gain_star"] == 0.8
    assert result["gain_correction"] == 0.25
    assert result["gain_correction_ci_low"] == 0.25
    assert result["gain_correction_ci_high"] == 0.25


def test_cost_realized_uses_flow_specific_rho():
    actual = cost_realized(
        np.array([1, 1, 0]), np.array([1, 0, 1]), 20, 1, np.array([0.2, 0.8, 0.5])
    )

    assert actual == 21.2


def test_group_overlap_audit_counts_reused_identifiers():
    rows = group_overlap_rows({"client": np.array(["a", "b"] * 50)}, 100, 3)

    assert len(rows) == 3
    assert all(row["n_overlapping_groups"] > 0 for row in rows)


def test_load_finds_client_asn_domain_and_stably_sorts_ties(tmp_path):
    path = tmp_path / "flows.csv"
    pd.DataFrame(
        {
            "start_time": [2, 1, 1],
            "label": ["other", "target", "other"],
            "flow_total_packets": [4, 5, 6],
            "client_id": ["c2", "c1", "c3"],
            "dst_asn": [64502, 64501, 64503],
            "sni": ["b.example", "a.example", "c.example"],
            "size_1": [2.0, 1.0, 3.0],
            "iat_1": [0.0, 0.0, 0.0],
        }
    ).to_csv(path, index=False)

    sizes, _, _, _, _, _, _, group_fields, _, calendar_groups = load(
        SimpleNamespace(synthetic=False, data=str(path))
    )

    assert sizes[:, 0].tolist() == [1.0, 3.0, 2.0]
    assert set(group_fields) == {"client", "asn", "domain"}
    assert group_fields["domain"].tolist() == ["a.example", "c.example", "b.example"]
    assert calendar_groups is None


def test_length_model_returns_bounded_rho_estimates():
    rng = np.random.default_rng(4)
    features = rng.normal(size=(80, 5))
    observed = np.full(80, 3.0)
    total = np.linspace(10, 40, 80)
    labels = np.tile([0, 1], 40)

    model, rho_mean, rho_test = fit_length_rho_model(
        features[:60],
        observed[:60],
        total[:60],
        labels[:60],
        features[60:],
        observed[60:],
        seed=11,
    )

    assert model is not None
    assert 0.0 <= rho_mean <= 1.0
    assert np.all((rho_test >= 0.0) & (rho_test <= 1.0))


def test_missing_probability_files_reports_test_and_threshold_files(tmp_path):
    args = SimpleNamespace(
        save_probabilities=True,
        folds=2,
        out=str(tmp_path),
    )

    missing = missing_probability_files(
        args,
        positive_target="target",
        seed=42,
        max_train=5000,
        window=10,
        only={"Random Forest"},
    )

    assert len(missing) == 2
    assert all(str(tmp_path) in path for path in missing)


def test_missing_probability_files_disabled_when_save_is_false(tmp_path):
    args = SimpleNamespace(save_probabilities=False, folds=3, out=str(tmp_path))

    assert missing_probability_files(args, "target", 42, 5000, 10, {"Random Forest"}) == []
