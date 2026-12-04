#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сравнение алгоритмов классификации TLS/QUIC-потоков с учётом момента решения прокси.

Что делает скрипт
-----------------
1. Читает размеченный набор потоков (CSV/Parquet), где для каждого потока есть метка,
   время начала и последовательность первых пакетов (размер со знаком направления и
   интервал до предыдущего пакета).
2. Для каждого окна решения «не более N пакетов и не более T мс от начала потока»
   строит признаки, доступные прокси к моменту решения.
3. Делит данные по времени expanding walk-forward фолдами: train / tune / calibration /
    threshold / test; каждая часть строго предшествует следующей.
    Подбор модели, калибровка и выбор порога используют отдельные предшествующие test части.
4. Обучает Random Forest, SVM (RBF), k-NN, градиентный бустинг, MLP и печатает:
   Accuracy, Precision, Recall, F1, FPR, PR-AUC, цену ошибок и задержку вывода.
5. Сравнивает политики: «пропускать всё», «блокировать по argmax (τ=0,5)»,
   «блокировать при p >= c_fp/(c_fp+c_fn)» и «порог τ*, подобранный на valid».

Ожидаемые столбцы входного файла
--------------------------------
  start_time        — время начала потока (число или дата; по нему идёт разбиение)
  label             — метка класса (строка или число)
  size_1 .. size_K  — размер k-го пакета в байтах; знак + (клиент→сервер), − (сервер→клиент);
                      0 или NaN, если пакета нет
  iat_1 .. iat_K    — интервал до предыдущего пакета, мс (для первого пакета 0)
Для CESNET-TLS22 / CESNET-QUIC22 и подобных наборов нужно один раз преобразовать
последовательности пакетов в такие столбцы.

Пример запуска
--------------
  python compare_models.py --data flows.parquet --positive "Service A,Service B" \
      --windows 5,10,20,30 --max-wait-ms 500 --c-fp 20 --c-fn 1 --out results

Режим --synthetic создаёт искусственные данные ТОЛЬКО для проверки работоспособности
скрипта. Его результаты нельзя использовать в статье.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import threading
import time
import numpy as np
import pandas as pd
from importlib.metadata import PackageNotFoundError, version
from joblib import Parallel, delayed, dump, load as joblib_load
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

SEED = 42
MODEL_ALIASES = {
    "rf": "Random Forest",
    "svm": "SVM (RBF)",
    "knn": "k-NN",
    "gb": "Градиентный бустинг",
    "mlp": "Нейронная сеть (MLP)",
    "lr": "Логистическая регрессия",
    "dt": "Дерево решений",
}


# ----------------------------------------------------------------------------- данные
def make_synthetic(n=12000, k=30, seed=SEED):
    """Искусственный набор для проверки кода: НЕ реальные данные."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    t0 = np.sort(rng.random(n)) * 1e6
    drift = (t0 / 1e6) * 40  # небольшой сдвиг распределения во времени
    sizes = np.zeros((n, k))
    iats = np.zeros((n, k))
    for i in range(n):
        base = 520 + 180 * y[i] + drift[i]
        up = rng.random(k) < (0.45 + 0.15 * y[i])
        mag = np.clip(rng.normal(base, 260, k), 60, 1450)
        sizes[i] = np.where(up, mag, -mag)
        iats[i] = np.r_[0, rng.exponential(8 + 6 * (1 - y[i]), k - 1)]
    df = pd.DataFrame(
        {
            "start_time": t0,
            "label": np.where(y == 1, "target", "other"),
            "flow_total_packets": np.full(n, k),
        }
    )
    for j in range(k):
        df[f"size_{j+1}"] = sizes[:, j]
        df[f"iat_{j+1}"] = iats[:, j]
    return df


def load(args):
    if args.synthetic:
        print(
            "!!! SYNTHETIC DATA — только проверка кода, результаты в статью не вносить !!!",
            file=sys.stderr,
        )
        df = make_synthetic()
    else:
        df = (
            pd.read_parquet(args.data)
            if args.data.lower().endswith(".parquet")
            else pd.read_csv(args.data)
        )
    df = df.sort_values("start_time", kind="stable").reset_index(drop=True)
    labels = df["label"].astype(str).to_numpy()
    K = max(int(c.split("_")[1]) for c in df.columns if c.startswith("size_"))
    S = df[[f"size_{j}" for j in range(1, K + 1)]].to_numpy(float)
    D = df[[f"iat_{j}" for j in range(1, K + 1)]].to_numpy(float)
    S = np.nan_to_num(S)
    D = np.nan_to_num(D)
    total_packets = (
        pd.to_numeric(df["flow_total_packets"], errors="coerce").fillna(0).to_numpy(float)
        if "flow_total_packets" in df.columns
        else None
    )
    sni = df["sni"].fillna("").astype(str).to_numpy() if "sni" in df.columns else None
    dst_asn = df["dst_asn"].fillna("").astype(str).to_numpy() if "dst_asn" in df.columns else None
    service_categories = (
        df["service_category"].fillna("").astype(str).to_numpy()
        if "service_category" in df.columns
        else None
    )
    candidates = {
        "client": ("client", "client_id", "client_ip", "src_ip", "source_ip", "ip_src", "ipv4_src"),
        "asn": ("src_asn", "dst_asn", "asn"),
        "domain": ("sni", "domain", "hostname"),
    }
    group_fields = {}
    lowered = {str(column).lower(): column for column in df.columns}
    for group_name, aliases in candidates.items():
        for alias in aliases:
            if alias in lowered:
                source_column = lowered[alias]
                group_fields[group_name] = df[source_column].fillna("").astype(str).to_numpy()
                break
    time_labels = make_time_labels(df)
    calendar_groups = make_calendar_groups(df, getattr(args, "calendar_group", "date"))
    return (
        S,
        D,
        labels,
        total_packets,
        sni,
        dst_asn,
        service_categories,
        group_fields,
        time_labels,
        calendar_groups,
    )


def group_overlap_rows(group_fields, n, n_folds, calendar_groups=None):
    rows = []
    for fold_id, parts in enumerate(temporal_folds(n, n_folds, calendar_groups)):
        train_slice, _, _, _, test_slice = parts
        for field_name, values in group_fields.items():
            train_values = {
                value for value in values[train_slice] if value not in ("", "nan", "None")
            }
            test_values = {
                value for value in values[test_slice] if value not in ("", "nan", "None")
            }
            overlap = train_values & test_values
            rows.append(
                dict(
                    fold=fold_id + 1,
                    group_field=field_name,
                    n_train_groups=len(train_values),
                    n_test_groups=len(test_values),
                    n_overlapping_groups=len(overlap),
                    overlap_share_of_test=(
                        len(overlap) / len(test_values) if test_values else float("nan")
                    ),
                )
            )
    return rows


def make_time_labels(df):
    if "date" in df.columns:
        return df["date"].astype(str).to_numpy()
    start = df["start_time"]
    if pd.api.types.is_integer_dtype(start) and len(start):
        first = int(start.min())
        unit = (
            "ns"
            if first > 10**17
            else (
                "us"
                if first > 10**14
                else "ms" if first > 10**11 else "s" if first > 10**8 else None
            )
        )
        if unit:
            return (
                pd.to_datetime(start, unit=unit, utc=True)
                .dt.strftime("%Y-%m-%d %H:%M:%S")
                .to_numpy()
            )
    return None


def make_calendar_groups(df, group_by="date"):
    """Return one group label per flow: calendar date or ISO week (``2021-W41``)."""
    labels = None
    if "date" in df.columns:
        labels = df["date"].astype(str).to_numpy()
    else:
        start = df["start_time"]
        if pd.api.types.is_integer_dtype(start) and len(start):
            first = int(start.min())
            unit = (
                "ns"
                if first > 10**17
                else (
                    "us"
                    if first > 10**14
                    else "ms" if first > 10**11 else "s" if first > 10**8 else None
                )
            )
            if unit:
                labels = (
                    pd.to_datetime(start, unit=unit, utc=True)
                    .dt.strftime("%Y-%m-%d")
                    .to_numpy()
                )
        elif pd.api.types.is_datetime64_any_dtype(start):
            labels = pd.to_datetime(start, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    if labels is None:
        return None
    if group_by == "date":
        return labels
    if group_by != "week":
        raise ValueError(f"unknown calendar group {group_by!r}; use 'date' or 'week'")
    dates = pd.to_datetime(pd.Series(labels), errors="coerce", utc=True)
    iso = dates.dt.isocalendar()
    weeks = (iso["year"].astype("Int64").astype(str) + "-W" + iso["week"].astype("Int64").astype(str).str.zfill(2))
    if weeks.isna().any():
        raise ValueError("cannot derive ISO weeks from the time column")
    return weeks.to_numpy()



def fold_boundary_rows(n, n_folds, time_labels, calendar_groups=None):
    rows = []
    names = ("train", "tune", "calibration", "threshold", "test")
    for fold_id, parts in enumerate(temporal_folds(n, n_folds, calendar_groups)):
        for name, part in zip(names, parts):
            nonempty = part.stop > part.start
            rows.append(
                dict(
                    fold=fold_id + 1,
                    part=name,
                    row_start=part.start,
                    row_stop=part.stop,
                    n=part.stop - part.start,
                    time_first=(
                        str(time_labels[part.start]) if time_labels is not None and nonempty else ""
                    ),
                    time_last=(
                        str(time_labels[part.stop - 1])
                        if time_labels is not None and nonempty
                        else ""
                    ),
                )
            )
    return rows


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- признаки
def window_features(S, D, n_pkts, max_wait_ms):
    """Признаки по первым n_pkts пакетам, пришедшим не позднее max_wait_ms от начала потока.
    Возвращает матрицу признаков и момент решения (мс) для каждого потока."""
    n, K = S.shape
    k = min(n_pkts, K)
    S, D = S[:, :k].copy(), D[:, :k].copy()
    t = np.cumsum(D, axis=1)
    present = S != 0
    if max_wait_ms is not None:
        present &= t <= max_wait_ms
    # пакеты после первого отсутствующего не учитываются
    present = np.cumprod(present, axis=1).astype(bool)
    S = np.where(present, S, 0.0)
    D = np.where(present, D, 0.0)
    cnt = present.sum(1)
    up = (S > 0).sum(1)
    down = (S < 0).sum(1)
    a = np.abs(S)
    bytes_up = np.where(S > 0, a, 0).sum(1)
    bytes_down = np.where(S < 0, a, 0).sum(1)
    safe = np.maximum(cnt, 1)
    mean_sz = a.sum(1) / safe
    max_sz = a.max(1)
    std_sz = np.sqrt(np.maximum((a**2).sum(1) / safe - mean_sz**2, 0))
    mean_iat = D.sum(1) / safe
    std_iat = np.sqrt(np.maximum((D**2).sum(1) / safe - mean_iat**2, 0))
    t_dec = np.where(present, np.cumsum(D, axis=1), 0).max(1)  # время последнего учтённого пакета
    raw = S[:, : min(10, k)]
    X = np.column_stack(
        [
            cnt,
            up,
            down,
            bytes_up,
            bytes_down,
            mean_sz,
            max_sz,
            std_sz,
            mean_iat,
            std_iat,
            t_dec,
            up / safe,
            raw,
        ]
    )
    return X, t_dec, cnt


# ----------------------------------------------------------------------------- метрики
def confusion(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def metrics(y, pred):
    tp, fp, fn, tn = confusion(y, pred)
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return dict(
        TP=tp, FP=fp, FN=fn, TN=tn, accuracy=acc, precision=prec, recall=rec, f1=f1, fpr=fpr
    )


def cost(y, pred, c_fp, c_fn, rho_avg=0.0):
    tp, fp, fn, _ = confusion(y, pred)
    return c_fp * fp + c_fn * fn + c_fn * rho_avg * tp


def cost_realized(y, pred, c_fp, c_fn, rho_flow_part):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    blocked_target = (pred == 1) & (y == 1)
    return float(c_fp * fp + c_fn * fn + c_fn * np.asarray(rho_flow_part)[blocked_target].sum())


def fit_length_rho_model(X_fit, observed_fit, total_fit, y_fit, X_test, observed_test, seed):
    target = np.log1p(np.maximum(np.asarray(total_fit, dtype=float), 0.0))
    valid = np.isfinite(target) & np.isfinite(observed_fit)
    if not valid.any():
        return None, 0.0, np.zeros(len(X_test), dtype=float)
    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, random_state=seed)
    with threadpool_limits(limits=1):
        model.fit(X_fit[valid], target[valid])
        fit_length = np.expm1(model.predict(X_fit))
        test_length = np.expm1(model.predict(X_test))
    fit_length = np.maximum(fit_length, np.asarray(observed_fit, dtype=float))
    test_length = np.maximum(test_length, np.asarray(observed_test, dtype=float))
    rho_fit = np.clip(
        np.divide(observed_fit, fit_length, out=np.zeros(len(fit_length)), where=fit_length > 0),
        0.0,
        1.0,
    )
    positive = rho_fit[np.asarray(y_fit, dtype=int) == 1]
    rho_avg = float(positive.mean()) if len(positive) else 0.0
    rho_test = np.clip(
        np.divide(
            observed_test, test_length, out=np.zeros(len(test_length)), where=test_length > 0
        ),
        0.0,
        1.0,
    )
    return model, rho_avg, rho_test


def best_threshold(p, y, c_fp, c_fn, rho_avg=0.0):
    tau_theory = c_fp / (c_fp + c_fn * (1 - rho_avg))
    grid = np.unique(np.r_[np.quantile(p, np.linspace(0, 1, 401)), 0.5, tau_theory])
    costs = [cost(y, (p >= g).astype(int), c_fp, c_fn, rho_avg) for g in grid]
    return float(grid[int(np.argmin(costs))])


def bootstrap_gain(y, pred, c_fp, c_fn, rho_avg=0.0, n_bootstrap=500, seed=SEED):
    """Paired test-set bootstrap for cost savings versus pass-all."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    pass_cost = c_fn * y
    block_cost = (
        c_fp * ((pred == 1) & (y == 0))
        + c_fn * ((pred == 0) & (y == 1))
        + c_fn * rho_avg * ((pred == 1) & (y == 1))
    )
    gains = pass_cost - block_cost
    baseline_cost = float(pass_cost.sum())
    observed_gain = float(gains.sum())
    observed_relative = observed_gain / baseline_cost if baseline_cost else float("nan")

    if n_bootstrap <= 0 or len(y) == 0:
        return dict(
            gain_tau_star_vs_pass_all=observed_gain,
            gain_tau_star_ci_low=float("nan"),
            gain_tau_star_ci_high=float("nan"),
            gain_tau_star_relative=observed_relative,
            gain_tau_star_relative_ci_low=float("nan"),
            gain_tau_star_relative_ci_high=float("nan"),
        )

    rng = np.random.default_rng(seed)
    bootstrap_gains = np.empty(n_bootstrap)
    bootstrap_relative = np.full(n_bootstrap, np.nan)
    batch_size = min(50, n_bootstrap)
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        indices = rng.integers(0, len(y), size=(stop - start, len(y)))
        sampled_gain = gains[indices].sum(axis=1)
        sampled_baseline = pass_cost[indices].sum(axis=1)
        bootstrap_gains[start:stop] = sampled_gain
        np.divide(
            sampled_gain,
            sampled_baseline,
            out=bootstrap_relative[start:stop],
            where=sampled_baseline > 0,
        )

    gain_low, gain_high = np.percentile(bootstrap_gains, [2.5, 97.5])
    relative_low, relative_high = np.nanpercentile(bootstrap_relative, [2.5, 97.5])
    return dict(
        gain_tau_star_vs_pass_all=observed_gain,
        gain_tau_star_ci_low=float(gain_low),
        gain_tau_star_ci_high=float(gain_high),
        gain_tau_star_relative=observed_relative,
        gain_tau_star_relative_ci_low=float(relative_low),
        gain_tau_star_relative_ci_high=float(relative_high),
    )


# ----------------------------------------------------------------------------- модели
def models(seed=SEED, n_jobs=-1):
    return {
        "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=n_jobs, random_state=seed),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, gamma="scale")),
        "k-NN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "Градиентный бустинг": HistGradientBoostingClassifier(random_state=seed),
        "Нейронная сеть (MLP)": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=seed
            ),
        ),
        "Логистическая регрессия": make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=500)
        ),
        "Дерево решений": DecisionTreeClassifier(
            max_depth=20, min_samples_leaf=5, random_state=seed
        ),
    }


def model_candidates(seed=SEED, n_jobs=-1):
    return {
        "Random Forest": [
            RandomForestClassifier(n_estimators=300, n_jobs=n_jobs, random_state=seed),
            RandomForestClassifier(
                n_estimators=300, max_depth=20, min_samples_leaf=5, n_jobs=n_jobs, random_state=seed
            ),
        ],
        "SVM (RBF)": [
            make_pipeline(StandardScaler(), SVC(kernel="rbf", C=c, gamma="scale"))
            for c in (1.0, 3.0)
        ],
        "k-NN": [
            make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)) for k in (15, 31)
        ],
        "Градиентный бустинг": [
            HistGradientBoostingClassifier(
                max_iter=iterations, max_leaf_nodes=leaves, random_state=seed
            )
            for iterations, leaves in ((100, 15), (150, 31))
        ],
        "Нейронная сеть (MLP)": [
            make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=layers, max_iter=250, early_stopping=True, random_state=seed
                ),
            )
            for layers in ((64,), (64, 32))
        ],
        "Логистическая регрессия": [
            make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500))
            for c in (0.1, 1.0, 10.0)
        ],
        "Дерево решений": [
            DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=seed)
            for depth, leaf in ((10, 5), (None, 10))
        ],
    }


def temporal_folds(n, n_folds, calendar_groups=None):
    """Expanding walk-forward folds, optionally keeping whole calendar groups together."""
    initial_train_tenths = 10 - (n_folds + 3)
    if initial_train_tenths <= 0:
        raise ValueError("слишком много временных фолдов для размера выборки")
    cut_tenths = sorted(
        {initial_train_tenths + fold + offset for fold in range(n_folds) for offset in range(4)}
        | {10}
    )
    cut_positions = {0: 0, 10: n}
    if calendar_groups is not None:
        groups = np.asarray(calendar_groups)
        if len(groups) != n:
            raise ValueError("calendar_groups must have the same length as the input data")
        if n and np.any(groups[1:] < groups[:-1]):
            raise ValueError("calendar_groups must be sorted in the same order as the input data")
        group_boundaries = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, n]
        internal_cuts = [tenth for tenth in cut_tenths if tenth < 10]
        group_count = len(group_boundaries) - 1
        if group_count < len(internal_cuts) + 1:
            raise ValueError(
                "not enough calendar groups for nonempty train/tune/calibration/threshold/test parts"
            )
        previous_group_index = 0
        for cut_index, tenth in enumerate(internal_cuts):
            remaining_cuts = len(internal_cuts) - cut_index - 1
            max_group_index = group_count - remaining_cuts
            candidates = np.arange(previous_group_index + 1, max_group_index + 1)
            candidate_positions = group_boundaries[candidates]
            target_position = n * tenth / 10
            selected = int(np.argmin(np.abs(candidate_positions - target_position)))
            previous_group_index = int(candidates[selected])
            cut_positions[tenth] = int(candidate_positions[selected])
        cut_positions[10] = n
    else:
        cut_positions.update({tenth: n * tenth // 10 for tenth in cut_tenths})

    folds = []
    for fold in range(n_folds):
        train_end = cut_positions[initial_train_tenths + fold]
        tune_end = cut_positions[initial_train_tenths + fold + 1]
        calibration_end = cut_positions[initial_train_tenths + fold + 2]
        threshold_end = cut_positions[initial_train_tenths + fold + 3]
        test_end = cut_positions[initial_train_tenths + fold + 4]
        folds.append(
            (
                slice(0, train_end),
                slice(train_end, tune_end),
                slice(tune_end, calibration_end),
                slice(calibration_end, threshold_end),
                slice(threshold_end, test_end),
            )
        )
    return folds


def expected_action_costs(p, rho_avg, c_fp, c_fn, observation_cost_legit, observation_cost_target):
    p = np.asarray(p, dtype=float)
    return np.column_stack(
        (
            c_fn * p,
            c_fp * (1 - p) + c_fn * rho_avg * p,
            observation_cost_legit * (1 - p) + observation_cost_target * p,
        )
    )


def expected_cost_actions(
    y, actions, rho_avg, c_fp, c_fn, observation_cost_legit, observation_cost_target
):
    y = np.asarray(y, dtype=int)
    actions = np.asarray(actions, dtype=int)
    losses = np.zeros(len(y), dtype=float)
    allow = actions == 0
    block = actions == 1
    abstain = actions == 2
    losses[allow & (y == 1)] = c_fn
    losses[block & (y == 0)] = c_fp
    losses[block & (y == 1)] = c_fn * rho_avg
    losses[abstain & (y == 0)] = observation_cost_legit
    losses[abstain & (y == 1)] = observation_cost_target
    return float(losses.sum())


def expected_calibration_error(y, p, n_bins=10):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.minimum(np.digitize(p, edges[1:-1], right=False), n_bins - 1)
    ece = 0.0
    for bin_index in range(n_bins):
        mask = bins == bin_index
        if mask.any():
            ece += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def select_candidate(name, X_train, y_train, X_tune, y_tune, seed=SEED, n_jobs=-1):
    candidates = model_candidates(seed, n_jobs)[name]
    best_candidate = None
    best_score = float("-inf")
    for candidate in candidates:
        candidate.fit(X_train, y_train)
        score = average_precision_score(y_tune, raw_score(candidate, X_tune))
        if score > best_score:
            best_candidate = candidate
            best_score = float(score)
    return clone(best_candidate), best_score


def sample_loss(y, pred, c_fp, c_fn, rho_avg=0.0):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    return (
        c_fp * ((pred == 1) & (y == 0))
        + c_fn * ((pred == 0) & (y == 1))
        + c_fn * rho_avg * ((pred == 1) & (y == 1))
    ).astype(float)


def bootstrap_cost_difference(
    y, pred_left, pred_right, c_fp, c_fn, rho_avg=0.0, n_bootstrap=500, seed=SEED
):
    left_loss = sample_loss(y, pred_left, c_fp, c_fn, rho_avg)
    right_loss = sample_loss(y, pred_right, c_fp, c_fn, rho_avg)
    differences = left_loss - right_loss
    observed = float(differences.sum())
    if n_bootstrap <= 0 or len(differences) == 0:
        return observed, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot = np.empty(n_bootstrap)
    for start in range(0, n_bootstrap, 50):
        stop = min(start + 50, n_bootstrap)
        indices = rng.integers(0, len(differences), size=(stop - start, len(differences)))
        boot[start:stop] = differences[indices].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return observed, float(low), float(high)


def pooled_bootstrap(losses, n_bootstrap=500, seed=SEED):
    """Paired bootstrap over pooled test-flow losses with fixed models and thresholds."""
    base = np.asarray(losses["pass_all"], dtype=float)
    base_sum = float(base.sum())
    n = len(base)
    nan = float("nan")
    out = {"pass_cost": base_sum, "n_test_total": n}
    for key in ("theory", "ref", "star"):
        values = np.asarray(losses[key], dtype=float)
        if len(values) != n:
            raise ValueError("All pooled loss arrays must have the same length")
        out[f"gain_{key}"] = 1 - float(values.sum()) / base_sum if base_sum else nan
    theory = np.asarray(losses["theory"], dtype=float)
    reference = np.asarray(losses["ref"], dtype=float)
    out["gain_correction"] = (
        (float(reference.sum()) - float(theory.sum())) / base_sum if base_sum else nan
    )
    names = ("gain_theory", "gain_ref", "gain_star", "gain_correction")
    if n_bootstrap <= 0 or n == 0 or base_sum == 0:
        for name in names:
            out[f"{name}_ci_low"] = out[f"{name}_ci_high"] = nan
        return out

    rng = np.random.default_rng(seed)
    bootstrap = {name: np.full(n_bootstrap, np.nan) for name in names}
    for start in range(0, n_bootstrap, 50):
        stop = min(start + 50, n_bootstrap)
        indices = rng.integers(0, n, size=(stop - start, n))
        sums = {
            key: np.asarray(value, dtype=float)[indices].sum(axis=1)
            for key, value in losses.items()
        }
        valid = sums["pass_all"] > 0
        for key in ("theory", "ref", "star"):
            part = np.full(stop - start, np.nan)
            part[valid] = 1 - sums[key][valid] / sums["pass_all"][valid]
            bootstrap[f"gain_{key}"][start:stop] = part
        correction = np.full(stop - start, np.nan)
        correction[valid] = (sums["ref"][valid] - sums["theory"][valid]) / sums["pass_all"][valid]
        bootstrap["gain_correction"][start:stop] = correction
    for name in names:
        values = bootstrap[name]
        if np.isfinite(values).any():
            low, high = np.nanpercentile(values, [2.5, 97.5])
        else:
            low = high = nan
        out[f"{name}_ci_low"] = float(low)
        out[f"{name}_ci_high"] = float(high)
    return out


def raw_score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def single_flow_latency_ms(model, X, n=200):
    idx = np.linspace(0, len(X) - 1, min(n, len(X))).astype(int)
    ts = []
    params = model.get_params(deep=True)
    parallel_params = {
        name: value
        for name, value in params.items()
        if name.split("__")[-1] == "n_jobs" and value != 1
    }
    try:
        if parallel_params:
            model.set_params(**{name: 1 for name in parallel_params})
        with threadpool_limits(limits=1):
            for i in idx:
                t = time.perf_counter()
                raw_score(model, X[i : i + 1])
                ts.append((time.perf_counter() - t) * 1e3)
    finally:
        if parallel_params:
            model.set_params(**parallel_params)
    return float(np.median(ts)), float(np.percentile(ts, 99))


def reliability_rows(y, p, context, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.minimum(np.digitize(p, edges[1:-1], right=False), n_bins - 1)
    rows = []
    for bin_index in range(n_bins):
        mask = bins == bin_index
        if mask.any():
            rows.append(
                dict(
                    **context,
                    bin=bin_index,
                    bin_low=float(edges[bin_index]),
                    bin_high=float(edges[bin_index + 1]),
                    count=int(mask.sum()),
                    mean_probability=float(np.mean(p[mask])),
                    observed_positive_rate=float(np.mean(y[mask])),
                )
            )
    return rows


def run_metadata_baselines(
    S,
    D,
    y,
    total_packets,
    sni,
    dst_asn,
    n_pkts,
    max_wait,
    args,
    positive_labels,
    positive_category,
    seed=SEED,
    max_train=None,
    calendar_groups=None,
):
    max_train = args.max_train if max_train is None else max_train
    _, _, packet_count = window_features(S, D, n_pkts, max_wait)
    if total_packets is not None:
        packet_count = np.minimum(packet_count, total_packets)
    folds = temporal_folds(len(y), args.folds, calendar_groups)
    rows = []
    metadata_features = {"SNI-only": sni, "ASN-only": dst_asn}
    for model_name, values in metadata_features.items():
        if values is None:
            rows.append(
                dict(
                    model=model_name,
                    available=False,
                    reason="metadata field not present in dataset",
                    n_pkts=n_pkts,
                    max_wait_ms=max_wait,
                    positive_labels=",".join(positive_labels),
                    positive_category=positive_category,
                )
            )
            continue
        X = np.asarray(values, dtype=object).reshape(-1, 1)
        for fold_id, (
            train_slice,
            tune_slice,
            calibration_slice,
            threshold_slice,
            test_slice,
        ) in enumerate(folds):
            train_indices = np.arange(train_slice.start, train_slice.stop)
            tune_indices = np.arange(tune_slice.start, tune_slice.stop)
            candidate_indices = train_indices
            if len(candidate_indices) > max_train:
                selected = np.random.default_rng(seed + fold_id).choice(
                    len(candidate_indices), max_train, replace=False
                )
                candidate_indices = candidate_indices[selected]
            best_c = None
            best_score = float("-inf")
            for c_value in (0.1, 1.0, 10.0):
                candidate = make_pipeline(
                    OneHotEncoder(handle_unknown="ignore", min_frequency=5),
                    LogisticRegression(C=c_value, max_iter=500),
                )
                candidate.fit(X[candidate_indices], y[candidate_indices])
                score = average_precision_score(y[tune_slice], raw_score(candidate, X[tune_slice]))
                if score > best_score:
                    best_c, best_score = c_value, float(score)

            fit_indices = np.r_[train_indices, tune_indices]
            if len(fit_indices) > max_train:
                selected = np.random.default_rng(seed + 100 + fold_id).choice(
                    len(fit_indices), max_train, replace=False
                )
                fit_indices = fit_indices[selected]
            model = make_pipeline(
                OneHotEncoder(handle_unknown="ignore", min_frequency=5),
                LogisticRegression(C=best_c, max_iter=500),
            ).fit(X[fit_indices], y[fit_indices])
            calibrator = IsotonicRegression(out_of_bounds="clip").fit(
                raw_score(model, X[calibration_slice]), y[calibration_slice]
            )
            p_threshold = calibrator.predict(raw_score(model, X[threshold_slice]))
            p_test = calibrator.predict(raw_score(model, X[test_slice]))
            y_test = y[test_slice]
            rho_avg = 0.0
            if total_packets is not None:
                rho_values = np.divide(
                    packet_count[fit_indices],
                    total_packets[fit_indices],
                    out=np.zeros(len(fit_indices), dtype=float),
                    where=total_packets[fit_indices] > 0,
                )
                positive_rho = rho_values[y[fit_indices] == 1]
                rho_avg = float(positive_rho.mean()) if len(positive_rho) else 0.0
            tau_star = best_threshold(
                p_threshold, y[threshold_slice], args.c_fp, args.c_fn, rho_avg
            )
            pred = (p_test >= tau_star).astype(int)
            rows.append(
                dict(
                    model=model_name,
                    available=True,
                    fold=fold_id + 1,
                    metadata_availability="offline oracle; timing not verified for early proxy use",
                    n_pkts=n_pkts,
                    max_wait_ms=max_wait,
                    positive_labels=",".join(positive_labels),
                    positive_category=positive_category,
                    selected_C=best_c,
                    selected_tune_pr_auc=best_score,
                    rho_avg=rho_avg,
                    rho_available=bool(
                        total_packets is not None and np.any(total_packets[fit_indices] > 0)
                    ),
                    n_train=len(fit_indices),
                    n_tune=len(tune_indices),
                    n_calibration=calibration_slice.stop - calibration_slice.start,
                    n_threshold=threshold_slice.stop - threshold_slice.start,
                    n_test=len(y_test),
                    pos_test=int(y_test.sum()),
                    tau_star=tau_star,
                    pr_auc=float(average_precision_score(y_test, p_test)),
                    brier=float(brier_score_loss(y_test, p_test)),
                    ece=expected_calibration_error(y_test, p_test),
                    **metrics(y_test, pred),
                    cost_pass_all=args.c_fn * int(y_test.sum()),
                    cost_tau_star=cost(y_test, pred, args.c_fp, args.c_fn, rho_avg),
                    **bootstrap_gain(
                        y_test, pred, args.c_fp, args.c_fn, rho_avg, args.bootstrap, seed + fold_id
                    ),
                    seed=seed,
                    max_train=max_train,
                )
            )
    return rows


def run_window(
    S,
    D,
    labels,
    total_packets,
    n_pkts,
    max_wait,
    args,
    positive_labels,
    positive_category,
    only=None,
    seed=SEED,
    max_train=None,
    n_jobs=-1,
    calendar_groups=None,
):
    max_train = args.max_train if max_train is None else max_train
    X, t_dec, packet_count = window_features(S, D, n_pkts, max_wait)
    y = np.isin(labels, positive_labels).astype(int)
    n = len(y)
    folds = temporal_folds(n, args.folds, calendar_groups)
    rows, curves, sensitivity, reliability, pairwise = [], [], [], [], []
    rho_rows, grid_rows, pooled_store = [], [], {}
    rho_flow = (
        np.clip(
            np.divide(
                packet_count, total_packets, out=np.zeros(n, dtype=float), where=total_packets > 0
            ),
            0.0,
            1.0,
        )
        if total_packets is not None
        else None
    )
    tau_reference = args.c_fp / (args.c_fp + args.c_fn)
    for fold_id, (
        train_slice,
        tune_slice,
        calibration_slice,
        threshold_slice,
        test_slice,
    ) in enumerate(folds):
        train_indices = np.arange(train_slice.start, train_slice.stop)
        tune_indices = np.arange(tune_slice.start, tune_slice.stop)
        candidate_indices = train_indices
        if len(candidate_indices) > max_train:
            selected = np.random.default_rng(seed + fold_id).choice(
                len(candidate_indices), max_train, replace=False
            )
            candidate_indices = candidate_indices[selected]

        fit_indices = np.r_[train_indices, tune_indices]
        if len(fit_indices) > max_train:
            selected = np.random.default_rng(seed + 100 + fold_id).choice(
                len(fit_indices), max_train, replace=False
            )
            fit_indices = fit_indices[selected]
        y_fit = y[fit_indices]
        if total_packets is None:
            rho_avg = 0.0
            rho_available = False
            positive_rho = np.array([], dtype=float)
        else:
            rho_values = np.divide(
                packet_count[fit_indices],
                total_packets[fit_indices],
                out=np.zeros(len(fit_indices), dtype=float),
                where=total_packets[fit_indices] > 0,
            )
            positive_rho = rho_values[y_fit == 1]
            rho_avg = float(positive_rho.mean()) if len(positive_rho) else 0.0
            rho_available = bool(np.any(total_packets[fit_indices] > 0))

        tau_theory = args.c_fp / (args.c_fp + args.c_fn * (1 - rho_avg))
        if total_packets is not None and np.any(total_packets[fit_indices] > 0):
            _, rho_length_avg, rho_length_test = fit_length_rho_model(
                X[fit_indices],
                packet_count[fit_indices],
                total_packets[fit_indices],
                y_fit,
                X[test_slice],
                packet_count[test_slice],
                seed + fold_id,
            )
        else:
            rho_length_avg = 0.0
            rho_length_test = None
        if rho_length_test is None:
            tau_length_test = np.full(len(y[test_slice]), args.c_fp / (args.c_fp + args.c_fn))
        else:
            tau_length_test = args.c_fp / (args.c_fp + args.c_fn * (1 - rho_length_test))
        tau_length = float(np.mean(tau_length_test))
        model_predictions = {}
        model_losses = {}
        for name in models(seed, n_jobs):
            if only is not None and name not in only:
                continue
            model, tune_pr_auc = select_candidate(
                name,
                X[candidate_indices],
                y[candidate_indices],
                X[tune_slice],
                y[tune_slice],
                seed=seed + fold_id,
                n_jobs=n_jobs,
            )
            model.fit(X[fit_indices], y_fit)

            calibration_scores = raw_score(model, X[calibration_slice])
            calibrator = IsotonicRegression(out_of_bounds="clip").fit(
                calibration_scores, y[calibration_slice]
            )
            p_threshold = calibrator.predict(raw_score(model, X[threshold_slice]))
            p_test = calibrator.predict(raw_score(model, X[test_slice]))
            y_threshold = y[threshold_slice]
            y_test = y[test_slice]
            tau_star = best_threshold(p_threshold, y_threshold, args.c_fp, args.c_fn, rho_avg)
            pred_05 = (p_test >= 0.5).astype(int)
            pred_theory = (p_test >= tau_theory).astype(int)
            pred_ref = (p_test >= tau_reference).astype(int)
            pred_length = (p_test >= tau_length_test).astype(int)
            pred_tau_star = (p_test >= tau_star).astype(int)
            action_costs = expected_action_costs(
                p_test,
                rho_avg,
                args.c_fp,
                args.c_fn,
                args.observation_cost_legit * args.c_fn,
                args.observation_cost_target * args.c_fn,
            )
            actions = np.argmin(action_costs, axis=1)
            wait_values = t_dec[test_slice]
            context = dict(
                fold=fold_id + 1,
                model=name,
                n_pkts=n_pkts,
                seed=seed,
                max_train=max_train,
                positive_labels=",".join(positive_labels),
                positive_category=positive_category,
            )
            row = dict(
                **context,
                max_wait_ms=max_wait,
                n_total=n,
                n_train_available=len(train_indices),
                n_train=len(fit_indices),
                n_tune=len(tune_indices),
                n_calibration=threshold_slice.start - calibration_slice.start,
                n_threshold=threshold_slice.stop - threshold_slice.start,
                n_test=len(y_test),
                pos_train=int(y_fit.sum()),
                pos_tune=int(y[tune_slice].sum()),
                pos_calibration=int(y[calibration_slice].sum()),
                pos_threshold=int(y_threshold.sum()),
                pos_test=int(y_test.sum()),
                selected_tune_pr_auc=tune_pr_auc,
                rho_avg=rho_avg,
                rho_available=rho_available,
                wait_median_ms=float(np.median(wait_values)),
                wait_p95_ms=float(np.percentile(wait_values, 95)),
                pr_auc=float(average_precision_score(y_test, p_test)),
                brier=float(brier_score_loss(y_test, p_test)),
                ece=expected_calibration_error(y_test, p_test),
                **metrics(y_test, pred_05),
                cost_pass_all=args.c_fn * int(y_test.sum()),
                cost_block_argmax=cost(y_test, pred_05, args.c_fp, args.c_fn, rho_avg),
                cost_block_theory=cost(y_test, pred_theory, args.c_fp, args.c_fn, rho_avg),
                cost_block_ref=cost(y_test, pred_ref, args.c_fp, args.c_fn, rho_avg),
                tau_ref=tau_reference,
                tau_theory=tau_theory,
                tau_star=tau_star,
                rho_avg_length_model=rho_length_avg,
                tau_length_model=tau_length,
                rho_length_model_available=rho_length_test is not None,
                cost_block_tau_star=cost(y_test, pred_tau_star, args.c_fp, args.c_fn, rho_avg),
                **bootstrap_gain(
                    y_test,
                    pred_tau_star,
                    args.c_fp,
                    args.c_fn,
                    rho_avg,
                    args.bootstrap,
                    seed + fold_id,
                ),
                cost_three_action=expected_cost_actions(
                    y_test,
                    actions,
                    rho_avg,
                    args.c_fp,
                    args.c_fn,
                    args.observation_cost_legit * args.c_fn,
                    args.observation_cost_target * args.c_fn,
                ),
                abstain_share=float(np.mean(actions == 2)),
                blocked_share_tau_star=float(pred_tau_star.mean()),
            )
            lat_med, lat_p99 = single_flow_latency_ms(model, X[test_slice])
            row.update(latency_median_ms=lat_med, latency_p99_ms=lat_p99)
            theory_gain = bootstrap_gain(
                y_test, pred_theory, args.c_fp, args.c_fn, rho_avg, args.bootstrap, seed + fold_id
            )
            row.update(
                {key.replace("tau_star", "theory"): value for key, value in theory_gain.items()}
            )
            difference, difference_low, difference_high = bootstrap_cost_difference(
                y_test,
                pred_theory,
                pred_ref,
                args.c_fp,
                args.c_fn,
                rho_avg,
                args.bootstrap,
                seed + fold_id,
            )
            row.update(
                diff_theory_minus_ref=difference,
                diff_theory_minus_ref_ci_low=difference_low,
                diff_theory_minus_ref_ci_high=difference_high,
            )
            wait_sum = float(wait_values.sum())
            delay_total = args.delay_cost_per_ms * args.c_fn * wait_sum
            row.update(
                wait_sum_ms=wait_sum,
                delay_cost_total=delay_total,
                cost_block_theory_with_delay=row["cost_block_theory"] + delay_total,
                breakeven_delay_cost_per_ms=(
                    (row["cost_pass_all"] - row["cost_block_theory"]) / (args.c_fn * wait_sum)
                    if wait_sum > 0
                    else float("nan")
                ),
            )
            if rho_flow is not None:
                rho_test = rho_flow[test_slice]
                row.update(
                    cost_block_theory_realized=cost_realized(
                        y_test, pred_theory, args.c_fp, args.c_fn, rho_test
                    ),
                    cost_block_ref_realized=cost_realized(
                        y_test, pred_ref, args.c_fp, args.c_fn, rho_test
                    ),
                    rho_test_mean_positive=(
                        float(rho_test[y_test == 1].mean()) if y_test.sum() else float("nan")
                    ),
                    cost_block_length_model_realized=(
                        cost_realized(y_test, pred_length, args.c_fp, args.c_fn, rho_test)
                        if rho_length_test is not None
                        else float("nan")
                    ),
                    rho_length_model_test_mean_positive=(
                        float(rho_length_test[y_test == 1].mean())
                        if rho_length_test is not None and y_test.sum()
                        else float("nan")
                    ),
                )
                variants = {
                    "none (rho=0)": 0.0,
                    "mean": rho_avg,
                    "median": float(np.median(positive_rho)) if len(positive_rho) else 0.0,
                    "q25": float(np.quantile(positive_rho, 0.25)) if len(positive_rho) else 0.0,
                    "q75": float(np.quantile(positive_rho, 0.75)) if len(positive_rho) else 0.0,
                    "mean-0.2": max(rho_avg - 0.2, 0.0),
                    "mean-0.1": max(rho_avg - 0.1, 0.0),
                    "mean+0.1": min(rho_avg + 0.1, 0.99),
                    "mean+0.2": min(rho_avg + 0.2, 0.99),
                }
                for variant, rho_value in variants.items():
                    variant_tau = args.c_fp / (args.c_fp + args.c_fn * (1 - rho_value))
                    variant_prediction = (p_test >= variant_tau).astype(int)
                    rho_rows.append(
                        dict(
                            **context,
                            rho_variant=variant,
                            rho_value=rho_value,
                            tau=variant_tau,
                            cost_pass_all=row["cost_pass_all"],
                            cost_realized=cost_realized(
                                y_test, variant_prediction, args.c_fp, args.c_fn, rho_test
                            ),
                            blocked_share=float(variant_prediction.mean()),
                        )
                    )
                if rho_length_test is not None:
                    rho_rows.append(
                        dict(
                            **context,
                            rho_variant="predicted_length_model",
                            rho_value=rho_length_avg,
                            tau=tau_length,
                            cost_pass_all=row["cost_pass_all"],
                            cost_realized=cost_realized(
                                y_test, pred_length, args.c_fp, args.c_fn, rho_test
                            ),
                            blocked_share=float(pred_length.mean()),
                        )
                    )

            if getattr(args, "save_probabilities", True) and n_pkts == args.main_window:
                save_probabilities(
                    args.out,
                    positive_labels[0],
                    seed,
                    max_train,
                    n_pkts,
                    fold_id + 1,
                    name,
                    np.arange(test_slice.start, test_slice.stop),
                    y_test,
                    p_test,
                    p_threshold,
                    y_threshold,
                    tau_star,
                    tau_theory,
                    tau_reference,
                    rho_flow[test_slice] if rho_flow is not None else None,
                    {
                        "positive_labels": positive_labels[0],
                        "fold": fold_id + 1,
                        "model": name,
                        "n_pkts": n_pkts,
                        "seed": seed,
                        "max_train": max_train,
                    },
                )
            store = pooled_store.setdefault(
                name, {key: [] for key in ("pass_all", "theory", "ref", "star")}
            )
            store["pass_all"].append(args.c_fn * y_test.astype(float))
            store["theory"].append(sample_loss(y_test, pred_theory, args.c_fp, args.c_fn, rho_avg))
            store["ref"].append(sample_loss(y_test, pred_ref, args.c_fp, args.c_fn, rho_avg))
            store["star"].append(sample_loss(y_test, pred_tau_star, args.c_fp, args.c_fn, rho_avg))
            rows.append(row)
            model_predictions[name] = pred_tau_star
            model_losses[name] = sample_loss(y_test, pred_tau_star, args.c_fp, args.c_fn, rho_avg)
            reliability.extend(reliability_rows(y_test, p_test, context))

            for obs_legit in args.obs_legit_grid:
                for obs_target in args.obs_target_grid:
                    grid_actions = np.argmin(
                        expected_action_costs(
                            p_test,
                            rho_avg,
                            args.c_fp,
                            args.c_fn,
                            obs_legit * args.c_fn,
                            obs_target * args.c_fn,
                        ),
                        axis=1,
                    )
                    grid_rows.append(
                        dict(
                            **context,
                            obs_cost_legit=obs_legit,
                            obs_cost_target=obs_target,
                            cost_three_action=expected_cost_actions(
                                y_test,
                                grid_actions,
                                rho_avg,
                                args.c_fp,
                                args.c_fn,
                                obs_legit * args.c_fn,
                                obs_target * args.c_fn,
                            ),
                            cost_pass_all=row["cost_pass_all"],
                            cost_block_theory=row["cost_block_theory"],
                            cost_best_two_action=min(
                                row["cost_pass_all"], row["cost_block_theory"]
                            ),
                            abstain_share=float(np.mean(grid_actions == 2)),
                        )
                    )

            thresholds = np.unique(
                np.r_[np.linspace(0, 1, 201), 0.5, tau_reference, tau_theory, tau_star]
            )
            for threshold in thresholds:
                markers = []
                if np.isclose(threshold, 0.5):
                    markers.append("tau_0.5")
                elif np.isclose(threshold, tau_reference):
                    markers.append("tau_0.952")
                elif np.isclose(threshold, tau_theory):
                    markers.append("tau_theory")
                if np.isclose(threshold, tau_theory) and "tau_theory" not in markers:
                    markers.append("tau_theory")
                if np.isclose(threshold, tau_star):
                    markers.append("tau_star")
                curves.append(
                    dict(
                        **context,
                        threshold=float(threshold),
                        threshold_marker="|".join(markers),
                        test_cost=cost(
                            y_test, (p_test >= threshold).astype(int), args.c_fp, args.c_fn, rho_avg
                        ),
                    )
                )

            for ratio in args.cost_ratios:
                c_fp_ratio = ratio * args.c_fn
                ratio_theory = c_fp_ratio / (c_fp_ratio + args.c_fn * (1 - rho_avg))
                ratio_tau_star = best_threshold(
                    p_threshold, y_threshold, c_fp_ratio, args.c_fn, rho_avg
                )
                ratio_prediction = (p_test >= ratio_tau_star).astype(int)
                ratio_result = bootstrap_gain(
                    y_test,
                    ratio_prediction,
                    c_fp_ratio,
                    args.c_fn,
                    rho_avg,
                    args.bootstrap,
                    seed + fold_id,
                )
                sensitivity.append(
                    dict(
                        **context,
                        cost_ratio_fp_fn=ratio,
                        tau_theory=ratio_theory,
                        tau_star=ratio_tau_star,
                        cost_pass_all=args.c_fn * int(y_test.sum()),
                        cost_tau_star=cost(
                            y_test, ratio_prediction, c_fp_ratio, args.c_fn, rho_avg
                        ),
                        **ratio_result,
                    )
                )

        names = list(model_predictions)
        for left_index, left_name in enumerate(names):
            for right_name in names[left_index + 1 :]:
                difference, low, high = bootstrap_cost_difference(
                    y[test_slice],
                    model_predictions[left_name],
                    model_predictions[right_name],
                    args.c_fp,
                    args.c_fn,
                    rho_avg,
                    args.bootstrap,
                    seed + fold_id,
                )
                pairwise.append(
                    dict(
                        fold=fold_id + 1,
                        n_pkts=n_pkts,
                        seed=seed,
                        max_train=max_train,
                        positive_labels=",".join(positive_labels),
                        model_a=left_name,
                        model_b=right_name,
                        cost_difference_a_minus_b=difference,
                        ci_low=low,
                        ci_high=high,
                    )
                )
    pooled_rows = []
    for name, store in pooled_store.items():
        losses = {key: np.concatenate(parts) for key, parts in store.items()}
        pooled_rows.append(
            dict(
                model=name,
                n_pkts=n_pkts,
                seed=seed,
                max_train=max_train,
                positive_labels=",".join(positive_labels),
                positive_category=positive_category,
                **pooled_bootstrap(losses, args.bootstrap, seed),
            )
        )
    return rows, curves, sensitivity, reliability, pairwise, pooled_rows, rho_rows, grid_rows


def probability_path(output_dir, positive_target, seed, max_train, window, fold_id, model_name):
    """Stable file name for per-flow test probabilities of one (task, fold, model)."""
    key = "|".join(
        [
            str(positive_target),
            f"seed{seed}",
            f"train{max_train}",
            f"N{window}",
            f"fold{fold_id}",
            model_name,
        ]
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return os.path.join(output_dir, "probabilities", f"{digest}.parquet")


def save_probabilities(
    output_dir,
    positive_target,
    seed,
    max_train,
    window,
    fold_id,
    model_name,
    test_rows,
    y_test,
    p_test,
    p_threshold,
    y_threshold,
    tau_star,
    tau_theory,
    tau_reference,
    rho_test,
    extra,
):
    """Persist per-flow scores so every table and interval can be rebuilt from one run."""
    path = probability_path(output_dir, positive_target, seed, max_train, window, fold_id, model_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame = pd.DataFrame(
        {
            "test_row": np.asarray(test_rows, dtype=np.int64),
            "y": np.asarray(y_test, dtype=np.int8),
            "p": np.asarray(p_test, dtype=np.float32),
            "rho_realized": (
                np.asarray(rho_test, dtype=np.float32)
                if rho_test is not None
                else np.full(len(test_rows), np.nan, dtype=np.float32)
            ),
        }
    )
    for column, value in extra.items():
        frame[column] = value
    frame["tau_star"] = float(tau_star)
    frame["tau_theory"] = float(tau_theory)
    frame["tau_reference"] = float(tau_reference)
    temporary = path + f".{os.getpid()}.{threading.get_ident()}.tmp"
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, path)
    threshold_frame = pd.DataFrame(
        {
            "y": np.asarray(y_threshold, dtype=np.int8),
            "p": np.asarray(p_threshold, dtype=np.float32),
        }
    )
    threshold_path = path.replace(".parquet", "_threshold.parquet")
    threshold_frame.to_parquet(threshold_path, index=False, compression="zstd")


def write_plots(curves, sensitivity, reliability, output_dir, main_window):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main_curves = curves[curves.n_pkts == main_window]
    figure, axis = plt.subplots(figsize=(8, 5))
    for name, group in main_curves.groupby("model"):
        summary = group.groupby("threshold")["test_cost"].mean()
        axis.plot(summary.index, summary.values, label=name)
    if not main_curves.empty:
        axis.axvline(0.5, color="black", linestyle="--", linewidth=1, label="tau=0.5")

        def marked_rows(marker):
            return main_curves.loc[
                main_curves.threshold_marker.str.split("|", regex=False).map(
                    lambda markers: marker in markers
                )
            ]

        reference = marked_rows("tau_0.952")["threshold"]
        if not reference.empty:
            axis.axvline(
                reference.mean(),
                color="tab:red",
                linestyle="-.",
                linewidth=1.5,
                label="tau=20/21 (rho=0)",
            )
        theoretical = marked_rows("tau_theory")["threshold"]
        selected = marked_rows("tau_star")["threshold"]
        if not theoretical.empty:
            axis.axvline(
                theoretical.mean(),
                color="tab:orange",
                linestyle=":",
                linewidth=1.5,
                label="theoretical tau",
            )
        if not selected.empty:
            axis.axvline(
                selected.mean(),
                color="tab:green",
                linestyle="-.",
                linewidth=1.5,
                label="validation tau*",
            )
    axis.set(
        xlabel="Blocking threshold",
        ylabel="Test-set cost",
        title=f"Cost vs threshold, N={main_window}",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "threshold_cost_curve.png"), dpi=160)
    plt.close(figure)

    main_sensitivity = sensitivity[sensitivity.n_pkts == main_window]
    figure, axis = plt.subplots(figsize=(8, 5))
    for name, group in main_sensitivity.groupby("model"):
        summary = (
            group.groupby("cost_ratio_fp_fn")
            .agg(
                gain=("gain_tau_star_relative", "mean"),
                low=("gain_tau_star_relative_ci_low", "mean"),
                high=("gain_tau_star_relative_ci_high", "mean"),
            )
            .sort_index()
        )
        axis.plot(summary.index, summary.gain, marker="o", label=name)
        axis.fill_between(summary.index, summary.low, summary.high, alpha=0.12)
    axis.axhline(0, color="black", linestyle="--", linewidth=1)
    axis.set(
        xlabel="False-block / false-pass cost ratio",
        ylabel="Relative cost saving vs pass-all",
        title=f"Cost sensitivity, N={main_window}",
    )
    axis.set_xscale("log")
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "cost_ratio_sensitivity.png"), dpi=160)
    plt.close(figure)

    main_reliability = reliability[reliability.n_pkts == main_window]
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    for name, group in main_reliability.groupby("model"):
        summary = group.groupby("bin").apply(
            lambda part: pd.Series(
                {
                    "mean_probability": np.average(part["mean_probability"], weights=part["count"]),
                    "observed_rate": np.average(
                        part["observed_positive_rate"], weights=part["count"]
                    ),
                    "count": part["count"].sum(),
                }
            ),
            include_groups=False,
        )
        summary = summary[summary["count"] > 0]
        axis.plot(summary.mean_probability, summary.observed_rate, marker="o", label=name)
    axis.set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive rate",
        title=f"Reliability diagram, N={main_window}",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "reliability_diagram.png"), dpi=160)
    plt.close(figure)


def run_checkpointed_window(
    S,
    D,
    labels,
    total_packets,
    sni,
    dst_asn,
    service_categories,
    args,
    positive_target,
    category,
    seed,
    max_train,
    window,
    only,
    n_jobs,
    calendar_groups,
):
    task_config = {
        "checkpoint_schema": 5,
        "split_strategy": "calendar groups" if calendar_groups is not None else "row order",
        "calendar_group": getattr(args, "calendar_group", "date"),
        "positive": positive_target,
        "positive_category": category,
        "seed": seed,
        "max_train": max_train,
        "window": window,
        "max_wait_ms": args.max_wait_ms,
        "folds": args.folds,
        "c_fp": args.c_fp,
        "c_fn": args.c_fn,
        "bootstrap": args.bootstrap,
        "cost_ratios": args.cost_ratios,
        "observation_cost_legit": args.observation_cost_legit,
        "observation_cost_target": args.observation_cost_target,
        "obs_legit_grid": args.obs_legit_grid,
        "obs_target_grid": args.obs_target_grid,
        "delay_cost_per_ms": args.delay_cost_per_ms,
        "selected_models": sorted(only) if only is not None else sorted(models()),
        "software": {
            "python": sys.version.split()[0],
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit-learn": version("scikit-learn"),
        },
        "data": (
            {"path": os.path.abspath(args.data), "sha256": args.input_sha256}
            if not args.synthetic
            else "synthetic-v1"
        ),
    }
    signature = json.dumps(task_config, sort_keys=True, ensure_ascii=False)
    checkpoint_key = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:20]
    checkpoint_dir = os.path.join(args.out, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"{checkpoint_key}.joblib")
    if args.resume and os.path.isfile(checkpoint_path):
        saved = joblib_load(checkpoint_path)
        if saved.get("signature") == signature:
            missing = missing_probability_files(
                args, positive_target, seed, max_train, window, only
            )
            if missing:
                print(
                    f"[rerun] {positive_target} seed={seed} train={max_train} N={window}: "
                    f"{len(missing)} probability files missing",
                    flush=True,
                )
            else:
                print(
                    f"[resume] {positive_target} seed={seed} train={max_train} N={window}",
                    flush=True,
                )
                return saved["result"]

    started = time.perf_counter()
    print(f"[start] {positive_target} seed={seed} train={max_train} N={window}", flush=True)
    result = run_window(
        S,
        D,
        labels,
        total_packets,
        window,
        args.max_wait_ms,
        args,
        [positive_target],
        category,
        only=only,
        seed=seed,
        max_train=max_train,
        n_jobs=n_jobs,
        calendar_groups=calendar_groups,
    )
    metadata = run_metadata_baselines(
        S,
        D,
        np.isin(labels, [positive_target]).astype(int),
        total_packets,
        sni,
        dst_asn,
        window,
        args.max_wait_ms,
        args,
        [positive_target],
        category,
        seed=seed,
        max_train=max_train,
        calendar_groups=calendar_groups,
    )
    result = (*result, metadata)
    temporary_path = checkpoint_path + f".{os.getpid()}.{threading.get_ident()}.tmp"
    dump({"signature": signature, "result": result}, temporary_path)
    os.replace(temporary_path, checkpoint_path)
    elapsed = time.perf_counter() - started
    print(
        f"[done] {positive_target} seed={seed} train={max_train} N={window} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return result


def missing_probability_files(args, positive_target, seed, max_train, window, only):
    """Return test/threshold parquet files missing for a completed task."""
    if not getattr(args, "save_probabilities", True):
        return []
    if only is None:
        model_names = list(models(seed).keys())
    else:
        model_names = sorted(only)
    missing = []
    for fold_id in range(1, args.folds + 1):
        for model_name in model_names:
            path = probability_path(
                args.out,
                positive_target,
                seed,
                max_train,
                window,
                fold_id,
                model_name,
            )
            threshold_path = path.replace(".parquet", "_threshold.parquet")
            if not os.path.isfile(path) or not os.path.isfile(threshold_path):
                missing.append(path)
    return missing


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data")
    ap.add_argument("--positive", help="метки положительного класса через запятую")
    ap.add_argument(
        "--positive-category",
        default="",
        help="категория положительного класса по servicemap, например Search",
    )
    ap.add_argument(
        "--positive-sweep",
        default="",
        help="список положительных сервисов для отдельных one-vs-rest экспериментов",
    )
    ap.add_argument("--windows", default="5,10,20,30", help="число пакетов в окне решения")
    ap.add_argument("--main-window", type=int, default=10, help="окно для основной таблицы моделей")
    ap.add_argument(
        "--max-wait-ms", type=float, default=None, help="T: предельное ожидание до решения, мс"
    )
    ap.add_argument("--c-fp", type=float, default=20.0)
    ap.add_argument("--c-fn", type=float, default=1.0)
    ap.add_argument("--max-train", type=int, default=30000)
    ap.add_argument(
        "--train-sizes",
        default="",
        help="training-size list, e.g. 5000,10000,20000; same temporal test slices",
    )
    ap.add_argument(
        "--aux-train-sizes",
        default="",
        help=(
            "training sizes for the non-main windows; defaults to --train-sizes. "
            "The learning curve only needs the main window, so listing one size here "
            "keeps the grid small without changing any test slice"
        ),
    )
    ap.add_argument(
        "--full-models-size",
        type=int,
        default=20000,
        help=(
            "training size at which every model from --models is fitted; at other sizes "
            "only --curve-models are used, so the seven-model comparison stays affordable"
        ),
    )
    ap.add_argument(
        "--curve-models",
        default="rf,gb",
        help="model aliases used at training sizes other than --full-models-size",
    )
    ap.add_argument("--seeds", default="42", help="comma-separated model/subsample seeds")
    ap.add_argument(
        "--models", default="", help="comma-separated model aliases: rf,gb,svm,knn,mlp,lr,dt"
    )
    ap.add_argument(
        "--jobs", type=int, default=1, help="parallel seed tasks; RF uses one thread when jobs > 1"
    )
    ap.add_argument("--resume", action="store_true", help="reuse completed per-task checkpoints")
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--cost-ratios", default="5,10,20,50,100")
    ap.add_argument(
        "--observation-cost-legit",
        type=float,
        default=0.2,
        help="стоимость воздержания для легитимного потока в долях c_fn",
    )
    ap.add_argument(
        "--observation-cost-target",
        type=float,
        default=0.4,
        help="стоимость воздержания для целевого потока в долях c_fn",
    )
    ap.add_argument("--obs-legit-grid", default="0.05,0.1,0.2,0.5")
    ap.add_argument("--obs-target-grid", default="0.2,0.4,0.6,0.8")
    ap.add_argument("--delay-cost-per-ms", type=float, default=0.0)
    ap.add_argument(
        "--save-probabilities",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="сохранять покадровые вероятности тестовых потоков основного окна",
    )
    ap.add_argument(
        "--calendar-group",
        choices=("date", "week"),
        default="date",
        help="held-out unit for calendar grouping: whole day or whole ISO week",
    )
    ap.add_argument("--out", default="results")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    if not a.synthetic and not (a.data and (a.positive or a.positive_sweep)):
        ap.error("нужны --data и --positive/--positive-sweep (или --synthetic для проверки кода)")
    if not a.synthetic and not os.path.isfile(a.data):
        ap.error(f"файл данных не найден: {a.data!r}; укажите существующий путь через --data")
    if a.bootstrap < 0 or a.folds < 1:
        ap.error("--bootstrap должен быть неотрицательным, --folds — положительным")
    a.cost_ratios = [float(value) for value in a.cost_ratios.split(",") if value.strip()]
    a.obs_legit_grid = [float(value) for value in a.obs_legit_grid.split(",") if value.strip()]
    a.obs_target_grid = [float(value) for value in a.obs_target_grid.split(",") if value.strip()]
    a.train_sizes_explicit = bool(a.train_sizes.strip())
    try:
        a.seeds = list(dict.fromkeys(int(value) for value in a.seeds.split(",") if value.strip()))
        a.train_sizes = list(
            dict.fromkeys(int(value) for value in a.train_sizes.split(",") if value.strip())
        ) or [a.max_train]
        a.aux_train_sizes = list(
            dict.fromkeys(int(value) for value in a.aux_train_sizes.split(",") if value.strip())
        ) or list(a.train_sizes)
        if a.models.strip():
            a.selected_models = {
                MODEL_ALIASES[value.strip().lower()]
                for value in a.models.split(",")
                if value.strip()
            }
        else:
            a.selected_models = None
        a.curve_models = {
            MODEL_ALIASES[value.strip().lower()]
            for value in a.curve_models.split(",")
            if value.strip()
        }
    except (ValueError, KeyError) as error:
        ap.error(f"invalid --seeds/--train-sizes/--models value: {error}")
    if not a.seeds or any(size < 1 for size in a.train_sizes) or a.jobs < 1 or a.max_train < 1:
        ap.error("--seeds must be nonempty; train sizes and --jobs must be positive")
    os.makedirs(a.out, exist_ok=True)
    (
        S,
        D,
        labels,
        total_packets,
        sni,
        dst_asn,
        service_categories,
        group_fields,
        time_labels,
        calendar_groups,
    ) = load(a)
    a.input_sha256 = sha256_file(a.data) if not a.synthetic else None
    wins = list(dict.fromkeys(int(value) for value in a.windows.split(",")))
    if a.synthetic:
        positive_targets = ["target"]
    elif a.positive_sweep:
        positive_targets = [value.strip() for value in a.positive_sweep.split(",") if value.strip()]
    else:
        positive_targets = [value.strip() for value in a.positive.split(",") if value.strip()]

    for positive_target in positive_targets:
        if positive_target not in set(labels):
            ap.error(f"positive label {positive_target!r} отсутствует в данных")
        target_mask = labels == positive_target
        target_categories = (
            sorted(set(service_categories[target_mask]) - {""})
            if service_categories is not None
            else []
        )
        category = a.positive_category or (",".join(target_categories) if target_categories else "")
        output_dir = a.out if len(positive_targets) == 1 else os.path.join(a.out, positive_target)
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n=== Positive: {positive_target}; category: {category or 'unspecified'} ===")
        print(f"Flows: {len(labels)}, positive: {int(target_mask.sum())}", file=sys.stderr)

        all_rows, curve_rows, sensitivity_rows, reliability_records, pairwise_rows = (
            [],
            [],
            [],
            [],
            [],
        )
        pooled_rows, rho_rows, grid_rows, metadata_rows = [], [], [], []
        tasks = []
        ensembles = {"Градиентный бустинг", "Random Forest"}
        for seed in a.seeds:
            for window in wins:
                train_sizes = a.train_sizes if window == a.main_window else a.aux_train_sizes
                for max_train in train_sizes:
                    only = (
                        a.selected_models
                        if window == a.main_window
                        else (
                            ensembles
                            if a.selected_models is None
                            else ensembles & a.selected_models
                        )
                    )
                    if (
                        a.train_sizes_explicit
                        and window == a.main_window
                        and max_train != a.full_models_size
                    ):
                        base = set(models(seed)) if only is None else set(only)
                        only = base & a.curve_models
                    if max_train > 30_000:
                        requested = set(models(seed)) if only is None else set(only)
                        excluded = requested & {"SVM (RBF)", "k-NN"}
                        if excluded:
                            print(
                                f"[skip] {', '.join(sorted(excluded))}: max_train={max_train} exceeds 30000",
                                file=sys.stderr,
                                flush=True,
                            )
                            only = requested - excluded
                    tasks.append((seed, max_train, window, only))

        n_jobs = 1 if a.jobs > 1 else -1
        task_args = [
            (
                S,
                D,
                labels,
                total_packets,
                sni,
                dst_asn,
                service_categories,
                a,
                positive_target,
                category,
                seed,
                max_train,
                window,
                only,
                n_jobs,
                calendar_groups,
            )
            for seed, max_train, window, only in tasks
        ]
        if a.jobs == 1:
            task_results = [run_checkpointed_window(*task) for task in task_args]
        else:
            with threadpool_limits(limits=1):
                task_results = Parallel(n_jobs=a.jobs, prefer="threads")(
                    delayed(run_checkpointed_window)(*task) for task in task_args
                )
        for result in task_results:
            all_rows.extend(result[0])
            curve_rows.extend(result[1])
            sensitivity_rows.extend(result[2])
            reliability_records.extend(result[3])
            pairwise_rows.extend(result[4])
            pooled_rows.extend(result[5])
            rho_rows.extend(result[6])
            grid_rows.extend(result[7])
            metadata_rows.extend(result[8])

        df = pd.DataFrame(all_rows)
        curves = pd.DataFrame(curve_rows)
        sensitivity = pd.DataFrame(sensitivity_rows)
        reliability = pd.DataFrame(reliability_records)
        pairwise = pd.DataFrame(pairwise_rows)
        pooled = pd.DataFrame(pooled_rows)
        rho_sensitivity = pd.DataFrame(rho_rows)
        three_action_grid = pd.DataFrame(grid_rows)
        metadata_baselines = pd.DataFrame(metadata_rows)
        group_audit_rows = group_overlap_rows(group_fields, len(labels), a.folds, calendar_groups)
        pd.DataFrame(fold_boundary_rows(len(labels), a.folds, time_labels, calendar_groups)).to_csv(
            os.path.join(output_dir, "fold_boundaries.csv"), index=False
        )
        pd.DataFrame(group_audit_rows).to_csv(
            os.path.join(output_dir, "group_overlap_audit.csv"), index=False
        )
        df.to_csv(os.path.join(output_dir, "all_results.csv"), index=False)
        curves.to_csv(os.path.join(output_dir, "threshold_cost_curve.csv"), index=False)
        sensitivity.to_csv(os.path.join(output_dir, "cost_sensitivity.csv"), index=False)
        reliability.to_csv(os.path.join(output_dir, "reliability_bins.csv"), index=False)
        pairwise.to_csv(os.path.join(output_dir, "paired_model_cost_differences.csv"), index=False)
        metadata_baselines.to_csv(os.path.join(output_dir, "metadata_baselines.csv"), index=False)
        pooled.to_csv(os.path.join(output_dir, "pooled_results.csv"), index=False)
        rho_sensitivity.to_csv(os.path.join(output_dir, "rho_sensitivity.csv"), index=False)
        three_action_grid.to_csv(os.path.join(output_dir, "three_action_grid.csv"), index=False)

        main_tbl = df[df.n_pkts == a.main_window].copy()
        main_tbl.to_csv(os.path.join(output_dir, "table_models.csv"), index=False)
        summary = df.groupby(["max_train", "seed", "n_pkts", "model"], as_index=False).agg(
            folds=("fold", "nunique"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            ece_mean=("ece", "mean"),
            brier_mean=("brier", "mean"),
            cost_pass_all=("cost_pass_all", "sum"),
            cost_tau_star=("cost_block_tau_star", "sum"),
            latency_median_ms=("latency_median_ms", "mean"),
            latency_p99_ms=("latency_p99_ms", "mean"),
        )
        summary["gain_relative"] = (summary["cost_pass_all"] - summary["cost_tau_star"]) / summary[
            "cost_pass_all"
        ].replace(0, np.nan)
        summary.to_csv(os.path.join(output_dir, "table_windows.csv"), index=False)
        write_plots(curves, sensitivity, reliability, output_dir, a.main_window)

        with open(
            os.path.join(output_dir, "run_config.json"), "w", encoding="utf-8"
        ) as config_file:
            run_config = vars(a).copy()
            run_config.pop("selected_models", None)
            run_config.pop("curve_models", None)
            run_config["selected_model_names"] = (
                sorted(a.selected_models) if a.selected_models is not None else None
            )
            run_config["curve_model_names"] = sorted(a.curve_models)
            run_config["positive"] = positive_target
            run_config["positive_category"] = category
            run_config["calendar_split"] = calendar_groups is not None
            run_config["n_calendar_groups"] = (
                int(len(np.unique(calendar_groups))) if calendar_groups is not None else None
            )
            run_config["runtime_environment"] = dict(
                platform=platform.platform(),
                processor=platform.processor() or "unknown",
                logical_cpu_count=os.cpu_count(),
                python=sys.version.split()[0],
            )
            json.dump(run_config, config_file, ensure_ascii=False, indent=2)
        packages = {}
        for package in (
            "numpy",
            "pandas",
            "scikit-learn",
            "joblib",
            "pyarrow",
            "matplotlib",
            "requests",
            "threadpoolctl",
            "cesnet-datazoo",
        ):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
        manifest = {
            "synthetic": bool(a.synthetic),
            "synthetic_warning": (
                "TEST DATA ONLY; never use these results in the article" if a.synthetic else None
            ),
            "dataset": (
                os.path.abspath(a.data) if not a.synthetic else "built-in synthetic generator"
            ),
            "input_sha256": a.input_sha256,
            "positive_label": positive_target,
            "seeds": a.seeds,
            "train_sizes": a.train_sizes,
            "windows": wins,
            "folds": a.folds,
            "calendar_split": calendar_groups is not None,
            "n_calendar_groups": (
                int(len(np.unique(calendar_groups))) if calendar_groups is not None else None
            ),
            "packages": packages,
            "runtime": run_config["runtime_environment"],
            "group_fields_available": sorted(group_fields),
            "group_overlap_audit": (
                "see group_overlap_audit.csv"
                if group_fields
                else "not available: input export has no recognized client/ASN/domain grouping fields"
            ),
            "independent_flows": "not established by temporal split; group overlap is diagnostic only",
        }
        with open(
            os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8"
        ) as manifest_file:
            json.dump(manifest, manifest_file, ensure_ascii=False, indent=2)
        print(
            main_tbl[
                [
                    "fold",
                    "model",
                    "f1",
                    "pr_auc",
                    "brier",
                    "ece",
                    "rho_avg",
                    "cost_pass_all",
                    "cost_block_tau_star",
                    "gain_tau_star_relative_ci_low",
                    "gain_tau_star_relative_ci_high",
                    "abstain_share",
                    "latency_median_ms",
                    "latency_p99_ms",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
