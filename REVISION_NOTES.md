# Revision Notes

## Реализовано

- `prepare_cesnet.py`: параметры `--seed` и `--per-date`, дата в экспорте, распределение фактически полученных строк по датам, SHA-256 parquet и версии пакетов в manifest. Поддерживаются размеры XS/S/M/L и объёмы через `--samples`.
- `compare_models.py`: multi-seed и train-size sweep; случайный seed применяется и к моделям, и к подвыборке train. Временные test-части одинаковы для всех train-size.
- `--models`, `--jobs`, `--resume`: выбор моделей, joblib-параллелизм по задачам, атомарные checkpoints с SHA-256 входа и параметрами расчёта. При `--jobs > 1` ограничены потоки threadpool и RF; выше 30k train автоматически исключаются SVM/k-NN.
- Добавлены pooled paired-bootstrap для `tau_theory`, 20/21, `tau_star` и вклада поправки; `fold_boundaries.csv`, `rho_sensitivity.csv`, `three_action_grid.csv`, breakeven delay cost и group-overlap audit.
- Реализован baseline оценки длины потока через `HistGradientBoostingRegressor` на `log1p(total_packets)`. Порог на его rho сравнивается по фактической per-flow rho на test.
- `aggregate_seeds.py` и `make_tables.py` строят сводки по seed и CSV/Markdown/LaTeX плюс PNG/SVG рисунки из сохранённых результатов.
- `run_all.ps1` описывает Windows pipeline: подготовка, trial, основной запуск, агрегация и таблицы. Runtime/dev зависимости закреплены в `requirements.txt` и `requirements-dev.txt`.
- Старые поля `all_results.csv` сохранены. Regression test сравнивает digest прежних стабильных метрик на полном synthetic запуске при seed 42 и legacy параметрах; времена инференса в digest не входят.

## Проверки

Локально проверено на Windows, Python 3.11.9:

```powershell
python -m pytest -q
ruff check compare_models.py prepare_cesnet.py aggregate_seeds.py make_tables.py tests
black --check compare_models.py prepare_cesnet.py aggregate_seeds.py make_tables.py tests
```

В pinned `.venv` зафиксировано `15 passed`; остаются сторонние deprecation warnings Matplotlib/Pyparsing. Отдельно проверены multi-seed/train-size synthetic CLI, одинаковые test counts, параллельный запуск с `--jobs 2`, `--resume`, pooled aggregation и экспорт таблиц/рисунков. Для календарного TLS разбиения дополнительно подтверждено 0 same-day boundaries на обеих задачах.

Эти synthetic данные нужны только для тестирования кода. Их нельзя использовать в статье или выдавать за CESNET измерения.

## Не проверено / ограничения

- Установлен `cesnet-datazoo==0.2.0`; TLS22 XS per-date 200k и полный TLS pipeline рассчитаны после исправления calendar-grouped folds. Основные CSV доступны в `results/run_cesnet-tls22/`, таблицы/рисунки — в `FINAL_GENERATED/`.
- QUIC22-S 1M экспортирован и полностью рассчитан для `google-www`/`google-services`; результаты: `results/run_cesnet-quic22-S-1m/`, таблицы: `FINAL_GENERATED/quic22-S-1m/`.
- QUIC22-M HDF5 (12.66 GB) скачан. Экспорт 2M был прерван во время сжатия DataZoo `train_indices.npz` (`KeyboardInterrupt`); parquet/manifest и M experiment outputs не созданы. Неполный index cache удалён, исходный HDF5 сохранён для повторного экспорта.
- Production proxy load test и реальные error costs не измерялись: в workspace нет proxy/server или production endpoint, а операционные стоимости/логи не предоставлены. Записанная inference latency относится только к одиночным локальным вызовам, не к нагрузке.
- TLS SNI, клиентские идентификаторы и часть ASN-полей могут отсутствовать в конкретном экспорте. Manifest перечисляет обнаруженные поля; отсутствие означает, что соответствующий baseline/групповой контроль недоступен.
- Group overlap между train/test лишь диагностирует повторение идентификаторов. Он не устраняет зависимость внутри групп и не доказывает независимость потоков.
- Инференсная latency не заменяет нагрузочный тест. Цены ошибок, цена ожидания и цены abstain должны быть подтверждены эксплуатационными данными.
- Все статьи/таблицы следует пересобрать только после успешного основного прогона на реальных данных. `manifest.json` идентифицирует вход и версии пакетов; synthetic manifest явно помечен как тестовый.

## Запуск

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Полный pipeline:

```powershell
.\run_all.ps1 -Dataset CESNET-TLS22 -Size XS -Samples 200000 -Seeds 42,43,44 -TrainSizes 5000,10000,20000 -Jobs 1
.\run_all.ps1 -Dataset CESNET-QUIC22 -Size XS -Samples 200000 -Seeds 42,43,44 -TrainSizes 5000,10000,20000 -Jobs 1
```