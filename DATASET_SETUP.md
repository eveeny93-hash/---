# Реальные данные для эксперимента TLS/QUIC

Используется официальный [CESNET DataZoo](https://github.com/CESNET/cesnet-datazoo), который предоставляет CESNET-TLS22 и CESNET-QUIC22 с метками приложений и последовательностями первых 30 пакетов. Набор XS содержит до 10 млн потоков; полный файл QUIC22-XS занимает около 2.53 ГБ. Подготовщик экспортирует только 50 000 потоков по всем доступным датам, чтобы последующий запуск был выполним на обычной рабочей станции.

## Подготовка окружения

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

При первом запуске DataZoo скачивает набор XS и служебную карту классов. Данные сохраняются под `data/`; убедитесь, что на диске достаточно места и загрузка завершилась.

## Экспорт и запуск

```powershell
python prepare_cesnet.py --dataset CESNET-TLS22
python compare_models.py --data data/cesnet-tls22_xs.parquet --positive-sweep google-www,office-365 --windows 5,10,20,30 --max-wait-ms 500 --c-fp 20 --c-fn 1 --max-train 5000 --folds 3 --cost-ratios 5,10,20,50,100 --out results/revision_tls22

python prepare_cesnet.py --dataset CESNET-QUIC22
python compare_models.py --data data/cesnet-quic22_xs.parquet --positive-sweep google-www,google-services --windows 5,10,20,30 --max-wait-ms 500 --c-fp 20 --c-fn 1 --max-train 5000 --folds 3 --cost-ratios 5,10,20,50,100 --out results/revision_quic22
```

`--positive-sweep` запускает отдельную one-vs-rest задачу для каждой указанной метки; все остальные метки становятся отрицательным классом. Для одного целевого класса используйте `--positive`. Скрипт сортирует потоки по `start_time` и выполняет expanding walk-forward оценку. При `--folds 3` каждый фолд содержит последовательные train, tune, calibration, threshold и test части; порог выбирается отдельно от калибровки, а test всегда расположен позже этих частей. Для QUIC используется `TIME_FIRST`; CESNET-TLS22 не содержит этого поля, поэтому экспортёр сохраняет официальный хронологический порядок DataZoo как порядковый `start_time`. Не интерпретируйте этот порядковый номер как секунды или миллисекунды.

Для каждого экспорта создаётся `*_manifest.json` с версией набора, распределением классов, способом упорядочивания, размером выборки и библиографической ссылкой. Сохраните эти файлы вместе с таблицами результатов. Синтетический режим `--synthetic` в статью не включать.

Таблицы результатов содержат `positive_labels` и размеры train/tune/calibration/threshold/test частей. Команды выше ограничивают обучающую выборку 5 000 потоков на фолд для контроля времени выполнения; указывайте этот лимит при интерпретации метрик. `threshold_cost_curve.csv` и `threshold_cost_curve.png` показывают потери по порогу с отметками `0.5`, `20/21 = 0.952`, теоретического порога с `rho`-поправкой и выбранного `tau*`; `cost_sensitivity.csv` сравнивает соотношения цены ложной блокировки и пропуска 5:1, 10:1, 20:1, 50:1 и 100:1. Отчёт включает Brier score, ECE, диаграмму надёжности и парный bootstrap разности потерь между моделями. `metadata_baselines.csv` содержит SNI-only и ASN-only результаты, если соответствующие поля присутствуют в экспорте; для таких offline-признаков своевременная доступность прокси не подтверждена. В имеющемся TLS22 parquet SNI и ASN отсутствуют, поэтому baseline для него будет отмечен как недоступный. Доля `rho_avg` оценивается по положительным потокам обучающей части как отношение числа наблюдённых к моменту решения пакетов к общему числу пакетов. Трёхдействующая политика использует цены воздержания `0.2 * c_fn` для легитимного и `0.4 * c_fn` для целевого потока (их можно задать аргументами). Эксперименты остаются one-vs-rest; отбраковка неизвестных классов/open-set распознавание не проверялись. Файл `run_config.json` сохраняет параметры запуска и версию платформы/процессора/число логических CPU/Python. Для текущих измерений использовались Windows, AMD Ryzen 5 7520U, 4 ядра/8 логических процессоров, 15.3 GiB RAM и Python 3.11.9; инференс измерялся в однопоточном режиме. По умолчанию `--bootstrap 500` считает парный bootstrap 95%-интервал выигрыша политики `tau*` относительно `pass-all`; положительный выигрыш означает снижение стоимости ошибок. Интервал рассчитан по тестовым потокам при фиксированных обученной модели и пороге; он не отражает вариацию повторного обучения. `--bootstrap 0` отключает оценку интервала.

Задержка инференса (`latency_median_ms`, `latency_p99_ms`) измеряется в однопоточном режиме. Параметры параллельного обучения при этом восстанавливаются и не меняются.

### Основной запуск на 100k потоках

Подготовить экспорт через `.venv`:

```powershell
& .\.venv\Scripts\python.exe prepare_cesnet.py --dataset CESNET-TLS22 --samples 100000 --out data/cesnet-tls22_xs_100k.parquet
& .\.venv\Scripts\python.exe prepare_cesnet.py --dataset CESNET-QUIC22 --samples 100000 --out data/cesnet-quic22_xs_100k.parquet
```

Основные сравнения:

```powershell
& .\.venv\Scripts\python.exe compare_models.py --data data/cesnet-tls22_xs_100k.parquet --positive-sweep google-www,office-365 --windows 5,10,20,30 --max-wait-ms 500 --c-fp 20 --c-fn 1 --max-train 20000 --folds 3 --bootstrap 500 --cost-ratios 5,10,20,50,100 --out results/flows100k_tls22

& .\.venv\Scripts\python.exe compare_models.py --data data/cesnet-quic22_xs_100k.parquet --positive-sweep google-www,google-services --windows 5,10,20,30 --max-wait-ms 500 --c-fp 20 --c-fn 1 --max-train 20000 --folds 3 --bootstrap 500 --cost-ratios 5,10,20,50,100 --out results/flows100k_quic22

& .\.venv\Scripts\python.exe prepare_article_results.py
```

`max-train 20000` ограничивает фактическую обучающую выборку до 20 000 потоков в каждом фолде; выборки калибровки, порога и test остаются отдельными временными частями полного набора из 100 000 потоков. Каталог `results/train20k_*` является проверкой на исходном 50 000-потоковом наборе при том же лимите обучения. Для статьи основным считается `results/flows100k_*`, а 50k — независимой проверкой масштаба выборки.

`prepare_article_results.py` выполняет пять seed-повторов Random Forest (42, 43, 44, 45, 46), сохраняет среднее и разброс PR-AUC/Brier и сравнивает пороги `20/21`, `τ(ρ)` и `τ*` для всех четырёх задач на основном 100k наборе.

## Источники и оговорки

- [CESNET DataZoo: репозиторий и API](https://github.com/CESNET/cesnet-datazoo)
- [CESNET-TLS22, статья о наборе данных](https://doi.org/10.1016/j.comnet.2022.109467)
- [CESNET-QUIC22, статья о наборе данных](https://doi.org/10.1016/j.dib.2023.108888)

Экспортёр использует воспроизводимый seed, но DataZoo XS является уменьшенной версией исходных наборов. В статье нужно прямо указать размер XS, число фактически экспортированных потоков и выбранную бинарную постановку `google-www` против остальных классов. Результаты не следует выдавать за оценку полного набора.

## Актуальный pipeline и проверки

Команды этого раздела заменяют старые одиночные запуски выше. Окружение рассчитано на Windows, PowerShell и Python 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check compare_models.py prepare_cesnet.py aggregate_seeds.py make_tables.py tests
black --check compare_models.py prepare_cesnet.py aggregate_seeds.py make_tables.py tests
```

`run_all.ps1` запускает экспорт, небольшой реальный trial, основной прогон, агрегацию seed и генерацию таблиц/рисунков. Для TLS включается `--per-date`; QUIC использует TIME_FIRST:

```powershell
.\run_all.ps1 -Dataset CESNET-TLS22 -Size XS -Samples 200000 -Seeds 42,43,44 -TrainSizes 5000,10000,20000 -Jobs 1
.\run_all.ps1 -Dataset CESNET-QUIC22 -Size XS -Samples 200000 -Seeds 42,43,44 -TrainSizes 5000,10000,20000 -Jobs 1
```

Для экспорта доступны `--size XS|S|M|L`, `--samples`, `--seed` и `--per-date`. Имя выходного файла содержит размер, объём, seed и режим даты. По каждому календарному дню запрашивается отдельная квота; фактически экспортированное число строк и распределение дат фиксируются в manifest. TLS22 XS `--per-date` проверен на локальном DataZoo HDF5: экспортировано 50 000 потоков по 14 датам. S/M и 1–2 млн строк требуют локального диска/RAM; эти режимы не запускались.

`compare_models.py` поддерживает `--seeds`, `--train-sizes`, `--models rf,gb,lr,dt`, `--jobs` и `--resume`. Все объёмы используют одни и те же временные test-части; меняется только случайная подвыборка train. Checkpoint индексируется по задаче, seed, объёму, окну, параметрам анализа и SHA-256 входа. Для `--jobs > 1` worker ограничивает threadpool одним потоком, а Random Forest работает с `n_jobs=1`. SVM/k-NN автоматически исключаются при `max_train > 30000`; при прежнем default 30000 старое поведение сохраняется.

Один task пишет исходную `all_results.csv` с прежними колонками и дополнительно `pooled_results.csv`, `fold_boundaries.csv`, `rho_sensitivity.csv`, `three_action_grid.csv`, `group_overlap_audit.csv`, `manifest.json`. `aggregate_seeds.py` строит среднее и sd pooled-выигрыша по seed. `make_tables.py` формирует аналоги таблиц 2–10 в CSV, Markdown и LaTeX, а пороговые кривые, sensitivity, окна и reliability сохраняет в PNG и SVG.

Проверки, выполненные локально: pytest для метрик/folds/converter/HGB rho/tables/regression; `--per-date` экспорт на настоящем TLS22 XS HDF5 сформировал 200k потоков по 14 датам. При проверке `fold_boundaries.csv` выявлено, что row-based разбиение могло разделять один день между train и tune. Добавлено calendar-grouped walk-forward разбиение; TLS полный pipeline пересчитан с ним для `google-www` и `office-365`, seeds 42/43/44, train-size 5k/10k/20k, windows 5/10/20/30. В обоих `fold_boundaries.csv` нет границ внутри одного календарного дня. Текущие результаты находятся в `results/run_cesnet-tls22/`, таблицы/рисунки — в `FINAL_GENERATED/`.

QUIC22-S 1M также экспортирован и полностью рассчитан для `google-www` и `google-services`: `results/run_cesnet-quic22-S-1m/`; таблицы — `FINAL_GENERATED/quic22-S-1m/`. QUIC22-M HDF5 (12.66 GB) скачан, но экспорт 2M был прерван при записи `train_indices.npz` и не создал parquet/manifest; повреждённый cache index удалён, HDF5 оставлен для повтора. Полный QUIC-M прогон и тест 1–2M на M не выполнены.

Нагрузочный тест proxy и реальные эксплуатационные цены не измерялись: в репозитории нет работающего proxy/server или production endpoint, а цены ложной блокировки/пропуска требуют бизнес-стоимости инцидентов и эксплуатационных логов. `latency_median_ms`/`latency_p99_ms` — только одиночный локальный inference, не нагрузочный результат. В TLS экспорте нет client/ASN/domain полей; manifest/audit это фиксируют, SNI/ASN baselines недоступны. Group overlap, если поля доступны, диагностичен и не доказывает независимость потоков.