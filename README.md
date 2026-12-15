# Своя планировка - ML System Design

**[Открыть сервис на svoya-planirovka.ru](https://svoya-planirovka.ru/)** · [Посмотреть 3D-квартиру без регистрации](https://svoya-planirovka.ru/example)

Загрузите план от застройщика, чтобы увидеть квартиру в 3D. Расстановку мебели можно менять текстом, например "Поставь кровать у окна". В готовом примере можно сравнить квартиру до и после правок.

Здесь собраны код и результаты экспериментов для курса ML System Design в ИТМО.

[Дизайн-документ](docs/ml_system_design_doc.md) · [Анализ данных](notebooks/eda.ipynb) · [Локальный запуск](#инференс-дз-4) · [Нагрузочные тесты](#нагрузочные-тесты)

## Распознавание плана (ДЗ 3)

В [ноутбуке](notebooks/model.ipynb) сравнили базовый алгоритм и модель Raster2Seq на чертежах ПИК. Результаты можно посмотреть без запуска. Данные и веса хранятся вне репозитория.

<details><summary>Как обучали модель</summary>

1. Подготовили [группы планировок](train/layouts.py), [зеркальные копии](train/mirror.py) и [выборки](train/make_coco.py).
2. Настроили [окружение](train/setup_env.sbatch) и [собрали операции CUDA](train/build_ops_cluster.sbatch) на кластере.
3. [Обучили модель](train/train.sbatch), [сравнили эпохи](train/val_all.sbatch) и [выбрали лучшую](train/val_finalize.sbatch).
4. [Проверили обе версии на тестовой выборке](train/eval_test.sbatch).
</details>

## Инференс (ДЗ 4)

Базовый алгоритм находит комнаты, двери и окна по линиям на плане. Его можно запустить без весов модели и доступа к закрытому проекту.

### Интерфейс Gradio

Понадобятся Linux, `uv` и `libGL`. Откройте два терминала в корне репозитория.

**1. Запустите [распознавание](train/service.py) в первом терминале.**

```bash
PLAN_MODEL=baseline uv run --no-project --python 3.12 \
  --with-requirements train/requirements-inference.txt \
  python -m uvicorn service:create_app --factory --app-dir train --port 18404
```

**2. Запустите [Gradio](train/demo.py) во втором терминале.**

```bash
uv run --no-project --python 3.12 --with gradio==6.33.0 python train/demo.py
```

Откройте [127.0.0.1:7860](http://127.0.0.1:7860), загрузите план ПИК с площадями комнат (PNG, JPEG или WebP до 5 МБ) и нажмите "Распознать". Gradio покажет разметку и объяснит причину отказа, если план не прошёл проверку.

<details><summary>Как проверить API без Gradio</summary>

Сохраните план как `plan.png`. После первого шага выполните эти команды во втором терминале.

```bash
curl -fsS http://127.0.0.1:18404/health
curl -fsS -H 'Content-Type: image/png' --data-binary @plan.png http://127.0.0.1:18404/predict
```

В ответе `rooms`, `doors` и `windows` содержат координаты в пикселях. Если `refused=true`, поле `refusal` объясняет, почему по этому плану нельзя собрать квартиру. Иначе `m_per_px` задаёт масштаб в метрах на пиксель.
</details>
<details><summary>Как подключить обученную модель Raster2Seq</summary>

Остановите базовый сервис. В окружении ДЗ 3 (Python 3.12, PyTorch 2.6) укажите пути к [Raster2Seq](https://github.com/Cornell-VAILab/Raster2Seq/tree/a6c4e27a68d11d7a459f6e4a2601fd887227dd1a) с [патчем](train/raster2seq.patch) и весам модели ПИК.

```bash
uv pip install --python "$(command -v python)" -r train/requirements-inference.txt
export RASTER2SEQ_ROOT="$PWD/runs/raster2seq"
export PLAN_WEIGHTS="$PWD/runs/pik_split_cc5k/pik_split_cc5k/checkpoint0058.pth"
PLAN_MODEL=raster2seq python -m uvicorn service:create_app --factory --app-dir train --host 127.0.0.1 --port 18404 --limit-concurrency 9
```
</details>
<details><summary>Как собрать 3D-квартиру и менять мебель на закрытом стенде</summary>

Нужны Raster2Seq, модули основного проекта, каталог мебели, OpenCode, PyVista и VTK. Оставьте сервис распознавания включённым. В окружении стенда замените второй шаг этими командами.

```bash
uv pip install gradio==6.33.0 trimesh==4.12.2
python train/demo.py --agent
```

Загрузите план, выберите готовую команду и нажмите "Применить". Эти команды бесплатны. Для свободного ввода нужен [шлюз стенда](#нагрузочный-тест-агента) с ключом OpenRouter. С флагом `--budget-usd 3` лимит платных запросов составит $3 на весь процесс Gradio. Модель получает текст и данные сцены.
</details>

## Нагрузочные тесты

[Архитектура и графики](docs/ml_system_design_doc.md#4-внедрение) · [Распознавание, CSV](docs/load.csv) · [Правки, CSV](docs/agent.csv)

### Нагрузочный тест распознавания

Raster2Seq обрабатывала около 29 запросов в минуту при 1, 2 и 4 клиентах. В каждой серии сервис отклонил 4 из 20 планов по результатам проверки геометрии.

<details><summary>Как повторить замер распознавания</summary>

Запустите Raster2Seq и передайте [скрипту](train/load_test.py) каталог с 818 планами из ДЗ 3. Скрипт выберет один PNG для прогрева и ещё 20 для всех трёх серий.

```bash
python3.12 train/load_test.py runs/data/coco/val > runs/load.csv
```
</details>

### Нагрузочный тест агента

Провели две серии по 8 правок, сначала с двумя клиентами, затем с одним. Все 16 правок прошли проверку. Каждый раз агент ставил кровать или шкаф у стены в одной и той же пустой квартире. Самая долгая правка заняла 39,1 с.

<details><summary>Как пересчитать результаты по CSV без платных запросов</summary>

```bash
uv run --no-project --with pandas python - <<'PY'
import pandas as pd

for n, rows in pd.read_csv("docs/agent.csv").groupby("clients"):
    rate = 60 * rows.passed.sum() / rows.elapsed_s.max()
    print(f"Клиентов {n}, прошли проверку {rows.passed.sum()} из {len(rows)}")
    print(f"Медиана {rows.seconds.median():.2f} с, максимум {rows.seconds.max()} с, {rate:.2f} правки/мин")
    print(f"Вызовов {rows.calls.sum()}, стоимость ${rows.usd.sum():.4f}")
PY
```
</details>
<details><summary>Как повторить платный тест на закрытом стенде</summary>

[Скрипт](train/agent_load.py) использует OpenCode, шаблоны и каталог мебели. Укажите путь к основному проекту (`PROJECT`, версия `8fc8b380f`), каталогу с `agent_gateway.py` (`STAND`) и интерпретатору макета (`PLAN3D_MOCK_PYTHON`). Шлюзу нужны `OPENROUTER_API_KEY` и `HTTPS_PROXY`. Лимит расходов на тест составляет $2,75.

```bash
mkdir -p runs
export PYTHONPATH="$STAND:$PROJECT/worker:$PROJECT/worker/tests:$PROJECT/pipeline"
export NO_PROXY=127.0.0.1,localhost
python train/agent_load.py --budget-usd 2.75 > runs/agent.csv
```
</details>
