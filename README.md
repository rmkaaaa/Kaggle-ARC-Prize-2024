# ARC Prize · public grids

[Data / Данные](https://github.com/fchollet/ARC-AGI/tree/v1.0.2)

Which grid rules transfer to new puzzles? / Какие правила работают на новых задачах?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · Exact match 13 / 400

Each rule must reproduce every demonstration. The solver tries geometry, connected components, masks, panel overlays and compositions, then infers a color map. It keeps the first two distinct candidates and falls back to the input and a blank grid. The log tracks cumulative solved training tasks, including rules that added zero. Fixed rules solved 30 of 400 training tasks. Palette inference raised that to 34.

Evaluation answers are removed before prediction. Every query in a task must match exactly. Both one and two attempts solved 13 of 400 public tasks (3.25%). The solver misses most puzzles and does not search arbitrary programs. These are public ARC-AGI v1.0.2 results, independent of the hidden Kaggle set.

Правило должно точно воспроизвести все демонстрации. Решатель перебирает геометрию, связные области, маски, наложения и композиции, затем подбирает замену цветов. Оставляет первые два разных варианта, при нехватке использует исходную сетку и пустое поле. В журнале указано накопленное число решённых обучающих задач. Базовые правила решили 30 из 400, с подбором цветов получилось 34.

Перед прогнозом эталоны удаляются. Для зачёта нужны точные ответы на все запросы задачи. Одна и две попытки дали одинаковые 13 из 400 на открытой проверке (3,25%). Большинство задач остаётся нерешённым. Закрытый набор Kaggle не использовался.

Use the archive's data/training and data/evaluation folders. / Сохраните структуру data/training и data/evaluation из архива.


## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
