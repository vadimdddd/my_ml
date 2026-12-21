# HistGradientBoosting

Метод `hist_gradient_boosting` из папки `my_tabular`. Карточка нужна агенту, чтобы предложить метод и объяснить выбор.

## Паспорт

| Поле | Значение |
|---|---|
| Библиотека | scikit-learn |
| Лицензия | BSD-3-Clause |
| Вход | table |
| Выход | class_or_number |
| Нужна разметка | да |
| Минимум объектов | 100 |
| Интерпретируемость | medium |
| Задачи | tabular_classification, tabular_regression |

## Когда брать

Бустинг без внешних пакетов, есть пропуски, таблица средняя или большая.

## Почему этот метод

Гистограммный бустинг sklearn сам держит NaN и обычно сильнее леса.

## Когда не брать

Много категорий высокой кардинальности: CatBoost удобнее.

## Данные

Числовая таблица. Категории кодировать или перейти на CatBoost/LightGBM.

## Как делить выборку

Стратифицированный hold-out или CV. Если в строках есть время, дели только по времени.

## Гиперпараметры для старта

Начни с глубины 4-8, learning_rate 0.05-0.1, class_weight при дисбалансе.

## Метрики

roc_auc, pr_auc, mae

## Ловушки

- Переобучение при большой глубине и малом learning_rate без early stopping.

## Чем заменить

- `lightgbm`: Нужна скорость на очень больших таблицах.

## Когда классики мало

Сырые неструктурированные входы.

## Вопросы к постановке

- Можно ли остаться только на sklearn?

## Запуск

Демо на встроенных данных:

```bash
python scripts/run_method.py --method hist_gradient_boosting
```

Свои данные:

```bash
python scripts/run_method.py --method hist_gradient_boosting --csv data/sample_table.csv --target target
```

Демо пишет `runs/hist_gradient_boosting/metrics.json`. Это проверка, что метод считается, не оценка качества на вашей задаче.
