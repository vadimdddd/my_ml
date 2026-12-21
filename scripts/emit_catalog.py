"""Emit catalog/methods.json and per-method cards from the tables below.

Why this file exists: one source of method facts for README tables, agent
cards, and check_repo.py. Owned by the my_ml repository.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog" / "methods.json"


def m(**kwargs):
    kwargs.setdefault("questions", [])
    kwargs.setdefault("alternatives", [])
    kwargs.setdefault("pitfalls", [])
    kwargs.setdefault("metrics", [])
    return kwargs


METHODS = [
    m(
        id="logistic_regression",
        family="my_tabular",
        title="Логистическая регрессия",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_classification", "probability", "baseline"],
        input_types=["table"],
        output="class_and_probability",
        needs_labels=True,
        min_samples=50,
        interpretability="high",
        when="Нужен класс или вероятность по таблице, важны коэффициенты и быстрый baseline.",
        why="Линейная граница, калибруемые вероятности, устойчива на малых выборках, легко объяснить бизнесу.",
        not_when="Сильные нелинейности и взаимодействия без ручных признаков. Тогда бустинг.",
        data="Числовые и категориальные столбцы, целевой класс. Пропуски заполнить. Категории кодировать.",
        metrics=["roc_auc", "pr_auc", "logloss", "f1"],
        pitfalls=["Не масштабировать признаки.", "Мультиколлинеарность раздувает коэффициенты.", "Дисбаланс без class_weight."],
        alternatives=[
            {"id": "linear_regression", "why": "Если цель непрерывная, не класс."},
            {"id": "xgboost", "why": "Если линейной границы мало и строк достаточно."},
        ],
        neural_instead="Таблица с сырыми картинками или текстом внутри ячеек: сначала признаки, иначе my_containers.",
        questions=["Цель — класс или число?", "Нужно ли объяснять вклад признаков?"],
    ),
    m(
        id="linear_regression",
        family="my_tabular",
        title="Линейная регрессия",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_regression", "baseline"],
        input_types=["table"],
        output="number",
        needs_labels=True,
        min_samples=30,
        interpretability="high",
        when="Непрерывная цель, почти линейная связь, нужна формула.",
        why="Прозрачные коэффициенты, быстрый расчёт, понятный baseline до бустинга.",
        not_when="Выбросы, нелинейность, много категорий высокой кардинальности без регуляризации.",
        data="Таблица с числовой целью. Проверить линейность хотя бы по графикам остатков.",
        metrics=["mae", "rmse", "r2"],
        pitfalls=["Выбросы тянут прямую.", "Экстраполяция за диапазон обучения.", "Категории без кодирования."],
        alternatives=[
            {"id": "ridge", "why": "Много коррелирующих признаков."},
            {"id": "hist_gradient_boosting", "why": "Нелинейная зависимость."},
        ],
        neural_instead="Прогноз по сырому видео или звуку без табличных признаков.",
        questions=["Цель непрерывная?", "Нужна формула или только точность?"],
    ),
    m(
        id="ridge",
        family="my_tabular",
        title="Ridge-регрессия",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_regression"],
        input_types=["table"],
        output="number",
        needs_labels=True,
        min_samples=30,
        interpretability="high",
        when="Линейная регрессия, признаки коррелируют, все признаки нужно оставить.",
        why="L2 сжимает коэффициенты и стабилизирует оценку при мультиколлинеарности.",
        not_when="Нужен отбор признаков: тогда Lasso или Elastic Net.",
        data="Как у линейной регрессии. Признаки масштабировать.",
        metrics=["mae", "rmse", "r2"],
        pitfalls=["Забыть масштабирование.", "Слишком большой alpha недообучает."],
        alternatives=[{"id": "lasso", "why": "Нужны нулевые коэффициенты и отбор."}],
        neural_instead="Сырые изображения вместо таблицы.",
        questions=["Признаки сильно коррелируют?"],
    ),
    m(
        id="lasso",
        family="my_tabular",
        title="Lasso-регрессия",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_regression", "feature_selection"],
        input_types=["table"],
        output="number",
        needs_labels=True,
        min_samples=40,
        interpretability="high",
        when="Линейная модель и нужно отбросить лишние признаки.",
        why="L1 зануляет слабые коэффициенты и даёт короткий список факторов.",
        not_when="Группа почти одинаковых признаков: Lasso оставит один случайный. Тогда Elastic Net.",
        data="Масштабированная таблица, числовая цель.",
        metrics=["mae", "rmse", "r2"],
        pitfalls=["Случайный выбор внутри коррелирующей группы.", "Нестабильный отбор на малых данных."],
        alternatives=[{"id": "elastic_net", "why": "Коррелирующие признаки нужно сохранить группой."}],
        neural_instead="Нужны нелинейные представления сырого сигнала.",
        questions=["Нужен короткий список признаков?"],
    ),
    m(
        id="elastic_net",
        family="my_tabular",
        title="Elastic Net",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_regression", "feature_selection"],
        input_types=["table"],
        output="number",
        needs_labels=True,
        min_samples=40,
        interpretability="high",
        when="Нужны и сжатие, и отбор, признаки группами коррелируют.",
        why="Смесь L1 и L2 устойчивее чистого Lasso на коррелирующих столбцах.",
        not_when="Связь явно нелинейная.",
        data="Масштабированная таблица.",
        metrics=["mae", "rmse", "r2"],
        pitfalls=["Два гиперпараметра: alpha и l1_ratio.", "Без масштаба штраф врёт."],
        alternatives=[{"id": "ridge", "why": "Отбор не нужен, важна стабильность всех коэффициентов."}],
        neural_instead="Сырые неструктурированные входы.",
        questions=["Признаки идут коррелирующими группами?"],
    ),
    m(
        id="knn",
        family="my_tabular",
        title="k ближайших соседей",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_classification", "tabular_regression"],
        input_types=["table"],
        output="class_or_number",
        needs_labels=True,
        min_samples=40,
        interpretability="medium",
        when="Мало признаков, локальная похожесть важнее глобальной формулы, выборка небольшая.",
        why="Нет обучения весов: ответ по ближайшим объектам. Хорош как локальный baseline.",
        not_when="Много признаков, разный масштаб, нужна скорость на больших таблицах.",
        data="Обязательно масштабировать. Категории кодировать.",
        metrics=["accuracy", "f1", "mae"],
        pitfalls=["Проклятие размерности.", "Медленный поиск без индекса.", "Дисбаланс соседей."],
        alternatives=[{"id": "random_forest", "why": "Больше признаков и нужна устойчивость."}],
        neural_instead="Поиск похожих картинок современным эмбеддингом — my_containers, DINOv2/SigLIP.",
        questions=["Объекты близки в пространстве признаков?"],
    ),
    m(
        id="svm",
        family="my_tabular",
        title="Метод опорных векторов",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_classification", "tabular_regression"],
        input_types=["table"],
        output="class_or_number",
        needs_labels=True,
        min_samples=50,
        interpretability="low",
        when="Средняя выборка, чёткая граница, признаки уже числовые.",
        why="RBF-ядро ловит нелинейность без бустинга. На малых и средних данных часто силён.",
        not_when="Сотни тысяч строк, нужна вероятность без калибровки, категории высокой кардинальности.",
        data="Масштаб обязателен. Для вероятностей включать probability или калибровку.",
        metrics=["roc_auc", "f1", "mae"],
        pitfalls=["Без масштаба ядро ломается.", "Медленно на больших n.", "Слабая интерпретация."],
        alternatives=[{"id": "logistic_regression", "why": "Нужны коэффициенты и скорость."}],
        neural_instead="Картинки и тексты большого объёма.",
        questions=["Выборка меньше десятков тысяч строк?"],
    ),
    m(
        id="naive_bayes",
        family="my_tabular",
        title="Наивный Байес",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_classification", "text_classification", "baseline"],
        input_types=["table", "text_counts"],
        output="class_and_probability",
        needs_labels=True,
        min_samples=30,
        interpretability="medium",
        when="Очень быстрый baseline, счётчики, текст после мешка слов.",
        why="Считается мгновенно, мало данных, вероятности по условной независимости.",
        not_when="Признаки сильно зависят друг от друга и нужна точная граница.",
        data="Для GaussianNB — числовые столбцы. Для текста — счётчики или TF-IDF.",
        metrics=["accuracy", "f1", "logloss"],
        pitfalls=["Нулевые частоты без сглаживания.", "Плохая калибровка вероятностей."],
        alternatives=[{"id": "tfidf_linear", "why": "Текст, нужна более сильная линейная модель."}],
        neural_instead="Сложный смысл текста, сарказм, длинный контекст.",
        questions=["Нужен самый быстрый baseline?"],
    ),
    m(
        id="decision_tree",
        family="my_tabular",
        title="Решающее дерево",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_classification", "tabular_regression", "rules"],
        input_types=["table"],
        output="class_or_number",
        needs_labels=True,
        min_samples=40,
        interpretability="high",
        when="Нужны правила вида если-то, смешанные типы, нелинейные пороги.",
        why="Дерево читается человеком и само находит пороги.",
        not_when="Нужна стабильность: одно дерево легко переобучается. Тогда лес или бустинг.",
        data="Пропуски обработать. Категории можно кодировать или оставить для реализаций с native category.",
        metrics=["f1", "roc_auc", "mae"],
        pitfalls=["Глубокое дерево запоминает шум.", "Нестабильность к малым сдвигам данных."],
        alternatives=[{"id": "random_forest", "why": "Нужна точность, правила можно ослабить."}],
        neural_instead="Сырые пиксели.",
        questions=["Нужно показать правила решения?"],
    ),
    m(
        id="random_forest",
        family="my_tabular",
        title="Случайный лес",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_classification", "tabular_regression"],
        input_types=["table"],
        output="class_or_number",
        needs_labels=True,
        min_samples=80,
        interpretability="medium",
        when="Таблица, нелинейность, мало настройки, нужна устойчивая модель.",
        why="Ансамбль деревьев снижает переобучение одного дерева и почти не требует масштаба.",
        not_when="Нужна максимальная точность на больших таблицах: чаще выигрывает бустинг.",
        data="Таблица. Категории кодировать для sklearn RandomForest.",
        metrics=["roc_auc", "f1", "mae"],
        pitfalls=["Важность признаков смещена к высокой кардинальности.", "Большой лес тяжёлый в проде."],
        alternatives=[{"id": "xgboost", "why": "Нужна более высокая точность и контроль регуляризации."}],
        neural_instead="Сырые изображения.",
        questions=["Можно ли пожертвовать чуть точности ради простоты?"],
    ),
    m(
        id="extra_trees",
        family="my_tabular",
        title="Extremely Randomized Trees",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_classification", "tabular_regression"],
        input_types=["table"],
        output="class_or_number",
        needs_labels=True,
        min_samples=80,
        interpretability="medium",
        when="Как лес, но нужна ещё большая случайность порогов и скорость.",
        why="Случайные пороги часто быстрее леса и иногда лучше обобщают шумные таблицы.",
        not_when="Нужна максимальная точность бустинга.",
        data="Как у случайного леса.",
        metrics=["roc_auc", "f1", "mae"],
        pitfalls=["Слишком случайные пороги на очень малых выборках."],
        alternatives=[{"id": "random_forest", "why": "Нужна более привычная важность и стабильность."}],
        neural_instead="Сырые картинки.",
        questions=["Лес уже пробовали?"],
    ),
    m(
        id="hist_gradient_boosting",
        family="my_tabular",
        title="HistGradientBoosting",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_classification", "tabular_regression"],
        input_types=["table"],
        output="class_or_number",
        needs_labels=True,
        min_samples=100,
        interpretability="medium",
        when="Бустинг без внешних пакетов, есть пропуски, таблица средняя или большая.",
        why="Гистограммный бустинг sklearn сам держит NaN и обычно сильнее леса.",
        not_when="Много категорий высокой кардинальности: CatBoost удобнее.",
        data="Числовая таблица. Категории кодировать или перейти на CatBoost/LightGBM.",
        metrics=["roc_auc", "pr_auc", "mae"],
        pitfalls=["Переобучение при большой глубине и малом learning_rate без early stopping."],
        alternatives=[{"id": "lightgbm", "why": "Нужна скорость на очень больших таблицах."}],
        neural_instead="Сырые неструктурированные входы.",
        questions=["Можно ли остаться только на sklearn?"],
    ),
    m(
        id="xgboost",
        family="my_tabular",
        title="XGBoost",
        license="Apache-2.0",
        library="xgboost",
        tasks=["tabular_classification", "tabular_regression", "ranking"],
        input_types=["table"],
        output="class_probability_or_number",
        needs_labels=True,
        min_samples=150,
        interpretability="medium",
        when="Табличная классификация или регрессия, нужна сильная точность и контроль регуляризации.",
        why="Градиентный бустинг деревьев обычно лучший классический метод на таблицах.",
        not_when="Очень мало строк, нужна полностью прозрачная формула, категории сверхвысокой кардинальности без кодирования.",
        data="Таблица. Категории кодировать. Для дисбаланса задать scale_pos_weight.",
        metrics=["roc_auc", "pr_auc", "mae", "rmse"],
        pitfalls=["Утечка целевой переменной в признаки.", "Случайный split на временных данных.", "Переобучение без early stopping."],
        alternatives=[
            {"id": "lightgbm", "why": "Больше строк и категорий, нужна скорость."},
            {"id": "catboost", "why": "Много сырых категорий."},
            {"id": "logistic_regression", "why": "Нужны коэффициенты и baseline."},
        ],
        neural_instead="Если вход — сырое изображение, звук или свободный текст без ручных признаков.",
        questions=["Данные табличные?", "Есть ли время в строках?", "Какая метрика важнее accuracy?"],
    ),
    m(
        id="lightgbm",
        family="my_tabular",
        title="LightGBM",
        license="MIT",
        library="lightgbm",
        tasks=["tabular_classification", "tabular_regression", "ranking"],
        input_types=["table"],
        output="class_probability_or_number",
        needs_labels=True,
        min_samples=200,
        interpretability="medium",
        when="Большая таблица, категории, нужна скорость обучения.",
        why="Листовой рост и гистограммы быстрее многих бустингов на больших данных.",
        not_when="Очень маленькая выборка: легко переобучается.",
        data="Таблица. Категории можно отдать как category dtype.",
        metrics=["roc_auc", "pr_auc", "mae"],
        pitfalls=["Малые данные и глубокие листья.", "Категории с редкими уровнями."],
        alternatives=[{"id": "xgboost", "why": "Нужна более консервативная регуляризация."}],
        neural_instead="Сырые картинки и тексты.",
        questions=["Строк десятки тысяч и больше?"],
    ),
    m(
        id="catboost",
        family="my_tabular",
        title="CatBoost",
        license="Apache-2.0",
        library="catboost",
        tasks=["tabular_classification", "tabular_regression"],
        input_types=["table"],
        output="class_probability_or_number",
        needs_labels=True,
        min_samples=150,
        interpretability="medium",
        when="В таблице много категориальных столбцов, не хочется вручную кодировать.",
        why="Нативная обработка категорий и ordered boosting снижают утечку target encoding.",
        not_when="Все признаки числовые и критична скорость обучения LightGBM.",
        data="Таблица со строковыми категориями. Указать cat_features.",
        metrics=["roc_auc", "pr_auc", "mae"],
        pitfalls=["Забыть передать cat_features.", "Слишком много итераций без od/early stopping."],
        alternatives=[{"id": "xgboost", "why": "Категории уже закодированы, нужен привычный стек."}],
        neural_instead="Сырой текст или изображение в ячейке.",
        questions=["Есть ли категориальные столбцы без кодирования?"],
    ),
    m(
        id="gaussian_process",
        family="my_tabular",
        title="Гауссовский процесс",
        license="BSD-3-Clause",
        library="scikit-learn",
        tasks=["tabular_classification", "tabular_regression", "uncertainty"],
        input_types=["table"],
        output="number_with_uncertainty",
        needs_labels=True,
        min_samples=20,
        interpretability="medium",
        when="Мало строк, дорогой эксперимент, нужна оценка неопределённости.",
        why="Даёт не только прогноз, но и дисперсию. Удобен для активного выбора следующей точки.",
        not_when="Тысячи строк: кубическая сложность.",
        data="Небольшая числовая таблица, масштаб обязателен.",
        metrics=["mae", "nll", "roc_auc"],
        pitfalls=["Плохое ядро.", "Медленный fit.", "Категории нужно кодировать отдельно."],
        alternatives=[{"id": "ridge", "why": "Неопределённость не нужна, строк больше."}],
        neural_instead="Большие выборки и сырые сигналы.",
        questions=["Строк меньше нескольких сотен?", "Нужна неопределённость?"],
    ),
]


def _ts():
    return [
        m(
            id="seasonal_naive",
            family="my_timeseries",
            title="Сезонный наивный прогноз",
            license="BSD-3-Clause",
            library="numpy",
            tasks=["forecast", "baseline"],
            input_types=["series"],
            output="future_values",
            needs_labels=True,
            min_samples=24,
            interpretability="high",
            when="Есть сезонность, нужен baseline до сложных моделей.",
            why="Прогноз равен значению прошлого сезона. Если сложная модель его не бьёт, она бесполезна.",
            not_when="Нет повторяющегося сезона или ряд рваный.",
            data="Равномерный ряд и известный период: 7, 12, 24.",
            metrics=["mae", "smape", "mase"],
            pitfalls=["Сравнивать модели без этого baseline.", "Неверный период сезона."],
            alternatives=[{"id": "holt_winters", "why": "Нужны тренд и сезон вместе."}],
            neural_instead="Сотни рядов и сложные внешние факторы при большом бюджете — всё равно сначала этот baseline.",
            questions=["Есть ли явный сезон?"],
        ),
        m(
            id="holt_winters",
            family="my_timeseries",
            title="Хольт-Уинтерс",
            license="BSD-3-Clause",
            library="statsmodels",
            tasks=["forecast"],
            input_types=["series"],
            output="future_values",
            needs_labels=True,
            min_samples=36,
            interpretability="high",
            when="Один ряд, тренд и сезон, нужна понятная модель без признаков.",
            why="Экспоненциальное сглаживание уровня, тренда и сезона. Хороший рабочий метод для одного ряда.",
            not_when="Много внешних регрессоров или прерывистый спрос.",
            data="Регулярный ряд без дыр, длина хотя бы два-три сезона.",
            metrics=["mae", "rmse", "mase"],
            pitfalls=["Дыры в календаре.", "Мультипликативный сезон при нулях."],
            alternatives=[{"id": "arima", "why": "Нужна автокорреляция остатков и диагностика ARIMA."}],
            neural_instead="Тысячи связанных рядов с картинками и текстами.",
            questions=["Один ряд или много?", "Есть сезон и тренд?"],
        ),
        m(
            id="arima",
            family="my_timeseries",
            title="ARIMA / SARIMA",
            license="BSD-3-Clause",
            library="statsmodels",
            tasks=["forecast"],
            input_types=["series"],
            output="future_values",
            needs_labels=True,
            min_samples=40,
            interpretability="medium",
            when="Один ряд, автокорреляция, сезон, нужна классическая диагностика.",
            why="Моделирует авторегрессию, разности и скользящее среднее. SARIMA добавляет сезон.",
            not_when="Прерывистый спрос с нулями или много рядов с общими признаками.",
            data="Стационаризовать ряд, проверить ACF/PACF, задать сезон.",
            metrics=["mae", "rmse", "aic"],
            pitfalls=["Не проверить стационарность.", "Слишком высокий порядок.", "Утечка будущего в тест."],
            alternatives=[{"id": "theta", "why": "Нужен устойчивый метод соревнований без долгого подбора."}],
            neural_instead="Очень длинные ряды с нелинейными режимами и большим бюджетом.",
            questions=["Ряд один?", "Нужна интерпретируемая диагностика?"],
        ),
        m(
            id="theta",
            family="my_timeseries",
            title="Theta-метод",
            license="BSD-3-Clause",
            library="statsmodels",
            tasks=["forecast"],
            input_types=["series"],
            output="future_values",
            needs_labels=True,
            min_samples=24,
            interpretability="medium",
            when="Нужен сильный простой прогноз одного ряда, особенно месячного.",
            why="Метод соревнований M3: декомпозиция и сглаживание, мало ручной настройки.",
            not_when="Нужны внешние регрессоры.",
            data="Регулярный ряд и период.",
            metrics=["mae", "smape", "mase"],
            pitfalls=["Игнорировать сезон.", "Сравнивать на одном коротком хвосте."],
            alternatives=[{"id": "holt_winters", "why": "Нужна явная модель тренда и сезона."}],
            neural_instead="Глобальная модель на тысячах рядов.",
            questions=["Нужен сильный метод без долгого подбора порядка?"],
        ),
        m(
            id="croston",
            family="my_timeseries",
            title="Кростон",
            license="BSD-3-Clause",
            library="numpy",
            tasks=["forecast", "intermittent_demand"],
            input_types=["series"],
            output="future_rate",
            needs_labels=True,
            min_samples=30,
            interpretability="high",
            when="Спрос прерывистый: много нулей, редкие ненулевые продажи или заявки.",
            why="Отдельно оценивает размер события и интервал между событиями.",
            not_when="Ряд плотный, почти без нулей.",
            data="Ряд спроса с нулями и редкими положительными значениями.",
            metrics=["mae", "mase"],
            pitfalls=["Применять ARIMA к ряду из нулей.", "Оценивать качество обычным MAPE."],
            alternatives=[{"id": "seasonal_naive", "why": "Нули редки, есть обычный сезон."}],
            neural_instead="Не требуется: сначала классика прерывистого спроса.",
            questions=["Много ли нулей в ряде?"],
        ),
        m(
            id="lag_boosting",
            family="my_timeseries",
            title="Бустинг на лагах",
            license="BSD-3-Clause",
            library="scikit-learn",
            tasks=["forecast", "tabular_from_series"],
            input_types=["series", "table"],
            output="future_values",
            needs_labels=True,
            min_samples=60,
            interpretability="medium",
            when="Есть календарные признаки, лаги, несколько рядов, табличный бустинг уместен.",
            why="Ряд превращается в таблицу лагов и признаков, дальше работает градиентный бустинг.",
            not_when="Один короткий ряд без признаков: классика сглаживания проще и честнее.",
            data="Лаги, календарь, внешние факторы. Split только по времени.",
            metrics=["mae", "rmse"],
            pitfalls=["Случайный shuffle.", "Лаги из будущего.", "Нет baseline seasonal naive."],
            alternatives=[{"id": "arima", "why": "Один ряд без внешних признаков."}],
            neural_instead="Сырые последовательности без табличных лагов и большой бюджет.",
            questions=["Есть внешние признаки кроме самого ряда?"],
        ),
    ]


METHODS.extend(_ts())


FAMILY_SPLIT = {
    "my_tabular": "Стратифицированный hold-out или CV. Если в строках есть время, дели только по времени.",
    "my_timeseries": "Хвост ряда как тест. Случайный shuffle запрещён.",
    "my_anomaly": "Норму для обучения отделяй от проверки. Порог не подбирай по тесту.",
    "my_clustering": "Масштаб на всей выборке допустим, но бизнес-проверку делай на отложенных объектах.",
    "my_nlp": "Одинаковые шаблоны не должны попадать и в train, и в test.",
    "my_cv": "Кадры одной сцены или одной детали не разноси случайно между train и test.",
    "my_recommenders": "Дели по времени события, не случайно по строкам.",
    "my_dimred": "Сначала fit на train, transform на test. t-SNE только для картинки.",
    "my_survival": "Цензурированные объекты оставляй. Не выкидывай их как пропуски.",
}
FAMILY_HYPER = {
    "my_tabular": "Начни с глубины 4-8, learning_rate 0.05-0.1, class_weight при дисбалансе.",
    "my_timeseries": "Сначала seasonal naive. Период сезона задай явно: 7, 12 или 24.",
    "my_anomaly": "contamination или nu задают ожидаемую долю выбросов, не качество.",
    "my_clustering": "Масштаб обязателен. k или min_cluster_size проверяй силуэтом и смыслом групп.",
    "my_nlp": "Для слов ngram (1,2). Для опечаток символьные n-граммы 3-5.",
    "my_cv": "Порог и размер шаблона подбирай на контрольных кадрах той же камеры.",
    "my_recommenders": "Сначала popularity baseline, потом персональный метод, k=5 или 10.",
    "my_dimred": "Число компонент выбирай по explained variance, не по красивой картинке.",
    "my_survival": "Проверь пропорциональность рисков для Cox.",
}


def enrich(item: dict) -> dict:
    family = item["family"]
    item.setdefault("split", FAMILY_SPLIT[family])
    item.setdefault("hyperparams", FAMILY_HYPER[family])
    if family == "my_tabular":
        item.setdefault(
            "example",
            f"python scripts/run_method.py --method {item['id']} --csv data/sample_table.csv --target target",
        )
    else:
        item.setdefault("example", f"python scripts/run_method.py --method {item['id']}")
    return item


def card_markdown(item: dict) -> str:
    alts = "\n".join(
        f"- `{alt['id']}`: {alt['why']}" for alt in item["alternatives"]
    ) or "- Нет близкой замены в каталоге."
    pitfalls = "\n".join(f"- {p}" for p in item["pitfalls"])
    metrics = ", ".join(item["metrics"])
    questions = "\n".join(f"- {q}" for q in item["questions"]) or "- Уточни тип входа и цель."
    labels = "да" if item["needs_labels"] else "нет"
    return f"""# {item["title"]}

Метод `{item["id"]}` из папки `{item["family"]}`. Карточка нужна агенту, чтобы предложить метод и объяснить выбор.

## Паспорт

| Поле | Значение |
|---|---|
| Библиотека | {item["library"]} |
| Лицензия | {item["license"]} |
| Вход | {", ".join(item["input_types"])} |
| Выход | {item["output"]} |
| Нужна разметка | {labels} |
| Минимум объектов | {item["min_samples"]} |
| Интерпретируемость | {item["interpretability"]} |
| Задачи | {", ".join(item["tasks"])} |

## Когда брать

{item["when"]}

## Почему этот метод

{item["why"]}

## Когда не брать

{item["not_when"]}

## Данные

{item["data"]}

## Как делить выборку

{item["split"]}

## Гиперпараметры для старта

{item["hyperparams"]}

## Метрики

{metrics}

## Ловушки

{pitfalls}

## Чем заменить

{alts}

## Когда классики мало

{item["neural_instead"]}

## Вопросы к постановке

{questions}

## Запуск

Демо на встроенных данных:

```bash
python scripts/run_method.py --method {item["id"]}
```

Свои данные:

```bash
{item["example"]}
```

Демо пишет `runs/{item["id"]}/metrics.json`. Это проверка, что метод считается, не оценка качества на вашей задаче.
"""


def family_readme(family: str, items: list[dict]) -> str:
    rows = "\n".join(
        f"| `{it['id']}` | {it['title']} | {it['license']} | {it['when']} |"
        for it in items
    )
    details = []
    for it in items:
        details.append(
            f"### {it['title']}\n\n"
            f"Лицензия: {it['license']}.\n\n"
            f"Что это: {it['why']}\n\n"
            f"Когда выбирать: {it['when']}\n\n"
            f"Когда не брать: {it['not_when']}\n\n"
            f"Запуск: `python scripts/run_method.py --method {it['id']}`.\n"
        )
    body = "\n".join(details)
    return f"""# {family}

Методы без нейросетей. Карточки лежат рядом: `<id>.md`.

## Обзор

| Метод | Название | Лицензия | Когда |
|---|---|---|---|
{rows}

## Методы

{body}
## Какой метод выбирать

Сначала тип входа и цель. Потом открой карточку кандидата и сравни с альтернативами в разделе «Чем заменить». Если вход — сырое фото, видео или свободный текст большого объёма, классического метода может не хватить: тогда смотри [my_containers](https://github.com/vadimdddd/my_containers).
"""


def main() -> None:
    from emit_catalog_rest import rest

    methods = [enrich(item) for item in METHODS + rest(m)]
    ids = [item["id"] for item in methods]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate method ids")
    CATALOG.parent.mkdir(parents=True, exist_ok=True)
    CATALOG.write_text(
        json.dumps({"methods": methods}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    families: dict[str, list[dict]] = {}
    for item in methods:
        families.setdefault(item["family"], []).append(item)
        folder = ROOT / item["family"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{item['id']}.md").write_text(card_markdown(item), encoding="utf-8")
    for family, items in families.items():
        (ROOT / family / "README.md").write_text(
            family_readme(family, items), encoding="utf-8"
        )
    print(f"wrote {len(methods)} methods, {len(families)} families")


if __name__ == "__main__":
    main()

