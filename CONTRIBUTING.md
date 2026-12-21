# Как добавить метод

1. Добавь runner в `src/myml/` и ключ в `src/myml/registry.py`.
2. Добавь факты метода в `scripts/emit_catalog.py` или `scripts/emit_catalog_rest.py`.
3. Если метод ищется по словам задачи, допиши ключи в `scripts/suggest.py`.
4. Выполни `python scripts/emit_catalog.py`.
5. Обнови число методов в `README.md`, `scripts/check_repo.py` и `tests/test_catalog.py`.
6. Проверь: `python scripts/run_method.py --method <id>`, `python scripts/check_repo.py`, `python -m pytest tests -q`.

Карточка, каталог и runner должны описывать один и тот же `id`. Нейросетевые библиотеки в `src/` запрещены.
