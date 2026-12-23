---
name: select-ml-method
description: Selects a classical ML method without neural networks from the my_ml catalog and argues the choice. Use when the user describes a prediction, forecast, anomaly, clustering, search, recommendation, survival, or simple vision task and asks which method to take.
---

# Выбор классического ML-метода

Читай `AGENTS.md`, `DECISION.md`, затем `README.md` (раздел «Какой метод брать») и `catalog/methods.json`. Примеры ответов: `examples/agent_answers.md`. Разборы задач и сводная таблица: `examples/task_guide.md`.

1. Разбери вход, выход, разметку, объём и ограничения.
2. Если классики мало, скажи это и укажи https://github.com/vadimdddd/my_containers.
3. Выбери основной метод и запасные только из каталога.
4. Открой карточки кандидатов.
5. Ответь шаблоном из `AGENTS.md`.

Поиск: `python scripts/suggest.py "текст задачи"`.
Демо: `python scripts/run_method.py --method <id>`.
