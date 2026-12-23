"""Check that the my_ml catalog, cards and code stay consistent.

Why this file exists: local and CI gate, analogous to my_containers/scripts/check_repo.py.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from myml.registry import METHODS as RUNNERS

REQUIRED = [
    "id",
    "family",
    "title",
    "license",
    "library",
    "tasks",
    "input_types",
    "output",
    "needs_labels",
    "min_samples",
    "interpretability",
    "when",
    "why",
    "not_when",
    "data",
    "metrics",
    "pitfalls",
    "alternatives",
    "neural_instead",
    "questions",
]
FORBIDDEN = (
    "torch",
    "tensorflow",
    "keras",
    "sklearn.neural_network",
    "MLPClassifier",
    "MLPRegressor",
)
EXPECTED = 61


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def read_utf8(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        fail(f"{path.relative_to(ROOT)}: not UTF-8 ({exc})")
        raise


def check_python(path: Path) -> None:
    text = read_utf8(path)
    try:
        ast.parse(text)
    except SyntaxError as exc:
        fail(f"{path.relative_to(ROOT)}: syntax error: {exc}")
    lowered = text.lower()
    for token in FORBIDDEN:
        if token.lower() in lowered:
            fail(f"{path.relative_to(ROOT)}: forbidden neural token {token}")


def main() -> None:
    catalog_path = ROOT / "catalog" / "methods.json"
    catalog = json.loads(read_utf8(catalog_path))
    methods = catalog.get("methods") or []
    if len(methods) != EXPECTED:
        fail(f"expected {EXPECTED} methods, found {len(methods)}")
    ids = [item["id"] for item in methods]
    if len(ids) != len(set(ids)):
        fail("duplicate ids in catalog")
    if set(ids) != set(RUNNERS):
        fail("catalog ids and registry runners differ")
    readme = read_utf8(ROOT / "README.md")
    agents = read_utf8(ROOT / "AGENTS.md")
    if "Какой метод брать" not in readme:
        fail("README.md missing decision section")
    if "Шаблон ответа" not in agents:
        fail("AGENTS.md missing answer template")
    for extra in ("DECISION.md", "CONTRIBUTING.md", "examples/agent_answers.md", "examples/task_guide.md"):
        if not (ROOT / extra).is_file():
            fail(f"missing {extra}")
    families = set()
    for item in methods:
        for field in REQUIRED:
            if field not in item or item[field] in ("", [], None):
                fail(f"{item.get('id')}: empty field {field}")
        card = ROOT / item["family"] / f"{item['id']}.md"
        if not card.is_file():
            fail(f"missing card {card.relative_to(ROOT)}")
        card_text = read_utf8(card)
        for heading in (
            "## Когда брать",
            "## Почему этот метод",
            "## Чем заменить",
            "## Как делить выборку",
            "## Гиперпараметры для старта",
        ):
            if heading not in card_text:
                fail(f"{card.relative_to(ROOT)}: missing {heading}")
        families.add(item["family"])
    family_texts = {}
    for family in families:
        family_readme = ROOT / family / "README.md"
        if not family_readme.is_file():
            fail(f"missing {family}/README.md")
        family_texts[family] = read_utf8(family_readme)
    for item in methods:
        mentioned = (
            item["id"] in readme
            or f"{item['family']}/{item['id']}" in readme
            or item["id"] in family_texts[item["family"]]
        )
        if not mentioned:
            fail(f"docs do not mention {item['id']}")
    for path in (ROOT / "src").rglob("*.py"):
        check_python(path)
    for path in (ROOT / "scripts").glob("*.py"):
        text = read_utf8(path)
        try:
            ast.parse(text)
        except SyntaxError as exc:
            fail(f"{path.relative_to(ROOT)}: syntax error: {exc}")
    print(f"OK: {len(methods)} methods, {len(families)} families")


if __name__ == "__main__":
    main()
