import pytest

from src.planner.service import _parse_json


def test_parse_planner_json_with_markdown_fence():
    result = _parse_json('```json\n{"plan":[{"id":1,"description":"Проверить окно"}]}\n```')

    assert result["plan"][0]["description"] == "Проверить окно"


def test_parse_planner_json_with_prefix_and_trailing_text():
    result = _parse_json(
        'Ответ планировщика:\n{"final_answer":"Готово"}\nКонец.'
    )

    assert result == {"final_answer": "Готово"}


@pytest.mark.parametrize("content", ["не JSON", "{}", '{"plan": []}', '[{"plan": []}]'])
def test_rejects_invalid_planner_payload(content):
    with pytest.raises(ValueError, match="invalid JSON"):
        _parse_json(content)
