из xml чтобы увидеть прогон нужно выполниь команду:
```
code defense/results_memento.xml
```
Для запуска тестов:
```
 python -m uv run pytest tests/memento_eval/test_live_scenarios.py -v -rA --junitxml=defense/results_memento.xml

```