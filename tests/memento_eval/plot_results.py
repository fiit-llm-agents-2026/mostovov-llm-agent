"""Plot the paired Memento-versus-direct-agent JUnit reports."""

import csv
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DEFENSE_DIR = ROOT / "defense"
REPORTS = {
    "Memento с кейсом": DEFENSE_DIR / "results_with_memento.xml",
    "Прямой Agent API": DEFENSE_DIR / "results_without_memento.xml",
}


def read_report(path: Path, condition: str) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Нет отчёта {path}. Сначала запусти оба режима тестов.")
    root = ET.parse(path).getroot()
    rows = []
    for case in root.iter("testcase"):
        match = re.search(r"\[([^\]]+)\]$", case.attrib.get("name", ""))
        if not match:
            continue
        properties = {
            item.attrib["name"]: item.attrib.get("value", "")
            for item in case.findall("./properties/property")
        }
        failed = case.find("failure") is not None or case.find("error") is not None
        skipped = case.find("skipped") is not None
        rows.append({
            "scenario": match.group(1),
            "condition": condition,
            "passed": int(not failed and not skipped),
            "skipped": int(skipped),
            "planner_tokens": _number(properties.get("planner_tokens")),
            "executor_tokens": _number(properties.get("executor_tokens")),
            "total_llm_tokens": _number(properties.get("total_llm_tokens")),
            "duration_seconds": _number(properties.get("duration_seconds")),
            "retrieved_cases": _number(properties.get("retrieved_cases")),
            "trace_urls": properties.get("trace_urls", ""),
            "eval_user_id": properties.get("eval_user_id", ""),
            "eval_thread_id": properties.get("eval_thread_id", ""),
        })
    return rows


def _number(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def main() -> None:
    rows = [row for label, path in REPORTS.items() for row in read_report(path, label)]
    if not rows:
        raise RuntimeError("В JUnit отчётах не найдены тестовые сценарии.")
    scenario_sets = {
        label: {row["scenario"] for row in rows if row["condition"] == label}
        for label in REPORTS
    }
    if len({frozenset(items) for items in scenario_sets.values()}) != 1:
        raise RuntimeError("JUnit отчёты содержат разные наборы сценариев; сравнение некорректно.")

    csv_path = DEFENSE_DIR / "memento_ablation.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    labels = list(REPORTS)
    finished = {
        label: [row for row in rows if row["condition"] == label and not row["skipped"]]
        for label in labels
    }
    rates = [
        100 * sum(row["passed"] for row in finished[label]) / max(1, len(finished[label]))
        for label in labels
    ]
    token_means = []
    for label in labels:
        values = [row["total_llm_tokens"] for row in finished[label]
                  if row["total_llm_tokens"] is not None]
        token_means.append(sum(values) / len(values) if values else math.nan)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(labels, rates, color=["#2b8a3e", "#748ffc"])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Успешные сценарии, %")
    axes[0].set_title("Качество по конечному состоянию БД")
    for index, label in enumerate(labels):
        axes[0].text(index, rates[index] + 2, f"{sum(r['passed'] for r in finished[label])}/{len(finished[label])}", ha="center")

    axes[1].bar(labels, token_means, color=["#2b8a3e", "#748ffc"])
    axes[1].set_ylabel("Среднее число LLM-токенов")
    axes[1].set_title("Среднее число токенов на запуск")
    axes[1].tick_params(axis="x", labelrotation=12)
    fig.suptitle("Агент с Memento case memory vs прямой Agent API")
    fig.tight_layout()
    chart_path = DEFENSE_DIR / "memento_ablation.png"
    fig.savefig(chart_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    scenarios = sorted({row["scenario"] for row in rows})
    by_condition = {
        label: {row["scenario"]: row for row in rows if row["condition"] == label}
        for label in labels
    }
    fig, ax = plt.subplots(figsize=(8, max(4, len(scenarios) * 0.38)))
    for y, scenario in enumerate(scenarios):
        for x, label in enumerate(labels):
            row = by_condition[label].get(scenario)
            if row is None or row["skipped"]:
                color, marker = "#adb5bd", "?"
            else:
                color, marker = ("#2b8a3e", "✓") if row["passed"] else ("#e03131", "×")
            ax.scatter(x, y, s=300, color=color)
            ax.text(x, y, marker, color="white", ha="center", va="center", fontsize=12, weight="bold")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(scenarios)), scenarios)
    ax.invert_yaxis()
    ax.set_title("Результат по каждому сценарию")
    ax.set_xlim(-0.6, len(labels) - 0.4)
    fig.tight_layout()
    paired_path = DEFENSE_DIR / "memento_scenario_results.png"
    fig.savefig(paired_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"CSV: {csv_path}")
    print(f"График метрик: {chart_path}")
    print(f"Сравнение сценариев: {paired_path}")
    print("Средние токены считаются по запускам с usage event; embeddings сюда не входят.")


if __name__ == "__main__":
    main()
