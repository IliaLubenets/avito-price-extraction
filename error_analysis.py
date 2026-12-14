"""Анализ ошибок на val.csv. В консоль выводится только сводная статистика."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib

from prices import features
from solution import NONE, POLICY, predict, read_rows
from scipy.special import expit

# Ручная разметка ошибок одного запуска. На каждом этапе ошибки пронумерованы
# в порядке строк CSV. Для других предсказаний эта нумерация не подходит.
SIGNATURE = "6faa90223fa2c9c3494db74c794637f2ea8f0e3a0c8d4df2436f8b47254e5917"
REVIEW = {
    "search": {
        "нет точной цитаты покупателя": [5, 7, 13, 15, 18, 20, 30],
        "составная или словесная сумма": [2, 4, 8, 16, 19, 21, 23, 25, 29, 32, 34],
        "разделители и группировка цифр": [3, 10, 14, 28, 33],
        "границы, единицы и окончания": [1, 6, 9, 11, 17, 22, 24, 27, 31],
        "метка включает диапазон или выражение": [12, 26],
    },
    "choice": {
        "позднее повышение суммы": [7, 11, 12, 14, 15, 16, 21, 26, 29, 41, 46, 48, 52, 53, 62, 64, 67, 70],
        "альтернативная запись или границы": [4, 5, 19, 31, 36, 37, 43, 54, 56, 57, 59, 61, 66],
        "отрицание или исправление": [1, 2, 3, 30],
        "постороннее число или часть суммы": [10, 17, 18, 20, 23, 35, 38, 51, 55, 63, 65],
        "несколько условий, сумм или неоднозначный торг": [6, 8, 9, 13, 22, 24, 25, 27, 28, 32, 33, 34, 39, 40, 42, 44, 45, 47, 49, 50, 58, 60, 68, 69],
    },
    "miss": {
        "бюджет, предел или доступные средства": [1, 2, 3, 4, 8, 9, 10, 18, 20, 25, 28, 29, 34, 36, 37, 40, 44, 47, 50, 60, 63, 76, 77],
        "короткая реплика или одиночное число": [6, 7, 11, 13, 14, 15, 24, 31, 43, 52, 58, 74, 75, 79],
        "спорная роль суммы или метка": [5, 12, 16, 21, 23, 33, 39, 46, 55, 56, 66, 69, 71, 72],
        "прочие условия покупки и вопросы": [17, 19, 22, 26, 27, 30, 32, 35, 38, 41, 42, 45, 48, 49, 51, 53, 54, 57, 59, 61, 62, 64, 65, 67, 68, 70, 73, 78, 80],
    },
    "extra": {
        "характеристика, время или количество": [7, 12, 14, 15, 19, 20, 23, 24, 29, 30, 38, 39, 40, 41, 42, 52, 54],
        "доплата, предоплата, скидка или затраты": [8, 18, 28, 47, 48, 61],
        "цитата, сравнение или обсуждение цены": [1, 2, 3, 4, 6, 9, 10, 16, 22, 32, 37, 43, 44, 45, 46, 49, 51, 55, 56, 57],
        "похоже на предложение, проверить метку": [17, 25, 26, 27, 31, 33, 35, 50, 60, 63, 65],
        "краткая или неоднозначная реплика": [5, 11, 13, 21, 34, 36, 53, 58, 59, 62, 64],
    },
}


def stage_for(target, answer, choices):
    if target == answer:
        return "ok"
    if target == NONE:
        return "extra"
    if target not in choices:
        return "search"
    if answer == NONE:
        return "miss"
    return "choice"


def main():
    rows = read_rows(Path("val.csv"), True)
    bundle = joblib.load("classifier.joblib")
    vectorizer, model, full = bundle
    predictions = predict(bundle, rows)
    gaps = {}
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    for index, (row, (answer, choices)) in enumerate(zip(rows, predictions, strict=True), 1):
        stage = stage_for(row.target, answer, choices)
        if len(choices) > 1:
            data = list(features(row.vertical, row.messages, choices, full))
            logits = model.decision_function(vectorizer.transform(data))
            weight, threshold = POLICY[row.vertical]
            logits[-1] = weight * logits[-1] + threshold
            scores = sorted(expit(logits))
            gaps[index] = (scores[-1] - scores[-2], stage != "ok")
        size = min(2, len(choices) - 1)
        for key in ("all", row.vertical, ("0", "1", "2+")[size]):
            counts[key][stage] += 1
        if stage != "ok":
            groups[stage].append((index, row.target, answer, row))
    for key, stats in sorted(counts.items()):
        print(key, stats.total(), dict(stats))
    for limit in (0.1, 0.2, 0.3, 0.5):
        selected = [error for gap, error in gaps.values() if gap < limit]
        print("gap <", limit, "errors", sum(selected), "of", len(selected))
    print("errors at gap >= 0.8", sum(error and gap >= 0.8 for gap, error in gaps.values()))

    signature_data = [[entry[:3] for entry in groups[key]] for key in REVIEW]
    signature = hashlib.sha256(json.dumps(signature_data).encode()).hexdigest()
    directory = Path("artifacts")
    directory.mkdir(exist_ok=True)
    records = []
    for stage, cases in groups.items():
        labels = {}
        if signature == SIGNATURE:
            for label, numbers in REVIEW[stage].items():
                assert not labels.keys() & set(numbers)
                labels.update(dict.fromkeys(numbers, label))
            assert set(labels) == set(range(1, len(cases)+1))
        for number, (index, target, answer, row) in enumerate(cases, 1):
            literal = target != NONE and any(
                target in text for seller, text in row.messages if not seller
            )
            records.append((index, row.chat_id, row.vertical, target, answer, stage,
                            labels.get(number, ""), literal if target != NONE else "",
                            gaps[index][0] if index in gaps else ""))
    path = directory / "validation_errors.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "chat_id", "vertical", "target", "prediction",
                         "stage", "review", "literal_buyer_target", "score_gap"])
        writer.writerows(sorted(records))
    print("reviewed", sum(bool(record[6]) for record in records), "/", len(records))
    print("errors without a literal target", sum(record[7] is False for record in records))


if __name__ == "__main__":
    main()
