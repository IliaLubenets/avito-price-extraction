"""Проверка сохранённой модели на синтетических примерах."""
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from solution import Row, predict_batch, write_answer
from prices import NONE, candidates, number_value

CASES = [
    (["За 12,5к заберу?"], "12,5к"),
    (["Бюджет 30–35 тыс. ₽"], "35 тыс. ₽"),
    (["За 18 000 заберу", "Нет", "Тогда 15к?"], "18 000"),
    (["11к?", "Мало", "Могу 12 500 ₽"], "12 500 ₽"),
    (["Полторы тысячи могу дать"], "Полторы тысячи"),
    (["За 5000?", "5000, сегодня заберу"], "5000"),
    (["За 14 тысяч отдам", "Дорого"], NONE),
    (["Скидку 2 тысячи сделаете?"], NONE),
    (["Доставка 500? За сам товар дам 8000"], "8000"),
    (["Обмен с моей доплатой 10к?"], NONE),
    (["Могу за 12"], NONE),
    (["За косарь заберу"], "косарь"),
    (["Дам пятихатку"], "пятихатку"),
    (["Дам два косаря"], "два косаря"),
    (["Доставка за косарь?"], NONE),
    (["Скинете пятихатку?"], NONE),
    (["Максимум 1 млн 200 тысяч"], "1 млн 200 тысяч"),
    (["Готов предложить 650", "Мало", "700"], "700"),
    (["Здравствуйте, в объявлении 15000?", "Да, могу уступить до 14000.",
      "За 12000 заберу.", "Маловато.", "Ну максимум 13000."], "13000"),
]


def main():
    inputs = []
    for index, (texts, _) in enumerate(CASES):
        seller_indices = {2: [1], 3: [1], 6: [0], 10: [0], 17: [1], 18: [1, 3]}.get(index, [])
        inputs.append(("Goods", [(i in seller_indices, text) for i, text in enumerate(texts)]))
    results = list(predict_batch(joblib.load("classifier.joblib"), inputs))
    correct = 0
    for (texts, expected), (actual, choices) in zip(CASES, results, strict=True):
        assert expected in choices, (texts, expected, choices)
        if expected == actual:
            correct += 1
        else:
            print("Model error:", texts, "expected", expected, "got", actual)
    print("Exact match:", correct, "/", len(CASES))
    if correct != len(CASES):
        raise SystemExit("Предсказания модели не совпали с ожидаемыми ответами")
    assert len(results[5][1]["5000"]) == 2
    assert number_value("12,5", "к") == 12500
    assert number_value("1.500.000", "") == 1500000
    for raw, value in [("два косаря", 2000), ("пятихатку", 500),
                       ("1 млн 200 тысяч", 1200000), ("триста сорок тысяч", 340000)]:
        assert candidates([(False, raw)])[raw][0].value == value
    assert "12 тысяч" in candidates([(False, "от 10 до 12 тысяч")])
    assert "1 200 000 ₽" in candidates([(False, "дам 1 200 000 ₽")])
    assert list(candidates([])) == [NONE]
    with TemporaryDirectory() as directory:
        row = Row("007", "Goods", inputs[0][1], None)
        write_answer(Path(directory) / "answer.csv", [row], ["12,5к"])
    print("Span and CSV checks passed")


if __name__ == "__main__":
    main()
