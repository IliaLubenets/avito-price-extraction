"""Проверка сохранённой модели на синтетических примерах."""
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from solution import Row, predict_batch, write_answer
from parser import NONE, candidates, number_value

BUYER = False
SELLER = True

REPEATED_PRICE = [(BUYER, "За 5000?"), (BUYER, "5000, сегодня заберу")]

CASES = [
    ([(BUYER, "За 12,5к заберу?")], "12,5к"),
    ([(BUYER, "Бюджет 30–35 тыс. ₽")], "35 тыс. ₽"),
    ([(BUYER, "За 18 000 заберу"), (SELLER, "Нет"), (BUYER, "Тогда 15к?")], "18 000"),
    ([(BUYER, "11к?"), (SELLER, "Мало"), (BUYER, "Могу 12 500 ₽")], "12 500 ₽"),
    ([(BUYER, "Полторы тысячи могу дать")], "Полторы тысячи"),
    (REPEATED_PRICE, "5000"),
    ([(SELLER, "За 14 тысяч отдам"), (BUYER, "Дорого")], NONE),
    ([(BUYER, "Скидку 2 тысячи сделаете?")], NONE),
    ([(BUYER, "Доставка 500? За сам товар дам 8000")], "8000"),
    ([(BUYER, "Обмен с моей доплатой 10к?")], NONE),
    ([(SELLER, "Могу за 12")], NONE),
    ([(BUYER, "За косарь заберу")], "косарь"),
    ([(BUYER, "Дам пятихатку")], "пятихатку"),
    ([(BUYER, "Дам два косаря")], "два косаря"),
    ([(BUYER, "Доставка за косарь?")], NONE),
    ([(BUYER, "Скинете пятихатку?")], NONE),
    ([(BUYER, "Максимум 1 млн 200 тысяч")], "1 млн 200 тысяч"),
    ([(BUYER, "Готов предложить 650"), (SELLER, "Мало"), (BUYER, "700")], "700"),
    ([
        (BUYER, "Здравствуйте, в объявлении 15000?"),
        (SELLER, "Да, могу уступить до 14000."),
        (BUYER, "За 12000 заберу."),
        (SELLER, "Маловато."),
        (BUYER, "Ну максимум 13000."),
    ], "13000"),
]


def main():
    inputs = [("Goods", messages) for messages, _ in CASES]
    results = list(predict_batch(joblib.load("classifier.joblib"), inputs))
    correct = 0
    for (messages, expected), (actual, choices) in zip(CASES, results, strict=True):
        assert expected in choices, (messages, expected, choices)
        if expected == actual:
            correct += 1
        else:
            print("Model error:", messages, "expected", expected, "got", actual)
    print("Exact match:", correct, "/", len(CASES))
    if correct != len(CASES):
        raise SystemExit("Предсказания модели не совпали с ожидаемыми ответами")
    assert len(candidates(REPEATED_PRICE)["5000"]) == 2
    assert number_value("12,5", "к") == 12500
    assert number_value("1.500.000", "") == 1500000
    for raw, value in [("два косаря", 2000), ("пятихатку", 500),
                       ("1 млн 200 тысяч", 1200000), ("триста сорок тысяч", 340000)]:
        assert candidates([(BUYER, raw)])[raw][0].value == value
    assert "12 тысяч" in candidates([(BUYER, "от 10 до 12 тысяч")])
    assert "1 200 000 ₽" in candidates([(BUYER, "дам 1 200 000 ₽")])
    assert list(candidates([])) == [NONE]
    with TemporaryDirectory() as directory:
        row = Row("007", "Goods", [(BUYER, "За 12,5к заберу?")], None)
        write_answer(Path(directory) / "answer.csv", [row], ["12,5к"])
    print("Span and CSV checks passed")


if __name__ == "__main__":
    main()
