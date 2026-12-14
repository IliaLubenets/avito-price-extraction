"""Расчёт F1 по точному совпадению цены и усреднение по категориям с равными весами."""
from collections import defaultdict

import numpy as np

from parser import NONE


def f1_counts(targets, answers):
    gold = sum(t != NONE for t in targets)
    predicted = sum(a != NONE for a in answers)
    hits = sum(t == a != NONE for t, a in zip(targets, answers, strict=True))
    score = 2 * hits / (gold + predicted) if gold + predicted else 0.0
    return score, hits, predicted, gold


def macro_f1(rows, answers, verbose=False):
    pairs = defaultdict(list)
    for row, answer in zip(rows, answers, strict=True):
        pairs[row.vertical].append((row.target, answer))
    scores = []
    for vertical in sorted(pairs):
        score, hits, predicted, gold = f1_counts(*zip(*pairs[vertical]))
        scores.append(score)
        if verbose:
            print(vertical, f"F1={score:.5f}", "correct", hits, "predicted", predicted, "gold", gold)
    return sum(scores) / len(scores)


def tune_thresholds(records):
    """Подбирает пороги выбора между лучшей ценой и NONE на отложенных данных."""
    by_category = defaultdict(list)
    for vertical, target, price, price_score, none_score in records:
        by_category[vertical].append((target != NONE, price == target != NONE,
                                      price_score, none_score))
    policies = {}
    for vertical, examples in sorted(by_category.items()):
        gold, hits, prices, absent = np.array(examples).T
        best = -1
        for weight in (1, 0.5, 0.25, 0):
            margin = prices - weight * absent
            for threshold in sorted(range(-16, 9), key=abs):
                use_price = margin > threshold / 2
                score = 2 * hits[use_price].sum() / (gold.sum() + use_price.sum())
                if score > best:
                    best = score
                    policies[vertical] = (weight, threshold / 2)
    return policies
