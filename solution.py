"""Обучение, оценка и применение классификатора для выбора цены в чатах Авито."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import numpy as np
from threadpoolctl import threadpool_limits

from prices import NONE, candidates, features
from metrics import macro_f1, tune_thresholds


@dataclass
class Row:
    chat_id: str
    vertical: str
    messages: tuple
    target: str | None


def read_rows(path, labelled):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = ["chat_id", "vertical", "payload"] + (["target"] if labelled else [])
        if reader.fieldnames != expected:
            raise ValueError(f"{path}: expected {expected}")
        for index, record in enumerate(reader, 1):
            try:
                if None in record or not all(record.values()):
                    raise ValueError("missing or extra field")
                messages = json.loads(record["payload"])
                if not isinstance(messages, list):
                    raise ValueError("expected message array")
                turns = tuple((msg["side"], msg["text"]) for msg in messages)
                if any(type(side) is not bool or not isinstance(text, str) for side, text in turns):
                    raise ValueError("invalid side or text")
                rows.append(Row(record["chat_id"], record["vertical"], turns, record.get("target")))
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"{path}, record {index}: {error}") from error
    return rows


def clean_split(train, val):
    # Объединяем диалоги в группы по совпадению ID или нормализованного текста.
    parent = list(range(len(train) + len(val)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(train + val):
        key = tuple((side, " ".join(text.casefold().split())) for side, text in row.messages)
        for link in (row.chat_id, key):
            parent[root(i)] = root(seen.setdefault(link, i))
    excluded = {root(i) for i in range(len(train), len(parent))}
    exact = defaultdict(list)
    removed = Counter()
    for i, row in enumerate(train):
        if root(i) in excluded:
            removed["overlap"] += 1
        else:
            exact[row.vertical, row.messages].append(i)
    clean, groups = [], []
    for indices in exact.values():
        if len({train[i].target for i in indices}) > 1:
            removed["conflict"] += len(indices)
            continue
        removed["duplicate"] += len(indices) - 1
        clean.append(train[indices[0]])
        groups.append(root(indices[0]))
    print("removed", dict(removed))
    return clean, groups


def training_matrix(rows, full):
    labels = []
    counts = Counter()

    def examples():
        for row in rows:
            options = candidates(row.messages)
            if row.target not in options:
                counts["missed"] += 1
                continue
            if len(options) == 1:
                counts["direct_none"] += 1
                continue
            counts["used"] += 1
            targets = [int(raw == row.target) for raw in options]
            assert sum(targets) == 1
            labels.extend(targets)
            yield from features(row.vertical, row.messages, options, full)

    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(examples())
    return vectorizer, matrix, labels, counts


def fit_model(matrix, labels, strength):
    # Более строгий критерий остановки снижает расхождения при близких оценках на разных процессорах.
    model = LogisticRegression(C=strength, solver="liblinear", tol=1e-6, max_iter=1000, random_state=42)
    model.fit(matrix, labels)
    if max(model.n_iter_) >= model.max_iter:
        raise RuntimeError("Training did not converge")
    return model


def tie_break(item):
    raw, spans = item
    if raw == NONE:
        return True, -1, -1, 0
    return False, spans[-1].message_index, spans[-1].start, len(raw)


def best_answer(choices, scores):
    ranked = [(next(scores), tie_break(item), item[0]) for item in choices.items()]
    return max(ranked)[2]


def score_batch(bundle, inputs):
    vectorizer, model, full = bundle
    options = [candidates(messages) for _, messages in inputs]
    records = []
    for (vertical, messages), choices in zip(inputs, options):
        if len(choices) > 1:
            records.extend(features(vertical, messages, choices, full))
    if records:
        scores = iter(model.decision_function(vectorizer.transform(records)))
    for choices in options:
        yield choices, ({key: next(scores) for key in choices} if len(choices) > 1 else {NONE: 0.0})


# Для каждой категории задаём вес оценки NONE и порог выбора цены.
POLICY = {"Goods": (0.25, -0.5), "Realty": (0.5, -0.5),
          "Services": (0.25, -1.5), "Transport": (0.5, 0.0)}


def predict_batch(bundle, inputs):
    for (vertical, _), (choices, scores) in zip(inputs, score_batch(bundle, inputs), strict=True):
        weight, threshold = POLICY.get(vertical, (1, 0))
        scores[NONE] = weight * scores[NONE] + threshold
        yield best_answer(choices, iter(scores.values())), choices


def predict(bundle, rows):
    for start in range(0, len(rows), 256):
        inputs = [(row.vertical, row.messages) for row in rows[start:start+256]]
        yield from predict_batch(bundle, inputs)


def evaluate(bundle, rows, name):
    started = perf_counter()
    results = list(predict(bundle, rows))
    elapsed = perf_counter() - started
    totals, correct = Counter(), Counter()
    errors = Counter()
    for row, (answer, choices) in zip(rows, results, strict=True):
        price = row.target != NONE
        hit = row.target in choices
        match = answer == row.target
        groups = ["all", row.vertical, "price" if price else "none"]
        if len(choices) >= 3:
            groups.append("multiple")
        if price and hit:
            groups.append("covered")
        for group in groups:
            totals[group] += 1
            correct[group] += match
        if not match:
            if not price:
                errors["false_price"] += 1
            elif not hit:
                errors["search_miss"] += 1
            elif answer == NONE:
                errors["false_none_covered"] += 1
            else:
                errors["wrong_choice"] += 1
    print(name, "seconds", round(elapsed, 3), "ms/chat", round(1000*elapsed/len(rows), 3))
    for group in ("all", "price", "covered", "multiple", "Goods", "Realty", "Services", "Transport"):
        report(group, correct[group], totals[group])
    report("coverage", totals["covered"], totals["price"])
    report("false_price", errors["false_price"], totals["none"])
    print("errors", dict(errors))
    print("macro F1", macro_f1(rows, [a for a, _ in results], verbose=True))
    return correct["all"]


def report(label, count, size):
    print(label, f"{count}/{size} = {count/size:.2%}" if size else "no data")


def benchmark(rows, groups):
    results = defaultdict(list)
    splitter = GroupKFold(5, shuffle=True, random_state=42)
    for fold, (fit, dev) in enumerate(splitter.split(rows, groups=groups), 1):
        assert {groups[i] for i in fit}.isdisjoint(groups[i] for i in dev)
        vectorizer, matrix, labels, _ = training_matrix([rows[i] for i in fit], "chars")
        matrix.eliminate_zeros()
        frequency = np.bincount(matrix.indices, minlength=matrix.shape[1])
        char = np.array([s.startswith("char_") for s in vectorizer.get_feature_names_out()])
        records, targets, options = [], [], []
        direct = 0
        for i in dev:
            row = rows[i]
            choices = candidates(row.messages)
            if len(choices) == 1:
                direct += row.target == NONE
                continue
            records.extend(features(row.vertical, row.messages, choices, "chars"))
            targets.append(row.target)
            options.append(choices)
        check = vectorizer.transform(records)
        for mode, minimum, strength in CONFIGS:
            mask = frequency >= minimum
            if mode == "context":
                mask &= ~char
            model = fit_model(matrix[:, mask], labels, strength)
            scores = iter(model.predict_proba(check[:, mask])[:, 1])
            correct = direct
            for choices, target in zip(options, targets):
                correct += best_answer(choices, scores) == target
            results[mode, minimum, strength].append(int(correct))
            print(fold, mode, minimum, strength, correct, len(dev), flush=True)
    for config, scores in results.items():
        print(config, scores, sum(scores), sum(scores)/len(rows))
    return max(results, key=lambda config: sum(results[config]))


V3_CONFIG = ("chars", 3, 1.0)
DEFAULT_CONFIG = ("intent", 3, 1.0)
CONFIGS = [("context", 3, 1.0), V3_CONFIG, ("chars", 3, 0.2),
           ("chars", 3, 4.0), ("chars", 8, 1.0)]


def fit_bundle(clean, config):
    mode, minimum, strength = config
    started = perf_counter()
    vectorizer, matrix, labels, counts = training_matrix(clean, mode)
    matrix.eliminate_zeros()
    mask = np.bincount(matrix.indices, minlength=matrix.shape[1]) >= minimum
    vectorizer.restrict(mask)
    model = fit_model(matrix[:, mask], labels, strength)
    bundle = vectorizer, model, mode
    print("fit", mode, minimum, strength, counts, sum(mask), perf_counter()-started)
    return bundle


def calibrate(rows, groups, config):
    records = []
    predictions = [None] * len(rows)
    for fit, dev in GroupKFold(5, shuffle=True, random_state=42).split(rows, groups=groups):
        bundle = fit_bundle([rows[i] for i in fit], config)
        for start in range(0, len(dev), 256):
            indices = dev[start:start+256]
            batch = [rows[i] for i in indices]
            inputs = [(r.vertical, r.messages) for r in batch]
            for index, row, (choices, scores) in zip(indices, batch, score_batch(bundle, inputs), strict=True):
                absent = scores.pop(NONE)
                price = max(scores, key=lambda raw: (scores[raw], tie_break((raw, choices[raw]))), default=NONE)
                score = scores.get(price, -np.inf)
                records.append((row.vertical, row.target, price, score, absent))
                weight, threshold = POLICY[row.vertical]
                predictions[index] = price if score > weight * absent + threshold else NONE
        print("fold macro F1", macro_f1([rows[i] for i in dev], [predictions[i] for i in dev]))
    print(config, "pooled macro F1", macro_f1(rows, predictions, verbose=True))
    print("Training-only thresholds", tune_thresholds(records))


def train(directory, path, compare=False):
    train_rows = read_rows(directory / "train.csv", True)
    val = read_rows(directory / "val.csv", True)
    clean, groups = clean_split(train_rows, val)
    if compare:
        calibrate(clean, groups, V3_CONFIG)
        calibrate(clean, groups, DEFAULT_CONFIG)
    bundle = fit_bundle(clean, DEFAULT_CONFIG)
    evaluate(bundle, val, "validation")
    temporary = path.with_suffix(".tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(path)


def write_answer(path, rows, answers):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        for row, answer in zip(rows, answers, strict=True):
            if not answer or (answer != NONE and not any(
                answer in text for seller, text in row.messages if not seller
            )):
                raise ValueError("Invalid answer")
            writer.writerow([row.chat_id, answer])
    with temporary.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != ["chat_id", "target_price"]:
            raise ValueError("Invalid header")
        for row, answer, record in zip(rows, answers, reader, strict=True):
            if [row.chat_id, answer] != record:
                raise ValueError("CSV round-trip failed")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "predict", "all", "calibrate", "benchmark-v2"])
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--model", type=Path, default=Path("classifier.joblib"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    sources = {(args.data / name).resolve() for name in ("train.csv", "val.csv", "test.csv")}
    paths = [args.model.resolve(), args.output.resolve()]
    if sources.intersection(paths) or paths[0] == paths[1]:
        parser.error("Use distinct paths for the source data, model and predictions")
    if args.command in ("calibrate", "benchmark-v2"):
        clean, groups = clean_split(read_rows(args.data / "train.csv", True),
                                    read_rows(args.data / "val.csv", True))
        if args.command == "calibrate":
            calibrate(clean, groups, DEFAULT_CONFIG)
        else:
            benchmark(clean, groups)
    if args.command in ("train", "all"):
        train(args.data, args.model, args.compare)
    if args.command in ("predict", "all"):
        rows = read_rows(args.data / "test.csv", False)
        if len(rows) != 3349 or len({row.chat_id for row in rows}) != len(rows):
            raise ValueError("Expected 3349 unique test IDs")
        bundle = joblib.load(args.model)
        answers = [answer for answer, _ in predict(bundle, rows)]
        write_answer(args.output, rows, answers)
        print(args.output, len(answers), "NONE", answers.count(NONE))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
