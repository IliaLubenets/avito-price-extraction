"""Признаки кандидатов для классификатора."""
import patterns


def add_words(features, prefix, words, pairs=False):
    for word in words:
        features[prefix + word] = 1
    if pairs:
        for first, second in zip(words, words[1:]):
            features[prefix + first + " " + second] = 1


def comparison_group(span):
    if span.currency.startswith(("доллар", "$")):
        return "usd"
    if span.currency == "€":
        return "eur"
    if span.scale or span.currency or span.value >= 1000:
        return "rub"
    return "unknown"


def context_features(data, text, span, choices, vertical, chars):
    left = text[:span.start].casefold().rstrip()
    right = text[span.end:].casefold().lstrip()
    numeric_form = str(span.value) if patterns.SLANG.search(span.raw) else span.raw
    data["digits_" + str(min(8, sum(c.isdigit() for c in numeric_form)))] = 1
    data["magnitude_" + vertical + str(span.value.adjusted())] = 1
    data["short_reply"] = len(left) + len(right) < 4
    data["question"] = right.startswith("?")
    data["budget"] = bool(patterns.BUDGET.search(left[-40:]))
    data["offer"] = bool(patterns.OFFER.search(left[-25:] + " " + right[:25]))
    data["other_unit"] = bool(patterns.OTHER_UNIT.match(right))
    data["rejected"] = bool(patterns.REJECTED.match(right))
    data["cost"] = bool(patterns.COST.search(left))
    for occurrences in choices.values():
        for other in occurrences:
            if other.message_index == span.message_index or not other.value:
                continue
            if comparison_group(span) != comparison_group(other):
                continue
            if other.value * 6 <= span.value * 10 <= other.value * 15:
                direction = "later" if span.message_index > other.message_index else "earlier"
                relation = "equal"
                if span.value != other.value:
                    relation = "higher" if span.value > other.value else "lower"
                data[direction + "_" + relation] = 1
    if chars:
        window = patterns.DIGITS.sub("0", left[-18:] + "@" + right[:18])
        for n in (3, 4):
            for start in range(len(window)-n+1):
                data["char_" + window[start:start+n]] = 0.35


def intent_features(data, messages, span, vertical):
    i = span.message_index
    text = messages[i][1].casefold()
    left = text[:span.start].rstrip()[-55:]
    right = text[span.end:].lstrip()[:55]
    previous = messages[i-1][1].casefold()[-110:] if i and messages[i-1][0] else ""
    reply = messages[i+1][1].casefold()[:110] if i+1 < len(messages) and messages[i+1][0] else ""
    context = left + " # " + right
    for label, pattern in patterns.INTENT_PATTERNS.items():
        if pattern.search(context):
            data["intent_" + label] = 1
            data[vertical + "_" + label] = 1
    flags = {
        "ask_budget": patterns.ASK_BUDGET.search(previous),
        "seller_declines": patterns.SELLER_DECLINES.search(reply),
        "seller_counter": patterns.SELLER_COUNTER.fullmatch(reply),
        "quoted": bool(span.raw in previous and patterns.DIGITS.search(span.raw)),
        "price_preposition": patterns.PRICE_PREPOSITION.search(left),
        "nonprice_unit": patterns.NONPRICE_UNIT.match(right),
        "latin_model": patterns.LATIN_MODEL.search(left),
        "bare": not left and not right.strip(" .!?"),
        "small": span.value < 10 and not span.scale,
        "rounded": span.value >= 50 and span.value % 50 == 0,
        "year": 1950 <= span.value <= 2035,
        "currency_or_scale": span.scale or span.currency,
        "end_question": right.startswith("?"),
        "interval": span.is_range,
    }
    for label, active in flags.items():
        if active:
            data["role_" + label] = 1
            data[vertical + "_role_" + label] = 1
    for side, part in (("l", left), ("r", right), ("prev", previous), ("reply", reply)):
        words = patterns.RUSSIAN_WORD.findall(part)
        for word in (words[-4:] if side in ("l", "prev") else words[:4]):
            data[side + "_stem_" + word[:5]] = 0.6


def features(vertical, messages, choices, full):
    tokens = [patterns.WORD.findall(text.casefold()) for _, text in messages]
    count = len(choices) - 1
    for raw, spans in choices.items():
        data = {}
        if full:
            data[vertical + ("_price" if spans else "_none")] = 1
        if not spans:
            data.update(none=1, none_count=count)
            for i, (seller, _) in enumerate(messages):
                if not seller:
                    add_words(data, "none_", tokens[i])
            yield data
            continue

        first = spans[0]
        slang = bool(patterns.SLANG.search(raw))
        form = str(first.value) if slang else raw.casefold()
        data.update(scale=bool(first.scale) and not slang, currency=bool(first.currency),
                    decimal=first.value % 1 != 0, interval=any(s.is_range for s in spans),
                    word_price=form[0].isalpha(), final_dot=raw.endswith("."))
        data["format_" + patterns.DIGITS.sub("#", form)] = 1
        for span in spans:
            i = span.message_index
            seller, text = messages[i]
            assert not seller and text[span.start:span.end] == raw
            if full == "intent":
                intent_features(data, messages, span, vertical)
            if full in ("context", "chars", "intent"):
                local = {}
                context_features(local, text, span, choices, vertical, full != "context")
                data.update({key: value for key, value in local.items() if value})
            left = patterns.WORD.findall(text[:span.start].casefold())[-5:]
            right = patterns.WORD.findall(text[span.end:].casefold())[:5]
            add_words(data, "left_", left, True)
            add_words(data, "right_", right, True)
            data["before_" + (left[-1] if left else "<start>")] = 1
            data["after_" + (right[0] if right else "<end>")] = 1
            if full:
                for j, prefix in ((i-1, "prev_"), (i+1, "next_")):
                    if 0 <= j < len(messages):
                        role = "seller_" if messages[j][0] else "buyer_"
                        add_words(data, prefix + role, tokens[j])
        if full:
            last_index = max(1, len(messages)-1)
            data.update(first=first.message_index / last_index,
                        last=spans[-1].message_index / last_index,
                        mentions=len(spans), count=count)
            group = comparison_group(first)
            for other, occurrences in choices.items():
                if not occurrences or other == raw:
                    continue
                candidate = occurrences[0]
                if group == "unknown" or comparison_group(candidate) != group:
                    data["uncertain"] = 1
                elif candidate.value > first.value:
                    data["has_larger"] = 1
                elif candidate.value < first.value:
                    data["has_smaller"] = 1
        yield data
