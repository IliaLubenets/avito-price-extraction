"""Поиск цен в репликах покупателя с сохранением границ исходного текста."""
from dataclasses import dataclass
from decimal import Decimal

import patterns

NONE = "NONE"


@dataclass(frozen=True)
class Span:
    message_index: int
    start: int
    end: int
    raw: str
    value: Decimal
    scale: str
    currency: str
    is_range: bool


def number_value(number, scale):
    if number in patterns.NUMBER_WORDS:
        value = Decimal(str(patterns.NUMBER_WORDS[number]))
    else:
        compact = "".join(number.split()).replace("’", ".").replace("'", ".")
        if patterns.GROUPED_NUMBER.fullmatch(compact):
            compact = compact.replace(".", "")
        value = Decimal(compact.replace(",", "."))
    if scale:
        value *= 1000000 if scale.startswith(("м", "m", "лям")) else 1000
    return value


def candidates(messages):
    choices = {}
    for index, (seller, text) in enumerate(messages):
        if seller:
            continue
        matches = list(patterns.AMOUNT.finditer(text))
        skip_tail = False
        for pos, match in enumerate(matches):
            if skip_tail:
                skip_tail = False
                continue
            if patterns.EXTRA_COST.search(text[:match.start()]):
                prefix = text[max(0, match.start() - 22):match.start()]
                if not patterns.INCLUDED_COST.search(prefix):
                    continue
            if pos + 1 < len(matches) and patterns.RANGE.fullmatch(text[match.end():matches[pos+1].start()]):
                continue
            is_range = pos > 0 and bool(patterns.RANGE.fullmatch(text[matches[pos-1].end():match.start()]))
            number, scale, currency = (part.casefold() if part else "" for part in match.groups())
            value = number_value(number, scale)
            if pos + 1 < len(matches) and value >= 1000000 and not currency:
                tail = matches[pos+1]
                if text[match.end():tail.start()].isspace() and (
                    scale.startswith(("м", "лям")) or number == "миллион"
                ):
                    part = number_value(tail["number"].casefold(), "")
                    tail_scale = (tail["scale"] or "").casefold()
                    if 0 < part < 1000 and not tail_scale.startswith(("м", "m", "лям")):
                        raw = text[match.start():tail.end()]
                        combined = Span(index, match.start(), tail.end(), raw,
                                        value + part * 1000, "млн", tail["currency"] or "", False)
                        choices.setdefault(raw, []).append(combined)
                        skip_tail = True
                        continue
            ends = [match.end()]
            if (scale or currency) and text[match.end():].startswith("."):
                ends.append(match.end() + 1)
            for end in ends:
                raw = text[match.start():end]
                span = Span(index, match.start(), end, raw, value, scale, currency, is_range)
                choices.setdefault(raw, []).append(span)
    choices[NONE] = []
    return choices
