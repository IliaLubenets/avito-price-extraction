"""Candidate spans and features. All offsets refer to original message text."""
import re
from dataclasses import dataclass
from decimal import Decimal

NONE = "NONE"
WORD = re.compile(r"\w+")
NUMBER = r"(?:\d{1,4}(?:[ \u00a0\u202f.]\d{3})+(?!\d)|\d+)(?:[.,'’]\d+)?"
SCALE = r"(?:миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|тысяч[аиу]?|тыс|тыщ[аиу]?|косар(?:ь|я|ей)|[ктkmм])"
CURRENCY = r"(?:рублей|рубля|рубль|руб|р|₽|\$|€|доллар(?:а|ов)?)"
WORDS = {
    "один": 1, "одну": 1, "полторы": 1.5, "полтора": 1.5, "две": 2,
    "два": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7,
    "восемь": 8, "девять": 9, "десять": 10, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "сто": 100, "двести": 200, "триста": 300, "пятьсот": 500,
    "тысяча": 1000, "тысячу": 1000, "тыщу": 1000, "миллион": 1000000,
    "лям": 1000000, "полмиллиона": 500000,
    "косарь": 1000, "косарик": 1000, "пятихатка": 500, "пятихатку": 500,
    "сотка": 100, "сотку": 100, "полтинник": 50, "десятку": 10,
    "трехсот": 300, "трёхсот": 300, "четыреста": 400, "шестьсот": 600,
    "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
}
for hundreds in "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split():
    for tens in "десять двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split():
        WORDS[hundreds + " " + tens] = WORDS[hundreds] + WORDS[tens]
SLANG = re.compile(r"косар|пятихат|сотк|полтинник|десятку", re.I)
AMOUNT = re.compile(
    rf"(?P<number>{NUMBER}|(?<!\w)(?:{'|'.join(sorted(WORDS, key=len, reverse=True))})(?!\w))"
    rf"(?:\s*(?P<scale>{SCALE})(?=\.|\s|{CURRENCY}|\W|$))?"
    rf"(?:\.?\s*(?P<currency>{CURRENCY})(?![а-яa-z]))?", re.I
)
RANGE = re.compile(r"\s*(?:[-–—]|до)\s*", re.I)
EXTRA_COST = re.compile(
    r"\b(?:доставк[ауи]|доплат[ауые]|скидк[ауи]|скинете|сбросите)"
    r"\s*(?:(?:за|на|в размере|стоит)\s+)?$", re.I
)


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
    if number in WORDS:
        value = Decimal(str(WORDS[number]))
    else:
        compact = "".join(number.split()).replace("’", ".").replace("'", ".")
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", compact):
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
        matches = list(AMOUNT.finditer(text))
        skip_tail = False
        for pos, match in enumerate(matches):
            if skip_tail:
                skip_tail = False
                continue
            if EXTRA_COST.search(text[:match.start()]) and not re.search(
                r"\b(?:с доставкой|со скидкой|с доплатой)\b", text[max(0, match.start()-22):match.start()], re.I
            ):
                continue
            # In an ascending range the upper endpoint carries the shared unit.
            if pos + 1 < len(matches) and RANGE.fullmatch(text[match.end():matches[pos+1].start()]):
                continue
            is_range = pos > 0 and bool(RANGE.fullmatch(text[matches[pos-1].end():match.start()]))
            number, scale, currency = (part.casefold() if part else "" for part in match.groups())
            value = number_value(number, scale)
            # Compound prices such as "2 млн 400" and "миллион сто".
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
    numeric_form = str(span.value) if SLANG.search(span.raw) else span.raw
    data["digits_" + str(min(8, sum(c.isdigit() for c in numeric_form)))] = 1
    data["magnitude_" + vertical + str(span.value.adjusted())] = 1
    data["short_reply"] = len(left) + len(right) < 4
    data["question"] = right.startswith("?")
    data["budget"] = bool(re.search(r"бюджет|предел|потолок|максим|на руках|располага|рассчитыва|не дороже|до$", left[-40:]))
    data["offer"] = bool(re.search(r"предлож|готов|куплю|заберу|отдад|возьму|договор|по рукам|дам\b", left[-25:] + " " + right[:25]))
    data["other_unit"] = bool(re.match(r"(?:км|шт|час|соток|лет|год|%|м2|минут|кг)\b", right))
    data["rejected"] = bool(re.match(r"(?:не готов|дорого|не могу|не возьму)", right))
    data["cost"] = bool(re.search(r"(?:скидк|доплат|доставк|ремонт|скинет)\w*.{0,8}$", left))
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
        # Local character fragments generalize across endings and misspellings.
        window = re.sub(r"\d+", "0", left[-18:] + "@" + right[:18])
        for n in (3, 4):
            for start in range(len(window)-n+1):
                data["char_" + window[start:start+n]] = 0.35


def intent_features(data, messages, span, vertical):
    """Local price role and the question or reply on either side of the offer."""
    i = span.message_index
    text = messages[i][1].casefold()
    left = text[:span.start].rstrip()[-55:]
    right = text[span.end:].lstrip()[:55]
    previous = messages[i-1][1].casefold()[-110:] if i and messages[i-1][0] else ""
    reply = messages[i+1][1].casefold()[:110] if i+1 < len(messages) and messages[i+1][0] else ""
    context = left + " # " + right
    patterns = {
        "limit": r"бюджет|потолок|максим|предел|рассчитыва|располага|на руках|уложи|не (?:более|дороже)|крайня|в районе|цену вижу",
        "trade": r"договор|уступ|торг|отдад|отдаш|отдаете|продад|соглас|рассмотр|по рукам|сойдет|забра|купить|забер|возьм|куплю",
        "cash": r"налич|на карт|сегодня|сразу|завтра|приед|могу дать|готов отдать",
        "other_offer": r"наш[её]л|предложили|в другом|на сайте|у других|в объявлен|мне предлагают|за такие|вы писали",
        "negative": r"дорог|не готов|не могу|не подходит|нет столько|не потяну|не вариант|многовато",
        "selling": r"хочу продать|продаю|сдать|отдам за|выкупаете|выкупите|скупаете",
        "expenses": r"доплат|скидк|сброс|скинет|ремонт|доставка|предоплат",
    }
    for label, pattern in patterns.items():
        if re.search(pattern, context):
            data["intent_" + label] = 1
            data[vertical + "_" + label] = 1
    flags = {
        "ask_budget": re.search(r"бюджет|сколько|сумм|предлаг|цен[ау]|рассчитыва|за что", previous),
        "seller_declines": re.search(r"^нет\b|мало|не интерес|не отдам|не готов|не продам|не устра|дороже|дешев|край|миним|низк|смешно", reply),
        "seller_counter": re.fullmatch(r"[\d ,.₽ктр!?]+", reply),
        "quoted": bool(span.raw in previous and re.search(r"\d", span.raw)),
        "price_preposition": re.search(r"\b(?:за|до|по|дам|есть|даю|предлагаю|хотя бы|хочу|готов|около|максимум)$", left),
        "nonprice_unit": re.match(r"(?:человек|лет|год|км|час|мин|шт|дн|рублей скид|мес|соток|кг|кв|раз|дня|метр|см|мм|комнат|числа|минут|тонн|штук)\b|[:/%]", right),
        "latin_model": re.search(r"[a-z]{2,}$", left),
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
        words = re.findall(r"[а-яё]{3,}", part)
        for word in (words[-4:] if side in ("l", "prev") else words[:4]):
            data[side + "_stem_" + word[:5]] = 0.6


def features(vertical, messages, choices, full):
    tokens = [WORD.findall(text.casefold()) for _, text in messages]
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
        # Share numeric features with rare colloquial amounts, keeping the original quote.
        slang = bool(SLANG.search(raw))
        form = str(first.value) if slang else raw.casefold()
        data.update(scale=bool(first.scale) and not slang, currency=bool(first.currency),
                    decimal=first.value % 1 != 0, interval=any(s.is_range for s in spans),
                    word_price=form[0].isalpha(), final_dot=raw.endswith("."))
        data["format_" + re.sub(r"\d+", "#", form)] = 1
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
            left = WORD.findall(text[:span.start].casefold())[-5:]
            right = WORD.findall(text[span.end:].casefold())[:5]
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
