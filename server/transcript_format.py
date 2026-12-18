"""Format spoken numbers only on ASR output, never on user-edited text."""
import re

_DIGITS = str.maketrans("零〇一二两三四五六七八九", "001223456789")
_CN_DIGIT = r"[零〇一二两三四五六七八九0-9]"
_CN_NUMBER = re.compile(
    rf"(?P<percent>百分之)?(?P<sign>负)?(?P<whole>(?:{_CN_DIGIT}|[十百千])+)"
    rf"(?:点(?P<fraction>{_CN_DIGIT}+))?"
)
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def _chinese(match):
    raw = match[0]
    whole = match["whole"].translate(_DIGITS)
    fraction = match["fraction"]
    before, after = match.string[:match.start()], match.string[match.end():]
    if not match["percent"] and not match["sign"]:
        # Avoid treating clock times, idioms and ordinary words as decimals or counts.
        if before.endswith("点") and after.startswith(("分", "刻")):
            return raw
        if after.startswith(("分之", "分为")) or (raw == "十" and after.startswith("分") and not after.startswith("分钟")):
            return raw
        if fraction and (after.startswith(("分", "刻", "滴", "十")) or before.endswith(("上午", "下午", "晚上"))):
            return raw
        if not fraction and not (
            before.endswith(("第", "编号", "学号", "等于", "答案是", "代码是"))
            or after.startswith(tuple("年月日号页章节题分秒元次米克岁倍度万亿班"))
            or len(whole) >= 3 and whole.isdigit()
            or match.string.strip("，。！？ ") == raw
        ):
            return raw
    if not whole.isdigit():
        total, digit, previous = 0, None, 10000
        for char in whole:
            if char.isdigit():
                if digit:
                    return raw
                digit = int(char)
            else:
                unit = _CN_UNITS[char]
                if unit >= previous or digit == 0 or (digit is None and (total or unit != 10)):
                    return raw
                total += (digit or 1) * unit
                previous, digit = unit, None
        if digit and previous > 10 and "0" not in whole:
            return raw  # 三百五 is ambiguous.
        whole = str(total + (digit or 0))
    return ("-" if match["sign"] else "") + whole + (
        "." + fraction.translate(_DIGITS) if fraction else ""
    ) + ("%" if match["percent"] else "")


_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_VALUES = {word: i for i, word in enumerate(_SMALL)}
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_VALUES.update({word: i * 10 for i, word in enumerate(_TENS, 2)})
_D = "(?:" + "|".join(_SMALL[:10]) + ")"
_PAIR = rf"(?:(?:{'|'.join(_TENS)})(?:[ -]{_D})?|{'|'.join(_SMALL)})"
_EN = re.compile(
    rf"(?<![a-z0-9_])(?P<whole>(?:{_D} hundred(?: (?:and )?{_PAIR})?|{_PAIR}|[0-9]+))"
    rf"(?: point (?P<fraction>{_D}(?: {_D})*))?(?P<percent> per ?cent)?(?![a-z0-9_])", re.I
)
_CODE = re.compile(
    rf"(?P<label>\b(?:code|pin|number|password|id)(?: is)?[: ]+|^(?={_D}(?:,? +{_D}){{2,}}[.!?]?$))"
    rf"(?P<digits>{_D}(?:,? +{_D})+)\b", re.I
)


def _english(match):
    whole = match["whole"].lower()
    if whole.isdigit():
        value = whole
    else:
        words = whole.replace("-", " ").split()
        numeric_context = re.search(
            r"\b(page|chapter|question|version|number|section|equals) $",
            match.string[:match.start()], re.I,
        )
        standalone = match.string.strip(" .!?").lower() == whole
        if len(words) == 1 and not (match["fraction"] or match["percent"] or numeric_context or standalone):
            return match[0]
        number = 0
        for word in words:
            if word == "hundred":
                number *= 100
            elif word != "and":
                number += _VALUES[word]
        value = str(number)
    if match["fraction"]:
        value += "." + "".join(str(_VALUES[w]) for w in match["fraction"].lower().split())
    return value + ("%" if match["percent"] else "")


def format_transcript(text):
    text = _CN_NUMBER.sub(_chinese, text)
    text = _CODE.sub(lambda m: m["label"] + "".join(
        str(_VALUES[w]) for w in m["digits"].lower().replace(",", "").split()), text)
    return _EN.sub(_english, text)


def segment_delta(previous, text):
    """Clients append this exact delta, including any necessary word boundary."""
    if previous and text and previous[-1].isascii() and text[0].isascii():
        if (previous[-1].isalnum() or previous[-1] in ".,!?;:%") and text[0].isalnum():
            return " " + text
    return text
