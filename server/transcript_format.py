"""Format explicit numbers in new ASR segments, leaving user edits untouched."""
import re

from cn2an import cn2an
from text_to_num import Token, find_numbers, text2num

_DIGIT = r"[零〇一二三四五六七八九]"
_INTEGER = r"[零〇一二两三四五六七八九十百千万亿]+"
_DECIMAL = rf"{_INTEGER}点{_DIGIT}+"
_MONTH = rf"{_INTEGER}月"
_DAY = rf"{_INTEGER}[日号]"

# Match complete expressions so ordinary words and names stay intact.
_CHINESE = re.compile(rf"""
    (?P<year>(?<!{_DIGIT}){_DIGIT}{{4}}年) (?:{_MONTH}(?:{_DAY})?)*
  | {_MONTH}{_DAY}
  | (?P<code>学号|编号|代码) 是? {_DIGIT}+
  | 第{_INTEGER}[页章节题]
  | (?P<percent>负?百分之|百分之负) {_INTEGER}(?:点{_DIGIT}+)?
  | (?<![肩担背辜胜欺])负 (?!{_INTEGER}分之) {_INTEGER}(?:点{_DIGIT}+)?
  | (?:版本是|版本号|等于|答案是|结果是|圆周率是) {_DECIMAL}
  | (?:等于|答案是|结果是) {_INTEGER} (?=[，,。！？!?；;\s]|$)
  | ^{_DECIMAL}(?=[。！？ ]*$)
""", re.VERBOSE)


def _chinese(match: re.Match) -> str:
    field = match[0]
    if match["year"] or match["code"]:
        field = re.sub(rf"{_DIGIT}+", lambda m: cn2an(m[0], "direct"), field, count=1)

    # Keep fractional digits as text, including trailing zeros.
    whole, _, fraction = field.replace("百分之", "").partition("点")
    try:
        result = re.sub(_INTEGER, lambda m: str(cn2an(m[0].replace("两", "二"))), whole)
    except ValueError:
        return match[0]  # Ambiguous spoken number, e.g. 三百五.
    if fraction:
        result += "." + cn2an(fraction, "direct")
    return result.replace("负", "-") + ("%" if match["percent"] else "")


_LABELS = {"page", "chapter", "question", "section", "version", "number", "equals"}
_PERCENT = r" +per ?cent\b"
_WORD_DIGIT = r"(?:zero|one|two|three|four|five|six|seven|eight|nine)"
_CODE = re.compile(
    rf"(\b(?:code|pin|id|number|password)(?: is)?[: ]+|^)"
    rf"({_WORD_DIGIT}(?:,? +{_WORD_DIGIT})+)\b", re.I | re.ASCII,
)


def _code(match: re.Match) -> str:
    label, digits = match.groups()
    words = digits.replace(",", "").split()
    if not label and (len(words) < 3 or match.string.strip(" .!?") != digits):
        return match[0]
    return label + "".join(str(text2num(word, "en")) for word in words)


class _Word(str, Token):
    def text(self):
        return str(self)


def _english(text: str) -> str:
    text = _CODE.sub(_code, text)
    words = list(re.finditer(r"[a-zA-Z]+(?:-[a-zA-Z]+)*|\S", text))
    numbers = find_numbers([_Word(w[0]) for w in words], "en", threshold=0)
    # Work backwards to keep token offsets valid and preserve original spacing.
    for number in reversed(numbers):
        start, end = words[number.start].start(), words[number.end - 1].end()
        label = words[number.start - 1][0].lower() if number.start else ""
        if label in _LABELS or "." in number.text or re.match(_PERCENT, text[end:], re.I | re.ASCII):
            text = text[:start] + number.text + text[end:]
    return re.sub(rf"(?<=\d){_PERCENT}", "%", text, flags=re.I | re.ASCII)


def format_transcript(text: str) -> str:
    text = _CHINESE.sub(_chinese, text)
    return _english(text) if re.search(r"[a-zA-Z]", text) else text


def segment_delta(previous, text):
    """Clients append this exact delta, including any necessary word boundary."""
    if previous and text and previous[-1].isascii() and text[0].isascii():
        if (previous[-1].isalnum() or previous[-1] in ".,!?;:%") and text[0].isalnum():
            return " " + text
    return text
