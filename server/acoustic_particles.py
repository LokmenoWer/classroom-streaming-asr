"""Disambiguate the neutral particle de in a confirmed stretch of speech.

Both spellings must come from the same decoding decision. The acoustic
timeline fixes the position and the surrounding words, not the orthography.
Never change the number of syllables, punctuation or lexical uses of 得/地.
"""
import re
from functools import lru_cache
from itertools import pairwise

if __package__:
    from .acoustic_timeline import _HAN, _strength, _PROTECTED
else:
    from acoustic_timeline import _HAN, _strength, _PROTECTED


@lru_cache(maxsize=1)
def _lexicon():
    # The POS tagger constructs a complete word index and an HMM. Here only
    # a few individual dictionary entries are needed for a whole lecture.
    try:
        import jieba
        with jieba.get_dict_file() as stream:
            return b"\n" + stream.read()
    except (ImportError, AttributeError, OSError):
        return b""


def _tag(word):
    records = _lexicon()
    key = b"\n" + word.encode() + b" "
    at = records.find(key)
    if at >= 0:
        start = at + len(key)
        fields = records[start:start + 40].partition(b"\n")[0].split()
        if len(fields) == 2 and fields[0].isdigit():
            return fields[1]
    return b""


def _word(side, left=False):
    for width in range(min(3, len(side)), 0, -1):
        word = side[-width:] if left else side[:width]
        tag = _tag(word)
        if tag:
            return word, tag
    return "", b""


_DEGREE = re.compile(
    r"(?:很|比较|特别|非常|更|最|太|极|颇|真|挺|稍微|相当|尤其|十分|格外|蛮)"
    r"([一-鿿]{1,3}?)[啊呀嘛呢吧]?"
)


def _role(left, right, particle):
    """Restrict 得 to clause-final degree complements and 地 to adverbials."""
    before, tag = _word(left, True)
    if particle == "地":
        if tag != b"ad" or len(before) < 2:
            return False
        verb, tag = _word(right)
        prefix = left[:-len(before)]
        predicate = prefix.endswith(tuple("敢会能要需将得已再")) or right[len(verb):].startswith("了")
        return predicate and tag == b"v" and len(verb) >= 2 and len(right) > len(verb)
    if tag != b"v":
        return False
    degree = _DEGREE.fullmatch(right)
    return bool(degree and _tag(degree[1]) in (b"a", b"ad", b"z"))


def _confirmed(key, track):
    """An unambiguous five-syllable sequence, including the disputed sound."""
    spoken = track.words
    at = spoken.find(key)
    if at < 0 or at != spoken.rfind(key):
        return False
    peaks = track.peaks[at:at + len(key)]
    return (_strength(peaks)[0] >= -.6 and peaks[0].frame >= 0
            and peaks[-1].frame < track.frames
            and all(1 <= b.frame - a.frame <= 10 for a, b in pairwise(peaks)))


def spell_particles(text, words, offsets, rivals, draft, track, context):
    changes = {}
    for start, size, candidate, gap in rivals:
        if (not 0 <= gap <= 4 or not 1 <= len(candidate) <= 3 or size != 1
                or start < 0 or start + len(candidate) > len(words)):
            continue
        previous = words[start:start + len(candidate)]
        differences = [i for i, (x, y) in enumerate(zip(previous, candidate)) if x != y]
        if len(differences) != 1:
            continue
        i, particle = start + differences[0], candidate[differences[0]]
        if not 2 <= i < len(words) - 2 or words[i] != "的" or particle not in "地得":
            continue
        # For a complement the runner-up must actually bind 得 to an
        # adjacent word in the same token. Never turn a lone 的 into 得.
        if particle == "得" and len(candidate) == 1:
            continue
        at = offsets[i]
        key = words[i - 2:i + 3]
        changed = key[:2] + particle + key[3:]
        if (text[at - 2:at + 3] != key or not _HAN.fullmatch(key)
                or words.find(key) != words.rfind(key)
                or key in context or changed in context
                or particle == "地" and key not in draft
                or any(p.search(key) for p in _PROTECTED)
                or not _confirmed(key, track)):
            continue
        left = text[max(0, at - 3):at]
        right = re.match("[一-鿿]+", text[at + 1:])[0]
        if _role(left, right, particle):
            if at in changes and changes[at] != particle:
                return text
            changes[at] = particle
    if not changes:
        return text
    return "".join(changes.get(i, ch) for i, ch in enumerate(text))
