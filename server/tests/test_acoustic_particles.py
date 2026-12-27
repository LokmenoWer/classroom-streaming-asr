"""Only respell a confirmed neutral particle, never generate extra speech."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustic_particles as p
from acoustic_timeline import Peak, Reading
from semantic import normalize_words_with_offsets

SAMPLE = "大家都说她写的很漂亮。"
ADVERB = "我们会认真地检查结果。"
LEXICON = "写 100 v\n漂亮 10 a\n认真 45 ad\n检查 300 v\n准备 12 v\n".encode()


def reading(words):
    peaks = tuple(Peak(c, i * 3, -.1, 3.) for i, c in enumerate(words))
    return Reading(len(words) * 3, peaks)


def check(text, proposal="写得", start=-1, *, at=None, gap=2., track=None, draft=None,
          context="", size=1):
    words, offsets = normalize_words_with_offsets(text)
    at = words.index("的") if at is None else at
    rivals = [(at + start, size, proposal, gap)]
    return p.spell_particles(text, words, offsets, rivals,
                             words if draft is None else draft,
                             track or reading(words), context)


class ParticleTests(unittest.TestCase):
    def setUp(self):
        lex = patch.object(p, "_lexicon", return_value=b"\n" + LEXICON)
        lex.start()
        self.addCleanup(lex.stop)

    def test_only_replace_the_confirmed_character_in_either_tokenization(self):
        source = "同学们说，" + SAMPLE
        expected = source.replace("的", "得")
        self.assertEqual(check(source), expected)
        self.assertEqual(check(source, "得很", 0), expected)
        self.assertEqual(len(source), len(expected))

    def test_keep_nominal_phrases_and_independent_character_choices(self):
        for x in ("大家都说她写的很漂亮的信。", "大家都说她写的很漂亮吗？",
                  "大家都说她写的，很漂亮。", "大家都说她写的很漂亮书法。"):
            self.assertEqual(check(x), x)
        for token, offset in (("得", 0), ("读得", -1), ("得更", 0), ("写地", -1)):
            self.assertEqual(check(SAMPLE, token, offset), SAMPLE)
        self.assertEqual(check(SAMPLE, gap=4.1), SAMPLE)
        self.assertEqual(check(SAMPLE, gap=float("nan")), SAMPLE)
        self.assertEqual(check(SAMPLE, size=2), SAMPLE)

    def test_candidates_are_not_allowed_to_cross_speaker_pauses_or_quotes(self):
        for text in ("这是她写，的很漂亮。", "这是她写的“很漂亮”。", "大家说她写的很 漂亮。"):
            self.assertEqual(check(text), text)

    def test_adverb_needs_a_verb_and_the_spoken_phrase_in_the_draft(self):
        source = ADVERB.replace("地", "的")
        self.assertEqual(check(source, "地", 0), ADVERB)
        self.assertEqual(check(source, "地", 0, draft="其他内容"), source)
        for text in ("这是认真的检查结果。", "我们会认真的同学们。", "我们会认真的检查。"):
            self.assertEqual(check(text, "地", 0), text)

    def test_context_or_unknown_word_classes_preserve_the_original(self):
        for word in ("她写的很漂", "她写得很漂"):
            self.assertEqual(check(SAMPLE, context=word), SAMPLE)
        with patch.object(p, "_lexicon", return_value=b""):
            self.assertEqual(check(SAMPLE), SAMPLE)

    def test_unique_nearby_acoustic_support_is_required(self):
        words, _ = normalize_words_with_offsets(SAMPLE)
        for track in (reading(words + words), reading(words.replace("的", "就")),
                      reading(words)._replace(frames=2)):
            self.assertEqual(check(SAMPLE, track=track), SAMPLE)
        orig = reading(words)
        for change in ({"frame": 1}, {"logp": -2.}, {"margin": float("nan")}):
            peaks = list(orig.peaks)
            i = words.index("的")
            peaks[i] = peaks[i]._replace(**change)
            self.assertEqual(check(SAMPLE, track=orig._replace(peaks=tuple(peaks))), SAMPLE)
        self.assertEqual(check(SAMPLE + SAMPLE), SAMPLE + SAMPLE)


if __name__ == "__main__":
    unittest.main()
