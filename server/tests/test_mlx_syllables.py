"""Cross-check short acoustic completions without a model or GPU."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio import SAMPLE_RATE
from mlx_phrases import verify_phrase


class SyllableTests(unittest.TestCase):
    def review(self, parts, index, alt, *, gap=.5, context="", disagree=None, changed=-1,
               seconds=12, ambiguous=False, draft="仅用于初次识别"):
        vocab = list(dict.fromkeys([*parts, alt, "啊", "。", "错误"]))
        tk = SimpleNamespace(decode=lambda ids: "".join(vocab[k] for k in ids))
        tokens = [vocab.index(x) for x in parts]
        baseline = tokens[:]
        levels = [(k, k, 9.) for k in tokens]
        levels[index] = tokens[index], vocab.index(alt), gap
        if ambiguous:
            levels[-3] = tokens[-3], vocab.index("啊"), .25
        if changed >= 0:
            levels[changed] = vocab.index("错误"), 0, 9.
        heard = []

        def check(signal, prefix, complete, ids, **options):
            # The off-model prefix must terminate before the disputed token.
            self.assertEqual(prefix, baseline[max(index - 9, 0):index])
            self.assertEqual(options["limit"], len(ids))
            self.assertGreater(options["first_min"], 0.)
            self.assertGreater(options["rest_min"], 0.)
            self.assertTrue(complete(tk.decode(ids)))
            self.assertFalse(complete(tk.decode(ids[:1])))
            heard.append((tk.decode(ids), len(signal)))
            if len(heard) == disagree:
                return "", (ids[0], vocab.index("错误"))
            return tk.decode(ids), ids

        audio = np.zeros(seconds * SAMPLE_RATE, dtype=np.float32)
        w = SimpleNamespace(audio=audio, tokenizer=tk, context=context, read_until=check)
        result = verify_phrase(w, tokens, levels, draft)
        self.assertEqual(tokens, baseline)
        self.assertFalse(np.any(audio))
        if result == tokens:
            self.assertIs(result, tokens)
        return tk.decode(result), heard

    def test_two_distinct_grades_require_both_readings_and_the_same_suffix(self):
        parts = ["按", "B", "级", "和", "BB", "级", "，", "B", "级", "的", "要求"]
        for margin in (2.5, 2.75, 3.0):
            updated, readings = self.review(parts, 7, "BB", gap=margin)
            self.assertEqual(updated, "按B级和BB级，BB级的要求")
            self.assertEqual([s for s, _ in readings], ["BB级"] * 2)
        for args in (dict(gap=3.25), dict(disagree=1), dict(disagree=2),
                     dict(changed=8), dict(context="BB级")):
            self.assertEqual(self.review(parts, 7, "BB", **args)[0], "".join(parts))
        for i, value in ((1, "C"), (4, "A"), (8, "组"), (9, "2")):
            changed = parts.copy()
            changed[i] = value
            self.assertEqual(self.review(changed, 7, "BB"), ("".join(changed), []))

    def test_keep_punctuation_and_every_existing_token(self):
        a = ["我们", "开始", "，", "下节", "继续", "。"]
        one = self.review(a, 2, "啊", gap=1.)
        self.assertEqual(one[0], "我们开始啊，下节继续。")
        self.assertEqual([s for s, _ in one[1]], ["啊，"] * 2)
        b = ["我们", "学过", "啊", "。", "下面", "复习"]
        two = self.review(b, 2, "了", gap=1.5)
        self.assertEqual(two[0], "我们学过了啊。下面复习")
        self.assertEqual([s for s, _ in two[1]], ["了啊"] * 2)

    def test_strong_draft_fillers_skip_duplicate_probes(self):
        parts = ["我们", "开始", "。", "下节", "继续", "。"]
        self.assertEqual(self.review(parts, 2, "啊", draft="开始啊下节"), ("".join(parts), []))

    def test_no_repair_when_either_window_changes_the_next_token(self):
        parts = ["下面", "讲解", "这", "章节", "重点", "。"]
        new, heard = self.review(parts, 2, "这个")
        self.assertEqual(new, "下面讲解这个章节重点。")
        self.assertEqual([s for s, _ in heard], ["这个章节"] * 2)
        self.assertNotEqual(heard[0][1], heard[1][1])
        for n in (1, 2):
            text, probes = self.review(parts, 2, "这个", disagree=n)
            self.assertEqual((text, len(probes)), ("".join(parts), n))

    def test_parallel_terms_need_existing_spelling_and_suffix(self):
        parts = ["刚才", "说过", "原子核和细胞核", "，", "原子", "和", "细胞核", "分别", "举例"]
        new, probes = self.review(parts, 4, "原子核", gap=2.5)
        self.assertEqual(new, "刚才说过原子核和细胞核，原子核和细胞核分别举例")
        self.assertEqual(len(probes), 2)
        for i, text in ((2, "例题"), (2, "原子核"), (5, "在"), (6, "细胞膜")):
            other = parts[:]
            other[i] = text
            self.assertEqual(self.review(other, 4, "原子核", gap=2.5), ("".join(other), []))

    def test_unsupported_edits_and_vulnerable_contexts_skip_inference(self):
        parts = ["请看", "屏幕", "这", "图案", "，", "各位", "同学"]
        for change in (
            dict(gap=.75), dict(gap=float("nan")), dict(draft=""),
            dict(seconds=7), dict(ambiguous=True), dict(context="屏幕这图案"),
            dict(changed=2), dict(changed=3),
        ):
            self.assertEqual(self.review(parts, 2, "这个", **change), ("".join(parts), []))
        for before, old, after, alt in (
            ("注意", "三", "步骤", "三个"), ("注意", "这", "五项", "这个"),
            ("注意", "这", "个字", "这个"), ("注意", "这", "名称", "不是"),
            ("这个", "节奏", "变化", "的节奏了"), ("请看", "描写", "风景", "描不写"),
            ("注意", "这", "儿子", "这儿"), ("注意", "这", "公式", "这是"),
            ("数量", "大于", "变量", "大的于"), ("注意", "啊", "，", "了"),
        ):
            x = ["老师", before, old, after, "请看", "下页"]
            self.assertEqual(self.review(x, 2, alt), ("".join(x), []))


if __name__ == "__main__":
    unittest.main()
