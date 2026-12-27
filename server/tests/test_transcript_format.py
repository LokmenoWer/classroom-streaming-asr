import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transcript_format import format_transcript, segment_delta


class TranscriptFormatTests(unittest.TestCase):
    def test_mixed_lesson(self):
        self.assertEqual(format_transcript("今天学习 Python 和 Java，打开第四十二页，版本是三点一四。"),
                         "今天学习 Python 和 Java，打开第42页，版本是3.14。")

    def test_dates_and_percentages(self):
        self.assertEqual(format_transcript("二零二六年十二月十八日，准确率百分之九十八点五。"),
                         "2026年12月18日，准确率98.5%。")
        self.assertEqual(format_transcript("负零点零五，第两千零七页"), "-0.05，第2007页")

    def test_only_explicit_classroom_references(self):
        self.assertEqual(format_transcript("翻到第四十二页，讲一元二次方程。这一次看第六章。"),
                         "翻到第42页，讲一元二次方程。这一次看第6章。")
        self.assertEqual(format_transcript("十月十日签订的双十协定，另见一九四六年六月。"),
                         "10月10日签订的双十协定，另见1946年6月。")

    def test_spoken_precision(self):
        self.assertEqual(format_transcript("版本号三点一零，误差百分之零点零零零零零一。"),
                         "版本号3.10，误差0.000001%。")
        self.assertEqual(format_transcript("负零点零五零"), "-0.050")

    def test_signed_percentages_fractions_and_explicit_answers(self):
        for spoken in ("负百分之三点零", "百分之负三点零"):
            self.assertEqual(format_transcript(spoken), "-3.0%")
        self.assertEqual(format_transcript("答案是三，结果是二十五。"), "答案是3，结果是25。")
        for text in ("负四分之三", "答案是三分之一", "结果是一样的", "肩负一项任务"):
            self.assertEqual(format_transcript(text), text)

    def test_english(self):
        self.assertEqual(format_transcript("Page forty-two. Three point one four percent."),
                         "Page 42. 3.14%.")
        self.assertEqual(format_transcript("Chapter five, page one hundred and twenty three."),
                         "Chapter 5, page 123.")
        self.assertEqual(format_transcript("翻到Page one thousand two hundred，读第七题。"),
                         "翻到Page 1200，读第7题。")
        self.assertEqual(format_transcript("One example on page two is 15 per cent."),
                         "One example on page 2 is 15%.")

    def test_identifiers_keep_leading_zeros(self):
        self.assertEqual(format_transcript("The code is zero, one, two, three."), "The code is 0123.")
        self.assertEqual(format_transcript("Zero one two three."), "0123.")
        self.assertEqual(format_transcript("学号零零一二三"), "学号00123")
        self.assertEqual(format_transcript("编号是〇〇七"), "编号是007")

    def test_preserves_ordinary_language_and_existing_numbers(self):
        for source in ("一个人一直在一起，一点一滴。", "下午三点十分，十分重要。", "三分之一",
                       "第一点一定要记住。", "九一八事变、赵一曼", "两组一分开就计时。",
                       "三三两两地讨论。", "第三百五页", "三五年后", "八到十倍",
                       "one of the best, someone, Python 3.14, 98.5%", "2026年12月18日", "一分为二"):
            with self.subTest(source=source):
                self.assertEqual(format_transcript(source), source)

    def test_boundaries(self):
        self.assertEqual(segment_delta("Hello", "world"), " world")
        self.assertEqual(segment_delta("Hello.", "Next"), " Next")
        self.assertEqual(segment_delta("第", "42页"), "42页")
        self.assertEqual(segment_delta("already ", "spaced"), "spaced")
