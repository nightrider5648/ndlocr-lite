import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ruby_align import align_ruby_to_base, split_ruby_lines, split_segments, prepare_ruby_crop  # noqa: E402


def make_root(*lines):
    page = ET.Element("PAGE")
    for attrs in lines:
        ET.SubElement(page, "LINE", {k: str(v) for k, v in attrs.items()})
    return page


class SplitSegmentsTest(unittest.TestCase):
    def test_merges_small_gaps_and_splits_large(self):
        mask = [False] + [True] * 5 + [False] * 2 + [True] * 5 + [False] * 20 + [True] * 4
        self.assertEqual(split_segments(mask, min_gap=5), [(1, 13), (33, 37)])


class SplitRubyLinesTest(unittest.TestCase):
    def test_splits_box_at_large_gap(self):
        img = np.full((200, 60, 3), 255, np.uint8)
        img[10:40, 10:30] = 0    # 1つめのルビ
        img[120:150, 10:30] = 0  # 2つめのルビ(隙間は十分大きい)
        root = make_root({"TYPE": "ルビ", "X": 0, "Y": 0, "WIDTH": 40, "HEIGHT": 190})
        self.assertEqual(split_ruby_lines(img, root), 2)
        ys = [(int(l.get("Y")), int(l.get("HEIGHT"))) for l in root.iter("LINE")]
        self.assertEqual(len(ys), 2)
        self.assertLess(ys[0][0] + ys[0][1], ys[1][0])

    def test_prepare_crop_makes_single_char_vertical(self):
        crop = np.full((30, 40, 3), 255, np.uint8)
        out = prepare_ruby_crop(crop, vertical_page=True)
        self.assertGreater(out.shape[0], out.shape[1])
        self.assertIs(prepare_ruby_crop(crop, vertical_page=False), crop)


class AlignRubyTest(unittest.TestCase):
    def body(self, x, text, order):
        return {"TYPE": "本文", "X": x, "Y": 0, "WIDTH": 40, "HEIGHT": 40 * len(text), "STRING": text, "ORDER": order}

    def test_assigns_to_left_neighbour_kanji_run(self):
        # 本文2行(右が先行行)。ルビは自分の本文行の右隣、先行行の左隣にも近い。
        root = make_root(
            self.body(100, "あいうえおかきくけこ", 1),
            self.body(50, "北鎌倉の坂を下りきった", 2),
            {"TYPE": "ルビ", "X": 92, "Y": 8, "WIDTH": 16, "HEIGHT": 100, "STRING": "き た かま くら"},
        )
        # 北鎌倉 = 3文字、y 0..120 の中央。ルビを y 10..110 に置く
        root[2].set("X", str(50 + 40 + 2))
        root[2].set("Y", "10")
        root[2].set("HEIGHT", "100")
        self.assertEqual(align_ruby_to_base(root), 1)
        ruby = root[2]
        self.assertEqual(ruby.get("STRING"), "きたかまくら")  # 空白は除去
        self.assertEqual(ruby.get("BASE_STRING"), "北鎌倉")
        self.assertEqual(ruby.get("BASE_ORDER"), "2")

    def test_unmatched_ruby_has_no_base(self):
        root = make_root(
            self.body(100, "漢字", 1),
            {"TYPE": "ルビ", "X": 500, "Y": 0, "WIDTH": 16, "HEIGHT": 60, "STRING": "かんじ"},
        )
        self.assertEqual(align_ruby_to_base(root), 0)
        self.assertIsNone(root[1].get("BASE_STRING"))


if __name__ == "__main__":
    unittest.main()
