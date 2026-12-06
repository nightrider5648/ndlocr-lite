"""ルビ(LINE@TYPE="ルビ")の分割と、本文の漢字への対応づけ。

現状は縦書き(右ルビ)のみ対応。横書きのルビ(上付き)は未対応で、そのまま素通しする。

1. split_ruby_lines(): レイアウト検出のルビ箱は、同じ行の複数のルビを1つにまとめることが多い。
   文字認識の前に、画像の縦方向の黒画素投影で、読みのまとまりごとの箱に分割する。
2. align_ruby_to_base(): 文字認識の後に、ルビ箱の左隣(=右ルビの親文字側)にある本文行を探し、
   ルビ箱の縦位置から対応する本文の文字範囲を求める。LINE に次の属性を付ける。
     BASE_STRING  対応する本文の文字列(漢字の連続に切り詰める)
     BASE_ORDER   本文行の ORDER
     BASE_START / BASE_END  本文行の STRING 内の文字位置 [START, END)
"""
import copy
import re
import xml.etree.ElementTree as ET

import numpy as np

RUBY_TYPE = "ルビ"
# ルビ内の隙間がこの倍率(ルビ幅に対する)以上なら、別のルビとして分割する
DEFAULT_GAP_RATIO = 1.6
_KANJI = re.compile(r"[一-鿿㐀-䶿々〆〇ヶヵ]")


def _is_ruby(line) -> bool:
    return str(line.get("TYPE") or "").strip() == RUBY_TYPE


def _geom(line):
    return (float(line.get("X")), float(line.get("Y")),
            float(line.get("WIDTH")), float(line.get("HEIGHT")))


def split_segments(mask, min_gap):
    """True の連続区間を求め、隙間が min_gap 未満の区間は結合して (start, end) の一覧を返す。"""
    runs = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(mask)])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged]


def split_ruby_lines(img, root, gap_ratio: float = DEFAULT_GAP_RATIO, pad: int = 2) -> int:
    """縦長のルビ LINE を、縦方向の投影の隙間で分割する(XML をその場で更新)。分割後のルビ数を返す。"""
    import cv2

    parents = {child: parent for parent in root.iter() for child in parent}
    count = 0
    for line in list(root.iter("LINE")):
        if not _is_ruby(line):
            continue
        x, y, w, h = (int(v) for v in _geom(line))
        if h <= w or w <= 0:  # 横長は未対応
            count += 1
            continue
        crop = img[max(y, 0):y + h, max(x, 0):x + w]
        if crop.size == 0:
            count += 1
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        profile = (binary > 0).sum(axis=1)
        segments = split_segments(profile > max(1.0, 0.08 * w), gap_ratio * w)
        segments = [(a, b) for a, b in segments if b - a >= 0.4 * w]
        if len(segments) <= 1:
            count += 1
            continue
        parent = parents[line]
        pos = list(parent).index(line)
        parent.remove(line)
        for k, (a, b) in enumerate(segments):
            seg = copy.deepcopy(line)
            ny = max(y + a - pad, 0)
            seg.set("Y", str(ny))
            seg.set("HEIGHT", str(y + b + pad - ny))
            parent.insert(pos + k, seg)
            count += 1
    return count


def is_vertical_page(root) -> bool:
    """ルビを除く LINE のうち、縦長が過半なら縦書きページとみなす。"""
    vertical = horizontal = 0
    for line in root.iter("LINE"):
        if _is_ruby(line):
            continue
        _, _, w, h = _geom(line)
        if h > w:
            vertical += 1
        else:
            horizontal += 1
    return vertical > horizontal


def prepare_ruby_crop(crop, vertical_page: bool):
    """1文字だけのルビは縦横がほぼ同じで、認識側で縦書きとして回転されない。
    縦書きページでは、縦長になるよう周囲色で余白埋めして縦書きとして読ませる。"""
    h, w = crop.shape[:2]
    if not vertical_page or h > w or h == 0 or w == 0:
        return crop
    border = np.concatenate([crop[0].reshape(-1, *crop.shape[2:]), crop[-1].reshape(-1, *crop.shape[2:])])
    fill = np.median(border, axis=0).astype(crop.dtype)
    extra = w + 2 - h
    top = extra // 2
    pad = np.empty((w + 2, w) + crop.shape[2:], dtype=crop.dtype)
    pad[:] = fill
    pad[top:top + h] = crop
    return pad


def _kanji_run(text, start, end):
    """text[start:end] から、最長の漢字連続を (s, e) で返す。漢字がなければ全体を返す。"""
    best = None
    i = start
    while i < end:
        if _KANJI.match(text[i]):
            j = i
            while j < end and _KANJI.match(text[j]):
                j += 1
            if best is None or j - i > best[1] - best[0]:
                best = (i, j)
            i = j
        else:
            i += 1
    return best if best else (start, end)


def align_ruby_to_base(root, tolerance: float = 0.25) -> int:
    """STRING 付与後に呼ぶ。縦書きルビ LINE に BASE_* 属性を付ける。対応づけできた数を返す。"""
    lines = list(root.iter("LINE"))
    for line in lines:  # 仮名の読みに空白は入らない(離れた字間を認識が空白にすることがある)
        if _is_ruby(line) and line.get("STRING"):
            line.set("STRING", re.sub(r"\s+", "", line.get("STRING")))
    bodies = []
    for line in lines:
        if _is_ruby(line) or not line.get("STRING"):
            continue
        x, y, w, h = _geom(line)
        if h > w:
            bodies.append((line, x, y, w, h))
    aligned = 0
    vertical_page = is_vertical_page(root)
    for ruby in lines:
        if not _is_ruby(ruby):
            continue
        rx, ry, rw, rh = _geom(ruby)
        if rh <= rw and not vertical_page:  # 横書きページのルビは未対応
            continue
        rcx = rx + rw / 2
        best = None
        for body, bx, by, bw, bh in bodies:
            text = body.get("STRING")
            pitch = bh / len(text)
            if bx + bw > rcx:  # 本文が右ルビより右にある=親文字ではない
                continue
            gap = rx - (bx + bw)
            if gap > bw:  # 離れすぎ
                continue
            cy = ry + rh / 2
            if not (by - pitch <= cy <= by + bh + pitch):
                continue
            if best is None or gap < best[0]:
                best = (gap, body, by, bh, text)
        if best is None:
            continue
        _, body, by, bh, text = best
        pitch = bh / len(text)
        lo, hi = ry - tolerance * pitch, ry + rh + tolerance * pitch
        idx = [i for i in range(len(text)) if lo <= by + (i + 0.5) * pitch <= hi]
        if not idx:
            continue
        s, e = _kanji_run(text, idx[0], idx[-1] + 1)
        ruby.set("BASE_STRING", text[s:e])
        ruby.set("BASE_START", str(s))
        ruby.set("BASE_END", str(e))
        if body.get("ORDER") is not None:
            ruby.set("BASE_ORDER", body.get("ORDER"))
        aligned += 1
    return aligned
