"""ルビ(LINE@TYPE="ルビ")の分割と、本文の漢字への対応づけ。

縦書き(右ルビ)と横書き(上ルビ)に対応する。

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


def drop_tiny_ruby(root, min_ratio: float = 0.32) -> int:
    """本文の行の太さ(縦書きなら幅、横書きなら高さ)の中央値に比べて極端に小さいルビ箱は誤検出として除く。
    読み順の計算(eval_xml)に混ざる前に呼ぶ。除いた数を返す。"""
    parents = {child: parent for parent in root.iter() for child in parent}
    thickness = []
    for line in root.iter("LINE"):
        if not _is_ruby(line):
            _, _, w, h = _geom(line)
            thickness.append(min(w, h))
    if not thickness:
        return 0
    limit = min_ratio * float(np.median(thickness))
    removed = 0
    for line in list(root.iter("LINE")):
        if _is_ruby(line):
            _, _, w, h = _geom(line)
            if min(w, h) < limit:
                parents[line].remove(line)
                removed += 1
    return removed


def ruby_is_vertical(w: float, h: float, vertical_page: bool, ratio: float = 1.8) -> bool:
    """ルビ箱が縦書きか。縦横比がはっきりしていればそれに従い、ほぼ正方形ならページの向きに従う。"""
    if h > ratio * w:
        return True
    if w > ratio * h:
        return False
    return vertical_page


def split_ruby_lines(img, root, gap_ratio: float = DEFAULT_GAP_RATIO, pad: int = 2) -> int:
    """ルビ LINE を、文字列方向の投影の隙間で分割する(XML をその場で更新)。分割後のルビ数を返す。
    縦書きは縦方向、横書きは横方向の投影を使う。"""
    import cv2

    vertical_page = is_vertical_page(root)
    parents = {child: parent for parent in root.iter() for child in parent}
    count = 0
    for line in list(root.iter("LINE")):
        if not _is_ruby(line):
            continue
        x, y, w, h = (int(v) for v in _geom(line))
        if w <= 0 or h <= 0:
            count += 1
            continue
        vertical = ruby_is_vertical(w, h, vertical_page)
        crop = img[max(y, 0):y + h, max(x, 0):x + w]
        if crop.size == 0:
            count += 1
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        across = w if vertical else h  # 文字の幅(字幅)に相当する長さ
        profile = (binary > 0).sum(axis=1 if vertical else 0)
        segments = split_segments(profile > max(1.0, 0.08 * across), gap_ratio * across)
        segments = [(a, b) for a, b in segments if b - a >= 0.4 * across]
        if len(segments) <= 1:
            count += 1
            continue
        parent = parents[line]
        pos = list(parent).index(line)
        parent.remove(line)
        for k, (a, b) in enumerate(segments):
            seg = copy.deepcopy(line)
            if vertical:
                ny = max(y + a - pad, 0)
                seg.set("Y", str(ny))
                seg.set("HEIGHT", str(y + b + pad - ny))
            else:
                nx = max(x + a - pad, 0)
                seg.set("X", str(nx))
                seg.set("WIDTH", str(x + b + pad - nx))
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


def prepare_ruby_crop(crop, vertical: bool):
    """1文字だけのルビは縦横がほぼ同じで、認識側の回転判定(縦長なら縦書きとして回転)を誤る。
    ルビの向きに合わせて、周囲色で余白埋めして縦長(縦書き)または横長(横書き)にする。"""
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return crop
    if (vertical and h > w) or (not vertical and w >= h):
        return crop
    border = np.concatenate([crop[0].reshape(-1, *crop.shape[2:]), crop[-1].reshape(-1, *crop.shape[2:]),
                             crop[:, 0].reshape(-1, *crop.shape[2:]), crop[:, -1].reshape(-1, *crop.shape[2:])])
    fill = np.median(border, axis=0).astype(crop.dtype)
    if vertical:  # 横長以下 → 縦長にする
        out = np.empty((w + 2, w) + crop.shape[2:], dtype=crop.dtype)
        out[:] = fill
        top = (w + 2 - h) // 2
        out[top:top + h] = crop
    else:  # 縦長 → 横長にする
        out = np.empty((h, h + 2) + crop.shape[2:], dtype=crop.dtype)
        out[:] = fill
        left = (h + 2 - w) // 2
        out[:, left:left + w] = crop
    return out


# 行頭の開き括弧はマスの右半分、行末の句読点・閉じ括弧はマスの左側にしかインクがない。
# 箱の長さ÷文字数で字幅を出すと小さく見積もるので、インクのないマス分を補正する。
_OPEN_BRACKETS = "「『（〔【〈《"
_CLOSE_PUNCT = {"。": 0.6, "、": 0.6, "，": 0.6, "．": 0.6, "」": 0.5, "』": 0.5, "）": 0.5, "〕": 0.5, "】": 0.5}
_OPEN_MISSING = 0.5


def char_cells(text: str, origin: float, length: float):
    """行の箱 [origin, origin+length) の中の文字マスの (原点, 字幅) を返す。"""
    n = len(text)
    lead = _OPEN_MISSING if text[0] in _OPEN_BRACKETS else 0.0
    tail = _CLOSE_PUNCT.get(text[-1], 0.0)
    pitch = length / max(n - lead - tail, 0.5)
    return origin - lead * pitch, pitch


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
    """STRING 付与後に呼ぶ。ルビ LINE に BASE_* 属性を付ける。対応づけできた数を返す。
    縦書き: 親文字の行はルビ箱の左隣。横書き: 親文字の行はルビ箱の下。"""
    lines = list(root.iter("LINE"))
    for line in lines:  # 仮名の読みに空白は入らない(離れた字間を認識が空白にすることがある)
        if _is_ruby(line) and line.get("STRING"):
            line.set("STRING", re.sub(r"\s+", "", line.get("STRING")))
    vertical_page = is_vertical_page(root)
    bodies = []
    for line in lines:
        if _is_ruby(line) or not line.get("STRING"):
            continue
        x, y, w, h = _geom(line)
        bodies.append((line, x, y, w, h, h > w))
    aligned = 0
    for ruby in lines:
        if not _is_ruby(ruby):
            continue
        rx, ry, rw, rh = _geom(ruby)
        vertical = ruby_is_vertical(rw, rh, vertical_page)
        best = None
        for body, bx, by, bw, bh, body_vertical in bodies:
            if body_vertical != vertical:
                continue
            text = body.get("STRING")
            if vertical:
                _, pitch = char_cells(text, by, bh)
                if bx + bw > rx + rw / 2:  # 本文が右ルビより右にある=親文字ではない
                    continue
                gap = rx - (bx + bw)
                near = gap <= bw
                c = ry + rh / 2
                along = by - pitch <= c <= by + bh + pitch
            else:
                _, pitch = char_cells(text, bx, bw)
                if by < ry + rh / 2:  # 本文がルビより上にある=親文字ではない
                    continue
                gap = by - (ry + rh)
                near = gap <= bh
                c = rx + rw / 2
                along = bx - pitch <= c <= bx + bw + pitch
            if not (near and along):
                continue
            if best is None or gap < best[0]:
                best = (gap, body, text)
        if best is None:
            continue
        _, body, text = best
        bx, by, bw, bh = _geom(body)
        if vertical:
            origin, pitch = char_cells(text, by, bh)
            lo0, hi0 = ry, ry + rh
        else:
            origin, pitch = char_cells(text, bx, bw)
            lo0, hi0 = rx, rx + rw
        lo, hi = lo0 - tolerance * pitch, hi0 + tolerance * pitch
        idx = [i for i in range(len(text)) if lo <= origin + (i + 0.5) * pitch <= hi]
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
