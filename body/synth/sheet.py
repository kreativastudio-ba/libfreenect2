#!/usr/bin/env python3
"""Contact sheet: per sample a row of [noisy depth | IR | parts + Kinect skeleton | whole-body keypoints on depth].
  python3 sheet.py DIR OUT.png [--ids 0,5,9 | --n 12 --start 0]
"""
import argparse, json, os, sys
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PART_RGB, sample_prefix

BONES = [(0, 1), (1, 20), (20, 2), (2, 3), (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22), (20, 8), (8, 9), (9, 10),
         (10, 11), (11, 23), (10, 24), (0, 12), (12, 13), (13, 14), (14, 15), (0, 16), (16, 17), (17, 18), (18, 19)]
LEFT = {4, 5, 6, 7, 12, 13, 14, 15, 21, 22}


def depth_rgb(d, lo=500, hi=4500):
    t = np.clip((d.astype(np.float32) - lo) / (hi - lo), 0, 1)
    rgb = np.stack([255 * (1 - t), 255 * (1 - np.abs(t - 0.5) * 2) * 0.8 + 40, 255 * t], -1)
    rgb[d == 0] = 0
    return rgb.astype(np.uint8)


def row(out, i):
    pre = sample_prefix(out, i)
    d = np.array(Image.open(pre + '_depth.png'))
    ir = np.array(Image.open(pre + '_ir.png')).astype(np.float32)
    parts = np.array(Image.open(pre + '_parts.png'))
    js = json.load(open(pre + '_joints.json'))
    a = Image.fromarray(depth_rgb(d))
    b = Image.fromarray(np.clip(np.sqrt(ir / 65535) * 255 * 2.2, 0, 255).astype(np.uint8)).convert('RGB')
    c = Image.fromarray(PART_RGB[parts])
    e = Image.fromarray((depth_rgb(d) * 0.6).astype(np.uint8))
    dc, de = ImageDraw.Draw(c), ImageDraw.Draw(e)
    for p in js['people']:
        uv, vis = np.array(p['kinect_joints']['uv']), p['kinect_joints']['vis']
        for j, k in BONES:
            if vis[j] and vis[k]:
                dc.line([tuple(uv[j]), tuple(uv[k])], fill=(255, 255, 255), width=2)
        for j, (x, y) in enumerate(uv):
            if vis[j]:
                col = (255, 60, 60) if j in LEFT else (60, 160, 255)
                r = 3 if vis[j] == 2 else 2
                dc.ellipse([x - r, y - r, x + r, y + r], fill=col if vis[j] == 2 else None, outline=col)
        uv, vis = np.array(p['wholebody']['uv']), p['wholebody']['vis']
        for j, (x, y) in enumerate(uv):
            if vis[j]:
                col = (255, 255, 0) if vis[j] == 2 else (160, 160, 160)
                de.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=col)
    for im, txt in ((a, f'{i} depth'), (b, 'IR'), (c, 'parts+joints'), (e, 'wholebody')):
        ImageDraw.Draw(im).text((4, 4), txt, fill=(255, 255, 255))
    r = Image.new('RGB', (512 * 4 + 6, 424))
    for k, im in enumerate((a, b, c, e)):
        r.paste(im, (k * 514, 0))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir'); ap.add_argument('out')
    ap.add_argument('--ids'); ap.add_argument('--n', type=int, default=8); ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--scale', type=float, default=0.5)
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(',')] if a.ids else list(range(a.start, a.start + a.n))
    rows = [row(a.dir, i) for i in ids]
    sheet = Image.new('RGB', (rows[0].width, sum(r.height + 2 for r in rows)))
    for k, r in enumerate(rows):
        sheet.paste(r, (0, k * (r.height + 2)))
    if a.scale != 1:
        sheet = sheet.resize((int(sheet.width * a.scale), int(sheet.height * a.scale)), Image.LANCZOS)
    sheet.save(a.out)
    print(a.out)


if __name__ == '__main__':
    main()
