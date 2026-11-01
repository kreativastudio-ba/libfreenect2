#!/usr/bin/env python3
"""Real vs synthetic sensor statistics, and a side-by-side picture.

  python3 compare_real.py --real-depth depth_und.f32 --real-ir ir_und.f32 --synth DIR --out cmp.png [--ids 0,1,..]

Real input: consecutive undistorted libfreenect2 frames (float32 512x424 each, depth in mm, IR in Frame::Ir units),
e.g. from Registration::undistortDepth on a replayed kinect_record file, of a mostly static scene.
Synthetic: per sample the clean depth + IR are re-noised 30x with noise.py (same seed scheme) to get per-pixel
temporal statistics comparable to the real frames.
Prints, binned by IR amplitude: valid-depth fraction, depth temporal std, IR temporal std; plus the spatial
lag-1 correlation of the depth noise.
"""
import argparse, os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common, noise
from sheet import depth_rgb

BINS = [0, 300, 450, 600, 1000, 2000, 4000, 8000, 16000, 65536]


def ir_grey(ir):
    return np.clip(np.sqrt(ir / 65535) * 255 * 2.2, 0, 255).astype(np.uint8)


def stats(depth, ir, label):
    """depth, ir: [T,H,W] (mm, IR units), static scene."""
    mi = ir.mean(0)
    valid = (depth > 0).mean(0)
    d = np.where(depth > 0, depth, np.nan)
    with np.errstate(all='ignore'):
        dstd = np.nanstd(d, 0)
        dmean = np.nanmean(d, 0)
    istd = ir.std(0)
    always = valid == 1
    # depth std only on smooth surfaces (no edges within 2 px)
    gy, gx = np.gradient(np.nan_to_num(dmean))
    smooth = always & (np.hypot(gx, gy) < 30)
    res = d[0] - dmean
    ok = smooth[:, :-1] & smooth[:, 1:]
    corr = np.corrcoef(res[:, :-1][ok], res[:, 1:][ok])[0, 1] if ok.sum() > 100 else float('nan')
    print(f'\n{label}: valid {np.mean(depth > 0):.3f}, depth-noise lag-1 correlation {corr:.2f}')
    print('   IR bin        pixels  valid  depth std mm  IR std')
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        s = (mi >= lo) & (mi < hi)
        if s.sum() < 50:
            continue
        s2 = s & smooth
        ds = f'{np.median(dstd[s2]):6.2f}' if s2.sum() > 30 else '     -'
        print(f'  {lo:5d}-{hi:5d}  {s.sum():7d}  {valid[s].mean():.2f}   {ds}      {np.median(istd[s & (mi < 60000)]) if (s & (mi < 60000)).sum() else 0:6.1f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real-depth', required=True); ap.add_argument('--real-ir', required=True)
    ap.add_argument('--synth', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--ids', default='0,1,2,3'); ap.add_argument('--draws', type=int, default=30)
    a = ap.parse_args()
    rd = np.fromfile(a.real_depth, np.float32).reshape(-1, common.H, common.W)
    ri = np.fromfile(a.real_ir, np.float32).reshape(-1, common.H, common.W)
    stats(rd, ri, f'REAL ({len(rd)} frames)')
    fx, fy, cx, cy = common.ir_params()[:4]
    v, u = np.mgrid[0:common.H, 0:common.W].astype(np.float64)
    rn = np.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1)
    foot = common.undistort_valid_mask()
    D, I, first = [], [], []
    for i in [int(x) for x in a.ids.split(',')]:
        pre = common.sample_prefix(a.synth, i)
        z = np.array(Image.open(pre + '_depth_clean.png')).astype(np.float64) / 1000
        ir_s = np.array(Image.open(pre + '_ir.png')).astype(np.float64)
        dep_s = np.array(Image.open(pre + '_depth.png'))
        first.append((dep_s, ir_s))
        # recover the clean amplitude from the stored IR (its noise is small relative to the bins) and re-noise
        amp = np.where(z > 0, ir_s, 0.0)
        gy, gx = np.gradient(z)
        cos = np.clip(1 / np.sqrt(1 + (gx * fx / np.maximum(z, 1e-3)) ** 2 + (gy * fy / np.maximum(z, 1e-3)) ** 2), 0, 1)
        rng = np.random.default_rng(i)
        dd, ii = zip(*[noise.apply(z, amp, cos, foot, rng) for _ in range(a.draws)])
        D.append(np.array(dd, np.float32)); I.append(np.array(ii, np.float32))
    stats(np.concatenate([d.reshape(a.draws, -1) for d in D], 1).reshape(a.draws, -1, common.W),
          np.concatenate([x.reshape(a.draws, -1) for x in I], 1).reshape(a.draws, -1, common.W),
          f'SYNTHETIC ({len(D)} samples x {a.draws} noise draws)')
    # picture: real frame | synthetic samples, depth over IR
    tiles = [(depth_rgb(rd[len(rd) // 2]), ir_grey(ri[len(ri) // 2]), 'real')] + \
            [(depth_rgb(d), ir_grey(x), f'synthetic {k}') for k, (d, x) in enumerate(first)]
    sheet = Image.new('RGB', (len(tiles) * 514, 2 * 426))
    for k, (dp, ir, _) in enumerate(tiles):
        sheet.paste(Image.fromarray(dp), (k * 514, 0))
        sheet.paste(Image.fromarray(ir).convert('RGB'), (k * 514, 426))
    sheet.save(a.out)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
