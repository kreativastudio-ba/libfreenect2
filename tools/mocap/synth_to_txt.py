#!/usr/bin/env python3
"""Synthetic ground truth (body/synth joints.json) -> text for `body_rig_test synth <file>`.

  python3 synth_to_txt.py ~/Videos/kreativa/body-data/synth_seed1 out.txt [--from 1000 --to 2000] [--standing]
                          [--frames DIR]

One person per line: "floor a b c w" and 90 points x y z (25 Kinect joints, COCO-WholeBody 0..22, 21 + 21 hand
keypoints), camera space in metres. --frames also writes the depth and IR images as kinect_mocap's raw frame folder
(params.txt, NNNNNNN_depth.f32, NNNNNNN_ir.f32), for a sequence made by synth_sequence.py.
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument('dir')
ap.add_argument('out')
ap.add_argument('--from', dest='lo', type=int, default=1000)
ap.add_argument('--to', dest='hi', type=int, default=2000)
ap.add_argument('--standing', action='store_true', help='only people who are not seated')
ap.add_argument('--frames')
a = ap.parse_args()
n = 0
with open(a.out, 'w') as out:
    for i in range(a.lo, a.hi):
        path = os.path.join(a.dir, '%05d' % (i // 1000), '%07d_joints.json' % i)
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        if a.frames:
            import numpy as np
            from PIL import Image
            os.makedirs(a.frames, exist_ok=True)
            c = d['camera']
            open(os.path.join(a.frames, 'params.txt'), 'w').write('%f %f %f %f\n' % (c['fx'], c['fy'], c['cx'], c['cy']))
            for k in ('depth', 'ir'):
                im = np.array(Image.open(path.replace('_joints.json', '_%s.png' % k))).astype(np.float32)
                im.tofile(os.path.join(a.frames, '%07d_%s.f32' % (i, k)))
        for p in d['people']:
            if a.standing and p['seated']:
                continue
            wb = p['wholebody']['xyz']
            pts = p['kinect_joints']['xyz'] + wb[:23] + wb[23:44] + wb[44:65]
            out.write('floor ' + ' '.join('%.6f' % v for v in d['camera']['floor']) + ' ' +
                      ' '.join('%.5f %.5f %.5f' % tuple(q) for q in pts) + '\n')
            n += 1
print(n, 'people')
