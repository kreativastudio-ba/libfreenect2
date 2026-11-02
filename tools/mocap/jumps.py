#!/usr/bin/env python3
"""Largest frame-to-frame rotation changes per bone in a kinect_mocap rig JSON (popping check).

  python3 jumps.py take.json [...]
"""
import json, sys
import numpy as np

for t in sys.argv[1:]:
    d = json.load(open(t))
    R = np.array([f['rot'] for f in d['frames']])
    v = np.array([f['valid'] for f in d['frames']])
    dots = np.abs((R[1:] * R[:-1]).sum(-1)).clip(0, 1)
    ang = np.degrees(2 * np.arccos(dots)) * (v[1:] & v[:-1])[:, None]
    worst = np.argsort(-ang.max(0))[:4]
    print('%s: largest change per frame: %s; body bones p99 %.1f deg' % (t, ', '.join(
        '%s %.1f (frame %d)' % (d['bones'][b], ang[:, b].max(), ang[:, b].argmax() + 1) for b in worst),
        np.percentile(ang[:, :22], 99)))
