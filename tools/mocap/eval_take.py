#!/usr/bin/env python3
"""Compare a kinect_mocap rig JSON with ground truth (synth_to_txt.py of a synth_sequence.py take, one line per frame):
joint position errors of the solved rig (forward kinematics), foot height and foot sliding while the true foot is
planted.

  python3 eval_take.py take.json gt.txt
"""
import json, sys
import numpy as np

take, gtf = sys.argv[1], sys.argv[2]
d = json.load(open(take))
names, parents = d['bones'], d['parents']
off = np.array(d['rest']['offsets'])
qs = d['sensor']['rotation']

def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
R, S = qmat(qs), np.array(d['sensor']['position'])
gt = []
for line in open(gtf):
    v = np.array(line.split()[5:], float).reshape(90, 3)
    gt.append(v @ R.T + S)
gt = np.array(gt)
# bone heads <-> Kinect joints
pairs = {'Hips': 0, 'Neck': 20, 'Head': 2, 'LeftUpperArm': 4, 'LeftLowerArm': 5, 'LeftHand': 6, 'RightUpperArm': 8,
         'RightLowerArm': 9, 'RightHand': 10, 'LeftUpperLeg': 12, 'LeftLowerLeg': 13, 'LeftFoot': 14,
         'RightUpperLeg': 16, 'RightLowerLeg': 17, 'RightFoot': 18}
heads = []
for f in d['frames']:
    G, H = [None] * len(names), [None] * len(names)
    for b, p in enumerate(parents):
        L = qmat(f['rot'][b])
        if p < 0:
            G[b], H[b] = L, np.array(f['hips'])
        else:
            G[b], H[b] = G[p] @ L, H[p] + G[p] @ off[b]
    heads.append(H)
heads = np.array(heads)
n = min(len(gt), len(heads))
valid = np.array([f['valid'] for f in d['frames']])[:n]
print('%s: %d frames, %d with the person' % (take, n, valid.sum()))
errs = {}
for b, j in pairs.items():
    e = np.linalg.norm(heads[:n, names.index(b)] - gt[:n, j], axis=1)[valid]
    errs[b] = e
allv = np.concatenate(list(errs.values()))
print('  joints (bone heads vs ground truth): mean %.0f mm, median %.0f, p95 %.0f' % (
    allv.mean() * 1000, np.median(allv) * 1000, np.percentile(allv, 95) * 1000))
print('  ' + ', '.join('%s %.0f' % (b, np.median(e) * 1000) for b, e in errs.items()))
for s, (bone, j) in enumerate((('LeftFoot', 14), ('RightFoot', 18))):
    a, g = heads[:n, names.index(bone)], gt[:n, j]
    gv = np.r_[0, np.linalg.norm(np.diff(g[:, [0, 2]], axis=0), axis=1)] * 30
    planted = (gv < 0.15) & valid
    sv = np.r_[0, np.linalg.norm(np.diff(a[:, [0, 2]], axis=0), axis=1)] * 30
    contact = np.array([f['contact'][s] for f in d['frames']])[:n]
    print('  %s: true planted %d frames; solved ankle speed there mean %.2f m/s (truth %.2f), height %.3f m (truth %.3f); '
          'contact flagged %d frames, %d of them truly planted' % (bone, planted.sum(), sv[planted].mean(), gv[planted].mean(),
          a[planted, 1].mean(), g[planted, 1].mean(), contact.sum(), (contact & planted).sum()))
