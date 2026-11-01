#!/usr/bin/env python3
"""Download the pinned assets (assets.json), verify SHA256, unpack, and preprocess the mocap.

Everything lands in ~/.cache/kreativa-body/ (override with KREATIVA_BODY_CACHE); nothing is committed.
  mpfb/data/...      MakeHuman base mesh, macro targets, default rig + weights (CC0, from the MPFB2 zip)
  cmu/*.bvh          CMU mocap, cgspeed BVH conversion (CMU terms, see README)
  motion.npz         all clips at 30 fps, ready for the Blender workers
Re-running is cheap: verified files are skipped.
"""
import hashlib, json, os, re, sys, urllib.request, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('KREATIVA_BODY_CACHE', os.path.expanduser('~/.cache/kreativa-body'))
MPFB_KEEP = re.compile(r'^data/(3dobjs/base\.obj|targets/macrodetails/.*\.target\.gz|rigs/standard/(rig|weights)\.default\.json|'
                       r'mesh_metadata/basemesh_vertex_groups\.json)$')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def fetch(url, path, digest):
    if os.path.exists(path) and sha256(path) == digest:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.part'
    urllib.request.urlretrieve(url, tmp)
    got = sha256(tmp)
    if got != digest:
        os.remove(tmp)
        sys.exit(f'SHA256 mismatch for {url}: got {got}, want {digest}')
    os.replace(tmp, path)


def parse_bvh(path):
    """-> names, parents, offsets [J,3], channels per joint, motion [F,C], frame_time"""
    names, parents, offsets, chans, stack = [], [], [], [], []
    with open(path) as f:
        lines = f.read().split('\n')
    i = 0
    while not lines[i].strip().startswith('MOTION'):
        t = lines[i].split()
        if t and t[0] in ('ROOT', 'JOINT'):
            names.append(t[1]); parents.append(stack[-1] if stack else -1)
        elif t and t[0] == 'End':
            names.append(None); parents.append(stack[-1])  # end site: kept as a leaf for bone directions
        elif t and t[0] == '{':
            stack.append(len(names) - 1)
        elif t and t[0] == '}':
            stack.pop()
        elif t and t[0] == 'OFFSET':
            offsets.append([float(v) for v in t[1:4]])
        elif t and t[0] == 'CHANNELS':
            chans.append((len(names) - 1, t[2:]))
        i += 1
    nframes = int(lines[i + 1].split()[1]); ftime = float(lines[i + 2].split()[2])
    motion = np.array([[float(v) for v in l.split()] for l in lines[i + 3:i + 3 + nframes] if l.strip()], np.float32)
    return names, parents, np.array(offsets, np.float32), chans, motion, ftime


def preprocess(files):
    clips, rots, roots, offs, starts = [], [], [], [], []
    names = parents = None
    n = 0
    for rel, _, desc in files:
        nm, par, off, chans, motion, ftime = parse_bvh(os.path.join(CACHE, 'cmu', os.path.basename(rel)))
        if names is None:
            names, parents = nm, par
            assert chans[0][1] == ['Xposition', 'Yposition', 'Zposition', 'Zrotation', 'Yrotation', 'Xrotation']
            assert all(c[1] == ['Zrotation', 'Yrotation', 'Xrotation'] for c in chans[1:])
        assert nm == names, rel
        step = max(1, round(1 / 30 / ftime))  # to ~30 fps; frame 0 is Hahne's T-pose and is kept as frame 0
        m = motion[::step]
        joints = [j for j, _ in chans]
        r = np.zeros((len(m), len(names), 3), np.float32)  # Z, Y, X degrees per joint (end sites stay 0)
        r[:, joints[0]] = m[:, 3:6]
        r[:, joints[1:]] = m[:, 6:].reshape(len(m), -1, 3)
        rots.append(r); roots.append(m[:, :3]); offs.append(off)
        starts.append(n); n += len(m)
        clips.append(f'{os.path.basename(rel)[:-4]}\t{desc}')
    np.savez(os.path.join(CACHE, 'motion.npz'), names=np.array([x or '' for x in names]), parents=np.array(parents),
             offsets=np.stack(offs), rot=np.concatenate(rots), root=np.concatenate(roots),
             start=np.array(starts + [n]), clip=np.array(clips))
    print(f'motion.npz: {len(clips)} clips, {n} frames at 30 fps')


def main():
    a = json.load(open(os.path.join(HERE, 'assets.json')))
    z = os.path.join(CACHE, 'dl', 'mpfb-2.0.18.zip')
    fetch(a['mpfb']['url'], z, a['mpfb']['sha256'])
    with zipfile.ZipFile(z) as zf:
        for name in zf.namelist():
            if MPFB_KEEP.match(name) and '..' not in name:
                dst = os.path.join(CACHE, 'mpfb', name)
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with zf.open(name) as s, open(dst, 'wb') as d:
                        d.write(s.read())
    files = a['cmu']['files']
    for i, (rel, digest, _) in enumerate(files):
        fetch(a['cmu']['base'] + rel, os.path.join(CACHE, 'cmu', os.path.basename(rel)), digest)
        print(f'\rcmu {i + 1}/{len(files)}', end='', flush=True)
    print()
    if not os.path.exists(os.path.join(CACHE, 'motion.npz')):
        preprocess(files)


if __name__ == '__main__':
    main()
