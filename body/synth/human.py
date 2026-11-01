"""MakeHuman body models in Blender (runs inside Blender): shape from the CC0 macro targets, default rig + weights,
31-part labels, clothing/hair volume, and CMU-mocap retargeting.

Blender world: Z up, metres. A person faces -Y at rest; the person's left is +X.
"""
import gzip, json, os
import numpy as np
import bpy
from mathutils import Matrix

from common import CACHE, PART_ID

MH = os.path.join(CACHE, 'mpfb', 'data')
BODY_END = 13380  # vertices [0, 13380) are the skin; the rest are helpers / joint cubes


def mh_to_bl(v):  # MakeHuman obj/target space (Y up, decimetres, faces +Z) -> Blender
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1) * 0.1


# ---------------------------------------------------------------- base data (parsed once per process)
class Base:
    def __init__(self):
        verts, faces, fgroup, group = [], [], [], None
        for line in open(os.path.join(MH, '3dobjs', 'base.obj')):
            if line.startswith('v '):
                verts.append(line.split()[1:4])
            elif line.startswith('g '):
                group = line.split()[1]
            elif line.startswith('f '):
                faces.append([int(t.split('/')[0]) - 1 for t in line.split()[1:]])
                fgroup.append(group)
        self.verts = mh_to_bl(np.array(verts, np.float64))
        self.faces, self.fgroup = faces, np.array(fgroup)
        self.vgroups = json.load(open(os.path.join(MH, 'mesh_metadata', 'basemesh_vertex_groups.json')))
        self.rig = json.load(open(os.path.join(MH, 'rigs', 'standard', 'rig.default.json')))
        self.weights = json.load(open(os.path.join(MH, 'rigs', 'standard', 'weights.default.json')))['weights']
        self.bones = list(self.rig)  # parents come before children in the file? not guaranteed -> sort
        order, seen = [], set()
        def visit(b):
            if b in seen:
                return
            p = self.rig[b]['parent']
            if p:
                visit(p)
            seen.add(b); order.append(b)
        for b in self.rig:
            visit(b)
        self.bones = order
        self.targets = {}
        self.parts = None

    def group_range(self, name):
        return np.concatenate([np.arange(a, b + 1) for a, b in self.vgroups[name]])

    def target(self, rel):
        if rel not in self.targets:
            p = os.path.join(MH, 'targets', 'macrodetails', rel + '.target.gz')
            if not os.path.exists(p):
                self.targets[rel] = None
            else:
                rows = [l.split() for l in gzip.open(p, 'rt') if l.strip() and not l.startswith('#')]
                idx = np.array([int(r[0]) for r in rows], np.int64)
                d = mh_to_bl(np.array([[float(x) for x in r[1:4]] for r in rows]).reshape(-1, 3))
                self.targets[rel] = (idx, d)
        return self.targets[rel]

    def joint_pos(self, verts, spec):
        s = spec['strategy']
        if s == 'CUBE':
            return verts[self.group_range(spec['cube_name'])].mean(0)
        if s == 'VERTEX':
            return verts[spec['vertex_index']]
        return verts[spec['vertex_indices']].mean(0)


_BASE = None


def base():
    global _BASE
    if _BASE is None:
        _BASE = Base()
    return _BASE


# ---------------------------------------------------------------- shape: MakeHuman macro modifiers
def _lerp3(v):  # slider 0..1 with 0.5 = average -> weights of (min, average, max)
    return (max(0.0, 1 - 2 * v), 1 - abs(2 * v - 1), max(0.0, 2 * v - 1))


def macro_targets(gender, age, muscle, weight, height, proportions, race):
    """Target-name -> weight, following MakeHuman 1.1's macro modifier (human.py _set*Vals)."""
    g = {'female': 1 - gender, 'male': gender}
    if age < 0.5:
        young = max(0.0, (age - 0.1875) * 3.2)
        a = {'baby': max(0.0, 1 - age * 5.333), 'child': max(0.0, min(1.0, 5.333 * age) - young), 'young': young, 'old': 0.0}
    else:
        old = max(0.0, age * 2 - 1)
        a = {'baby': 0.0, 'child': 0.0, 'young': 1 - old, 'old': old}
    m = dict(zip(['minmuscle', 'averagemuscle', 'maxmuscle'], _lerp3(muscle)))
    w = dict(zip(['minweight', 'averageweight', 'maxweight'], _lerp3(weight)))
    hmin, _, hmax = _lerp3(height)
    pmin, _, pmax = _lerp3(proportions)
    out = {}
    for gk, gv in g.items():
        for ak, av in a.items():
            for rk, rv in race.items():
                out[f'{rk}-{gk}-{ak}'] = gv * av * rv
            for mk, mv in m.items():
                for wk, wv in w.items():
                    base_w = gv * av * mv * wv
                    out[f'universal-{gk}-{ak}-{mk}-{wk}'] = base_w
                    out[f'height/{gk}-{ak}-{mk}-{wk}-minheight'] = base_w * hmin
                    out[f'height/{gk}-{ak}-{mk}-{wk}-maxheight'] = base_w * hmax
                    out[f'proportions/{gk}-{ak}-{mk}-{wk}-uncommonproportions'] = base_w * pmin
                    out[f'proportions/{gk}-{ak}-{mk}-{wk}-idealproportions'] = base_w * pmax
    return {k: v for k, v in out.items() if v > 1e-4}


def random_shape(rng):
    r = rng.dirichlet([1, 1, 1])
    sex = rng.random() < 0.5
    gender = rng.uniform(0.0, 0.25) if sex else rng.uniform(0.75, 1.0)
    if rng.random() < 0.15:
        gender = rng.uniform(0.25, 0.75)
    return dict(gender=gender, age=float(rng.choice([rng.uniform(0.2, 0.35), rng.uniform(0.35, 0.95)], p=[0.12, 0.88])),
                muscle=rng.beta(2, 2), weight=rng.beta(1.6, 1.6), height=rng.beta(1.5, 1.5),
                proportions=rng.uniform(0.2, 1.0), race=dict(caucasian=r[0], african=r[1], asian=r[2]))


def shaped_verts(shape):
    b = base()
    v = b.verts.copy()
    for t, wt in macro_targets(**shape).items():
        tg = b.target(t)
        if tg is not None:
            v[tg[0]] += wt * tg[1]
    return v


# ---------------------------------------------------------------- part labels (computed once on the neutral body)
HEAD_BONES = ('head', 'jaw', 'eye', 'special', 'tongue', 'oris', 'levator', 'oculi', 'orbicularis', 'risorius', 'temporalis')


def bone_region(bone):
    n = bone.split('.')[0]
    if n.startswith(HEAD_BONES):
        return 'head'
    if n.startswith('neck'):
        return 'neck'
    if n.startswith(('clavicle', 'shoulder')):
        return 'shoulder'
    if n.startswith('upperarm'):
        return 'upper_arm'
    if n.startswith('lowerarm'):
        return 'forearm'
    if n.startswith(('wrist', 'metacarpal', 'finger')):
        return 'hand'
    if n.startswith('upperleg'):
        return 'upper_leg'
    if n.startswith('lowerleg'):
        return 'lower_leg'
    if n.startswith(('foot', 'toe')):
        return 'foot'
    return 'torso'  # root, spine*, pelvis*, breast*


def rest_joints(verts):
    b = base()
    return {n: (b.joint_pos(verts, s['head']), b.joint_pos(verts, s['tail'])) for n, s in b.rig.items()}


def compute_parts(verts):
    """Per-vertex part id for the whole base mesh (helpers get the label of the nearest skin vertex)."""
    b = base()
    n = len(verts)
    best_w, best_b = np.zeros(n), np.full(n, '', object)
    for bone, lst in b.weights.items():
        idx = np.array([i for i, _ in lst], np.int64); w = np.array([x for _, x in lst], np.float64)
        m = w > best_w[idx]
        best_w[idx[m]] = w[m]; best_b[idx[m]] = bone
    region = np.array([bone_region(x) if x else 'torso' for x in best_b])
    side = np.where(verts[:, 0] >= 0, 'L', 'R')
    J = rest_joints(verts)
    part = np.zeros(n, np.int64)

    def band(mask, joint, a, c, half):
        axis = (J[c][0] - J[a][0]); axis /= np.linalg.norm(axis)
        return mask & (np.abs((verts - joint) @ axis) < half)

    for s in 'LR':
        sd = side == s
        arm = sd & np.isin(region, ['upper_arm', 'forearm', 'hand', 'shoulder'])
        leg = sd & np.isin(region, ['upper_leg', 'lower_leg', 'foot'])
        part[sd & (region == 'shoulder')] = PART_ID[f'shoulder_{s}']
        part[sd & (region == 'upper_arm')] = PART_ID[f'upper_arm_{s}']
        part[sd & (region == 'forearm')] = PART_ID[f'forearm_{s}']
        part[sd & (region == 'hand')] = PART_ID[f'hand_{s}']
        part[sd & (region == 'upper_leg')] = PART_ID[f'upper_leg_{s}']
        part[sd & (region == 'lower_leg')] = PART_ID[f'lower_leg_{s}']
        part[sd & (region == 'foot')] = PART_ID[f'foot_{s}']
        sh = J[f'upperarm01.{s}'][0]
        part[band(sd & (region == 'upper_arm'), sh, f'upperarm01.{s}', f'lowerarm01.{s}', 0.06)
             & (np.linalg.norm(verts - sh, axis=1) < 0.11)] = PART_ID[f'shoulder_{s}']
        part[band(arm & np.isin(region, ['upper_arm', 'forearm']), J[f'lowerarm01.{s}'][0], f'upperarm02.{s}', f'wrist.{s}', 0.045)] = PART_ID[f'elbow_{s}']
        part[band(arm & np.isin(region, ['forearm', 'hand']), J[f'wrist.{s}'][0], f'lowerarm02.{s}', f'finger3-1.{s}', 0.028)] = PART_ID[f'wrist_{s}']
        part[band(leg & np.isin(region, ['upper_leg', 'lower_leg']), J[f'lowerleg01.{s}'][0], f'upperleg02.{s}', f'foot.{s}', 0.055)] = PART_ID[f'knee_{s}']
        ank = J[f'foot.{s}'][0]
        part[leg & np.isin(region, ['lower_leg', 'foot']) & (np.linalg.norm(verts - ank, axis=1) < 0.065)] = PART_ID[f'ankle_{s}']
    eye_z = J['eye.L'][0][2]
    hd = region == 'head'
    part[hd] = np.where(verts[hd, 2] >= eye_z, np.where(side[hd] == 'L', PART_ID['head_LU'], PART_ID['head_RU']),
                        np.where(side[hd] == 'L', PART_ID['head_LW'], PART_ID['head_RW']))
    part[region == 'neck'] = PART_ID['neck']
    tz = 0.5 * (J['upperleg01.L'][0][2] + J['upperarm01.L'][0][2])
    to = region == 'torso'
    part[to] = np.where(verts[to, 2] >= tz, np.where(side[to] == 'L', PART_ID['torso_LU'], PART_ID['torso_RU']),
                        np.where(side[to] == 'L', PART_ID['torso_LW'], PART_ID['torso_RW']))
    # helpers (eyes, hair, skirt, ...): nearest skin vertex
    skin = verts[:BODY_END]
    for i0 in range(BODY_END, n, 512):
        blk = verts[i0:i0 + 512]
        d = ((blk[:, None, :] - skin[None, ::3, :]) ** 2).sum(-1)
        part[i0:i0 + 512] = part[:BODY_END:3][d.argmin(1)]
    return part, region


def landmarks(verts, J):
    """Fixed vertices for COCO surface keypoints, picked geometrically on the neutral mesh."""
    b = base()
    skin = np.arange(BODY_END)
    out = {}
    head = skin[(verts[skin, 2] > J['neck03'][1][2])]
    mid = head[np.abs(verts[head, 0]) < 0.004]
    out['nose'] = int(mid[verts[mid, 1].argmin()])
    for s, sg in (('L', 1), ('R', -1)):
        eye = b.group_range(f'helper-{s.lower()}-eye')
        out[f'eye_{s}'] = int(eye[verts[eye, 1].argmin()])  # front of the eyeball (cornea)
        ez = J['eye.L'][0][2]
        band = head[(verts[head, 2] > ez - 0.045) & (verts[head, 2] < ez - 0.005)]
        out[f'ear_{s}'] = int(band[(sg * verts[band, 0]).argmax()])
        out[f'big_toe_{s}'] = _nearest(verts, skin, J[f'toe1-2.{s}'][1])
        out[f'small_toe_{s}'] = _nearest(verts, skin, J[f'toe5-3.{s}'][1])
        ank = J[f'foot.{s}'][0]
        foot = skin[(np.abs(verts[skin, 0] - ank[0]) < 0.03) & (verts[skin, 2] < ank[2] - 0.03)]
        out[f'heel_{s}'] = int(foot[verts[foot, 1].argmax()])
    return out


def _nearest(verts, idx, p):
    return int(idx[np.linalg.norm(verts[idx] - p, axis=1).argmin()])


def neutral_data():
    """Parts/regions/landmarks on the neutral body, cached on disk."""
    b = base()
    if b.parts is None:
        p = os.path.join(CACHE, 'parts_v1.npz')
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            b.parts, b.region, b.landmarks = z['part'], z['region'], json.loads(str(z['landmarks']))
        else:
            v = shaped_verts(dict(gender=0.5, age=0.5, muscle=0.5, weight=0.5, height=0.5, proportions=0.5,
                                  race=dict(caucasian=1 / 3, african=1 / 3, asian=1 / 3)))
            b.parts, b.region = compute_parts(v)
            b.landmarks = landmarks(v, rest_joints(v))
            np.savez(p, part=b.parts, region=b.region, landmarks=json.dumps(b.landmarks))
    return b.parts, b.region, b.landmarks


# ---------------------------------------------------------------- clothing / hair (volume only: depth sees shape, not texture)
def vertex_normals(v, faces):
    n = np.zeros_like(v)
    tri = np.array([[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)])
    fn = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    for k in range(3):
        np.add.at(n, tri[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def smooth_scalar(x, edges, it):
    a, b = edges[:, 0], edges[:, 1]
    deg = np.bincount(a, minlength=len(x)) + np.bincount(b, minlength=len(x))
    for _ in range(it):
        s = np.bincount(a, x[b], len(x)) + np.bincount(b, x[a], len(x))
        x = np.where(deg > 0, 0.5 * x + 0.5 * s / np.maximum(deg, 1), x)
    return x


def random_outfit(rng):
    top = rng.choice(['bare', 'tight', 'tshirt', 'shirt', 'loose', 'jacket'], p=[0.05, 0.2, 0.3, 0.15, 0.2, 0.1])
    bottom = rng.choice(['shorts', 'tight', 'trousers', 'loose', 'skirt', 'dress'], p=[0.1, 0.2, 0.35, 0.15, 0.1, 0.1])
    hair = rng.choice(['none', 'short', 'bulk', 'ponytail', 'long'], p=[0.15, 0.35, 0.2, 0.15, 0.15])
    return dict(top=str(top), bottom=str(bottom), hair=str(hair), shoes=bool(rng.random() < 0.8),
                thick=float(rng.uniform(0.6, 1.4)))


def dress_verts(v, outfit, rng, faces, edges):
    """Offset skin along normals by garment thickness; returns new verts and the list of extra face groups."""
    b = base()
    _, region, _ = neutral_data()
    nrm = vertex_normals(v, faces)
    t = np.zeros(len(v))
    k = outfit['thick']
    z_hip = v[b.group_range('joint-pelvis')].mean(0)[2]
    torso, arm_u, arm_f = region == 'torso', region == 'upper_arm', region == 'forearm'
    leg_u, leg_l = region == 'upper_leg', region == 'lower_leg'
    shoulder = region == 'shoulder'
    top = outfit['top']
    if top != 'bare':
        base_t = {'tight': 0.004, 'tshirt': 0.008, 'shirt': 0.012, 'loose': 0.025, 'jacket': 0.035}[top] * k
        t[torso | shoulder | arm_u] = base_t
        if top in ('shirt', 'loose', 'jacket'):
            t[arm_f] = base_t * 0.9
        if top in ('loose', 'jacket', 'shirt'):  # hem flares out below the chest
            low = torso & (v[:, 2] < z_hip + 0.25)
            t[low] += 0.02 * k * np.clip((z_hip + 0.25 - v[low, 2]) / 0.25, 0, 1)
    bot = outfit['bottom']
    if bot != 'dress':
        bt = {'shorts': 0.01, 'tight': 0.004, 'trousers': 0.012, 'loose': 0.025, 'skirt': 0.004}[bot] * k
        hipzone = torso & (v[:, 2] < z_hip + 0.08)
        t[hipzone] = np.maximum(t[hipzone], bt)
        t[leg_u] = np.maximum(t[leg_u], bt)
        if bot in ('trousers', 'loose', 'tight'):
            t[leg_l] = bt * (1.4 if bot == 'loose' else 1.0)
    if outfit['shoes']:
        t[region == 'foot'] = 0.012
    t = smooth_scalar(t, edges, 6)
    v = v + nrm * t[:, None]
    extra = []
    if bot in ('skirt', 'dress'):
        extra.append('helper-skirt')
        sk = b.group_range('helper-skirt')
        c = v[sk].mean(0)
        flare = rng.uniform(1.0, 1.35) if bot == 'skirt' else rng.uniform(1.05, 1.5)
        rel = v[sk] - c
        lowness = np.clip((v[sk, 2].max() - v[sk, 2]) / max(np.ptp(v[sk, 2]), 1e-6), 0, 1)
        v[sk, :2] = c[:2] + rel[:, :2] * (1 + (flare - 1) * lowness[:, None])
        v[sk] += nrm[sk] * 0.006
    hair = outfit['hair']
    scalp = np.zeros(len(v), bool)
    if hair != 'none':  # hair = the scalp pushed out along its normals (helper-hair covers the face, unusable)
        head = region == 'head'
        head[BODY_END:] = False
        eye_z = v[b.group_range('helper-l-eye')].mean(0)[2]
        yc = v[head, 1].mean()
        scalp = head & ((v[:, 2] > eye_z + 0.035) | ((v[:, 1] > yc + 0.025) & (v[:, 2] > eye_z - 0.07)))
        bulk = {'short': rng.uniform(0.004, 0.012), 'bulk': rng.uniform(0.02, 0.05), 'ponytail': 0.006,
                'long': rng.uniform(0.008, 0.02)}[hair]
        th = smooth_scalar(np.where(scalp, bulk, 0.0), edges, 3)
        v = v + nrm * th[:, None]
        scalp = th > 0.5 * bulk
    if bot == 'skirt':  # shorten the (ankle-long) skirt helper
        sk = b.group_range('helper-skirt')
        top_z = v[sk, 2].max()
        v[sk, 2] = top_z - (top_z - v[sk, 2]) * rng.uniform(0.35, 0.7)
    return v, extra, scalp


def hair_tail(v, J, kind, rng):
    """Extra geometry rigidly attached to the head: a ponytail, or long hair down the back. -> verts, faces, bone."""
    head0, head1 = J['head']
    back = np.array([0.0, 1.0, 0.0])
    seg = 10
    if kind == 'ponytail':
        start = head0 + (head1 - head0) * 0.55 + back * 0.09
        length, r0 = rng.uniform(0.15, 0.35), rng.uniform(0.025, 0.04)
        path = [start + back * 0.03 * min(i, 3) / 3 + np.array([0, 0, -1.0]) * length * i / seg for i in range(seg + 1)]
        rad = [r0 * (1 - 0.7 * i / seg) for i in range(seg + 1)]
        sx = 1.0
    else:  # long hair: a flattened sheet behind the neck/shoulders
        start = head0 + (head1 - head0) * 0.45 + back * 0.08
        length = rng.uniform(0.15, 0.4)
        path = [start + np.array([0, 0.01 * i / seg, -length * i / seg]) for i in range(seg + 1)]
        rad = [0.075 for _ in range(seg + 1)]
        sx = 1.0
    ring = 8
    verts, faces = [], []
    for i, (p, r) in enumerate(zip(path, rad)):
        for j in range(ring):
            a = 2 * np.pi * j / ring
            verts.append(p + np.array([np.cos(a) * r * sx, np.sin(a) * r * (0.35 if kind == 'long' else 1.0), 0]))
    for i in range(seg):
        for j in range(ring):
            a, b2 = i * ring + j, i * ring + (j + 1) % ring
            faces.append([a, b2, b2 + ring, a + ring])
    faces.append(list(range(ring))[::-1])
    faces.append([seg * ring + j for j in range(ring)])
    return np.array(verts), faces


# ---------------------------------------------------------------- Blender objects
IR_ALBEDO = dict(skin=(0.45, 0.7), hair=(0.06, 0.45), shoe=(0.05, 0.5))  # ~850 nm reflectance


def cloth_albedo(rng):  # most dyes, even dark ones, are mid-grey at 850 nm; some black synthetics absorb it
    return rng.uniform(0.04, 0.15) if rng.random() < 0.12 else rng.uniform(0.18, 0.85)


class Person:
    """One body variant: mesh + armature. Labels and IR albedo are FACE attributes ('part', 'albedo')."""

    def __init__(self, name, shape, outfit, rng, material):
        b = base()
        parts, region, self.landmark_ids = neutral_data()
        v = shaped_verts(shape)
        J = rest_joints(v)
        groups = ['body', 'helper-l-eye', 'helper-r-eye']
        body_faces = [f for f, g in zip(b.faces, b.fgroup) if g in ('body',)]
        edges = np.array([[f[i], f[(i + 1) % len(f)]] for f in body_faces for i in range(len(f))])
        v, extra, scalp = dress_verts(v, outfit, rng, body_faces, edges)
        groups += extra
        faces = [f for f, g in zip(b.faces, b.fgroup) if g in groups]
        vpart = parts.copy()
        # IR albedo classes per vertex
        cls = np.full(len(v), 'skin', object)
        top, bot = outfit['top'], outfit['bottom']
        if top != 'bare':
            cls[np.isin(region, ['torso', 'shoulder', 'upper_arm'])] = 'top'
            if top in ('shirt', 'loose', 'jacket'):
                cls[region == 'forearm'] = 'top'
        lowzone = np.isin(region, ['upper_leg']) | ((region == 'torso') & (v[:, 2] < J['upperleg01.L'][0][2] + 0.08))
        cls[lowzone] = 'bottom'
        if bot in ('trousers', 'loose', 'tight'):
            cls[region == 'lower_leg'] = 'bottom'
        if outfit['shoes']:
            cls[region == 'foot'] = 'shoe'
        cls[b.group_range('helper-skirt')] = 'bottom'
        cls[scalp] = 'hair'
        alb = {'skin': rng.uniform(*IR_ALBEDO['skin']), 'hair': rng.uniform(*IR_ALBEDO['hair']),
               'top': cloth_albedo(rng), 'bottom': cloth_albedo(rng),
               'shoe': rng.uniform(*IR_ALBEDO['shoe'])}
        if bot == 'dress':
            alb['bottom'] = alb['top']
        valb = np.array([alb[c] for c in cls])
        extra_v, extra_f = (None, None)
        if outfit['hair'] in ('ponytail', 'long'):
            extra_v, extra_f = hair_tail(v, J, outfit['hair'], rng)
            n0 = len(v)
            v = np.vstack([v, extra_v])
            faces = faces + [[i + n0 for i in f] for f in extra_f]
            vpart = np.concatenate([vpart, np.where(extra_v[:, 0] >= 0, PART_ID['head_LW'], PART_ID['head_RW'])])
            valb = np.concatenate([valb, np.full(len(extra_v), alb['hair'])])
        self.n_tail = 0 if extra_v is None else len(extra_v)
        # ground the rest pose and centre it (helps nothing functionally, keeps numbers tidy)
        off = np.array([0, 0, -v[:BODY_END, 2].min()])
        v = v + off
        J = {k: (h + off, t + off) for k, (h, t) in J.items()}
        self.rest_J = J
        # mesh
        me = bpy.data.meshes.new(name)
        me.from_pydata(v.tolist(), [], faces)
        fp = np.array([np.bincount(vpart[f], minlength=32).argmax() for f in faces], np.float32)
        fa = np.array([valb[f].mean() for f in faces], np.float32)
        me.attributes.new('part', 'FLOAT', 'FACE').data.foreach_set('value', fp)
        me.attributes.new('albedo', 'FLOAT', 'FACE').data.foreach_set('value', fa)
        me.materials.append(material)
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        # armature
        ad = bpy.data.armatures.new(name + '_rig')
        arm = bpy.data.objects.new(name + '_rig', ad)
        bpy.context.scene.collection.objects.link(arm)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode='EDIT')
        for bn in b.bones:
            spec = b.rig[bn]
            eb = ad.edit_bones.new(bn)
            eb.head, eb.tail = J[bn][0].tolist(), J[bn][1].tolist()
            eb.roll = spec['roll']
            if spec['parent']:
                eb.parent = ad.edit_bones[spec['parent']]
                eb.use_connect = False
        bpy.ops.object.mode_set(mode='OBJECT')
        # weights
        for bn, lst in b.weights.items():
            vg = ob.vertex_groups.new(name=bn)
            by_w = {}
            for i, w in lst:
                by_w.setdefault(w, []).append(i)
            for w, ids in by_w.items():
                vg.add(ids, w, 'REPLACE')
        if self.n_tail:
            ob.vertex_groups['head'].add(list(range(len(v) - self.n_tail, len(v))), 1.0, 'REPLACE')
        mod = ob.modifiers.new('rig', 'ARMATURE')
        mod.object = arm
        ob.parent = arm
        self.ob, self.arm, self.shape, self.outfit = ob, arm, shape, outfit
        # rest rotations in armature space (bone y axis along head->tail)
        self.rest = {bn: np.array(ad.bones[bn].matrix_local.to_3x3()) for bn in b.bones}
        self.parent = {bn: b.rig[bn]['parent'] for bn in b.bones}
        self.leg_len = np.linalg.norm(J['upperleg01.L'][0] - J['foot.L'][0])
        self.n_verts = len(v)

    def remove(self):
        me, ad = self.ob.data, self.arm.data
        bpy.data.objects.remove(self.ob)
        bpy.data.objects.remove(self.arm)
        bpy.data.meshes.remove(me)
        bpy.data.armatures.remove(ad)

    # ------------------------------------------------------------ posing
    def set_pose(self, T):
        """T: bone -> 3x3 armature-space rotation of the posed bone (bones not in T follow their parent rigidly)."""
        b = base()
        pose = {}
        for bn in b.bones:
            p = self.parent[bn]
            if bn in T and isinstance(T[bn], tuple):  # ('local_x', angle): bend about the bone's own X axis
                a = T[bn][1]
                rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
                pose[bn] = pose[p] @ self.rest[p].T @ self.rest[bn] @ rx
            elif bn in T:
                pose[bn] = T[bn]
            elif p:
                pose[bn] = pose[p] @ self.rest[p].T @ self.rest[bn]
            else:
                pose[bn] = self.rest[bn]
        pb = self.arm.pose.bones
        for bn in b.bones:
            p = self.parent[bn]
            if p:
                basis = self.rest[bn].T @ self.rest[p] @ pose[p].T @ pose[bn]
            else:
                basis = self.rest[bn].T @ pose[bn]
            q = Matrix(basis.tolist()).to_quaternion()
            pb[bn].rotation_mode = 'QUATERNION'
            pb[bn].rotation_quaternion = q
            pb[bn].location = (0, 0, 0)

    def points(self, verts_world):
        """Posed world positions: dict bone -> (head, tail), plus landmark vertices."""
        mw = np.array(self.arm.matrix_world)
        out = {}
        for pb in self.arm.pose.bones:
            h = mw @ np.array([*pb.head, 1.0]); t = mw @ np.array([*pb.tail, 1.0])
            out[pb.name] = (h[:3], t[:3])
        lm = {k: verts_world[i] for k, i in self.landmark_ids.items()}
        return out, lm

    def world_verts(self, depsgraph):
        ev = self.ob.evaluated_get(depsgraph)
        me = ev.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3).astype(np.float64)
        mw = np.array(ev.matrix_world)
        return co @ mw[:3, :3].T + mw[:3, 3]


def eval_point(spec, bones, lm):
    k = spec[0]
    if k == 'mid':
        return 0.5 * (eval_point(spec[1], bones, lm) + eval_point(spec[2], bones, lm))
    if k == 'vertex':
        return lm[spec[1]]
    return bones[spec[1]][0 if k == 'head' else 1]
