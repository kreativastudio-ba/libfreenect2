"""CMU mocap (cgspeed BVH, preprocessed to motion.npz) -> MakeHuman default-rig bone rotations.

Retargeting by world-space rotation deltas: for a source joint j with T-pose (frame 0) world rotation S0 and current
world rotation St, a mapped target bone gets  Tt = (St S0^T) C T_rest,  where C swings the target rest bone direction
onto the source T-pose segment direction (MakeHuman rests in an A-pose, CMU frame 0 is a T-pose).
"""
import os
import numpy as np

from common import CACHE

# BVH (Y up, faces +Z, +X = actor's left) -> Blender (Z up, faces -Y, +X = left)
M = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])

# target bone -> (source joint, source child that gives the segment direction or None)
MAP = {'root': ('Hips', None),
       'spine05': ('LowerBack', 'Spine'), 'spine04': ('LowerBack', 'Spine'),
       'spine03': ('Spine', 'Spine1'), 'spine02': ('Spine', 'Spine1'), 'spine01': ('Spine1', None),
       'neck01': ('Neck', 'Neck1'), 'neck02': ('Neck1', 'Head'), 'neck03': ('Neck1', 'Head'), 'head': ('Head', 'HeadEnd')}
for s, S in (('L', 'Left'), ('R', 'Right')):
    MAP.update({f'clavicle.{s}': (f'{S}Shoulder', f'{S}Arm'),
                f'upperarm01.{s}': (f'{S}Arm', f'{S}ForeArm'), f'upperarm02.{s}': (f'{S}Arm', f'{S}ForeArm'),
                f'lowerarm01.{s}': (f'{S}ForeArm', f'{S}Hand'), f'lowerarm02.{s}': (f'{S}ForeArm', f'{S}Hand'),
                f'wrist.{s}': (f'{S}Hand', f'{S}HandIndex1'),
                f'pelvis.{s}': (f'{s}HipJoint', f'{S}UpLeg'),
                f'upperleg01.{s}': (f'{S}UpLeg', f'{S}Leg'), f'upperleg02.{s}': (f'{S}UpLeg', f'{S}Leg'),
                f'lowerleg01.{s}': (f'{S}Leg', f'{S}Foot'), f'lowerleg02.{s}': (f'{S}Leg', f'{S}Foot'),
                f'foot.{s}': (f'{S}Foot', f'{S}ToeBase')})
LEGS = [b for b in MAP if b.split('.')[0] in ('upperleg01', 'upperleg02', 'lowerleg01', 'lowerleg02', 'foot')]


def euler_zyx(a):
    z, y, x = np.radians(a[..., 0]), np.radians(a[..., 1]), np.radians(a[..., 2])
    cz, sz, cy, sy, cx, sx = np.cos(z), np.sin(z), np.cos(y), np.sin(y), np.cos(x), np.sin(x)
    R = np.empty(a.shape[:-1] + (3, 3))
    R[..., 0, 0] = cz * cy; R[..., 0, 1] = cz * sy * sx - sz * cx; R[..., 0, 2] = cz * sy * cx + sz * sx
    R[..., 1, 0] = sz * cy; R[..., 1, 1] = sz * sy * sx + cz * cx; R[..., 1, 2] = sz * sy * cx - cz * sx
    R[..., 2, 0] = -sy; R[..., 2, 1] = cy * sx; R[..., 2, 2] = cy * cx
    return R


def swing(a, b):
    """Smallest rotation taking direction a onto direction b."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(a @ b)
    if c < -0.9999:
        p = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]); p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def axis_angle(axis, ang):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


class Motion:
    def __init__(self):
        z = np.load(os.path.join(CACHE, 'motion.npz'))
        self.names = list(z['names']); self.parents = z['parents']
        # end site under Head -> 'HeadEnd'
        for i, n in enumerate(self.names):
            if n == '' and self.names[self.parents[i]] == 'Head':
                self.names[i] = 'HeadEnd'
        self.idx = {n: i for i, n in enumerate(self.names) if n}
        self.offsets, self.rot, self.start, self.clip = z['offsets'], z['rot'], z['start'], list(z['clip'])

    def sample(self, rng):
        c = int(rng.integers(len(self.clip)))
        a, b = self.start[c], self.start[c + 1]
        f = int(rng.integers(a + 1, b)) if b - a > 1 else a
        return c, f - a

    def fk(self, c, f):
        """World rotations [J,3,3] and positions [J,3] (Blender axes, BVH units) of clip c frame f."""
        r = self.rot[self.start[c] + f]
        L = euler_zyx(r)
        off = self.offsets[c]
        n = len(self.names)
        G = np.empty((n, 3, 3)); P = np.empty((n, 3))
        for j in range(n):
            p = self.parents[j]
            if p < 0:
                G[j] = L[j]; P[j] = off[j]
            else:
                G[j] = G[p] @ L[j]; P[j] = P[p] + G[p] @ off[j]
        return M @ G @ M.T, P @ M.T

    def retarget(self, person, c, f, seated=None, deyaw=False):
        """-> bone rotations for Person.set_pose. seated: None or dict(lean, thigh, knee, splay) in radians.
        deyaw: turn the whole body so the hips face -Y (the caller then chooses the heading)."""
        G0, P0 = self.fk(c, 0)
        Gt, _ = self.fk(c, f)
        D = {j: Gt[i] @ G0[i].T for j, i in self.idx.items()}
        if seated is not None:  # pelvis upright, facing -Y, leaning by 'lean' (+ = forward)
            Q = axis_angle([1, 0, 0], seated['lean']) @ D['Hips'].T
            D = {j: Q @ d for j, d in D.items()}
        elif deyaw:
            fwd = D['Hips'] @ np.array([0, -1.0, 0])
            Q = axis_angle([0, 0, 1], -np.arctan2(fwd[0], -fwd[1]))
            D = {j: Q @ d for j, d in D.items()}
        T = {}
        for bone, (sj, child) in MAP.items():
            R = person.rest[bone]
            if child is not None:
                ds = P0[self.idx[child]] - P0[self.idx[sj]]
                C = swing(R[:, 1], ds) if np.linalg.norm(ds) > 1e-6 else np.eye(3)
            else:
                C = np.eye(3)
            T[bone] = D[sj] @ C @ R
        if seated is not None:
            T.update(self.seated_legs(person, 0.0, seated))
        return T

    def seated_legs(self, person, yaw, s):
        Rz = axis_angle([0, 0, 1], yaw)
        fwd, down = Rz @ np.array([0, -1.0, 0]), np.array([0, 0, -1.0])
        out = {}
        for side, sg in (('L', 1), ('R', -1)):
            lat = Rz @ np.array([sg * 1.0, 0, 0])
            thigh = fwd * np.cos(s['thigh']) + down * np.sin(s['thigh']) + lat * s['splay']
            shin = down * np.cos(s['knee'] - np.pi / 2) - fwd * np.sin(s['knee'] - np.pi / 2) + lat * 0.5 * s['splay']
            foot = fwd + down * 0.35
            for bones, d in (((f'upperleg01.{side}', f'upperleg02.{side}'), thigh),
                             ((f'lowerleg01.{side}', f'lowerleg02.{side}'), shin), ((f'foot.{side}',), foot)):
                for bn in bones:
                    R = person.rest[bn]
                    RzR = Rz @ R
                    out[bn] = swing(RzR[:, 1], d) @ RzR
        return out


def finger_pose(person, rng, T):
    """Random hand states (open / relaxed / fist / point) as rotations of the finger bones about their local X."""
    states = []
    for side in 'LR':
        st = rng.choice(['open', 'relaxed', 'fist', 'point'], p=[0.3, 0.35, 0.2, 0.15])
        states.append(str(st))
        curl = {'open': 0.0, 'relaxed': 0.45, 'fist': 1.0, 'point': 1.0}[st]
        for i in range(1, 6):
            c = curl * rng.uniform(0.85, 1.0)
            if st == 'point' and i == 2:
                c = 0.05
            for k, mx in zip((1, 2, 3), (np.radians(75), np.radians(95), np.radians(70)) if i > 1 else
                             (np.radians(15), np.radians(35), np.radians(45))):
                T[f'finger{i}-{k}.{side}'] = ('local_x', c * mx)
    return states
