"""Definitions shared by the Blender workers and the plain-Python tools: paths, camera, parts, joints, PNG I/O.

Image convention (all outputs): the libfreenect2 *undistorted* depth geometry (Registration::undistortDepth),
in the Kinect's raw orientation, which is mirrored like the Kinect SDK's depth frame. A camera-space point
(X, Y, Z) in the Kinect SDK convention (metres, +X to the sensor's left, +Y up, +Z out of the sensor) lands on
pixel  u = cx + fx * X / Z,  v = cy - fy * Y / Z  (pixel centres at integer u, v), i.e. exactly where
undistortDepth puts it.
"""
import json, os, struct, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('KREATIVA_BODY_CACHE', os.path.expanduser('~/.cache/kreativa-body'))
W, H = 512, 424

# IR/depth camera of the user's Kinect v2 (raw/params.txt of a kinect-recorder take): fx fy cx cy k1 k2 k3 p1 p2.
# Override with KINECT_PARAMS=path/to/params.txt.
DEFAULT_IR = [366.408386, 366.408386, 260.365814, 202.096207, 0.0878022686, -0.27236101, 0.0976577029, 0.0, 0.0]


def ir_params():
    p = os.environ.get('KINECT_PARAMS')
    if p:
        for line in open(p):
            t = line.split()
            if t and t[0] == 'ir':
                return [float(v) for v in t[1:10]]
    return DEFAULT_IR


def undistort_valid_mask(ir=None):
    """Pixels libfreenect2's undistortDepth can fill: its map sends undistorted pixel (x, y) to the distorted
    pixel distort(x, y) (rounded); outside the sensor it writes 0. Same formula as RegistrationImpl::distort."""
    fx, fy, cx, cy, k1, k2, k3, p1, p2 = ir or ir_params()
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    dx, dy = (x - cx) / fx, (y - cy) / fy
    r2 = dx * dx + dy * dy
    kr = 1 + ((k3 * r2 + k2) * r2 + k1) * r2
    mx = fx * (dx * kr + p2 * (r2 + 2 * dx * dx) + p1 * 2 * dx * dy) + cx
    my = fy * (dy * kr + p1 * (r2 + 2 * dy * dy) + p2 * 2 * dx * dy) + cy
    ix, iy = np.round(mx), np.round(my)  # libfreenect2: (int)(mx + 0.5)
    return (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)


# --- 31 body parts (Shotton et al. 2011 layout). L/R = the person's own left/right. -------------------------
PARTS = [  # id, name, RGB for visualisation
    (0, 'background', (0, 0, 0)),
    (1, 'head_LU', (255, 106, 77)), (2, 'head_RU', (255, 196, 0)), (3, 'head_LW', (186, 120, 255)),
    (4, 'head_RW', (0, 214, 255)), (5, 'neck', (255, 255, 255)),
    (6, 'shoulder_L', (255, 0, 140)), (7, 'shoulder_R', (0, 160, 80)),
    (8, 'upper_arm_L', (255, 140, 200)), (9, 'upper_arm_R', (110, 230, 110)),
    (10, 'elbow_L', (150, 0, 60)), (11, 'elbow_R', (0, 90, 40)),
    (12, 'forearm_L', (255, 80, 80)), (13, 'forearm_R', (80, 255, 200)),
    (14, 'wrist_L', (120, 60, 0)), (15, 'wrist_R', (0, 70, 120)),
    (16, 'hand_L', (255, 230, 120)), (17, 'hand_R', (120, 170, 255)),
    (18, 'torso_LU', (200, 40, 255)), (19, 'torso_RU', (40, 120, 255)),
    (20, 'torso_LW', (255, 150, 40)), (21, 'torso_RW', (60, 200, 220)),
    (22, 'upper_leg_L', (230, 230, 0)), (23, 'upper_leg_R', (0, 120, 230)),
    (24, 'knee_L', (130, 130, 0)), (25, 'knee_R', (0, 50, 140)),
    (26, 'lower_leg_L', (255, 120, 0)), (27, 'lower_leg_R', (100, 80, 255)),
    (28, 'ankle_L', (140, 50, 0)), (29, 'ankle_R', (50, 0, 140)),
    (30, 'foot_L', (255, 60, 30)), (31, 'foot_R', (30, 100, 255)),
]
PART_ID = {n: i for i, n, _ in PARTS}
PART_RGB = np.array([c for _, _, c in PARTS], np.uint8)

# --- Kinect SDK v2 JointType order (0..24). Each joint is defined on the MakeHuman default rig:
# ('head'|'tail', bone) = that end of the posed bone; ('mid', a, b) = midpoint of two such points.
KINECT_JOINTS = [
    ('SpineBase', ('mid', ('head', 'upperleg01.L'), ('head', 'upperleg01.R'))),
    ('SpineMid', ('head', 'spine03')),
    ('Neck', ('head', 'neck02')),
    ('Head', ('mid', ('head', 'head'), ('tail', 'head'))),
    ('ShoulderLeft', ('head', 'upperarm01.L')),
    ('ElbowLeft', ('head', 'lowerarm01.L')),
    ('WristLeft', ('head', 'wrist.L')),
    ('HandLeft', ('mid', ('head', 'wrist.L'), ('head', 'finger3-1.L'))),
    ('ShoulderRight', ('head', 'upperarm01.R')),
    ('ElbowRight', ('head', 'lowerarm01.R')),
    ('WristRight', ('head', 'wrist.R')),
    ('HandRight', ('mid', ('head', 'wrist.R'), ('head', 'finger3-1.R'))),
    ('HipLeft', ('head', 'upperleg01.L')),
    ('KneeLeft', ('head', 'lowerleg01.L')),
    ('AnkleLeft', ('head', 'foot.L')),
    ('FootLeft', ('head', 'toe3-1.L')),
    ('HipRight', ('head', 'upperleg01.R')),
    ('KneeRight', ('head', 'lowerleg01.R')),
    ('AnkleRight', ('head', 'foot.R')),
    ('FootRight', ('head', 'toe3-1.R')),
    ('SpineShoulder', ('head', 'neck01')),
    ('HandTipLeft', ('tail', 'finger3-3.L')),
    ('ThumbLeft', ('tail', 'finger1-3.L')),
    ('HandTipRight', ('tail', 'finger3-3.R')),
    ('ThumbRight', ('tail', 'finger1-3.R')),
]

# --- COCO-WholeBody keypoints 0..22 (body + feet) and 91..132 (hands); face 23..90 is not produced.
# ('vertex', name) = a fixed base-mesh vertex chosen in human.py (surface landmarks); others as above.
_HAND = lambda s: [('wrist', ('head', f'wrist.{s}'))] + [
    (f'{f}{k}', (e, f'finger{i}-{j}.{s}'))
    for i, f in enumerate(['thumb', 'index', 'middle', 'ring', 'pinky'], 1)
    for k, (e, j) in enumerate([('head', 1), ('head', 2), ('head', 3), ('tail', 3)], 1)]
COCO_WB = [
    ('nose', ('vertex', 'nose')), ('left_eye', ('vertex', 'eye_L')), ('right_eye', ('vertex', 'eye_R')),
    ('left_ear', ('vertex', 'ear_L')), ('right_ear', ('vertex', 'ear_R')),
    ('left_shoulder', ('head', 'upperarm01.L')), ('right_shoulder', ('head', 'upperarm01.R')),
    ('left_elbow', ('head', 'lowerarm01.L')), ('right_elbow', ('head', 'lowerarm01.R')),
    ('left_wrist', ('head', 'wrist.L')), ('right_wrist', ('head', 'wrist.R')),
    ('left_hip', ('head', 'upperleg01.L')), ('right_hip', ('head', 'upperleg01.R')),
    ('left_knee', ('head', 'lowerleg01.L')), ('right_knee', ('head', 'lowerleg01.R')),
    ('left_ankle', ('head', 'foot.L')), ('right_ankle', ('head', 'foot.R')),
    ('left_big_toe', ('vertex', 'big_toe_L')), ('left_small_toe', ('vertex', 'small_toe_L')),
    ('left_heel', ('vertex', 'heel_L')), ('right_big_toe', ('vertex', 'big_toe_R')),
    ('right_small_toe', ('vertex', 'small_toe_R')), ('right_heel', ('vertex', 'heel_R')),
] + [('left_hand_' + n, d) for n, d in _HAND('L')] + [('right_hand_' + n, d) for n, d in _HAND('R')]
COCO_WB_INDEX = list(range(23)) + list(range(91, 133))  # index of each entry above in the 133-point layout


def _vis_parts():
    """Joint name -> body parts that count as 'this joint is seen' when they cover its pixel."""
    p = PART_ID
    def side(s):
        S = s[0].upper()
        return {
            'shoulder': {p[f'shoulder_{S}'], p[f'upper_arm_{S}'], p[f'torso_{S}U'], p['neck']},
            'elbow': {p[f'elbow_{S}'], p[f'upper_arm_{S}'], p[f'forearm_{S}']},
            'wrist': {p[f'wrist_{S}'], p[f'forearm_{S}'], p[f'hand_{S}']},
            'hand': {p[f'hand_{S}'], p[f'wrist_{S}']},
            'hip': {p[f'torso_{S}W'], p[f'upper_leg_{S}']},
            'knee': {p[f'knee_{S}'], p[f'upper_leg_{S}'], p[f'lower_leg_{S}']},
            'ankle': {p[f'ankle_{S}'], p[f'lower_leg_{S}'], p[f'foot_{S}']},
            'foot': {p[f'foot_{S}'], p[f'ankle_{S}']}}
    head = {p['head_LU'], p['head_RU'], p['head_LW'], p['head_RW']}
    torso = {p['torso_LU'], p['torso_RU'], p['torso_LW'], p['torso_RW']}
    out = {'SpineBase': {p['torso_LW'], p['torso_RW'], p['upper_leg_L'], p['upper_leg_R']}, 'SpineMid': torso,
           'Neck': head | {p['neck'], p['torso_LU'], p['torso_RU']}, 'Head': head | {p['neck']},
           'SpineShoulder': {p['neck'], p['torso_LU'], p['torso_RU'], p['shoulder_L'], p['shoulder_R']},
           'nose': head, 'left_eye': head, 'right_eye': head, 'left_ear': head, 'right_ear': head}
    for s, S in (('left', 'Left'), ('right', 'Right')):
        d = side(s)
        for k in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle'):
            out[k.capitalize() + S] = out[f'{s}_{k}'] = d[k]
        out['Hand' + S] = out['HandTip' + S] = out['Thumb' + S] = d['hand']
        out['Foot' + S] = out[f'{s}_big_toe'] = out[f'{s}_small_toe'] = out[f'{s}_heel'] = d['foot']
        for n, _ in _HAND(S[0]):
            out[f'{s}_hand_{n}'] = d['hand'] | (d['wrist'] if n == 'wrist' else set())
    return out


VIS_PARTS = _vis_parts()


def write_png(path, a):
    """Minimal PNG encoder (Blender's Python has no PIL): uint8/uint16 grey, uint8 RGB. Sub filter."""
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    ch = 1 if a.ndim == 2 else a.shape[2]
    bits = 16 if a.dtype == np.uint16 else 8
    bpp = ch * bits // 8
    rows = a.astype('>u2' if bits == 16 else np.uint8).view(np.uint8).reshape(h, w * bpp)
    f = rows.copy()
    f[:, bpp:] -= rows[:, :-bpp]  # PNG "Sub": byte-wise difference to the pixel on the left, mod 256
    raw = np.hstack([np.ones((h, 1), np.uint8), f]).tobytes()

    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    hdr = struct.pack('>IIBBBBB', w, h, bits, {1: 0, 3: 2}[ch], 0, 0, 0)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        fh.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', hdr) + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))
    os.replace(tmp, path)


def sample_dir(out, idx):
    return os.path.join(out, f'{idx // 1000:05d}')


def sample_prefix(out, idx):
    return os.path.join(sample_dir(out, idx), f'{idx:07d}')


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, separators=(',', ':'))
    os.replace(tmp, path)
