# SPDX-License-Identifier: GPL-3.0-or-later
"""The Kinect rig (libfreenect2 body_rig.h) in Blender: armature from the rig JSON, keyframes, forward kinematics.

Rig space: right-handed, metres, +Y up, floor y = 0, the person faces +Z, their left +X. Blender: (x, y, z) ->
(x, -z, y), so the person faces -Y (Blender's front view) with their left at +X. Rest: T-pose, every local rotation
the identity.
"""
import json
import bpy
from mathutils import Matrix, Quaternion, Vector

BONES = ['Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', 'Head']
for _s in ('Left', 'Right'):
    BONES += [_s + n for n in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand')]
for _s in ('Left', 'Right'):
    BONES += [_s + n for n in ('UpperLeg', 'LowerLeg', 'Foot', 'Toes')]
FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
for _s in ('Left', 'Right'):
    BONES += [_s + f + j for f in FINGERS for j in ('Proximal', 'Intermediate', 'Distal')]
PARENTS = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20] + \
    [p for h in (9, 13) for f in range(5) for p in (h, 22 + (h == 13) * 15 + f * 3, 23 + (h == 13) * 15 + f * 3)]
BODY = BONES[:22]
INDEX = {n: i for i, n in enumerate(BONES)}

# A default skeleton (an adult, measured by kinect_mocap) for bones a live sender leaves out.
DEFAULT_OFFSETS = [(0, 0.806, 0), (0, 0.045, 0), (0, 0.125, 0), (0, 0.139, 0), (0, 0.139, 0), (0, 0.041, 0),
                   (0.032, 0.09, -0.018), (0.129, 0, 0), (0.26, 0, 0), (0.278, 0, 0),
                   (-0.032, 0.09, -0.018), (-0.129, 0, 0), (-0.26, 0, 0), (-0.278, 0, 0),
                   (0.081, 0, 0), (0, -0.376, 0), (0, -0.367, 0), (0, -0.032, 0.102),
                   (-0.081, 0, 0), (0, -0.376, 0), (0, -0.367, 0), (0, -0.032, 0.102)]
_FINGER_L = [(0.024, -0.007, 0.021), (0.026, 0, 0.026), (0.02, 0, 0.02), (0.097, 0, 0.022), (0.033, 0, 0),
             (0.024, 0, 0), (0.098, 0, 0), (0.036, 0, 0), (0.026, 0, 0), (0.096, 0, -0.02), (0.031, 0, 0),
             (0.023, 0, 0), (0.078, 0, -0.04), (0.024, 0, 0), (0.017, 0, 0)]
DEFAULT_OFFSETS += _FINGER_L + [(-x, y, z) for x, y, z in _FINGER_L]
_LEAF_TAILS = {'Head': (0, 0.236, 0), 'LeftHand': (0.098, 0, 0), 'RightHand': (-0.098, 0, 0),
               'LeftToes': (0, -0.014, 0.044), 'RightToes': (0, -0.014, 0.044)}

# Rig space -> Blender: a quarter turn about X.
C = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
CQ = C.to_quaternion()


def default_tails(offsets):
    """Bone tips: the first child's head (the hands: a palm length), finger ends: as long as the bone before."""
    tails = []
    for b, n in enumerate(BONES):
        if n in _LEAF_TAILS:
            t = Vector(_LEAF_TAILS[n])
            if n.endswith('Hand'):
                t = t * (Vector(offsets[INDEX[n.replace('Hand', 'MiddleProximal')]]).length / 0.098)
            tails.append(tuple(t))
        elif b in PARENTS:
            tails.append(tuple(offsets[PARENTS.index(b)]))
        else:
            tails.append(tuple(offsets[b]))  # finger tip: the same as the bone's own offset from its parent
    return tails


def rig_to_blender_quat(q):
    """(x, y, z, w) rig space -> Blender Quaternion in armature space."""
    return CQ @ Quaternion((q[3], q[0], q[1], q[2])) @ CQ.conjugated()


def load_json(path):
    with open(path) as f:
        d = json.load(f)
    if not str(d.get('format', '')).startswith('libfreenect2 rig') or d.get('bones') != BONES:
        raise ValueError('%s: not a libfreenect2 rig JSON (kinect_mocap --json)' % path)
    return d


def ensure_object_mode(context):
    if context.view_layer.objects.active and context.view_layer.objects.active.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')


def build_armature(context, name, offsets, tails):
    """The T-pose rest skeleton (rig-space offsets and tails, metres) as an armature object at the origin."""
    ensure_object_mode(context)
    arm = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, arm)
    context.scene.collection.objects.link(obj)
    obj.show_in_front = True
    obj['kinect_rig'] = 1
    context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    heads = []
    for b, n in enumerate(BONES):
        p = PARENTS[b]
        heads.append(Vector(offsets[b]) + (heads[p] if p >= 0 else Vector()))
        eb = arm.edit_bones.new(n)
        eb.head = C @ heads[b]
        t = Vector(tails[b])
        eb.tail = C @ (heads[b] + (t if t.length > 1e-4 else Vector((0, 0.02, 0))))
        eb.roll = 0
        if p >= 0:
            eb.parent = arm.edit_bones[BONES[p]]
            eb.use_connect = (Vector(offsets[b]) - Vector(tails[p])).length < 1e-5
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in obj.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    return obj


class Poser:
    """Local rig rotations -> pose bone values of a Kinect armature (any bone roll)."""

    def __init__(self, obj):
        self.obj = obj
        self.rest = [obj.data.bones[n].matrix_local.to_quaternion() for n in BONES]
        self.rest_inv = [q.inverted() for q in self.rest]
        self.hips_head = obj.data.bones['Hips'].head_local.copy()

    def basis(self, b, q):
        """Pose bone rotation_quaternion of bone b for the local rig rotation q (x, y, z, w)."""
        return self.rest_inv[b] @ rig_to_blender_quat(q) @ self.rest[b]

    def location(self, hips):
        """Hips pose bone location for a rig-space hips position."""
        return self.rest_inv[0] @ (C @ Vector(hips) - self.hips_head)

    def apply(self, rots, hips):
        """Pose the armature now: rots {name: (x, y, z, w)} (missing: unchanged), hips rig-space position or None."""
        pbs = self.obj.pose.bones
        for n, q in rots.items():
            if n in INDEX:
                pbs[n].rotation_quaternion = self.basis(INDEX[n], q)
        if hips is not None:
            pbs['Hips'].location = self.location(hips)


def write_curves(obj, action, channels):
    """channels: [(data_path, index, group, [frame...], [value...])] -> F-curves with linear keys (replacing)."""
    obj.animation_data_create()
    obj.animation_data.action = action
    for path, idx, group, xs, ys in channels:
        if hasattr(action, 'fcurve_ensure_for_datablock'):
            fc = action.fcurve_ensure_for_datablock(obj, path, index=idx, group_name=group)
        else:  # Blender < 4.4: legacy actions
            fc = action.fcurves.find(path, index=idx) or action.fcurves.new(path, index=idx, action_group=group)
        kp = fc.keyframe_points
        kp.clear()
        kp.add(len(xs))
        kp.foreach_set('co', [v for xy in zip(xs, ys) for v in xy])
        kp.foreach_set('interpolation', [1] * len(xs))  # LINEAR
        fc.update()


def keyframe_take(obj, frames, start, name, fingers=True):
    """frames: [(hips (x, y, z) rig space, [52 x (x, y, z, w)])] -> a new action on the Kinect armature, one key per
    frame from `start`. Quaternions are kept sign-continuous. fingers False: the fingers stay at rest (not keyed)."""
    poser = Poser(obj)
    xs = [start + i for i in range(len(frames))]
    bones = range(len(BONES) if fingers else len(BODY))
    vals = {b: [] for b in bones}
    locs = []
    for hips, rots in frames:
        locs.append(poser.location(hips))
        for b in bones:
            q = poser.basis(b, rots[b])
            if vals[b] and vals[b][-1].dot(q) < 0:
                q.negate()
            vals[b].append(q)
    channels = [('pose.bones["Hips"].location', i, 'Hips', xs, [v[i] for v in locs]) for i in range(3)]
    for b in bones:
        n = BONES[b]
        channels += [('pose.bones["%s"].rotation_quaternion' % n, i, n, xs, [q[i] for q in vals[b]]) for i in range(4)]
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    write_curves(obj, action, channels)
    return action


def world_deltas(rots, obj_rot=Quaternion()):
    """Forward kinematics of local rig rotations: {name: world rotation relative to the T-pose rest} in Blender's
    world (obj_rot: the armature object's rotation). Bones missing in rots keep their rest (identity) locally."""
    g, out = [], {}
    for b, n in enumerate(BONES):
        q = rots.get(n)
        local = Quaternion((q[3], q[0], q[1], q[2])) if q is not None else Quaternion()
        g.append(g[PARENTS[b]] @ local if PARENTS[b] >= 0 else local)
        out[n] = obj_rot @ CQ @ g[b] @ CQ.conjugated() @ obj_rot.conjugated()
    return out
