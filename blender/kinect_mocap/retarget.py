# SPDX-License-Identifier: GPL-3.0-or-later
"""Bone mapping presets and world-space retargeting from a Kinect armature (Unity HumanBodyBones names) to any
humanoid armature.

Retargeting: each mapped target bone gets the source bone's world rotation relative to the source's rest pose,
applied on top of the target's rest pose after aligning the two rest poses bone by bone (the target bone turned
onto the source bone's rest direction: T-pose vs A-pose, bone roll and bone axis conventions do not matter). The
rigs may face different ways (the yaw between them is found from the shoulders and hips). Hips position: relative
to the start, scaled by the ratio of leg lengths. The target is driven through Copy Rotation / Copy Location
constraints on empties, so rigs whose controls hang under constrained helper bones (Rigify) evaluate correctly, and
baked with visual keying.
"""
import re
import bpy
from mathutils import Matrix, Vector

from .rig import BONES, FINGERS, write_curves

SIDES = ('Left', 'Right')
CONSTRAINT = 'Kinect retarget'

# Which bone's head the bone points at (first one mapped); none: the bone's own axis.
NEXT = {'Hips': ['Neck', 'UpperChest', 'Chest', 'Spine'], 'Spine': ['Chest', 'UpperChest', 'Neck'],
        'Chest': ['UpperChest', 'Neck'], 'UpperChest': ['Neck', 'Head'], 'Neck': ['Head']}
for _s in SIDES:
    NEXT.update({_s + 'Shoulder': [_s + 'UpperArm'], _s + 'UpperArm': [_s + 'LowerArm'],
                 _s + 'LowerArm': [_s + 'Hand'],
                 _s + 'Hand': [_s + 'MiddleProximal', _s + 'IndexProximal', _s + 'RingProximal'],
                 _s + 'UpperLeg': [_s + 'LowerLeg'], _s + 'LowerLeg': [_s + 'Foot'], _s + 'Foot': [_s + 'Toes']})
    for _f in FINGERS:
        NEXT[_s + _f + 'Proximal'] = [_s + _f + 'Intermediate']
        NEXT[_s + _f + 'Intermediate'] = [_s + _f + 'Distal']


# ---------------------------------------------------------------------------------------------------------------
# Mapping presets: functions of the target armature object -> {kinect bone: target bone}

def _sided(table, side_fmt):
    """table: {'Shoulder': 'shoulder.{s}', ...} -> both sides, {s} = side_fmt[side]."""
    return {s + k: v.format(s=side_fmt[s]) for s in SIDES for k, v in table.items()}


_RIGIFY_FINGERS = {f + j: n + '.0%d.{s}' % (i + 1) for f, n in zip(FINGERS, ('thumb', 'f_index', 'f_middle', 'f_ring',
                                                                            'f_pinky'))
                   for i, j in enumerate(('Proximal', 'Intermediate', 'Distal'))}
_RIGIFY_LIMBS = {'Shoulder': 'shoulder.{s}', 'UpperArm': 'upper_arm.{s}', 'LowerArm': 'forearm.{s}',
                 'Hand': 'hand.{s}', 'UpperLeg': 'thigh.{s}', 'LowerLeg': 'shin.{s}', 'Foot': 'foot.{s}',
                 'Toes': 'toe.{s}'}
RIGIFY_META = {'Hips': 'spine', 'Spine': 'spine.001', 'Chest': 'spine.002', 'UpperChest': 'spine.003',
               'Neck': 'spine.004', 'Head': 'spine.006'}
RIGIFY_META.update(_sided(dict(_RIGIFY_LIMBS, **_RIGIFY_FINGERS), {'Left': 'L', 'Right': 'R'}))
RIGIFY_DEF = {k: 'DEF-' + v for k, v in RIGIFY_META.items()}
# Generated rig: the FK controls (the limbs are switched to FK when baking).
RIGIFY_FK = {'Hips': 'torso', 'Spine': 'spine_fk.001', 'Chest': 'spine_fk.002', 'UpperChest': 'spine_fk.003',
             'Neck': 'neck', 'Head': 'head'}
RIGIFY_FK.update(_sided(dict({k: v.replace('.{s}', '_fk.{s}') if k != 'Shoulder' else v
                              for k, v in _RIGIFY_LIMBS.items()}, **_RIGIFY_FINGERS), {'Left': 'L', 'Right': 'R'}))

_MIXAMO = {'Hips': 'Hips', 'Spine': 'Spine', 'Chest': 'Spine1', 'UpperChest': 'Spine2', 'Neck': 'Neck', 'Head': 'Head'}
_MIXAMO.update(_sided({'Shoulder': '{s}Shoulder', 'UpperArm': '{s}Arm', 'LowerArm': '{s}ForeArm', 'Hand': '{s}Hand',
                       'UpperLeg': '{s}UpLeg', 'LowerLeg': '{s}Leg', 'Foot': '{s}Foot', 'Toes': '{s}ToeBase'},
                      {'Left': 'Left', 'Right': 'Right'}))
_MIXAMO.update(_sided({f + j: '{s}Hand' + m + str(i + 1) for f, m in zip(FINGERS, ('Thumb', 'Index', 'Middle', 'Ring',
                                                                                   'Pinky'))
                       for i, j in enumerate(('Proximal', 'Intermediate', 'Distal'))},
                      {'Left': 'Left', 'Right': 'Right'}))


def mixamo_map(obj):
    hips = next((b.name for b in obj.data.bones if b.name.endswith('Hips')), 'Hips')
    prefix = hips[:-4]  # "mixamorig:", "mixamorig1:", ""
    return {k: prefix + v for k, v in _MIXAMO.items()}


def _lower_camel(n):
    return n[0].lower() + n[1:]


def _snake(n):
    return re.sub(r'(?<!^)([A-Z])', r'_\1', n).lower()


def vrm_map(obj):
    """The VRM add-on's humanoid bone assignment (VRM 0.x or 1.0), or {} without it."""
    ext = getattr(obj.data, 'vrm_addon_extension', None)
    if ext is None:
        return {}
    out = {}
    try:
        if str(getattr(ext, 'spec_version', '')).startswith('1'):
            hb = ext.vrm1.humanoid.human_bones
            for k in BONES:
                # VRM 1.0 renamed the thumb: Metacarpal, Proximal, Distal (Unity: Proximal, Intermediate, Distal).
                v = k.replace('ThumbProximal', 'ThumbMetacarpal').replace('ThumbIntermediate', 'ThumbProximal')
                v = 'upperChest' if v == 'UpperChest' else _lower_camel(v)
                prop = getattr(hb, _snake(v), None) or getattr(hb, v, None)
                name = getattr(getattr(prop, 'node', None), 'bone_name', '') if prop is not None else ''
                if name:
                    out[k] = name
        else:
            byname = {_lower_camel(k): k for k in BONES}
            for hb in ext.vrm0.humanoid.human_bones:
                if hb.bone in byname and hb.node.bone_name:
                    out[byname[hb.bone]] = hb.node.bone_name
    except AttributeError:
        return {}
    return out


_SIDE_RE = re.compile(r'(?:^|(?<=[._\- ])|(?<=[a-z0-9]))(left|right)|(?:^|(?<=[._\- ]))([LRlr])(?=$|[._\- ])', re.I)
_PREFIX_RE = re.compile(r'^(DEF|ORG|J_Bip_C|J_Bip|J_Adj|CC_Base|Bip0?1|Bip|Armature)[-_ .]*', re.I)
_KEYS = {'hips': 'Hips', 'hip': 'Hips', 'pelvis': 'Hips', 'neck': 'Neck', 'neck1': 'Neck', 'neck01': 'Neck',
         'head': 'Head', 'shoulder': 'Shoulder', 'clavicle': 'Shoulder', 'collar': 'Shoulder',
         'collarbone': 'Shoulder', 'upperarm': 'UpperArm', 'arm': 'UpperArm', 'uparm': 'UpperArm',
         'lowerarm': 'LowerArm', 'forearm': 'LowerArm', 'elbow': 'LowerArm', 'hand': 'Hand', 'wrist': 'Hand',
         'upperleg': 'UpperLeg', 'upleg': 'UpperLeg', 'thigh': 'UpperLeg', 'lowerleg': 'LowerLeg', 'leg': 'LowerLeg',
         'calf': 'LowerLeg', 'shin': 'LowerLeg', 'knee': 'LowerLeg', 'foot': 'Foot', 'ankle': 'Foot',
         'toes': 'Toes', 'toe': 'Toes', 'toebase': 'Toes', 'ball': 'Toes'}
_FINGER_RE = re.compile(r'(thumb|index|middle|ring|little|pinky)\D*?(\d+|metacarpal|proximal|intermediate|distal)$')
_ORDINAL = {'metacarpal': 0, 'proximal': 1, 'intermediate': 2, 'distal': 3}


def split_side(name):
    """'mixamorig:LeftForeArm' -> ('Left', 'forearm'); 'upper_arm.L.001' -> ('Left', 'upperarm')."""
    n = _PREFIX_RE.sub('', name.split(':')[-1])
    n = re.sub(r'\.\d{3}$', '', n)
    side = None
    m = _SIDE_RE.search(n)
    if m:
        side = 'Left' if (m.group(1) or m.group(2)).lower()[0] == 'l' else 'Right'
        n = n[:m.start()] + n[m.end():]
    return side, re.sub(r'[^a-z0-9]', '', n.lower())


def name_map(obj):
    """Common humanoid names (Mixamo, VRoid/VRM, Unreal, Character Creator, MakeHuman, Rigify DEF ...)."""
    out, spine, fingers = {}, [], {}
    for b in obj.data.bones:  # parents before children
        side, key = split_side(b.name)
        if side is None and re.fullmatch(r'(spine\d*|chest|upperchest)', key):
            spine.append(b.name)
            continue
        m = _FINGER_RE.search(key)
        if m and side:
            f = 'Little' if m.group(1) == 'pinky' else m.group(1).capitalize()
            o = m.group(2)
            o = _ORDINAL[o] if o in _ORDINAL else int(o)
            if f != 'Thumb' and o == 0 and not m.group(2).isdigit():
                continue  # a metacarpal of a long finger: not in the Kinect rig
            fingers.setdefault((side, f), []).append((o, b.name))
            continue
        k = _KEYS.get(key)
        if k is None:
            continue
        if k in ('Hips', 'Neck', 'Head') and side is None:
            out.setdefault(k, b.name)
        elif k not in ('Hips', 'Neck', 'Head') and side:
            out.setdefault(side + k, b.name)
    for k, n in zip(('Spine', 'Chest', 'UpperChest'), spine):
        out.setdefault(k, n)
    for (side, f), lst in fingers.items():
        for j, (_, n) in zip(('Proximal', 'Intermediate', 'Distal'), sorted(lst)):
            out.setdefault(side + f + j, n)
    return out


def _exists(obj, table):
    return {k: v for k, v in table.items() if v in obj.data.bones}


PRESETS = [('AUTO', 'Auto-detect', 'Detect the rig type from its bone names'),
           ('RIGIFY', 'Rigify (generated)', 'Rigify generated rig: FK controls (torso, spine_fk, *_fk, fingers)'),
           ('RIGIFY_META', 'Rigify metarig', 'Rigify human metarig (spine, upper_arm.L, ...)'),
           ('RIGIFY_DEF', 'Rigify DEF bones', 'The DEF- bones of a Rigify rig without its controls (e.g. exported)'),
           ('MIXAMO', 'Mixamo', 'mixamorig: bones'),
           ('VRM', 'VRM', "The VRM add-on's humanoid mapping, else common names"),
           ('NAMES', 'Name matching', 'Common bone names (left/right, upper arm/forearm, ...)'),
           ('KINECT', 'Kinect (same names)', 'Unity HumanBodyBones names, e.g. another Kinect armature')]


def preset_map(obj, preset):
    names = set(b.name for b in obj.data.bones)
    if preset == 'AUTO':
        if {'torso', 'upper_arm_fk.L'} <= names:
            preset = 'RIGIFY'
        elif 'DEF-spine' in names and 'spine' not in names:
            preset = 'RIGIFY_DEF'
        elif {'spine.006', 'upper_arm.L'} <= names:
            preset = 'RIGIFY_META'
        elif vrm_map(obj):
            preset = 'VRM'
        elif any(n.endswith(':Hips') for n in names):
            preset = 'MIXAMO'
        elif {'Hips', 'LeftUpperArm'} <= names:
            preset = 'KINECT'
        else:
            preset = 'NAMES'
    if preset == 'RIGIFY':
        return _exists(obj, RIGIFY_FK)
    if preset == 'RIGIFY_META':
        return _exists(obj, RIGIFY_META)
    if preset == 'RIGIFY_DEF':
        return _exists(obj, RIGIFY_DEF)
    if preset == 'MIXAMO':
        return _exists(obj, mixamo_map(obj))
    if preset == 'KINECT':
        return _exists(obj, {k: k for k in BONES})
    if preset == 'VRM':
        return _exists(obj, vrm_map(obj)) or name_map(obj)
    return name_map(obj)


# ---------------------------------------------------------------------------------------------------------------
# Retargeting

def _rot(m):
    return m.to_3x3().normalized().to_quaternion()


def _align(src_dir, tgt_dir, src_side=None, tgt_side=None):
    """World rotation turning tgt_dir onto src_dir (shortest arc), then about it so tgt_side lines up with src_side."""
    q = tgt_dir.rotation_difference(src_dir)
    if src_side is not None and tgt_side is not None:
        axis = src_dir.normalized()
        a = (q @ tgt_side) - axis * axis.dot(q @ tgt_side)
        b = src_side - axis * axis.dot(src_side)
        if a.length > 1e-6 and b.length > 1e-6:
            q = a.rotation_difference(b) @ q
    return q


class Retargeter:
    """Source Kinect armature -> mapped target bones through constraints on empties.

    pairs: [(kinect bone, target bone)]. apply(deltas, hips) poses the empties (the target follows on the next
    depsgraph update); bake() keys the target over frames; remove() deletes constraints and empties."""

    def __init__(self, context, src, tgt, pairs, in_place=False):
        self.context, self.src, self.tgt, self.in_place = context, src, tgt, in_place
        pairs = [(k, t) for k, t in pairs if k in src.data.bones and t in tgt.data.bones]
        if not pairs:
            raise ValueError('no mapped bones between %s and %s' % (src.name, tgt.name))
        tmap = dict(pairs)
        Ws, Wt = src.matrix_world, tgt.matrix_world
        hs = {k: Ws @ src.data.bones[k].head_local for k in BONES if k in src.data.bones}
        ht = {k: Wt @ tgt.data.bones[t].head_local for k, t in pairs}

        def axis(obj, name):
            b = obj.data.bones[name]
            return (obj.matrix_world.to_3x3() @ (b.tail_local - b.head_local)).normalized()

        # Facing: the character's left x up; the yaw turns source directions into the target's frame.
        def forward(h):
            for a, b in (('LeftUpperArm', 'RightUpperArm'), ('LeftUpperLeg', 'RightUpperLeg'),
                         ('LeftShoulder', 'RightShoulder')):
                if a in h and b in h and (h[a] - h[b]).length > 1e-4:
                    f = (h[a] - h[b]).cross(Vector((0, 0, 1)))
                    f.z = 0
                    if f.length > 1e-6:
                        return f.normalized()
            return Vector((0, -1, 0))
        self.yaw = forward({k: hs[k] for k in ht}).rotation_difference(forward(ht))
        self.yaw_inv = self.yaw.conjugated()

        def leg(h):
            for s in SIDES:
                ks = [s + 'UpperLeg', s + 'LowerLeg', s + 'Foot']
                if all(k in h for k in ks):
                    return (h[ks[0]] - h[ks[1]]).length + (h[ks[1]] - h[ks[2]]).length
            return 0.0
        ls, lt = leg({k: hs[k] for k in ht}), leg(ht)
        self.scale = lt / ls if ls > 1e-4 and lt > 1e-4 else 1.0

        self.items = []
        for k, t in pairs:
            nxt = next((n for n in NEXT.get(k, []) if n in tmap and tmap[n] != t and n in hs), None)
            sd = td = None
            if nxt:
                sd, td = hs[nxt] - hs[k], ht[nxt] - ht[k]
                if td.length < 0.2 * tgt.data.bones[t].length * Wt.to_scale().x or td.length < 1e-4:
                    sd = td = None
            if sd is None:
                sd, td = axis(src, k), axis(tgt, t)
            side = None
            if k.endswith('Hand'):
                s = k[:-4]
                ki, kl = s + 'IndexProximal', s + 'LittleProximal'
                if ki in tmap and kl in tmap and ki in hs and kl in hs:
                    side = (self.yaw @ (hs[ki] - hs[kl]), ht[ki] - ht[kl])
            O = _align(self.yaw @ sd, td, *(side or (None, None)))
            rs_inv = _rot(Ws @ src.data.bones[k].matrix_local).conjugated()
            A = O @ _rot(Wt @ tgt.data.bones[t].matrix_local)
            self.items.append((k, t, rs_inv, self.yaw_inv @ A))
        self.hips = next(((k, t) for k, t in pairs if k == 'Hips'), None)
        self.src_hips_rest = hs.get('Hips', Vector())
        self.tgt_hips_rest = ht['Hips'] if self.hips else Vector()
        self.origin = None  # source hips world xy at the start (set by the first apply)
        self.empties = {}

    # -- the drive: empties + constraints
    def attach(self):
        coll = bpy.data.collections.get('Kinect Retarget') or bpy.data.collections.new('Kinect Retarget')
        if coll.name not in self.context.scene.collection.children:
            self.context.scene.collection.children.link(coll)
        for k, t, _, _ in self.items:
            name = 'KRT %s %s' % (self.tgt.name, t)
            e = bpy.data.objects.get(name) or bpy.data.objects.new(name, None)
            if e.name not in coll.objects:
                coll.objects.link(e)
            e.empty_display_size = 0.03
            self.empties[t] = e
            pb = self.tgt.pose.bones[t]
            kinds = ['COPY_ROTATION'] + (['COPY_LOCATION'] if self.hips and t == self.hips[1] else [])
            for kind in kinds:
                c = pb.constraints.new(kind)
                c.name = CONSTRAINT
                c.target = e
                c.owner_space = c.target_space = 'WORLD'
        for e in self.empties.values():
            e.hide_set(True)

    def remove(self):
        for pb in self.tgt.pose.bones:
            for c in [c for c in pb.constraints if c.name.startswith(CONSTRAINT)]:
                pb.constraints.remove(c)
        for e in self.empties.values():
            bpy.data.objects.remove(e)
        self.empties = {}
        coll = bpy.data.collections.get('Kinect Retarget')
        if coll and not coll.objects:
            bpy.data.collections.remove(coll)

    def apply(self, deltas, hips_world):
        """deltas {kinect bone: world rotation relative to its rest}, hips_world: source hips head (world)."""
        if self.origin is None:
            self.origin = hips_world.copy()
        d = hips_world - Vector((self.origin.x, self.origin.y, self.src_hips_rest.z))
        if self.in_place:
            d.x = d.y = 0
        pos = self.tgt_hips_rest + self.scale * (self.yaw @ d)
        for k, t, _, B in self.items:
            q = self.yaw @ deltas[k] @ B
            self.empties[t].matrix_world = Matrix.LocRotScale(pos if self.hips and t == self.hips[1] else None, q, None)

    def source_deltas(self):
        """The source armature's evaluated pose -> (deltas, hips world)."""
        Ws = self.src.matrix_world
        pbs = self.src.pose.bones
        deltas = {k: _rot(Ws @ pbs[k].matrix) @ rs_inv for k, _, rs_inv, _ in self.items}
        return deltas, Ws @ pbs['Hips'].head if 'Hips' in pbs else Vector()

    def bake(self, frames, action_name):
        """Keys the mapped target bones over frames (visual keying) into a new action on the target."""
        scene, tgt = self.context.scene, self.tgt
        for pb in tgt.pose.bones:  # Rigify limbs: FK
            if 'IK_FK' in pb and pb.name.endswith(('_parent.L', '_parent.R')):
                pb['IK_FK'] = 1.0
        bones = [t for _, t, _, _ in self.items]
        for t in bones:
            if tgt.pose.bones[t].rotation_mode == 'AXIS_ANGLE':
                tgt.pose.bones[t].rotation_mode = 'QUATERNION'
        hips_t = self.hips[1] if self.hips else None
        keys = {t: [] for t in bones}
        locs = []
        self.attach()
        try:
            for f in frames:
                scene.frame_set(f)
                self.apply(*self.source_deltas())
                self.context.view_layer.update()
                for t in bones:
                    pb = tgt.pose.bones[t]
                    m = tgt.convert_space(pose_bone=pb, matrix=pb.matrix, from_space='POSE', to_space='LOCAL')
                    prev = keys[t][-1] if keys[t] else None
                    if pb.rotation_mode == 'QUATERNION':
                        q = m.to_quaternion()
                        if prev is not None and prev.dot(q) < 0:
                            q.negate()
                        keys[t].append(q)
                    else:
                        keys[t].append(m.to_euler(pb.rotation_mode, prev) if prev else m.to_euler(pb.rotation_mode))
                    if t == hips_t:
                        locs.append(m.to_translation())
        finally:
            self.remove()
        xs = list(frames)
        channels = []
        for t in bones:
            mode = tgt.pose.bones[t].rotation_mode
            path = 'pose.bones["%s"].%s' % (t, 'rotation_quaternion' if mode == 'QUATERNION' else 'rotation_euler')
            channels += [(path, i, t, xs, [v[i] for v in keys[t]]) for i in range(4 if mode == 'QUATERNION' else 3)]
        if hips_t:
            channels += [('pose.bones["%s"].location' % hips_t, i, hips_t, xs, [v[i] for v in locs]) for i in range(3)]
        action = bpy.data.actions.new(action_name)
        action.use_fake_user = True
        write_curves(tgt, action, channels)
        scene.frame_set(frames[0])
        return action
