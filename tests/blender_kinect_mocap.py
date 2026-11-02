# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless tests of the Blender add-on (blender/kinect_mocap). Never touches a running Blender or its settings.

As a driver (plain python3; ctest runs it this way, exit 77 = skipped when Blender is missing):

    python3 tests/blender_kinect_mocap.py [--blender PATH] [--work DIR] [--session Raw_folder --frames 298]
                                          [--render DIR] [--tool kinect_mocap]

builds the extension zip with `blender --command extension build`, installs it into scratch user directories
(BLENDER_USER_RESOURCES/CONFIG/SCRIPTS/EXTENSIONS/DATAFILES under --work) and runs this file inside
`blender -b --factory-startup`. There it checks, on a synthetic take (deterministic): the OSC/VMC codec, importing
a rig JSON, retargeting onto a Rigify metarig, a generated Rigify rig (when Rigify can generate headless), a
Mixamo-named T-pose armature (centimetres, rotated object, odd bone rolls) and an A-pose armature with VRoid names
(name matching): every mapped bone must point where the source bone points; live VMC over UDP must pose the target
like the baked take; the cleanup operators. --session also imports a real recording through kinect_mocap (frame
count, audio strip); --render writes contact sheets (source and every target, front and side) for looking at.
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ADDON_SRC = os.path.join(os.path.dirname(HERE), 'blender', 'kinect_mocap')


def arg(name, default=None):
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


# ------------------------------------------------------------------------------------------------ driver (no bpy)
def driver():
    blender = arg('--blender') or os.environ.get('BLENDER') or shutil.which('blender')
    if not blender or not os.path.exists(blender):
        print('blender not found: skipped')
        return 77
    work = arg('--work') or tempfile.mkdtemp(prefix='kinect_mocap_test_')
    env = dict(os.environ)
    for k, sub in (('RESOURCES', ''), ('CONFIG', 'config'), ('SCRIPTS', 'scripts'), ('EXTENSIONS', 'extensions'),
                   ('DATAFILES', 'datafiles')):
        env['BLENDER_USER_' + k] = os.path.join(work, 'user', sub)
    os.makedirs(os.path.join(work, 'user', 'config'), exist_ok=True)
    zipdir = os.path.join(work, 'zip')
    os.makedirs(zipdir, exist_ok=True)
    run = lambda cmd: subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    r = run([blender, '--command', 'extension', 'build', '--source-dir', ADDON_SRC, '--output-dir', zipdir])
    zips = [f for f in os.listdir(zipdir) if f.endswith('.zip')]
    if r.returncode or not zips:
        print(r.stdout)
        return 1
    r = run([blender, '--command', 'extension', 'install-file', '-r', 'user_default', os.path.join(zipdir, zips[0])])
    if r.returncode:
        print(r.stdout)
        return 1
    passthru = sys.argv[1:]
    r = subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code', '1', '--python', __file__, '--',
                        '--work', work] + passthru, env=env)
    return r.returncode


if __name__ == '__main__' and 'bpy' not in sys.modules:
    try:
        import bpy  # noqa: F401  (inside Blender)
    except ImportError:
        sys.exit(driver())

# ------------------------------------------------------------------------------------------------ inside Blender
import addon_utils  # noqa: E402
import bpy  # noqa: E402
from mathutils import Matrix, Quaternion, Vector  # noqa: E402

 # Rigify registers its rig parameters when enabled: enable it before the empty scene too (as a user's startup would).
addon_utils.enable('rigify', default_set=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
MOD = 'bl_ext.user_default.kinect_mocap'
addon_utils.enable(MOD, default_set=False)
km = sys.modules[MOD]
from bl_ext.user_default.kinect_mocap import rig, retarget, vmc  # noqa: E402

WORK = arg('--work') or tempfile.mkdtemp()
FAILS = []


def check(cond, msg):
    print(('ok   ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


# --- synthetic take: arms raised and lowered, elbows and knees bent, a turn, a step; rig JSON like kinect_mocap's
def qaxis(axis, deg):
    q = Quaternion(Vector(axis).normalized(), math.radians(deg))
    return [q.x, q.y, q.z, q.w]


def synth_json(path, n=60):
    frames = []
    for i in range(n):
        t = i / (n - 1)
        rot = [[0, 0, 0, 1] for _ in rig.BONES]
        s = math.sin(2 * math.pi * t)
        R = rig.INDEX
        rot[R['Hips']] = qaxis((0, 1, 0), 30 * s)                   # turn about up
        rot[R['Spine']] = qaxis((1, 0, 0), 10 * s)                  # lean
        rot[R['Head']] = qaxis((0, 1, 0), -25 * s)
        rot[R['LeftUpperArm']] = qaxis((0, 0, 1), 70 * s)           # +: arm up (rig: +X arm, about +Z)
        rot[R['RightUpperArm']] = qaxis((0, 0, 1), 60 * t - 30)     # -X arm: + about Z lowers it
        rot[R['LeftLowerArm']] = qaxis((0, 1, 0), 80 * t)            # bend forward (+Z)
        rot[R['RightLowerArm']] = qaxis((0, 1, 0), -50 * t)
        rot[R['LeftHand']] = qaxis((1, 0, 0), 40 * s)               # twist about the arm
        rot[R['LeftUpperLeg']] = qaxis((1, 0, 0), -50 * t)          # thigh forward
        rot[R['LeftLowerLeg']] = qaxis((1, 0, 0), 70 * t)           # knee
        rot[R['RightUpperLeg']] = qaxis((0, 0, 1), -20 * s)         # out to the side
        rot[R['LeftIndexProximal']] = qaxis((0, 0, 1), -60 * t)     # curl
        rot[R['LeftThumbProximal']] = qaxis((0, 1, 0), 30 * t)
        frames.append({'valid': True, 'hips': [0.3 * t, 0.85 - 0.1 * t, -2.5 + 0.5 * t], 'contact': [False, False],
                       'rot': rot, 'conf': [1] * len(rig.BONES)})
    off = rig.DEFAULT_OFFSETS
    d = {'format': 'libfreenect2 rig 1', 'fps': 30, 'bones': rig.BONES, 'parents': rig.PARENTS,
         'rest': {'offsets': [list(o) for o in off], 'tails': [list(t) for t in rig.default_tails(off)]},
         'sensor': {'position': [0, 1, 0], 'rotation': [0, 1, 0, 0]}, 'frames': frames}
    import json
    with open(path, 'w') as f:
        json.dump(d, f)
    return d


# --- test armatures
def humanoid(arm_down=0.0, leg_out=0.0, height=1.0):
    """Joint heads/tails of a humanoid in Blender world space (Z up, facing -Y, left +X): {kinect: (head, tail)}."""
    h = height
    P = {'Hips': (0, 0, .95), 'Spine': (0, 0, 1.05), 'Chest': (0, 0, 1.18), 'UpperChest': (0, 0, 1.30),
         'Neck': (0, 0, 1.45), 'Head': (0, 0, 1.55)}
    out = {k: [Vector(v) * h] for k, v in P.items()}
    chain = ['Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', 'Head']
    for a, b in zip(chain, chain[1:]):
        out[a].append(out[b][0])
    out['Head'].append(Vector((0, 0, 1.75)) * h)
    for sx, side in ((1, 'Left'), (-1, 'Right')):
        d = Vector((sx * math.cos(arm_down), 0, -math.sin(arm_down)))
        sh = Vector((sx * 0.02, -0.01, 1.40)) * h
        ua = Vector((sx * 0.17, 0.0, 1.40)) * h
        la, ha = ua + d * 0.29 * h, ua + d * 0.55 * h
        out[side + 'Shoulder'] = [sh, ua]
        out[side + 'UpperArm'] = [ua, la]
        out[side + 'LowerArm'] = [la, ha]
        out[side + 'Hand'] = [ha, ha + d * 0.09 * h]
        fwd = Vector((0, -1, 0))
        for f, lat, ln in (('Index', -0.025, 0.03), ('Middle', -0.005, 0.033), ('Ring', 0.012, 0.03),
                           ('Little', 0.027, 0.024)):
            p = ha + d * 0.095 * h - fwd * lat * h  # index to the front (-Y), little to the back
            for j in ('Proximal', 'Intermediate', 'Distal'):
                out[side + f + j] = [p, p + d * ln * h]
                p = p + d * ln * h
        td = (d + fwd).normalized()
        p = ha + d * 0.025 * h + fwd * 0.02 * h
        for j in ('Proximal', 'Intermediate', 'Distal'):
            out[side + 'Thumb' + j] = [p, p + td * 0.03 * h]
            p = p + td * 0.03 * h
        ld = Vector((sx * math.sin(leg_out), 0, -math.cos(leg_out)))
        hip = Vector((sx * 0.09, 0, 0.93)) * h
        kn, an = hip + ld * 0.43 * h, hip + ld * 0.85 * h
        out[side + 'UpperLeg'] = [hip, kn]
        out[side + 'LowerLeg'] = [kn, an]
        toe = Vector((an.x, -0.12 * h, 0.02 * h))
        out[side + 'Foot'] = [an, toe]
        out[side + 'Toes'] = [toe, toe + Vector((0, -0.06, 0)) * h]
    return out


def make_armature(name, names, joints, data_matrix=Matrix(), rolls=0.0, location=(0, 0, 0)):
    """names {kinect: bone name}; joints from humanoid(); the object gets data_matrix (data = its inverse)."""
    rig.ensure_object_mode(bpy.context)
    arm = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(obj)
    obj.matrix_world = Matrix.Translation(location) @ data_matrix
    inv = data_matrix.inverted()
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    for i, k in enumerate(rig.BONES):
        if k not in names:
            continue
        eb = arm.edit_bones.new(names[k])
        eb.head, eb.tail = inv @ joints[k][0], inv @ joints[k][1]
        eb.roll = rolls * ((i * 7) % 5 - 2)  # different rolls per bone
        p = rig.PARENTS[i]
        while p >= 0 and rig.BONES[p] not in names:
            p = rig.PARENTS[p]
        if p >= 0:
            eb.parent = arm.edit_bones[names[rig.BONES[p]]]
    bpy.ops.object.mode_set(mode='OBJECT')
    return obj


MIXAMO = {k: 'mixamorig:' + v for k, v in retarget._MIXAMO.items()}
VROID = {'Hips': 'J_Bip_C_Hips', 'Spine': 'J_Bip_C_Spine', 'Chest': 'J_Bip_C_Chest', 'UpperChest': 'J_Bip_C_UpperChest',
         'Neck': 'J_Bip_C_Neck', 'Head': 'J_Bip_C_Head'}
for _s, _c in (('Left', 'L'), ('Right', 'R')):
    for _k in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot'):
        VROID[_s + _k] = 'J_Bip_%s_%s' % (_c, _k)
    VROID[_s + 'Toes'] = 'J_Bip_%s_ToeBase' % _c
    for _f in rig.FINGERS:
        for _i, _j in enumerate(('Proximal', 'Intermediate', 'Distal')):
            VROID[_s + _f + _j] = 'J_Bip_%s_%s%d' % (_c, _f, _i + 1)


def direction(obj, bone_a, bone_b=None):
    """World direction of a pose bone: to bone_b's head, or along the bone."""
    W = obj.matrix_world
    a = obj.pose.bones[bone_a]
    end = obj.pose.bones[bone_b].head if bone_b else a.tail
    return (W @ end - W @ a.head).normalized()


def compare(src, tgt, frames, tol_deg, label, skip=()):
    """Every mapped pair with a 'next' bone: the target points where the source points (the rigs face alike)."""
    tmap = {it.source: it.target for it in tgt.kinect_map if it.target in tgt.data.bones}
    worst, worst_bone, n = 0.0, '-', 0
    for f in frames:
        bpy.context.scene.frame_set(f)
        for k, t in tmap.items():
            if k in skip:
                continue
            nxt = next((n for n in retarget.NEXT.get(k, []) if n in tmap and tmap[n] != t), None)
            if not nxt or k == 'Hips':
                continue
            rest = tgt.data.bones
            if (rest[tmap[nxt]].head_local - rest[t].head_local).length < 0.2 * rest[t].length:
                a = direction(src, k).angle(direction(tgt, t))  # heads together: along the bones (as the retarget)
            else:
                a = direction(src, k, nxt).angle(direction(tgt, t, tmap[nxt]))
            n += 1
            if math.degrees(a) > worst:
                worst, worst_bone = math.degrees(a), '%s frame %d' % (k, f)
        for side in ('Left', 'Right'):  # twist: the knuckle line (index - little) of the hands
            ki, kl = side + 'IndexProximal', side + 'LittleProximal'
            if ki in tmap and kl in tmap:
                W, V = src.matrix_world, tgt.matrix_world
                ax = direction(src, side + 'Hand', side + 'MiddleProximal')
                flat = lambda v: v - ax * ax.dot(v)  # the rigs' knuckle rows differ in shape: only the twist counts
                a = flat(W @ src.pose.bones[ki].head - W @ src.pose.bones[kl].head).angle(
                    flat(V @ tgt.pose.bones[tmap[ki]].head - V @ tgt.pose.bones[tmap[kl]].head))
                n += 1
                if math.degrees(a) > worst:
                    worst, worst_bone = math.degrees(a), '%s knuckles frame %d' % (side, f)
    check(worst < tol_deg and n > 30 * len(frames), '%s: %d bone directions match the source (worst %.3f deg, %s)' % (
        label, n, worst, worst_bone))
    return worst


# ------------------------------------------------------------------------------------------------ tests
def test_vmc():
    msg = vmc.message('/VMC/Ext/Bone/Pos', 'LeftUpperArm', 0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)
    out = vmc.parse(vmc.bundle(vmc.message('/VMC/Ext/OK', 1, 3, 0), msg))
    check(out[1][0] == '/VMC/Ext/Bone/Pos' and out[1][1][0] == 'LeftUpperArm' and abs(out[1][1][3] - 0.3) < 1e-6
          and out[0][1] == [1, 3, 0], 'OSC bundle round trip')
    p, q = vmc.to_unity((1, 2, 3), (0.1, 0.2, 0.3, 0.9))
    check(p == (-1, 2, 3) and q == (0.1, -0.2, -0.3, 0.9), 'Unity conversion as in body_rig.h')


def test_mapping_names():
    cases = {'mixamorig:LeftForeArm': ('Left', 'forearm'), 'upper_arm.L.001': ('Left', 'upperarm'),
             'J_Bip_R_UpperLeg': ('Right', 'upperleg'), 'thigh_l': ('Left', 'thigh'), 'Bip01 R Hand': ('Right', 'hand'),
             'RightHandPinky2': ('Right', 'handpinky2'), 'Hips': (None, 'hips'), 'DEF-spine.003': (None, 'spine')}
    bad = {n: retarget.split_side(n) for n, v in cases.items() if retarget.split_side(n) != v}
    check(not bad, 'side and name normalisation %s' % (bad or ''))


def import_synth():
    path = os.path.join(WORK, 'synth.json')
    d = synth_json(path)
    check(rig.PARENTS == d['parents'] and len(rig.BONES) == 52, '52 bones, parents as in body_rig.h')
    r = bpy.ops.kinect_mocap.import_session(filepath=path, audio=False)
    src = bpy.context.scene.objects['Kinect ' + os.path.basename(WORK)]
    act = src.animation_data.action
    check(r == {'FINISHED'} and tuple(act.frame_range) == (1, 60), 'import: 60 frames (%r)' % (tuple(act.frame_range),))
    check(bpy.context.scene.render.fps == 30 and bpy.context.scene.frame_end == 60, 'scene 30 fps, range 1-60')
    # The Kinect armature's pose = the rig's forward kinematics.
    worst = 0.0
    for i in (0, 17, 45):
        bpy.context.scene.frame_set(i + 1)
        rots = dict(zip(rig.BONES, d['frames'][i]['rot']))
        D = rig.world_deltas(rots)
        for n in ('LeftUpperArm', 'RightLowerArm', 'LeftLowerLeg', 'Head', 'LeftIndexProximal'):
            rest = (src.data.bones[n].tail_local - src.data.bones[n].head_local).normalized()
            worst = max(worst, (D[n] @ rest).angle(direction(src, n)))
        hips = src.matrix_world @ src.pose.bones['Hips'].head
        want = rig.C @ Vector(d['frames'][i]['hips'])
        worst_pos = (hips - want).length
    check(math.degrees(worst) < 0.01 and worst_pos < 1e-5,
          'Kinect armature pose = forward kinematics (%.4f deg, %.2g m)' % (math.degrees(worst), worst_pos))
    # Left is left: frame 1 (sin 0 = 0, so arms horizontal) the left hand is at +X, the person faces -Y.
    bpy.context.scene.frame_set(1)
    lh, rh = src.pose.bones['LeftHand'].head, src.pose.bones['RightHand'].head
    check(lh.x > rh.x + 1, 'left hand at +X (left = left), facing -Y')
    return src, d


def targets(xs):
    out = {}
    addon_utils.enable('rigify', default_set=True)
    if 'rigify' in {m.__name__ for m in addon_utils.modules()} and hasattr(bpy.ops.object, 'armature_human_metarig_add'):
        rig.ensure_object_mode(bpy.context)
        bpy.ops.object.armature_human_metarig_add()
        meta = bpy.context.object
        meta.name = 'Rigify metarig'
        meta.location.x = xs[0]
        out['metarig'] = meta
        try:
            bpy.ops.object.mode_set(mode='OBJECT')
            bpy.context.view_layer.objects.active = meta
            bpy.ops.pose.rigify_generate()
            gen = next(o for o in bpy.data.objects if o.type == 'ARMATURE' and 'torso' in o.data.bones)
            gen.name = 'Rigify rig'
            gen.location.x = xs[1]
            out['rigify'] = gen
            # The metarig and the generated rig would overlap: move the metarig after generating.
        except Exception as e:  # noqa: BLE001
            print('rigify generate failed (skipped):', e)
    else:
        print('rigify not available: skipped')
    # Mixamo: centimetres, the data Y up (as an FBX import), the object turned and scaled; odd rolls.
    data = Matrix.Rotation(math.pi / 2, 4, 'X') @ Matrix.Scale(0.01, 4)
    out['mixamo'] = make_armature('Mixamo', MIXAMO, humanoid(height=1.08), data, rolls=0.6,
                                  location=(xs[2], 0, 0))
    # A-pose (arms 45 degrees down, legs apart), VRoid names (name matching), shorter.
    out['apose'] = make_armature('A-pose VRoid', VROID, humanoid(math.radians(45), math.radians(6), 0.9),
                                 rolls=-0.4, location=(xs[3], 0, 0))
    return out


def test_retarget(src, tg):
    expect = {'metarig': 'RIGIFY_META', 'rigify': 'RIGIFY', 'mixamo': 'MIXAMO', 'apose': 'NAMES'}
    s = bpy.context.scene.kinect_mocap
    s.source = src
    for key, tgt in tg.items():
        s.target = tgt
        s.preset = 'AUTO'
        bpy.ops.kinect_mocap.map_preset()
        n = sum(1 for it in tgt.kinect_map if it.target in tgt.data.bones)
        check(n == 52, '%s: AUTO mapping (%s) maps %d of 52 bones' % (key, expect[key], n))
        r = bpy.ops.kinect_mocap.retarget()
        check(r == {'FINISHED'} and tgt.animation_data.action is not None, '%s: baked %s' % (
            key, tgt.animation_data.action.name if tgt.animation_data and tgt.animation_data.action else '-'))
        check(not any(c.name.startswith(retarget.CONSTRAINT) for pb in tgt.pose.bones for c in pb.constraints)
              and 'Kinect Retarget' not in bpy.data.collections, '%s: helper constraints and empties removed' % key)
        if key == 'rigify':
            # The deforming bones follow the FK controls: compare DEF bones too.
            tol = 2.0
        else:
            tol = 0.5
        compare(src, tgt, (1, 12, 23, 37, 50, 60), tol, key)
    if 'rigify' in tg:
        gen = tg['rigify']
        defmap = {it.source: 'DEF-' + retarget.RIGIFY_META[it.source] for it in gen.kinect_map
                  if 'DEF-' + retarget.RIGIFY_META.get(it.source, '') in gen.data.bones}
        worst = 0.0
        for f in (1, 23, 50):
            bpy.context.scene.frame_set(f)
            for k in ('LeftUpperArm', 'RightUpperArm', 'LeftUpperLeg', 'RightUpperLeg', 'LeftLowerLeg'):
                nxt = retarget.NEXT[k][0]
                worst = max(worst, math.degrees(direction(src, k, nxt).angle(direction(gen, defmap[k], defmap[nxt]))))
        check(worst < 3, 'rigify: DEF bones follow the baked FK controls (worst %.2f deg)' % worst)
    # Root motion: scaled by the leg ratio, relative to the start.
    t = tg['apose']
    bpy.context.scene.frame_set(1)
    p0 = t.matrix_world @ t.pose.bones['J_Bip_C_Hips'].head
    s0 = src.matrix_world @ src.pose.bones['Hips'].head
    bpy.context.scene.frame_set(60)
    p1 = t.matrix_world @ t.pose.bones['J_Bip_C_Hips'].head
    s1 = src.matrix_world @ src.pose.bones['Hips'].head
    ratio = (p1 - p0).length / (s1 - s0).length
    rest = (t.matrix_world @ t.data.bones['J_Bip_C_Hips'].head_local)
    check(abs(ratio - 0.9 * 0.85 / (0.376 + 0.367)) < 0.02 and (p0.xy - rest.xy).length < 1e-4,
          'root motion scaled by leg length (ratio %.3f) and starts at the target' % ratio)


def test_live(src, d, tgt):
    """VMC frames of the synthetic take sent over UDP: the target matches the baked take at the same frames."""
    baked = {}
    tmap = {it.source: it.target for it in tgt.kinect_map if it.target in tgt.data.bones}
    probe = ['LeftUpperArm', 'RightLowerArm', 'LeftUpperLeg', 'Head', 'LeftIndexProximal']
    for f in (10, 40):
        bpy.context.scene.frame_set(f)
        baked[f] = {k: direction(tgt, tmap[k], tmap[retarget.NEXT[k][0]] if retarget.NEXT.get(k) else None)
                    for k in probe}
    action = tgt.animation_data.action
    tgt.animation_data.action = None  # live: no action under the constraints (not needed, but cleaner)
    km.live_start(bpy.context, '127.0.0.1', 0, tgt, False, True)
    port = km._LIVE['rx'].sock.getsockname()[1]
    import socket
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    offs = d['rest']['offsets']

    def send(i):
        fr = d['frames'][i]
        msgs = [vmc.message('/VMC/Ext/Root/Pos', 'root', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)]
        for b, n in enumerate(rig.BONES):
            p, q = vmc.to_unity(fr['hips'] if b == 0 else offs[b], fr['rot'][b])
            msgs.append(vmc.message('/VMC/Ext/Bone/Pos', n, *[float(v) for v in p + q]))
        msgs.append(vmc.message('/VMC/Ext/OK', 1, 3, 0))
        tx.sendto(vmc.bundle(*msgs), ('127.0.0.1', port))

    import time
    worst = 0.0
    km._LIVE['samples'] = []
    # Like a live take: frame 0 first (the start), then every frame; the retargeter's start is the first one.
    for i in range(len(d['frames'])):
        send(i)
        time.sleep(0.002)
        for _ in range(50):
            if km.live_update(bpy.context):
                break
            time.sleep(0.002)
        if i + 1 in baked:
            bpy.context.view_layer.update()
            for k in probe:
                got = direction(tgt, tmap[k], tmap[retarget.NEXT[k][0]] if retarget.NEXT.get(k) else None)
                worst = max(worst, math.degrees(got.angle(baked[i + 1][k])))
    check(km._LIVE['rx'].frames == len(d['frames']), 'live: %d of %d VMC bundles received' % (
        km._LIVE['rx'].frames, len(d['frames'])))
    check(worst < 0.5, 'live: target posed like the baked take (worst %.3f deg)' % worst)
    live_obj = km._LIVE['obj']
    rec, rec_baked = km.live_record_stop(bpy.context)
    check(rec is not None and rec_baked is not None and len(km._LIVE['samples'] or []) == 0,
          'live record: %s and %s' % (rec and rec.name, rec_baked and rec_baked.name))
    km.live_stop(bpy.context)
    check(not any(c.name.startswith(retarget.CONSTRAINT) for pb in tgt.pose.bones for c in pb.constraints),
          'live stopped: constraints removed')
    tgt.animation_data.action = action
    return live_obj


def test_cleanup(src):
    import random
    random.seed(1)
    bpy.context.view_layer.objects.active = src
    for pb in src.pose.bones:
        for o in (pb, pb.bone):  # PoseBone.select since 5.0, Bone.select before
            if hasattr(o, 'select'):
                o.select = False
    fcs = km.bone_curves(src, selected_only=False)
    fc = next(f for f in fcs if f.data_path.endswith('"LeftUpperArm"].rotation_quaternion') and f.array_index == 3)
    xs, ys = km._values(fc)
    noisy = [y + random.uniform(-0.02, 0.02) for y in ys]
    km._set_values(fc, noisy)
    rough = sum(abs(a - b) for a, b in zip(noisy, ys))
    bpy.ops.kinect_mocap.smooth(sigma=2.0)
    smooth = sum(abs(a - b) for a, b in zip(km._values(fc)[1], ys))
    check(smooth < 0.5 * rough, 'smooth: noise %.3f -> %.3f' % (rough, smooth))
    # A quaternion sign flip is undone.
    fq = [f for f in fcs if f.data_path.endswith('"Head"].rotation_quaternion')]
    vals = [km._values(f)[1] for f in sorted(fq, key=lambda f: f.array_index)]
    for f in fq:
        v = km._values(f)[1]
        v[30] = -v[30]
        km._set_values(f, v)
    bpy.ops.kinect_mocap.continuity()
    after = [km._values(f)[1] for f in sorted(fq, key=lambda f: f.array_index)]
    check(all(abs(a[30] - b[30]) < 1e-6 for a, b in zip(after, vals)), 'continuity: quaternion flip undone')
    n0 = sum(len(f.keyframe_points) for f in fcs)
    bpy.ops.kinect_mocap.reduce(tolerance=0.001)
    n1 = sum(len(f.keyframe_points) for f in km.bone_curves(src, selected_only=False))
    check(n1 < n0, 'reduce: %d -> %d keys' % (n0, n1))
    xs = [0, 1, 2, 3, 4, 5]
    check(km.reduce_keys(xs, [0, 1, 2, 3, 2, 1], 1e-6) == [0, 3, 5], 'reduce: keeps the corners')
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 5, 20
    bpy.ops.kinect_mocap.trim()
    r = [(k.co.x) for f in km.bone_curves(src, selected_only=False) for k in f.keyframe_points]
    check(min(r) >= 5 and max(r) <= 20, 'trim: keys within 5-20')


def test_session(path, frames):
    """A real recording through kinect_mocap: frame count, audio strip."""
    tool = arg('--tool')
    if tool:
        bpy.context.preferences.addons[MOD].preferences.tool_path = tool
    if not km.find_tool(bpy.context):
        print('kinect_mocap not found: real session skipped')
        return None
    before = set(bpy.data.objects)
    r = bpy.ops.kinect_mocap.import_session(filepath=path, audio=True)
    obj = next(iter(set(bpy.data.objects) - before), None)
    n = int(obj.animation_data.action.frame_range[1]) if obj else 0
    check(r == {'FINISHED'} and (frames is None or n == int(frames)), 'real session: %d frames' % n)
    se = bpy.context.scene.sequence_editor
    strips = list(se.strips) if se else []
    check(len(strips) == 1 and strips[0].type == 'SOUND', 'real session: audio strip %r' % (
        strips and (strips[0].name, strips[0].frame_start, round(strips[0].sound_offset, 4)),))
    return obj


# ------------------------------------------------------------------------------------------------ contact sheets
import re  # noqa: E402
FACE = re.compile(r'^(DEF-)?(lip|brow|lid|ear|nose|cheek|chin|jaw|tongue|teeth|eye|forehead|temple|face|breast|'
                  r'pelvis|heel)s?([._]|$)')


def mannequin(obj, bones):
    """A capsule per bone (left blue, right red), a nose on the head showing where the face points."""
    mats = {}
    for k, rgb in (('Left', (0.2, 0.45, 1.0)), ('Right', (1.0, 0.3, 0.25)), (None, (0.8, 0.8, 0.75)),
                   ('nose', (1, 0.85, 0.1))):
        m = bpy.data.materials.get('mq %s' % k) or bpy.data.materials.new('mq %s' % k)
        m.diffuse_color = (*rgb, 1)
        mats[k] = m
    parts = []
    scale = obj.matrix_world.to_scale().x
    for name in bones:
        b = obj.data.bones[name]
        L = b.length
        r = min(max(0.12 * L * scale, 0.006), 0.06) / scale
        me = bpy.data.meshes.new('mq')
        import bmesh
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=r, radius2=r * 0.8, depth=L,
                              matrix=Matrix.Translation((0, L / 2, 0)) @ Matrix.Rotation(-math.pi / 2, 4, 'X'))
        side, key = retarget.split_side(name)
        if key == 'head' or name in ('spine.006', 'DEF-spine.006'):
            # nose: forward is world -Y in the rest pose
            fwd = b.matrix_local.to_3x3().inverted() @ (obj.matrix_world.to_3x3().inverted() @ Vector((0, -1, 0)))
            fwd = fwd.normalized() * 0.12 / scale
            bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.03 / scale, radius2=0.0,
                                  depth=fwd.length, matrix=Matrix.Translation(Vector((0, L * 0.5, 0)) + fwd / 2) @
                                  fwd.to_track_quat('Z', 'Y').to_matrix().to_4x4())
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new('mq ' + name, me)
        ob.data.materials.append(mats[side])
        bpy.context.scene.collection.objects.link(ob)
        ob.parent, ob.parent_type, ob.parent_bone = obj, 'BONE', name
        ob.matrix_parent_inverse = Matrix.Translation((0, -L, 0))
        parts.append(ob)
    return parts


def drawn_bones(obj):
    names = []
    gen = 'torso' in obj.data.bones
    for b in obj.data.bones:
        if gen and not b.name.startswith('DEF-'):
            continue
        if FACE.match(b.name) or b.length < 1e-4:
            continue
        if any(p.name == 'face' for p in b.parent_recursive):
            continue
        names.append(b.name)
    return names


def contact_sheet(out_dir, rigs, frames, tag):
    """rigs: [(label, armature)]. Renders each rig alone, front and side, per frame, into one PNG per take."""
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene
    groups = {o.name: mannequin(o, drawn_bones(o)) for _, o in rigs}
    for o in bpy.data.objects:
        if o.type == 'ARMATURE':
            o.hide_render = True
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'MATERIAL'
    W, H = 240, 320
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    cam_data = bpy.data.cameras.new('cam')
    cam_data.type = 'ORTHO'
    cam = bpy.data.objects.new('cam', cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    rows = []
    tile = os.path.join(out_dir, '_tile.png')
    for f in frames:
        scene.frame_set(f)
        row = []
        for label, o in rigs:
            for name, parts in groups.items():
                for p in parts:
                    p.hide_render = name != o.name
            pts = [p.matrix_world.translation for p in groups[o.name]]
            pts += [o.matrix_world @ o.pose.bones[b].tail for b in drawn_bones(o)]
            lo = Vector((min(p.x for p in pts), min(p.y for p in pts), 0.0))
            hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
            c = (lo + hi) / 2
            cam_data.ortho_scale = 2.3
            for view in ('front', 'side'):
                if view == 'front':
                    cam.location, cam.rotation_euler = (c.x, c.y - 10, 1.0), (math.pi / 2, 0, 0)
                else:
                    cam.location, cam.rotation_euler = (c.x + 10, c.y, 1.0), (math.pi / 2, 0, math.pi / 2)
                scene.render.filepath = tile
                bpy.ops.render.render(write_still=True)
                img = bpy.data.images.load(tile)
                px = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)
                bpy.data.images.remove(img)
                row.append(px)
        rows.append(np.concatenate(row, axis=1))
    sheet = np.concatenate(rows[::-1], axis=0)  # Blender images are bottom-up
    h, w = sheet.shape[:2]
    img = bpy.data.images.new('sheet', w, h, alpha=True)
    img.pixels.foreach_set(sheet.ravel())
    path = os.path.join(out_dir, 'sheet_%s.png' % tag)
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    os.remove(tile)
    for parts in groups.values():
        for p in parts:
            bpy.data.objects.remove(p)
    print('contact sheet', path, '(rows: frames %s; columns: %s, front and side each)' % (
        list(frames), ', '.join(l for l, _ in rigs)))
    return path


def retarget_all(src, tg):
    s = bpy.context.scene.kinect_mocap
    s.source = src
    for tgt in tg.values():
        s.target = tgt
        s.preset = 'AUTO'
        bpy.ops.kinect_mocap.map_preset()
        bpy.ops.kinect_mocap.retarget()


def main():
    test_vmc()
    test_mapping_names()
    src, d = import_synth()
    tg = targets([1.2, 2.4, 3.6, 4.8])
    test_retarget(src, tg)
    test_live(src, d, tg['apose'])
    render = arg('--render')
    if render:
        contact_sheet(render, [('Kinect', src)] + [(k, o) for k, o in tg.items()], (1, 15, 30, 45, 60), 'synthetic')
    test_cleanup(src)
    session = arg('--session')
    if session:
        real = test_session(session, arg('--frames'))
        if real and render:
            for o in tg.values():
                o.animation_data.action = None
            bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, int(real.animation_data.action.frame_range[1])
            retarget_all(real, tg)
            n = int(real.animation_data.action.frame_range[1])
            contact_sheet(render, [('Kinect', real)] + [(k, o) for k, o in tg.items()],
                          sorted(set([1] + list(range(50, n, 50)) + [n])), 'session')
    print('%d failure(s)' % len(FAILS))
    if FAILS:
        sys.exit(1)


main()
