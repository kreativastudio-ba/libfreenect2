"""Render a BVH from kinect_mocap headless, to check it by eye: a mannequin (a shape per bone, the person's left
blue, right red) from the front and the side, on a floor grid.

  blender -b --factory-startup --python tools/mocap/blender_check.py -- take.bvh outdir [--frames 0,30,60 | --every 30]
          [--scale 0.01] [--json take.json]

Writes outdir/front_NNNNN.png and outdir/side_NNNNN.png (NNNNN = BVH frame, 0-based); with the rig JSON of the same
take (kinect_mocap --json) also outdir/kinect_NNNNN.png, seen from the Kinect (512x424, nominal IR intrinsics, true
view like kinect_mocap --ir images), to lay over the IR image. Never touches a running
Blender (factory settings, background mode).
"""
import math, os, sys
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
bvh, out = argv[0], argv[1]
opts = dict(zip(argv[2::2], argv[3::2]))
scale = float(opts.get('--scale', 0.01))
os.makedirs(out, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_anim.bvh(filepath=bvh, global_scale=scale, frame_start=1, use_fps_scale=False, rotate_mode='NATIVE',
                        axis_forward='-Z', axis_up='Y')
arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
scene = bpy.context.scene
nframes = int(arm.animation_data.action.frame_range[1])
if '--frames' in opts:
    frames = [int(f) for f in opts['--frames'].split(',')]
else:
    frames = list(range(0, nframes, int(opts.get('--every', 30))))

def mat(name, rgb):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    return m
MAT = {'L': mat('left', (0.2, 0.45, 1.0)), 'R': mat('right', (1.0, 0.3, 0.25)), 'C': mat('centre', (0.8, 0.8, 0.75)),
       'F': mat('floor', (0.35, 0.35, 0.35)), 'N': mat('nose', (1.0, 0.85, 0.1))}

def side(name):
    n = name.split(':')[-1]
    return 'L' if n.startswith('Left') else 'R' if n.startswith('Right') else 'C'

def capsule(r0, r1, length, segs=12, rings=4):
    """Tapered capsule along +Y from 0 to length (bone space)."""
    verts, faces = [], []
    prof = [(math.sin(a) * r0, -math.cos(a) * r0) for a in [i * math.pi / 2 / rings for i in range(rings + 1)]]
    prof += [(math.sin(a) * r1, length + math.cos(a) * r1) for a in [math.pi / 2 - i * math.pi / 2 / rings for i in range(rings + 1)]]
    for rad, y in prof:
        for k in range(segs):
            t = 2 * math.pi * k / segs
            verts.append((rad * math.cos(t), y, rad * math.sin(t)))
    n = len(prof)
    for i in range(n - 1):
        for k in range(segs):
            a, b = i * segs + k, i * segs + (k + 1) % segs
            faces.append((a, b, b + segs, a + segs))
    return verts, faces

def box(x0, x1, y0, y1, z0, z1):
    v = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, f

def add(name, verts, faces, bone, material):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new(name, me)
    ob.data.materials.append(material)
    scene.collection.objects.link(ob)
    ob.parent = arm
    ob.parent_type = 'BONE'
    ob.parent_bone = bone.name
    # Mesh in bone space (head at 0, +Y along the bone); bone parenting starts at the tail.
    ob.matrix_parent_inverse = Matrix.Translation((0, -bone.length, 0))
    return ob

# One shape per bone, in the bone's rest frame. The rest pose is a T-pose facing -Y (Blender), up +Z.
for b in arm.data.bones:
    n = b.name.split(':')[-1]
    L = b.length
    s = side(b.name)
    finger = any(k in n for k in ('Thumb', 'Index', 'Middle', 'Ring', 'Little', 'Pinky'))
    if n in ('Hips',):
        r = 0.11
    elif n in ('Spine', 'Chest', 'UpperChest', 'Spine1', 'Spine2'):
        r = 0.12
    elif finger:
        r = 0.008
    elif 'Hand' in n:
        r = 0.03
    elif 'Shoulder' in n:
        r = 0.04
    elif 'UpperArm' in n or n.endswith('Arm'):
        r = 0.045
    elif 'LowerArm' in n or 'ForeArm' in n:
        r = 0.035
    elif 'UpperLeg' in n or 'UpLeg' in n:
        r = 0.07
    elif 'LowerLeg' in n or n.endswith('Leg'):
        r = 0.05
    elif 'Toe' in n:
        r = 0.025
    elif 'Foot' in n:
        r = 0.035
    elif n == 'Neck':
        r = 0.045
    elif n == 'Head':
        r = 0.0
    else:
        r = 0.03
    if n == 'Head':
        # A head sphere and a nose: the nose shows where the face points.
        v, f = capsule(0.09, 0.09, max(L - 0.18, 0.01) if L > 0.18 else 0.01)
        v = [(x, y + 0.09, z) for x, y, z in v]
        add(b.name + '_head', v, f, b, MAT[s])
        # Forward in the bone's rest frame: world -Y.
        fwd = b.matrix_local.to_3x3().inverted() @ Vector((0, -1, 0))
        up = b.matrix_local.to_3x3().inverted() @ Vector((0, 0, 1))
        c = Vector((0, 0.1, 0)) + up * 0.0
        tip = c + fwd * 0.14
        side_v = fwd.cross(up).normalized() * 0.025
        nv = [tuple(c + side_v), tuple(c - side_v), tuple(c + up * 0.03), tuple(c - up * 0.03), tuple(tip)]
        add(b.name + '_nose', nv, [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4)], b, MAT['N'])
        continue
    if 'Hand' in n and not finger:
        # Flat palm (rest: palm down), thumb side forward: shows the forearm twist.
        m = b.matrix_local.to_3x3().inverted()
        up, fwd = m @ Vector((0, 0, 1)), m @ Vector((0, -1, 0))
        v = []
        for a in (0.0, 0.09):
            for w in (-0.045, 0.045):
                for t in (-0.012, 0.012):
                    v.append(tuple(Vector((0, a, 0)) + fwd * w + up * t))
        f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        add(b.name + '_palm', v, f, b, MAT[s])
        # A thumb stub on the thumb side.
        tv, tf = capsule(0.012, 0.01, 0.05)
        rotm = Matrix.Rotation(0, 3, 'Z')
        base = Vector((0, 0.03, 0)) + fwd * 0.045
        dirv = (fwd + Vector((0, 1, 0)) * 0.6).normalized()
        q = Vector((0, 1, 0)).rotation_difference(dirv)
        tv = [tuple(base + q @ Vector(p)) for p in tv]
        if not any(c.name.split(':')[-1].startswith(n.replace('Hand', '') + 'Thumb') or 'Thumb' in c.name for c in b.children):
            add(b.name + '_thumb', tv, tf, b, MAT['N'])
        continue
    v, f = capsule(r, r * 0.8, L)
    add(b.name + '_shape', v, f, b, MAT[s])

# Floor grid at z = 0.
for i in range(-6, 7):
    for horiz in (0, 1):
        v, f = box(-3, 3, i * 0.5 - 0.004, i * 0.5 + 0.004, -0.002, 0.0) if horiz else box(i * 0.5 - 0.004, i * 0.5 + 0.004, -3, 3, -0.002, 0.0)
        me = bpy.data.meshes.new('grid'); me.from_pydata(v, [], f)
        ob = bpy.data.objects.new('grid', me); ob.data.materials.append(MAT['F']); scene.collection.objects.link(ob)

scene.render.engine = 'BLENDER_WORKBENCH'
scene.display.shading.light = 'STUDIO'
scene.display.shading.color_type = 'MATERIAL'
scene.render.resolution_x, scene.render.resolution_y = 480, 640
scene.render.film_transparent = False
world = bpy.data.worlds.new('w'); scene.world = world
cam_data = bpy.data.cameras.new('cam'); cam_data.type = 'ORTHO'
cam = bpy.data.objects.new('cam', cam_data); scene.collection.objects.link(cam); scene.camera = cam

kinect = None
if '--json' in opts:
    import json
    sensor = json.load(open(opts['--json']))['sensor']
    from mathutils import Quaternion
    q = sensor['rotation']
    R = Quaternion((q[3], q[0], q[1], q[2])).to_matrix()
    rig2bl = lambda v: Vector((v[0], -v[2], v[1]))
    # Blender camera axes (x right, y up, looking down -z) in camera space: -x, y, -z (the true view).
    cols = [rig2bl(R @ Vector(a)) for a in ((-1, 0, 0), (0, 1, 0), (0, 0, -1))]
    m = Matrix((cols[0], cols[1], cols[2])).transposed().to_4x4()
    m.translation = rig2bl(sensor['position'])
    kd = bpy.data.cameras.new('kinect'); kd.sensor_fit = 'HORIZONTAL'; kd.sensor_width = 36
    kd.lens = 365.5 * 36 / 512; kd.clip_start = 0.05
    kinect = bpy.data.objects.new('kinect', kd); scene.collection.objects.link(kinect)
    kinect.matrix_world = m

for fr in frames:
    scene.frame_set(fr + 1)
    bpy.context.view_layer.update()
    pts = [arm.matrix_world @ p.head for p in arm.pose.bones] + [arm.matrix_world @ p.tail for p in arm.pose.bones]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(min(p.z for p in pts), 0)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    c = (lo + hi) / 2
    size = max(hi.z - lo.z, hi.x - lo.x, hi.y - lo.y) * 1.25 + 0.2
    cam_data.ortho_scale = size
    for view, loc, rotz in (('front', (c.x, c.y - 10, c.z), 0), ('side', (c.x + 10, c.y, c.z), math.pi / 2)):
        cam.location = loc
        cam.rotation_euler = (math.pi / 2, 0, rotz)
        scene.render.filepath = os.path.join(out, '%s_%05d.png' % (view, fr))
        bpy.ops.render.render(write_still=True)
    if kinect:
        scene.camera = kinect
        scene.render.resolution_x, scene.render.resolution_y = 512, 424
        scene.render.filepath = os.path.join(out, 'kinect_%05d.png' % fr)
        bpy.ops.render.render(write_still=True)
        scene.camera = cam
        scene.render.resolution_x, scene.render.resolution_y = 480, 640
print('rendered', len(frames), 'frames to', out)
