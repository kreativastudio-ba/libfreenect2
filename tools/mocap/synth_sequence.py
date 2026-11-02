"""A synthetic take for kinect_mocap's leg path: one MakeHuman person performing consecutive frames of a CMU clip
(moved along by the stance foot) in front of a fixed Kinect, rendered with body/synth's sensor model. Runs inside Blender:

  blender -b --factory-startup --python tools/mocap/synth_sequence.py -- --out DIR --clip 02_01 [--frames 90]
          [--seed 3] [--distance 3.2] [--height 0.9]

DIR gets body/synth's sample format (DIR/00000/NNNNNNN_{depth,ir,joints,...}), one sample per frame at 30 fps, the
Kinect fixed. Never touches a running Blender.
"""
import argparse, math, os, sys, tempfile
import numpy as np
import bpy
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'body', 'synth'))
import common, human, motion, worker  # noqa: E402

a = argparse.ArgumentParser()
a.add_argument('--out', required=True); a.add_argument('--clip', default='02_01')
a.add_argument('--frames', type=int, default=0); a.add_argument('--seed', type=int, default=3)
a.add_argument('--distance', type=float, default=3.2); a.add_argument('--height', type=float, default=0.9)
a = a.parse_args(sys.argv[sys.argv.index('--') + 1:])

pm, om, cam, coll = worker.setup(4)
props = worker.Props(coll, om)
mo = motion.Motion()
human.neutral_data()
c = next(i for i, s in enumerate(mo.clip) if s.split('\t')[0] == a.clip)
nclip = int(mo.start[c + 1] - mo.start[c])
n = min(a.frames or nclip - 1, nclip - 1)  # frame 0 of the clips is a T-pose
rng = np.random.default_rng(a.seed)
p = human.Person('seq', human.random_shape(rng), human.random_outfit(rng), rng, pm)

def update():
    bpy.context.view_layer.update()
    return bpy.context.evaluated_depsgraph_get()

# The clips have no root translation: walk the body so that the lower (stance) ankle stays put from frame to frame.
def ankles():
    return [np.array(p.arm.matrix_world @ p.arm.pose.bones['foot.%s' % sd].head) for sd in 'LR']

def walk(psi, start):
    p.arm.rotation_euler = (0, 0, psi)
    locs, loc, prev = [], np.array(start, float), None
    for f in range(n):
        p.set_pose(mo.retarget(p, c, f + 1, None, deyaw=False))
        p.arm.location = tuple(loc)
        update()
        A = ankles()
        if prev is not None:
            st = 0 if prev[0][2] < prev[1][2] else 1
            loc = loc + np.array([prev[st][0] - A[st][0], prev[st][1] - A[st][1], 0])
            p.arm.location = tuple(loc)
            update()
            A = ankles()
        locs.append(loc.copy())
        prev = A
    return np.array(locs)

p.set_pose(mo.retarget(p, c, 1, None, deyaw=False))
p.arm.location = (0, 0, 0)
dg = update()
lift = -p.world_verts(dg)[:, 2].min()
locs = walk(0.0, (0, 0, lift))
travel = locs[-1, :2] - locs[0, :2]
# Walk towards the Kinect at an angle, centred on the camera axis at the given distance.
psi = math.atan2(-1.0, 0.5) - math.atan2(travel[1], travel[0]) if np.linalg.norm(travel) > 0.2 else 0.0
locs = walk(psi, (0, 0, lift))
locs += np.array([0, a.distance, 0]) - (locs[0] + locs[-1]) / 2 * np.array([1, 1, 0])
props.add('floor', [((0, 0, -0.005), (40, 40, 0.01))], (0, 0, 0), 0, 0.4)
props.add('wall_back', [((0, 0, 1.4), (16, 0.1, 2.8))], (0, a.distance + 2.5, 0), 0, 0.6)
mid = locs[n // 2]
yaw = math.atan2(-mid[0], mid[1])
pitch = math.atan2(0.9 - a.height, np.linalg.norm(mid[:2]))
cam.matrix_world = Matrix.Translation((0, 0, a.height)) @ Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Rotation(math.pi / 2 + pitch, 4, 'X')
exr = os.path.join(tempfile.gettempdir(), f'kreativa-seq-{os.getpid()}.exr')
bpy.context.scene.render.filepath = exr
p.ob.pass_index = 1
for f in range(n):
    T = mo.retarget(p, c, f + 1, None, deyaw=False)
    p.set_pose(T)
    p.arm.location = tuple(locs[f])
    dg = update()
    os.makedirs(common.sample_dir(a.out, f), exist_ok=True)
    meta = dict(id=f, camera=dict(height=a.height, pitch_deg=math.degrees(pitch), roll_deg=0.0, desk=False, kinect_on_desk=False),
                people=[dict(p=p, seated=False, hands=['relaxed', 'relaxed'], clip=a.clip, frame=f + 1, desc=mo.clip[c].split('\t')[1])])
    bpy.ops.render.render(write_still=True)
    worker.finish(f, a.out, meta, dg, cam, exr, np.random.default_rng([a.seed, f, 2]))
    print('frame', f, flush=True)
if os.path.exists(exr):
    os.remove(exr)
