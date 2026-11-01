"""Blender worker: renders samples [block * BLOCK, ...) for the blocks assigned to it. Started by generate.py:
  blender -b --factory-startup --python worker.py -- --out DIR --seed S --count N --worker k --workers K
Per sample: depth.png (noisy, uint16 mm), depth_clean.png, ir.png (uint16), parts.png (uint8 part id),
person.png (uint8 person index), joints.json.  A sample is complete when its joints.json exists.
"""
import argparse, math, os, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
from mathutils import Matrix

import common, human, motion, noise
from common import W, H, PART_ID

BLOCK = 20        # samples per body pool; pool = POOL random people, rebuilt every block
POOL = 3


# ---------------------------------------------------------------- scene setup
def setup(threads):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.device = 'CPU'
    s.cycles.samples = 1
    s.cycles.use_adaptive_sampling = False
    s.cycles.use_denoising = False
    s.cycles.pixel_filter_type = 'BOX'
    s.cycles.filter_width = 0.01   # one ray through the pixel centre: exact depth, crisp labels
    s.cycles.max_bounces = 0
    s.cycles.seed = 0
    s.render.threads_mode = 'FIXED'
    s.render.threads = threads
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = W, H, 100
    s.render.use_compositing = False
    s.render.use_sequencer = False
    s.world = s.world or bpy.data.worlds.new('w')
    vl = s.view_layers[0]
    vl.use_pass_z = vl.use_pass_normal = vl.use_pass_object_index = vl.use_pass_diffuse_color = True
    if 'part' not in vl.aovs:
        a = vl.aovs.add(); a.name = 'part'; a.type = 'VALUE'
    s.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
    s.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    s.render.image_settings.color_depth = '32'
    s.render.image_settings.exr_codec = 'NONE'

    # person material: albedo + part from face attributes
    pm = bpy.data.materials.new('person'); pm.use_nodes = True
    nt = pm.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); bsdf = nt.nodes.new('ShaderNodeBsdfDiffuse')
    a_alb = nt.nodes.new('ShaderNodeAttribute'); a_alb.attribute_name = 'albedo'
    a_part = nt.nodes.new('ShaderNodeAttribute'); a_part.attribute_name = 'part'
    aov = nt.nodes.new('ShaderNodeOutputAOV'); aov.aov_name = 'part'
    nt.links.new(a_alb.outputs['Fac'], bsdf.inputs['Color'])
    nt.links.new(bsdf.outputs[0], out.inputs['Surface'])
    nt.links.new(a_part.outputs['Fac'], aov.inputs['Value'])
    # prop material: albedo from the object's custom property
    om = bpy.data.materials.new('prop'); om.use_nodes = True
    nt = om.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); bsdf = nt.nodes.new('ShaderNodeBsdfDiffuse')
    a = nt.nodes.new('ShaderNodeAttribute'); a.attribute_type = 'OBJECT'; a.attribute_name = 'albedo'
    nt.links.new(a.outputs['Fac'], bsdf.inputs['Color']); nt.links.new(bsdf.outputs[0], out.inputs['Surface'])

    cam = bpy.data.objects.new('kinect', bpy.data.cameras.new('kinect'))
    s.collection.objects.link(cam); s.camera = cam
    fx, fy, cx, cy = common.ir_params()[:4]
    cxu = W - 1 - cx  # principal point in the un-mirrored render
    cd = cam.data
    cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36.0
    cd.lens = fx * cd.sensor_width / W
    cd.shift_x = (W / 2 - cxu - 0.5) / W
    cd.shift_y = (cy + 0.5 - H / 2) / W
    cd.clip_start, cd.clip_end = 0.05, 50
    s.render.pixel_aspect_x = 1.0; s.render.pixel_aspect_y = fy / fx
    props = bpy.data.collections.new('props'); s.collection.children.link(props)
    return pm, om, cam, props


def boxes_mesh(name, boxes):
    """boxes: list of (center xyz, size xyz) in the object's frame -> one mesh."""
    v, f = [], []
    for c, sz in boxes:
        n = len(v)
        for dx in (-.5, .5):
            for dy in (-.5, .5):
                for dz in (-.5, .5):
                    v.append((c[0] + dx * sz[0], c[1] + dy * sz[1], c[2] + dz * sz[2]))
        f += [[n + i for i in q] for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
    me = bpy.data.meshes.new(name); me.from_pydata(v, [], f)
    return me


class Props:
    def __init__(self, coll, mat):
        self.coll, self.mat, self.items = coll, mat, []

    def clear(self):
        for o in self.items:
            me = o.data
            bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
        self.items = []

    def add(self, name, boxes, loc, yaw, albedo):
        me = boxes_mesh(name, boxes); me.materials.append(self.mat)
        o = bpy.data.objects.new(name, me); self.coll.objects.link(o)
        o.location = loc; o.rotation_euler = (0, 0, yaw)
        o['albedo'] = float(albedo); o.pass_index = 0
        o['boxes'] = [list(c) + list(sz) for c, sz in boxes]
        self.items.append(o)
        return o

    def drop_containing(self, p, margin=0.08):
        """Remove props whose boxes contain point p (the camera must not sit inside furniture)."""
        for o in list(self.items):
            q = np.array(o.matrix_world.inverted() @ p)
            if any(np.all(np.abs(q - np.array(b[:3])) < np.array(b[3:]) / 2 + margin) for b in o['boxes']):
                me = o.data
                self.items.remove(o); bpy.data.objects.remove(o); bpy.data.meshes.remove(me)


def chair_boxes(rng, seat_h):
    w, d = rng.uniform(0.4, 0.52), rng.uniform(0.4, 0.5)
    t = 0.05
    back_h = rng.uniform(0.3, 0.6)
    bx = [((0, 0, seat_h - t / 2), (w, d, t)),  # seat (local +Y = back of the chair)
          ((0, d / 2 - 0.02, seat_h + back_h / 2 + 0.03), (w * 0.95, 0.04, back_h))]
    if rng.random() < 0.5:  # four legs
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx.append(((sx * (w / 2 - 0.03), sy * (d / 2 - 0.03), (seat_h - t) / 2), (0.035, 0.035, seat_h - t)))
    else:  # office chair: column + cross base
        bx += [((0, 0, (seat_h - t) / 2), (0.06, 0.06, seat_h - t)),
               ((0, 0, 0.05), (0.6, 0.06, 0.06)), ((0, 0, 0.05), (0.06, 0.6, 0.06))]
        if rng.random() < 0.5:  # armrests
            for sx in (-1, 1):
                bx.append(((sx * (w / 2 + 0.03), 0.02, seat_h + 0.2), (0.05, d * 0.8, 0.04)))
    return bx, d


def desk_boxes(rng, top_h, w, d, keep_centre_free=False):
    t = 0.03
    bx = [((0, 0, top_h - t / 2), (w, d, t))]
    if rng.random() < 0.5:
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx.append(((sx * (w / 2 - 0.04), sy * (d / 2 - 0.04), (top_h - t) / 2), (0.04, 0.04, top_h - t)))
    else:
        for sx in (-1, 1):
            bx.append(((sx * (w / 2 - 0.02), 0, (top_h - t) / 2), (0.03, d * 0.9, top_h - t)))
    for _ in range(int(rng.integers(0, 4))):  # clutter on the desk: laptop, monitor, books, mug
        sz = (rng.uniform(0.08, 0.5), rng.uniform(0.08, 0.35), rng.uniform(0.02, 0.4))
        x = rng.uniform(-w / 2 + .2, w / 2 - .2)
        if keep_centre_free and abs(x) < 0.45 + sz[0] / 2:  # Kinect on the desk: nothing between it and the person
            continue
        bx.append(((x, rng.uniform(-d / 4, d / 4), top_h + sz[2] / 2), sz))
    return bx


# ---------------------------------------------------------------- one sample
def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def sample(idx, seed, pool, mo, cam, props, depsgraph_update):
    rng = np.random.default_rng([seed, idx, 1])
    meta = dict(id=idx)
    n = int(rng.choice([1, 2, 3], p=[0.55, 0.3, 0.15]))
    order = rng.permutation(len(pool))[:n]
    desk = rng.random() < 0.35
    ondesk = desk and rng.random() < 0.5  # the user's setup: Kinect standing on the desk, facing the seated person
    cam_h = rng.uniform(0.8, 1.7) if desk else rng.uniform(0.5, 2.0)
    props.clear()
    placed = []  # (xy, radius)
    people = []
    for k, pi in enumerate(order):
        p = pool[pi]
        seated = (k == 0 and desk) or rng.random() < 0.2
        for _ in range(50):
            if k == 0:
                d = rng.uniform(0.8, 1.3) if ondesk else rng.uniform(1.0, 2.6) if desk else rng.uniform(0.8, 4.5)
                az = rng.uniform(-0.45, 0.45)
            else:
                d, az = rng.uniform(0.8, 4.5), rng.uniform(-0.75, 0.75)
            xy = np.array([d * math.sin(az), d * math.cos(az)])
            if all(np.linalg.norm(xy - q) > r + 0.45 for q, r in placed):
                break
        placed.append((xy, 0.45 if not seated else 0.6))
        face_cam = desk and k == 0 or rng.random() < 0.6
        turn = 0.35 if ondesk and k == 0 else 0.6
        psi = (-az + rng.uniform(-turn, turn)) if face_cam else rng.uniform(-math.pi, math.pi)
        c, f = mo.sample(rng)
        st = dict(lean=rng.uniform(-0.25, 0.3), thigh=rng.uniform(-0.05, 0.2), knee=rng.uniform(1.25, 1.95),
                  splay=rng.uniform(0.0, 0.25)) if seated else None
        T = mo.retarget(p, c, f, st, deyaw=True)
        hands = motion.finger_pose(p, rng, T)
        p.set_pose(T)
        p.arm.location = (xy[0], xy[1], 0.0)
        p.arm.rotation_euler = (0, 0, psi)
        p.ob.pass_index = k + 1
        p.ob.hide_render = False
        people.append(dict(p=p, xy=xy, psi=psi, seated=seated, clip=mo.clip[c].split('\t')[0], frame=f,
                           desc=mo.clip[c].split('\t')[1], hands=hands, seat=st))
    for i, p in enumerate(pool):
        if i not in order:
            p.ob.hide_render = True
            p.arm.location = (0, -100, 0)  # out of the way
    dg = depsgraph_update()
    for q in people:  # stand on the floor; seated people get a chair under their buttocks
        V = q['p'].world_verts(dg)
        q['p'].arm.location.z = -V[:, 2].min()
    dg = depsgraph_update()
    parts, _, _ = human.neutral_data()
    for k, q in enumerate(people):
        if not q['seated']:
            continue
        p = q['p']
        V = p.world_verts(dg)[:len(parts)]
        bott = np.isin(parts, [PART_ID['torso_LW'], PART_ID['torso_RW']])
        seat_h = float(V[bott, 2].min())
        fwd = rot_z(q['psi']) @ np.array([0, -1.0, 0])
        pel = np.array(p.arm.matrix_world @ p.arm.pose.bones['root'].head)
        bx, dd = chair_boxes(rng, seat_h)
        ctr = pel[:2] + fwd[:2] * (dd / 2 - 0.14)
        props.add(f'chair{k}', bx, (ctr[0], ctr[1], 0), q['psi'], rng.uniform(0.03, 0.6))
        if desk and k == 0:
            gap = rng.uniform(0.18, 0.3)
            w, d = rng.uniform(1.0, 1.8), rng.uniform(0.55, 0.8)
            if ondesk:  # deep enough to reach the camera
                d = float(np.clip(np.linalg.norm(pel[:2]) - gap - rng.uniform(0.0, 0.15), 0.45, 1.1))
            top = seat_h + rng.uniform(0.2, 0.32)
            dc = pel[:2] + fwd[:2] * (gap + d / 2)
            if ondesk:
                cam_h = top + rng.uniform(0.03, 0.35)
            props.add('desk', desk_boxes(rng, top, w, d, ondesk), (dc[0], dc[1], 0), q['psi'], rng.uniform(0.05, 0.8))
            placed.append((dc, 0.5 * math.hypot(w, d)))
    # camera: aim at person 0 with jitter
    t0 = people[0]['xy']
    aim_z = rng.uniform(0.9, 1.3) if ondesk else rng.uniform(0.7, 1.3) if desk else rng.uniform(0.3, 1.5)
    yaw = math.atan2(-t0[0], t0[1]) + rng.normal(0, 0.12)
    pitch = math.atan2(aim_z - cam_h, np.linalg.norm(t0)) + rng.normal(0, 0.07)
    roll = rng.normal(0, 0.05)
    R = Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Rotation(math.pi / 2 + pitch, 4, 'X') @ Matrix.Rotation(roll, 4, 'Z')
    cam.matrix_world = Matrix.Translation((0, 0, cam_h)) @ R
    meta['camera'] = dict(height=cam_h, pitch_deg=math.degrees(pitch), roll_deg=math.degrees(roll), desk=desk, kinect_on_desk=ondesk)
    # room: floor always, walls sometimes, boxes / chairs / occluders
    props.add('floor', [((0, 0, -0.005), (40, 40, 0.01))], (0, 0, 0), 0, rng.uniform(0.1, 0.7))
    far = max(np.linalg.norm(q['xy']) for q in people)
    ryaw = yaw + rng.uniform(-0.4, 0.4)
    fwd2, side2 = np.array([-math.sin(ryaw), math.cos(ryaw)]), np.array([math.cos(ryaw), math.sin(ryaw)])
    wall_h = rng.uniform(2.4, 3.0)
    if rng.random() < 0.8:
        c = fwd2 * rng.uniform(far + 0.4, far + 2.5)
        props.add('wall_back', [((0, 0, wall_h / 2), (16, 0.1, wall_h))], (c[0], c[1], 0), ryaw, rng.uniform(0.3, 0.9))
    for sgn in (-1, 1):
        if rng.random() < 0.5:
            c = side2 * sgn * rng.uniform(1.3, 3.5) + fwd2 * 4
            props.add('wall_side', [((0, 0, wall_h / 2), (0.1, 16, wall_h))], (c[0], c[1], 0), ryaw, rng.uniform(0.3, 0.9))
    if rng.random() < 0.6:
        props.add('ceiling', [((0, 0, wall_h + 0.005), (40, 40, 0.01))], (0, 0, 0), 0, rng.uniform(0.4, 0.9))
    nbox = int(rng.integers(0, 5))
    for i in range(nbox + 2):
        occl = i == 0 and rng.random() < 0.3
        kind = 'box' if i < nbox or occl else ('chair' if rng.random() < 0.5 else None)
        if kind is None:
            continue
        for _ in range(30):
            if occl:  # between the camera and person 0
                d = np.linalg.norm(t0) * rng.uniform(0.35, 0.7)
                a = math.atan2(t0[0], t0[1]) + rng.uniform(-0.15, 0.15)
            else:
                d, a = rng.uniform(0.8, 6.0), yaw * -1 + rng.uniform(-0.8, 0.8)
            xy = np.array([d * math.sin(a), d * math.cos(a)])
            sz = (rng.uniform(0.2, 1.2), rng.uniform(0.2, 0.8), rng.uniform(0.3, 1.2 if occl else 2.0))
            r = 0.5 * math.hypot(sz[0], sz[1])
            if d > 0.6 and all(np.linalg.norm(xy - q) > rr + r + 0.1 for q, rr in placed):
                break
        else:
            continue
        placed.append((xy, r))
        if kind == 'box':
            props.add(f'box{i}', [((0, 0, sz[2] / 2), sz)], (xy[0], xy[1], 0), rng.uniform(0, math.pi), rng.uniform(0.02, 0.9))
        else:
            bx, _ = chair_boxes(rng, rng.uniform(0.42, 0.52))
            props.add(f'chair_x{i}', bx, (xy[0], xy[1], 0), rng.uniform(0, 2 * math.pi), rng.uniform(0.03, 0.7))
    depsgraph_update()
    props.drop_containing(cam.matrix_world.to_translation())
    dg = depsgraph_update()
    meta['people'] = people
    return meta, dg


# ---------------------------------------------------------------- outputs
def read_exr(path):
    import OpenImageIO as oiio
    inp = oiio.ImageInput.open(path)
    out, i = {}, 0
    while inp.seek_subimage(i, 0):
        spec = inp.spec()
        px = inp.read_image(i, 0, 0, spec.nchannels, 'float')
        for c, name in enumerate(spec.channelnames):
            out[name.split('.', 1)[1]] = np.asarray(px)[:, :, c]
        i += 1
    inp.close()
    return out


def kinect_from_world(cam, P):
    """World points [N,3] -> Kinect camera space (X left, Y up, Z forward)."""
    M = np.array(cam.matrix_world)
    R, C = M[:3, :3], M[:3, 3]
    b = (P - C) @ R  # Blender camera coords: x right, y up, -z forward
    return np.stack([-b[:, 0], b[:, 1], -b[:, 2]], 1)


def project(K):
    fx, fy, cx, cy = common.ir_params()[:4]
    Z = np.maximum(K[:, 2], 1e-6)
    return np.stack([cx + fx * K[:, 0] / Z, cy - fy * K[:, 1] / Z], 1)


def finish(idx, out, meta, dg, cam, exr, rng):
    fx, fy, cx, cy = common.ir_params()[:4]
    px = read_exr(exr)
    z = px['Depth.Z'].astype(np.float64)
    hit = z < 1e5
    z = np.where(hit, z, 0.0)
    obj = np.rint(px['Object Index.X']).astype(np.int64)
    part = np.where(obj > 0, np.rint(px['part.X']), 0).astype(np.uint8)
    alb = px['Diffuse Color.R'].astype(np.float64)
    nw = np.stack([px['Normal.X'], px['Normal.Y'], px['Normal.Z']], -1).astype(np.float64)
    R = np.array(cam.matrix_world)[:3, :3]
    nc = nw @ R  # camera coords
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    cxu = W - 1 - cx
    ray = np.stack([(u - cxu) / fx, -(v - cy) / fy, -np.ones_like(u)], -1)
    rn = np.linalg.norm(ray, axis=-1)
    cos_inc = np.abs((nc * ray).sum(-1)) / rn
    # to the Kinect's raw (mirrored) orientation
    z, obj, part, alb, cos_inc = (a[:, ::-1] for a in (z, obj, part, alb, cos_inc))
    amp = noise.amplitude(z, alb, cos_inc, rn, 1.0 / rn)
    foot = common.undistort_valid_mask()
    depth, ir = noise.apply(z, amp, cos_inc, foot, rng)
    clean = np.where(foot & (z > 0), np.round(z * 1000), 0).astype(np.uint16)
    pre = common.sample_prefix(out, idx)
    common.write_png(pre + '_depth.png', depth)
    common.write_png(pre + '_depth_clean.png', clean)
    common.write_png(pre + '_ir.png', ir)
    common.write_png(pre + '_parts.png', np.where(foot, part, 0).astype(np.uint8))
    common.write_png(pre + '_person.png', np.where(foot, obj, 0).astype(np.uint8))
    # joints
    people_out = []
    for k, q in enumerate(meta['people']):
        p = q['p']
        V = p.world_verts(dg)
        bones, lm = p.points(V)
        res = {}
        for key, table in (('kinect', common.KINECT_JOINTS), ('wholebody', common.COCO_WB)):
            P = np.array([human.eval_point(spec, bones, lm) for _, spec in table])
            K = kinect_from_world(cam, P)
            uv = project(K)
            ui, vi = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
            inside = (K[:, 2] > 0.05) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            vis = np.zeros(len(P), np.int64)
            for j in np.nonzero(inside)[0]:  # seen = this person's pixel shows a part adjacent to the joint
                own = obj[vi[j], ui[j]] == k + 1 and part[vi[j], ui[j]] in common.VIS_PARTS[table[j][0]]
                vis[j] = 2 if own and K[j, 2] - z[vi[j], ui[j]] < 0.35 else 1
            res[key] = dict(xyz=np.round(K, 5).tolist(), uv=np.round(uv, 2).tolist(), vis=vis.tolist())
        m = obj == k + 1
        ys, xs = np.nonzero(m)
        sh = p.shape
        people_out.append(dict(
            person=k + 1, pixels=int(m.sum()),
            bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None,
            kinect_joints=res['kinect'], wholebody=res['wholebody'], seated=bool(q['seated']), hands=q['hands'],
            mocap=dict(clip=q['clip'], frame=int(q['frame']), desc=q['desc']),
            body=dict(gender=round(sh['gender'], 3), age=round(sh['age'], 3), muscle=round(float(sh['muscle']), 3),
                      weight=round(float(sh['weight']), 3), height=round(float(sh['height']), 3),
                      proportions=round(float(sh['proportions']), 3), outfit=p.outfit)))
    # floor plane in Kinect camera space (like the SDK's FloorClipPlane: n . p + w = 0)
    n = np.array([0, 0, 1.0]) @ R
    fl = [-n[0], n[1], -n[2], float(np.array(cam.matrix_world)[2, 3])]
    js = dict(id=idx, camera=dict(meta['camera'], fx=fx, fy=fy, cx=cx, cy=cy, floor=np.round(fl, 6).tolist()),
              people=people_out)
    common.write_json(pre + '_joints.json', js)
    return js


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--count', type=int, required=True)
    ap.add_argument('--worker', type=int, default=0); ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    pm, om, cam, coll = setup(a.threads)
    props = Props(coll, om)
    mo = motion.Motion()
    human.neutral_data()
    exr = os.path.join(tempfile.gettempdir(), f'kreativa-body-{os.getpid()}.exr')
    bpy.context.scene.render.filepath = exr

    def update():
        bpy.context.view_layer.update()
        return bpy.context.evaluated_depsgraph_get()
    nblocks = (a.count + BLOCK - 1) // BLOCK
    pool = []
    for blk in range(a.worker, nblocks, a.workers):
        ids = [i for i in range(blk * BLOCK, min(a.count, (blk + 1) * BLOCK))
               if not os.path.exists(common.sample_prefix(a.out, i) + '_joints.json')]
        if not ids:
            continue
        for p in pool:
            p.remove()
        prng = np.random.default_rng([a.seed, blk, 0])
        pool = [human.Person(f'b{blk}_{j}', human.random_shape(prng), human.random_outfit(prng), prng, pm) for j in range(POOL)]
        for i in ids:
            t0 = time.time()
            os.makedirs(common.sample_dir(a.out, i), exist_ok=True)
            meta, dg = sample(i, a.seed, pool, mo, cam, props, update)
            bpy.ops.render.render(write_still=True)
            finish(i, a.out, meta, dg, cam, exr, np.random.default_rng([a.seed, i, 2]))
            print(f'sample {i} {time.time() - t0:.2f}s', flush=True)
    if os.path.exists(exr) and not os.environ.get('KEEP_EXR'):
        os.remove(exr)


if __name__ == '__main__':
    main()
