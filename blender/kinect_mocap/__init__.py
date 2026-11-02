# SPDX-License-Identifier: GPL-3.0-or-later
"""Kinect Mocap: Kinect v2 motion capture (libfreenect2 fork, kinect_mocap / Stipple) into Blender.

Import a recorded session as an action on a Kinect armature (with its audio), retarget it onto your character
(Rigify, Mixamo, VRM, any humanoid), receive live VMC body data, clean up F-curves.
"""
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty,
                       StringProperty)
from bpy_extras.io_utils import ImportHelper
from mathutils import Euler, Vector

from . import rig, retarget, vmc


def prefs(context):
    a = context.preferences.addons.get(__package__)
    return a.preferences if a else None


# ---------------------------------------------------------------------------------------------------------------
# kinect_mocap: finding it and running it

_SEARCH = ('libfreenect2/build/bin', '*/libfreenect2/build/bin', '*/*/libfreenect2/build/bin',
           'stipple/build/deps/bin', '*/stipple/build/deps/bin', '*/*/stipple/build/deps/bin')


def find_tool(context):
    """kinect_mocap: the preference, else PATH, else a libfreenect2 build (this checkout's, or one under ~), else
    Stipple's build/deps/bin. None if not found."""
    p = prefs(context)
    if p and p.tool_path:
        t = bpy.path.abspath(p.tool_path)
        return t if os.path.isfile(t) else None
    t = shutil.which('kinect_mocap')
    if t:
        return t
    here = Path(__file__).resolve().parents[2] / 'build' / 'bin' / 'kinect_mocap'  # running from the repo
    if here.is_file():
        return str(here)
    for pattern in _SEARCH:
        for c in sorted(Path.home().glob(pattern + '/kinect_mocap')):
            if c.is_file():
                return str(c)
    return None


def resolve_input(path):
    """A Raw_ folder, a .lf2r or a rig .json -> (session or None, json or None, audio or None, name)."""
    p = Path(bpy.path.abspath(path)).expanduser()
    if p.is_dir():
        p = p / 'session.lf2r'
    if p.suffix == '.json':
        audio = p.parent / 'audio.wav'
        return None, str(p), str(audio) if audio.is_file() else None, p.parent.name or p.stem
    if p.suffix != '.lf2r' or not p.is_file():
        raise ValueError('%s: pick a Stipple Raw_ folder, a .lf2r recording or a kinect_mocap .json' % path)
    audio = p.parent / 'audio.wav'
    return str(p), None, str(audio) if audio.is_file() else None, p.parent.name if p.name == 'session.lf2r' else p.stem


def tool_command(tool, session, out, frame_from=0, frame_to=-1, person='auto', smooth=True):
    cmd = [tool, session, out]
    if frame_from > 0:
        cmd += ['--from', str(frame_from)]
    if frame_to >= 0:
        cmd += ['--to', str(frame_to)]
    if person and person != 'auto':
        cmd += ['--person', person]
    if not smooth:
        cmd += ['--no-smooth']
    return cmd


def tool_env(tool):
    env = dict(os.environ)
    lib = str(Path(tool).resolve().parent.parent / 'lib')  # the tool has no rpath (Stipple runs it the same way)
    env['LD_LIBRARY_PATH'] = lib + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    return env


def start_offset(stderr):
    """Seconds into the recording of output frame 0 (kinect_mocap prints it), 0 if not printed."""
    m = re.search(r'([0-9.]+) s after the recording started', stderr)
    return float(m.group(1)) if m else 0.0


class ToolRun(threading.Thread):
    """kinect_mocap in the background; progress, rc and the whole stderr when done."""

    def __init__(self, cmd, env):
        super().__init__(daemon=True)
        self.cmd, self.env = cmd, env
        self.progress, self.stderr, self.rc, self.proc = 'starting', '', None, None

    def run(self):
        try:
            self.proc = subprocess.Popen(self.cmd, env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except OSError as e:
            self.stderr, self.rc = str(e), -1
            return
        buf = b''
        for chunk in iter(lambda: self.proc.stderr.read(256), b''):
            buf += chunk
            last = [s for s in re.split(r'[\r\n]', buf.decode('utf-8', 'replace')) if s.strip()]
            if last:
                self.progress = last[-1][:80]
        self.stderr = buf.decode('utf-8', 'replace')
        self.rc = self.proc.wait()


# ---------------------------------------------------------------------------------------------------------------
# Import

def import_take(context, json_path, name, t0=0.0, fingers=True, audio=None):
    """Rig JSON -> Kinect armature with the take as its action; scene fps and range; audio in the sequencer."""
    d = rig.load_json(json_path)
    obj = rig.build_armature(context, 'Kinect ' + name, d['rest']['offsets'], d['rest']['tails'])
    frames = [(f['hips'], f['rot']) for f in d['frames']]
    scene = context.scene
    fps = int(round(d.get('fps', 30)))
    scene.render.fps, scene.render.fps_base = fps, 1.0
    action = rig.keyframe_take(obj, frames, 1, 'Kinect ' + name, fingers)
    scene.frame_start, scene.frame_end = 1, len(frames)
    scene.frame_set(1)
    obj['kinect_json'] = json_path
    obj['kinect_start_seconds'] = t0
    if audio:
        add_audio(scene, audio, 'Kinect ' + name, t0, fps)
    return obj, action


def add_audio(scene, path, name, t0, fps):
    """The recording's audio (sample 0 = recording start) so that frame 1 is t0 seconds into it."""
    se = scene.sequence_editor_create()
    shift = t0 * fps
    whole = math.floor(shift)
    strip = (se.strips if hasattr(se, 'strips') else se.sequences).new_sound(name, path, channel=1, frame_start=1 - whole)
    strip.sound_offset = (shift - whole) / fps  # the sub-frame rest: skip that much more of the sound
    return strip


_IMPORT = {}  # the running background import (one at a time)


class KINECT_OT_import_session(bpy.types.Operator, ImportHelper):
    """Run kinect_mocap on a Kinect recording (Stipple Raw_ folder or .lf2r) and import the take as an action on a
    Kinect armature, with the recording's audio. A kinect_mocap rig .json is imported directly"""
    bl_idname = 'kinect_mocap.import_session'
    bl_label = 'Import Kinect Session'
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = '.lf2r'
    filter_glob: StringProperty(default='*.lf2r;*.json', options={'HIDDEN'})
    fingers: BoolProperty(name='Fingers', default=True, description='Animate the finger bones (rough beyond 1.5 m)')
    smooth: BoolProperty(name='Smooth', default=True,
                         description='Whole-take smoothing and foot locking (off: raw per-frame solve)')
    frame_from: IntProperty(name='From', default=0, min=0, description='First depth frame of the recording')
    frame_to: IntProperty(name='To', default=-1, min=-1, description='Last depth frame (-1: the end)')
    person: StringProperty(name='Person', default='auto',
                           description='"auto" (tracked longest) or a tracking ID (kinect_mocap lists them)')
    audio: BoolProperty(name='Audio', default=True, description="Put the session's audio.wav in the sequencer")
    direct: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})  # the panel's button: no file browser

    def invoke(self, context, event):
        return self.execute(context) if self.direct else ImportHelper.invoke(self, context, event)

    def draw(self, context):
        col = self.layout.column()
        for p in ('fingers', 'smooth', 'frame_from', 'frame_to', 'person', 'audio'):
            col.prop(self, p)

    def execute(self, context):
        if _IMPORT.get('run'):
            self.report({'ERROR'}, 'An import is running')
            return {'CANCELLED'}
        try:
            session, json_path, audio, name = resolve_input(self.filepath)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        audio = audio if self.audio else None
        if json_path:
            context.scene.kinect_mocap.source = import_take(context, json_path, name, 0.0, self.fingers, audio)[0]
            return {'FINISHED'}
        tool = find_tool(context)
        if not tool:
            self.report({'ERROR'}, 'kinect_mocap not found: set its path in the add-on preferences (it is built with '
                        "libfreenect2's body tracking, build/bin/kinect_mocap, or comes with Stipple in "
                        'build/deps/bin)')
            return {'CANCELLED'}
        out = str(Path(session).parent / 'mocap.json')
        cmd = tool_command(tool, session, out, self.frame_from, self.frame_to, self.person, self.smooth)
        job = ToolRun(cmd, tool_env(tool))
        args = dict(out=out, name=name, fingers=self.fingers, audio=audio)
        if bpy.app.background:
            job.run()
            return self.finish(context, job, **args, report=self.report)
        _IMPORT.update(run=job, args=args, window=context.window, started=time.time())
        job.start()
        bpy.app.timers.register(_import_poll, first_interval=0.2)
        self.report({'INFO'}, 'kinect_mocap is running')
        return {'FINISHED'}

    @staticmethod
    def finish(context, job, out, name, fingers, audio, report=None):
        report = report or (lambda kind, msg: print(msg))
        if job.rc != 0:
            msg = 'kinect_mocap failed (%s): %s' % (job.rc, (job.stderr.strip().splitlines() or [''])[-1])
            report({'ERROR'}, msg)
            return {'CANCELLED'}
        obj, action = import_take(context, out, name, start_offset(job.stderr), fingers, audio)
        context.scene.kinect_mocap.source = obj
        report({'INFO'}, 'Imported %s: %d frames' % (obj.name, int(action.frame_range[1] - action.frame_range[0] + 1)))
        return {'FINISHED'}


def _import_poll():
    job = _IMPORT.get('run')
    if job is None:
        return None
    _redraw()
    if job.rc is None:
        return 0.2
    args, window = _IMPORT['args'], _IMPORT['window']
    _IMPORT.clear()
    try:
        win = window if window in bpy.context.window_manager.windows[:] else bpy.context.window_manager.windows[0]
        with bpy.context.temp_override(window=win):
            KINECT_OT_import_session.finish(bpy.context, job, **args,
                                            report=lambda k, m: _IMPORT_LOG.append(m) or print(m))
    except Exception as e:  # noqa: BLE001 (shown in the panel)
        _IMPORT_LOG.append('Import failed: %s' % e)
    _redraw()
    return None


_IMPORT_LOG = []


class KINECT_OT_cancel_import(bpy.types.Operator):
    """Stop the running kinect_mocap"""
    bl_idname = 'kinect_mocap.cancel_import'
    bl_label = 'Cancel'

    def execute(self, context):
        job = _IMPORT.get('run')
        if job and job.proc:
            job.proc.kill()
        return {'FINISHED'}


def _redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type in ('VIEW_3D', 'PROPERTIES'):
                a.tag_redraw()


# ---------------------------------------------------------------------------------------------------------------
# Mapping (stored on the target armature object)

class KinectPair(bpy.types.PropertyGroup):
    source: StringProperty(name='Kinect bone')
    target: StringProperty(name='Target bone')


def presets_dir(create=False):
    try:
        return Path(bpy.utils.extension_path_user(__package__, path='presets', create=create))
    except (ValueError, AttributeError):  # not installed as an extension
        return Path(bpy.utils.user_resource('SCRIPTS', path='presets/kinect_mocap', create=create))


_ENUM_CACHE = []


def preset_items(self, context):
    items = list(retarget.PRESETS)
    d = presets_dir()
    if d.is_dir():
        items += [('USER:' + p.stem, p.stem, 'Saved preset ' + str(p)) for p in sorted(d.glob('*.json'))]
    _ENUM_CACHE[:] = items  # Blender needs the strings kept alive
    return _ENUM_CACHE


def set_mapping(obj, table):
    obj.kinect_map.clear()
    for k in rig.BONES:
        it = obj.kinect_map.add()
        it.source, it.target = k, table.get(k, '')


def mapping_pairs(obj, fingers=True):
    return [(it.source, it.target) for it in obj.kinect_map
            if it.target and it.target in obj.data.bones and (fingers or it.source in rig.BODY)]


class KINECT_OT_map_preset(bpy.types.Operator):
    """Fill the target's bone mapping from the chosen preset"""
    bl_idname = 'kinect_mocap.map_preset'
    bl_label = 'Apply Preset'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.kinect_mocap
        tgt = s.target
        if not tgt or tgt.type != 'ARMATURE':
            self.report({'ERROR'}, 'Choose a target armature')
            return {'CANCELLED'}
        if s.preset.startswith('USER:'):
            with open(presets_dir() / (s.preset[5:] + '.json')) as f:
                table = json.load(f)
        else:
            table = retarget.preset_map(tgt, s.preset)
        set_mapping(tgt, table)
        n = sum(1 for it in tgt.kinect_map if it.target in tgt.data.bones)
        self.report({'INFO'}, '%d of %d bones mapped' % (n, len(rig.BONES)))
        return {'FINISHED'}


class KINECT_OT_map_save(bpy.types.Operator):
    """Save the target's bone mapping as a preset"""
    bl_idname = 'kinect_mocap.map_save'
    bl_label = 'Save Mapping Preset'
    name: StringProperty(name='Name', default='My rig')

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        tgt = context.scene.kinect_mocap.target
        if not tgt or not len(tgt.kinect_map):
            self.report({'ERROR'}, 'The target has no mapping')
            return {'CANCELLED'}
        name = re.sub(r'[^\w\- ]', '_', self.name).strip() or 'preset'
        path = presets_dir(create=True) / (name + '.json')
        with open(path, 'w') as f:
            json.dump({it.source: it.target for it in tgt.kinect_map if it.target}, f, indent=1)
        context.scene.kinect_mocap.preset = 'USER:' + name
        self.report({'INFO'}, 'Saved %s' % path)
        return {'FINISHED'}


class KINECT_UL_mapping(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=item.source)
        row.prop_search(item, 'target', data.data, 'bones', text='')

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        flags = [self.bitflag_filter_item] * len(items)
        if self.filter_name:
            f = self.filter_name.lower()
            flags = [self.bitflag_filter_item if f in (it.source + ' ' + it.target).lower() else 0 for it in items]
        return flags, []


# ---------------------------------------------------------------------------------------------------------------
# Retarget (bake)

def retarget_bake(context, src, tgt, in_place=False, fingers=True, frames=None):
    pairs = mapping_pairs(tgt, fingers)
    if not pairs:
        set_mapping(tgt, retarget.preset_map(tgt, 'AUTO'))
        pairs = mapping_pairs(tgt, fingers)
    rt = retarget.Retargeter(context, src, tgt, pairs, in_place)
    if frames is None:
        a = src.animation_data.action if src.animation_data else None
        r = a.frame_range if a else (context.scene.frame_start, context.scene.frame_end)
        frames = range(int(r[0]), int(r[1]) + 1)
    src_action = src.animation_data.action.name if src.animation_data and src.animation_data.action else src.name
    return rt.bake(list(frames), '%s <- %s' % (tgt.name, src_action))


class KINECT_OT_retarget(bpy.types.Operator):
    """Bake the source take onto the target armature (a new action; the source is kept)"""
    bl_idname = 'kinect_mocap.retarget'
    bl_label = 'Retarget and Bake'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.kinect_mocap
        if not s.source or not s.target or s.source == s.target:
            self.report({'ERROR'}, 'Choose a Kinect source armature and a different target armature')
            return {'CANCELLED'}
        if _LIVE.get('rt') and _LIVE['rt'].tgt == s.target:
            self.report({'ERROR'}, 'Stop live mode first')
            return {'CANCELLED'}
        rig.ensure_object_mode(context)
        try:
            action = retarget_bake(context, s.source, s.target, s.in_place, s.rt_fingers)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'INFO'}, 'Baked %s' % action.name)
        return {'FINISHED'}


# ---------------------------------------------------------------------------------------------------------------
# Live (VMC)

_LIVE = {}  # rx, obj, poser, rt, samples, stats


def live_start(context, host, port, target=None, in_place=False, fingers=True):
    live_stop(context)
    _LIVE.update(rx=vmc.Receiver(host, port), obj=None, rt=None, target=target, in_place=in_place, fingers=fingers,
                 samples=None, age=0.0, window=context.window)


def live_stop(context):
    rx = _LIVE.get('rx')
    if rx:
        rx.close()
    if _LIVE.get('rt'):
        _LIVE['rt'].remove()
    _LIVE.clear()


def live_update(context):
    """Reads the socket and poses the live Kinect armature and the target. True if a new pose came."""
    rx = _LIVE.get('rx')
    if not rx or not rx.poll() or 'Hips' not in rx.rot:
        return False
    obj = _LIVE.get('obj')
    if obj is None or obj.name not in bpy.data.objects:
        offsets = [rx.offset.get(n, rig.DEFAULT_OFFSETS[i]) if i else (0, rx.hips()[1], 0)
                   for i, n in enumerate(rig.BONES)]
        obj = rig.build_armature(context, 'Kinect Live', offsets, rig.default_tails(offsets))
        _LIVE.update(obj=obj, poser=rig.Poser(obj))
        tgt = _LIVE.get('target')
        if tgt and tgt.name in bpy.data.objects:
            pairs = mapping_pairs(tgt, _LIVE['fingers'])
            if not pairs:
                set_mapping(tgt, retarget.preset_map(tgt, 'AUTO'))
                pairs = mapping_pairs(tgt, _LIVE['fingers'])
            _LIVE['rt'] = retarget.Retargeter(context, obj, tgt, pairs, _LIVE['in_place'])
            _LIVE['rt'].attach()
    hips = rx.hips()
    _LIVE['poser'].apply(rx.rot, hips)
    if _LIVE.get('rt'):
        rot = obj.matrix_world.to_quaternion()
        _LIVE['rt'].apply(rig.world_deltas(rx.rot, rot), obj.matrix_world @ (rig.C @ Vector(hips)))
    now = time.perf_counter()
    if _LIVE.get('samples') is not None:
        _LIVE['samples'].append((now, dict(rx.rot), hips))
    _LIVE['age'] = now - rx.last_arrival
    return True


def _live_tick():
    if not _LIVE.get('rx'):
        return None
    try:
        win = _LIVE.get('window')
        wm = bpy.context.window_manager
        with bpy.context.temp_override(window=win if win in wm.windows[:] else wm.windows[0]):
            new = live_update(bpy.context)  # may build the armature (edit mode): needs a window
        if new:
            _redraw()
    except Exception as e:  # noqa: BLE001 (a timer must not raise every tick)
        print('Kinect live stopped:', e)
        live_stop(bpy.context)
        return None
    return 1 / 120


def resample(samples, fps):
    """[(seconds, {bone: quat}, hips)] -> one (hips, [52 quats]) per frame at fps (the latest sample at or before)."""
    t0, t1 = samples[0][0], samples[-1][0]
    out, j = [], 0
    for i in range(int((t1 - t0) * fps) + 1):
        t = t0 + i / fps
        while j + 1 < len(samples) and samples[j + 1][0] <= t + 1e-6:
            j += 1
        _, rots, hips = samples[j]
        out.append((hips, [rots.get(n, (0.0, 0.0, 0.0, 1.0)) for n in rig.BONES]))
    return out


def live_record_stop(context):
    """Keys the recorded samples on the live Kinect armature (scene fps from frame 1) and bakes the target."""
    samples = _LIVE.get('samples')
    _LIVE['samples'] = None
    if not samples or len(samples) < 2:
        return None, None
    scene = context.scene
    fps = scene.render.fps / scene.render.fps_base
    frames = resample(samples, fps)
    obj = _LIVE['obj']
    name = 'Kinect Live ' + time.strftime('%H%M%S')
    action = rig.keyframe_take(obj, frames, 1, name, _LIVE['fingers'])
    scene.frame_start, scene.frame_end = 1, len(frames)
    baked = None
    rt = _LIVE.get('rt')
    if rt:
        rt.remove()
        baked = retarget.Retargeter(context, obj, rt.tgt, mapping_pairs(rt.tgt, _LIVE['fingers']), rt.in_place).bake(
            list(range(1, len(frames) + 1)), '%s <- %s' % (rt.tgt.name, name))
        rt.attach()  # back to live
    obj.animation_data.action = None  # live posing again
    return action, baked


class KINECT_OT_live(bpy.types.Operator):
    """Receive VMC (e.g. Stipple --vmc 127.0.0.1:39539) and drive the Kinect Live armature and the target"""
    bl_idname = 'kinect_mocap.live'
    bl_label = 'Start Live'
    action: EnumProperty(items=[('START', 'Start', ''), ('STOP', 'Stop', ''), ('RECORD', 'Record', ''),
                                ('RECORD_STOP', 'Stop Recording', '')])

    def execute(self, context):
        s = context.scene.kinect_mocap
        if self.action == 'START':
            rig.ensure_object_mode(context)
            try:
                live_start(context, s.host, s.port, s.target, s.in_place, s.rt_fingers)
            except OSError as e:
                self.report({'ERROR'}, 'Cannot listen on %s:%d: %s' % (s.host, s.port, e))
                return {'CANCELLED'}
            bpy.app.timers.register(_live_tick, first_interval=0.01)
        elif self.action == 'STOP':
            live_stop(context)
        elif self.action == 'RECORD':
            if not _LIVE.get('rx'):
                return {'CANCELLED'}
            _LIVE['samples'] = []
        else:
            action, baked = live_record_stop(context)
            if action:
                self.report({'INFO'}, 'Recorded %s%s' % (action.name, ', baked ' + baked.name if baked else ''))
        _redraw()
        return {'FINISHED'}


# ---------------------------------------------------------------------------------------------------------------
# Cleanup (the active armature's action; selected bones, or all when none are selected)

def bone_curves(obj, selected_only=True):
    from bpy_extras import anim_utils
    ad = obj.animation_data
    if not ad or not ad.action:
        return []
    get = getattr(anim_utils, 'animdata_get_channelbag_for_assigned_slot', None)
    cb = get(ad) if get else ad.action  # Blender < 4.4: legacy action.fcurves
    if not cb:
        return []
    sel = {pb.name for pb in obj.pose.bones if getattr(pb, 'select', None) or getattr(pb.bone, 'select', False)}
    out = []
    for fc in cb.fcurves:
        m = re.match(r'pose\.bones\["(.+?)"\]', fc.data_path)
        if m and (not selected_only or not sel or m.group(1) in sel):
            out.append(fc)
    return out


def _values(fc):
    co = [0.0] * (2 * len(fc.keyframe_points))
    fc.keyframe_points.foreach_get('co', co)
    return co[0::2], co[1::2]


def _set_values(fc, ys):
    xs, _ = _values(fc)
    fc.keyframe_points.foreach_set('co', [v for xy in zip(xs, ys) for v in xy])
    fc.update()


def gaussian(ys, sigma):
    if sigma <= 0 or len(ys) < 3:
        return list(ys)
    r = max(1, int(3 * sigma + 0.5))
    w = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(-r, r + 1)]
    out = []
    for i in range(len(ys)):
        s = n = 0.0
        for j in range(-r, r + 1):
            if 0 <= i + j < len(ys):
                s += w[j + r] * ys[i + j]
                n += w[j + r]
        out.append(s / n)
    return out


def reduce_keys(xs, ys, tol):
    """Indices to keep so that linear interpolation of the kept keys is within tol of every removed one."""
    keep, a = [0], 0
    for j in range(2, len(xs) + 1):
        if j == len(xs) or any(abs(ys[a] + (ys[j] - ys[a]) * (xs[i] - xs[a]) / (xs[j] - xs[a]) - ys[i]) > tol
                               for i in range(a + 1, j)):
            keep.append(j - 1)
            a = j - 1
    return sorted(set(keep))


def _groups(curves, prop):
    g = {}
    for fc in curves:
        if fc.data_path.endswith(prop):
            g.setdefault(fc.data_path, {})[fc.array_index] = fc
    return g


def continuity(curves):
    """Quaternion sign flips and Euler wraps removed (keys of a bone's rotation channels taken together)."""
    for chans in _groups(curves, 'rotation_quaternion').values():
        if len(chans) == 4:
            vals = [_values(chans[i])[1] for i in range(4)]
            if len(set(len(v) for v in vals)) == 1:
                for k in range(1, len(vals[0])):
                    if sum(vals[i][k] * vals[i][k - 1] for i in range(4)) < 0:
                        for i in range(4):
                            vals[i][k] = -vals[i][k]
                for i in range(4):
                    _set_values(chans[i], vals[i])
    for chans in _groups(curves, 'rotation_euler').values():
        if len(chans) == 3:
            vals = [_values(chans[i])[1] for i in range(3)]
            if len(set(len(v) for v in vals)) == 1:
                prev = None
                for k in range(len(vals[0])):
                    e = Euler((vals[0][k], vals[1][k], vals[2][k]))
                    if prev is not None:
                        e.make_compatible(prev)
                    for i in range(3):
                        vals[i][k] = e[i]
                    prev = e
                for i in range(3):
                    _set_values(chans[i], vals[i])


def _active_armature(context):
    o = context.active_object
    return o if o and o.type == 'ARMATURE' and o.animation_data and o.animation_data.action else None


class _Cleanup:
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _active_armature(context) is not None


class KINECT_OT_smooth(_Cleanup, bpy.types.Operator):
    """Gaussian smoothing of the selected bones' F-curves (all bones when none are selected)"""
    bl_idname = 'kinect_mocap.smooth'
    bl_label = 'Smooth'
    sigma: FloatProperty(name='Sigma (frames)', default=1.5, min=0.1, max=30)

    def execute(self, context):
        curves = bone_curves(_active_armature(context))
        continuity(curves)  # never average across a sign flip
        for fc in curves:
            _set_values(fc, gaussian(_values(fc)[1], self.sigma))
        self.report({'INFO'}, 'Smoothed %d curves' % len(curves))
        return {'FINISHED'}


class KINECT_OT_continuity(_Cleanup, bpy.types.Operator):
    """Euler filter and quaternion sign continuity on the selected bones (all when none are selected)"""
    bl_idname = 'kinect_mocap.continuity'
    bl_label = 'Rotation Continuity'

    def execute(self, context):
        continuity(bone_curves(_active_armature(context)))
        return {'FINISHED'}


class KINECT_OT_trim(_Cleanup, bpy.types.Operator):
    """Delete keys outside the scene's frame range (all bones)"""
    bl_idname = 'kinect_mocap.trim'
    bl_label = 'Trim to Scene Range'

    def execute(self, context):
        s = context.scene
        lo, hi = (s.frame_preview_start, s.frame_preview_end) if s.use_preview_range else (s.frame_start, s.frame_end)
        n = 0
        for fc in bone_curves(_active_armature(context), selected_only=False):
            kps = fc.keyframe_points
            for k in reversed([k for k in kps if not lo <= k.co.x <= hi]):
                kps.remove(k, fast=True)
                n += 1
            fc.update()
        self.report({'INFO'}, 'Removed %d keys' % n)
        return {'FINISHED'}


class KINECT_OT_reduce(_Cleanup, bpy.types.Operator):
    """Remove keys that linear interpolation reproduces within the tolerance (selected bones, all when none)"""
    bl_idname = 'kinect_mocap.reduce'
    bl_label = 'Reduce Keys'
    tolerance: FloatProperty(name='Tolerance', default=0.002, min=0.0, precision=4,
                             description='Largest allowed change of a removed value (quaternion units, radians, m)')

    def execute(self, context):
        before = after = 0
        for fc in bone_curves(_active_armature(context)):
            xs, ys = _values(fc)
            keep = set(reduce_keys(xs, ys, self.tolerance))
            kps = fc.keyframe_points
            before += len(kps)
            for i in reversed(range(len(kps))):
                if i not in keep:
                    kps.remove(kps[i], fast=True)
            fc.update()
            after += len(kps)
        self.report({'INFO'}, 'Keys: %d -> %d' % (before, after))
        return {'FINISHED'}


# ---------------------------------------------------------------------------------------------------------------
# Settings and UI

def _is_armature(self, obj):
    return obj.type == 'ARMATURE'


class KinectSettings(bpy.types.PropertyGroup):
    session: StringProperty(name='Session', subtype='FILE_PATH',
                            description='Stipple Raw_ folder, .lf2r recording or kinect_mocap .json')
    fingers: BoolProperty(name='Fingers', default=True)
    smooth: BoolProperty(name='Smooth', default=True)
    frame_from: IntProperty(name='From', default=0, min=0)
    frame_to: IntProperty(name='To', default=-1, min=-1)
    person: StringProperty(name='Person', default='auto')
    audio: BoolProperty(name='Audio', default=True)
    source: PointerProperty(name='Source', type=bpy.types.Object, poll=_is_armature,
                            description='The Kinect armature (imported or live)')
    target: PointerProperty(name='Target', type=bpy.types.Object, poll=_is_armature,
                            description='Your character\'s armature')
    preset: EnumProperty(name='Preset', items=preset_items)
    in_place: BoolProperty(name='In Place', default=False, description='No horizontal root motion')
    rt_fingers: BoolProperty(name='Fingers', default=True, description='Retarget the finger bones')
    host: StringProperty(name='Host', default='0.0.0.0', description='Address to listen on')
    port: IntProperty(name='Port', default=39539, min=1, max=65535)


class KinectPrefs(bpy.types.AddonPreferences):
    bl_idname = __package__
    tool_path: StringProperty(name='kinect_mocap', subtype='FILE_PATH',
                              description='Path of kinect_mocap (empty: PATH, a libfreenect2 build, Stipple)')

    def draw(self, context):
        self.layout.prop(self, 'tool_path')
        self.layout.label(text='Found: ' + (find_tool(context) or 'nothing'))


class _Panel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Kinect'


class KINECT_PT_import(_Panel, bpy.types.Panel):
    bl_label = 'Import Session'

    def draw(self, context):
        s, col = context.scene.kinect_mocap, self.layout.column()
        col.prop(s, 'session', text='')
        row = col.row(align=True)
        row.prop(s, 'frame_from')
        row.prop(s, 'frame_to')
        row = col.row(align=True)
        row.prop(s, 'fingers', toggle=True)
        row.prop(s, 'smooth', toggle=True)
        row.prop(s, 'audio', toggle=True)
        col.prop(s, 'person')
        job = _IMPORT.get('run')
        if job:
            row = col.row()
            row.label(text=job.progress, icon='TIME')
            row.operator(KINECT_OT_cancel_import.bl_idname, text='', icon='CANCEL')
        else:
            op = col.operator(KINECT_OT_import_session.bl_idname, text='Import', icon='IMPORT')
            op.filepath, op.direct = s.session, True
            for p in ('fingers', 'smooth', 'frame_from', 'frame_to', 'person', 'audio'):
                setattr(op, p, getattr(s, p))
            if _IMPORT_LOG:
                col.label(text=_IMPORT_LOG[-1])


class KINECT_PT_retarget(_Panel, bpy.types.Panel):
    bl_label = 'Retarget'

    def draw(self, context):
        s, col = context.scene.kinect_mocap, self.layout.column()
        col.prop(s, 'source')
        col.prop(s, 'target')
        row = col.row(align=True)
        row.prop(s, 'preset', text='')
        row.operator(KINECT_OT_map_preset.bl_idname, text='', icon='CHECKMARK')
        row.operator(KINECT_OT_map_save.bl_idname, text='', icon='FILE_TICK')
        if s.target and s.target.type == 'ARMATURE':
            col.template_list('KINECT_UL_mapping', '', s.target, 'kinect_map', s.target, 'kinect_map_index', rows=6)
        row = col.row(align=True)
        row.prop(s, 'in_place', toggle=True)
        row.prop(s, 'rt_fingers', toggle=True)
        col.operator(KINECT_OT_retarget.bl_idname, icon='ACTION')


class KINECT_PT_live(_Panel, bpy.types.Panel):
    bl_label = 'Live (VMC)'

    def draw(self, context):
        s, col = context.scene.kinect_mocap, self.layout.column()
        row = col.row(align=True)
        row.prop(s, 'host', text='')
        row.prop(s, 'port', text='')
        rx = _LIVE.get('rx')
        if not rx:
            col.operator(KINECT_OT_live.bl_idname, text='Start Live', icon='PLAY').action = 'START'
            col.label(text='Stipple: --vmc 127.0.0.1:%d' % s.port)
            return
        row = col.row(align=True)
        row.operator(KINECT_OT_live.bl_idname, text='Stop', icon='PAUSE').action = 'STOP'
        if _LIVE.get('samples') is None:
            row.operator(KINECT_OT_live.bl_idname, text='Record', icon='REC').action = 'RECORD'
        else:
            row.operator(KINECT_OT_live.bl_idname, text='Stop Recording', icon='SNAP_FACE').action = 'RECORD_STOP'
            col.label(text='Recording: %d samples' % len(_LIVE['samples']))
        col.label(text='%.1f fps, latency %.0f ms, %d frames%s' % (
            rx.fps(), _LIVE.get('age', 0) * 1000, rx.frames,
            '' if rx.calibration in (None, 3) else ', calibrating'))


class KINECT_PT_cleanup(_Panel, bpy.types.Panel):
    bl_label = 'Cleanup'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        col = self.layout.column(align=True)
        col.label(text='Active armature, selected bones:')
        col.operator(KINECT_OT_smooth.bl_idname, icon='SMOOTHCURVE')
        col.operator(KINECT_OT_continuity.bl_idname, icon='IPO_EASE_IN_OUT')
        col.operator(KINECT_OT_reduce.bl_idname, icon='IPO_LINEAR')
        col.operator(KINECT_OT_trim.bl_idname, icon='ARROW_LEFTRIGHT')


def menu_import(self, context):
    self.layout.operator(KINECT_OT_import_session.bl_idname, text='Kinect session (.lf2r)')


CLASSES = (KinectPair, KinectSettings, KinectPrefs, KINECT_OT_import_session, KINECT_OT_cancel_import,
           KINECT_OT_map_preset, KINECT_OT_map_save, KINECT_UL_mapping, KINECT_OT_retarget, KINECT_OT_live,
           KINECT_OT_smooth, KINECT_OT_continuity, KINECT_OT_trim, KINECT_OT_reduce,
           KINECT_PT_import, KINECT_PT_retarget, KINECT_PT_live, KINECT_PT_cleanup)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.kinect_mocap = PointerProperty(type=KinectSettings)
    bpy.types.Object.kinect_map = CollectionProperty(type=KinectPair)
    bpy.types.Object.kinect_map_index = IntProperty()
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    live_stop(None)
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    del bpy.types.Object.kinect_map_index
    del bpy.types.Object.kinect_map
    del bpy.types.Scene.kinect_mocap
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
