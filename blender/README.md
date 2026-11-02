# Kinect Mocap for Blender

A Blender extension (Blender 4.2 or newer; tested on 5.2) that brings this fork's Kinect v2 motion capture into
Blender:

- **Import** a recording (a Stipple `Raw_*` folder or a `.lf2r`): runs `kinect_mocap` and imports the take as an
  action on a *Kinect armature* (the person's own bone lengths, T-pose rest), sets the scene to 30 fps and the take's
  frame range, and puts the recording's `audio.wav` in the sequencer, in sync.
- **Retarget** onto your character: Rigify (metarig or generated rig), Mixamo, VRM, or any humanoid by bone names;
  an editable bone mapping, saved as presets; baked to a new action on the character (the Kinect take is kept).
- **Live**: receives VMC (from Stipple's `--vmc`, or any VMC sender) and drives the character in the viewport;
  Record / Stop Recording bakes what came in.
- **Cleanup**: smooth, rotation continuity (Euler filter / quaternion signs), reduce keys, trim.

License: the add-on folder (`blender/kinect_mocap/`) is **GPL-3.0-or-later** (Blender extensions must be GPL), see
its `LICENSE`; the rest of the repository stays Apache-2.0 / GPL-2.0.

## Install

Build the extension zip (headless, nothing is installed):

    blender --command extension build --source-dir blender/kinect_mocap --output-dir build/blender

Then in Blender: *Edit > Preferences > Get Extensions*, the menu at the top right, *Install from Disk...*, pick
`build/blender/kinect_mocap-0.1.0.zip`. (Or from a shell:
`blender --command extension install-file -r user_default -e build/blender/kinect_mocap-0.1.0.zip`.)

The add-on needs `kinect_mocap` to import recordings (not for importing a `.json`, nor for live mode). It looks, in
order, at the path in the add-on's preferences, `PATH`, a libfreenect2 build (`build/bin/kinect_mocap` of this
checkout, or `~/libfreenect2`, `~/*/libfreenect2`, `~/*/*/libfreenect2`), and Stipple's `build/deps/bin` (same
places). The preferences show what was found. `kinect_mocap` is built with the body tracking (`freenect2_body`) and
the pose network; it runs the depth pipeline on CUDA when available (about 90 recorded frames per second on an
RTX 3060).

## Recording a good take

- Stand **2-4 m** from the Kinect with your whole body in view, some floor around your feet.
- **Move at the start** (the tracker reports a person once they move) and hold a **T-pose** for a moment (arms out:
  the bone lengths are measured from the take, a T-pose gives clean ones).
- Face the sensor (within about 60 degrees); limbs behind the body are guessed. Fingers are rough beyond 1.5 m.
- Seated at a desk works for head, torso and arms; the legs stay at rest.

More in [doc/mocap.md](../doc/mocap.md).

## Import a session

*File > Import > Kinect session (.lf2r)*, or the sidebar of the 3D view (N), tab **Kinect**, *Import Session*:
pick a `Raw_*` folder, a `.lf2r`, or a rig `.json` written by `kinect_mocap --json`.

| Option | |
|---|---|
| From / To | depth frames of the recording (0-based; To -1 = the end). Tracking starts 3 s earlier by itself |
| Fingers | key the finger bones (off: they stay straight) |
| Smooth | whole-take smoothing and foot locking (off: `--no-smooth`, raw per frame) |
| Person | `auto` (the person tracked longest) or a tracking ID (`kinect_mocap` lists them when it is wrong) |
| Audio | the session's `audio.wav` into the sequencer |

The import writes `mocap.json` next to the recording (the take as rig JSON; import it again later without running
`kinect_mocap`). In the GUI `kinect_mocap` runs in the background; the panel shows its progress (Cancel stops it).
Result: an armature *Kinect &lt;session&gt;* (Unity HumanBodyBones bone names: Hips, Spine, ..., LeftUpperArm, ...),
its action, one key per frame from frame 1; the person faces -Y (Blender's front view) with their left at +X, the
floor at z = 0, standing where they were relative to the Kinect.

**Audio sync**: `audio.wav` (Kinect microphones, 4 channels, 16 kHz) starts with the recording. `kinect_mocap`
prints when its output frame 0 was in the recording; the sound strip is placed so that frame 1 is that moment
(whole frames by the strip's start, the rest by its *Sound Offset*).

## Retarget onto your character

In the **Retarget** panel:

1. *Source*: the Kinect armature (set by the import). *Target*: your character's armature.
2. Pick a preset and click the tick: the mapping list fills (Kinect bone -> your bone; edit any row, empty =
   not driven). *Auto-detect* chooses from the bone names. Save your own with the disk icon (stored as JSON in the
   extension's user folder, listed in the preset menu).
3. *In Place* (no horizontal travel), *Fingers*, then **Retarget and Bake**.

| Preset | Bones driven |
|---|---|
| Rigify (generated) | FK controls: `torso` (rotation and position), `spine_fk.001-.003`, `neck`, `head`, `shoulder.L/R`, `upper_arm_fk`, `forearm_fk`, `hand_fk`, `thigh_fk`, `shin_fk`, `foot_fk`, `toe_fk`, fingers `thumb.01-03`, `f_index.01-03` ... `f_pinky`. The arm and leg IK/FK switches are set to FK |
| Rigify metarig | `spine` ... `spine.006`, `shoulder`, `upper_arm`, `forearm`, `hand`, `thigh`, `shin`, `foot`, `toe`, fingers |
| Rigify DEF bones | the `DEF-` bones of a Rigify rig without its controls (e.g. an exported game rig) |
| Mixamo | `mixamorig:` (any prefix, e.g. `mixamorig1:`) Hips, Spine, Spine1, Spine2, Neck, Head, Shoulder, Arm, ForeArm, Hand, UpLeg, Leg, Foot, ToeBase, HandThumb1-3 ... HandPinky1-3 |
| VRM | the VRM add-on's humanoid assignment (VRM 0.x or 1.0) when that add-on is installed, else name matching |
| Name matching | left/right in any common form (`Left`, `.L`, `_l`, `L_`, ` R `...), prefixes `DEF-`, `ORG-`, `J_Bip_`, `CC_Base_`, `Bip01`, `mixamorig:`; upper arm/arm, forearm/lower arm, thigh/up leg, shin/calf/leg, toe/toe base, spine chain in order, fingers numbered or Proximal/Intermediate/Distal (VRoid, Unreal, Character Creator, MakeHuman ...) |
| Kinect | the same names (another Kinect armature, a BVH from `kinect_mocap` with generic names) |

How it works: each mapped bone gets the source bone's rotation *relative to its rest pose, in world space*, on top
of your bone's rest pose, after the two rest poses are lined up bone by bone (your bone is turned onto the Kinect
bone's rest direction; for the hands also the knuckle line). So T-pose vs A-pose, bone rolls and bone axis
conventions do not matter, and rigs facing another way are turned. The hips move relative to where the take
starts, scaled by your character's leg length over the person's. The bones are driven through temporary constraints
and baked with visual keying, so rigs whose controls hang under constrained helper bones (Rigify) come out right.
The result is a new action *&lt;target&gt; &lt;- &lt;take&gt;* (fake user, ready for the NLA); the Kinect armature
and its action are untouched.

## Live with Stipple

1. In Blender, **Live (VMC)** panel: host `0.0.0.0` (or `127.0.0.1`), port 39539, set the Retarget *Target* and
   its mapping (or leave the mapping empty: auto-detect), **Start Live**.
2. Run Stipple with the VMC output on: `stipple --vmc 127.0.0.1:39539` (or Body output > VMC in its panel; for
   another machine, Blender's address).
3. A *Kinect Live* armature appears with the first frame (the person's bone lengths as Stipple measured them), and
   the target follows in the viewport. The panel shows the frame rate, the latency (how old the newest frame is when
   applied) and "calibrating" while Stipple still measures the bone lengths (the first 3 s; start after it).
4. **Record**, perform, **Stop Recording**: the frames are keyed on the Kinect Live armature at the scene's frame
   rate from frame 1 and baked onto the target (a new action each time); live posing goes on.

Any VMC sender works (Unity HumanBodyBones local rotations; positions converted back from Unity's left-handed
space). Live mode receives on UDP; anyone who can reach the port can drive the armature while it runs.

## Cleanup

**Cleanup** panel, on the active armature's action, the selected pose bones (all when none are selected):
*Smooth* (Gaussian, sigma in frames; quaternion signs fixed first), *Rotation Continuity*, *Reduce Keys* (removes
keys that linear interpolation reproduces within a tolerance), *Trim to Scene Range* (all bones; the preview range
when it is on).

## Tests

`tests/blender_kinect_mocap.py` (ctest `blender_kinect_mocap`, skipped without Blender) builds the zip, installs it
into scratch Blender user directories and runs headless (`blender -b --factory-startup`, never your own settings):
a synthetic take imported and retargeted onto a Rigify metarig, a generated Rigify rig, a Mixamo-named rig
(centimetres, rotated object, odd rolls) and an A-pose rig with VRoid names, every mapped bone direction and the hand
twist compared with the source; VMC over UDP; the cleanup operators. With a real recording and contact sheets:

    python3 tests/blender_kinect_mocap.py --session ~/Videos/Stipple/Raw_... --frames 298 --render sheets/

## Limitations

- Retargeting matches bone *directions* and the hands' twist; the twist of other bones comes from the rest roll
  relation found by lining the bones up (a rig whose arms rest palms forward, not down, gets forearms twisted by
  that difference). Bone lengths are the target's (no IK: hands do not reach exactly where the person's did, feet can
  slide when the proportions differ much).
- The VRM add-on's mapping is read through its Python properties (`vrm_addon_extension`); not tested here with that
  add-on installed (name matching covers VRoid's `J_Bip_` names).
- Live mode ignores the VMC root's rotation (Stipple keeps the root at the origin), and the latency shown is the
  time in Blender, not from the camera.
- The sub-frame audio offset could not be checked by ear here (whole frames were).
- The rest of the Kinect's limits apply: see [doc/mocap.md](../doc/mocap.md).
