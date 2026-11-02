# Motion capture (body_rig.h, kinect_mocap)

Turns the body tracker (`BodyTracker` + `PoseJointEstimator`, see [body_tracking.md](body_tracking.md)) into a
motion-capture tool: a humanoid skeleton's bone rotations, for animating 3D characters.

- `include/libfreenect2/body_rig.h` (library `freenect2_body`): `RigSolver` turns a `Body` into the local rotations of
  a T-pose humanoid and the position of its hips, live (frame by frame, low latency) or for a whole take (smoothing
  with past and future frames, foot locking). `writeBvh()`, `writeRigJson()`.
- `kinect_mocap`: a recording (or the live Kinect, or a folder of frames) -> BVH and/or rig JSON.
- `tools/mocap/`: checking a take in Blender (headless), synthetic takes with ground truth, evaluation scripts.
- `blender/kinect_mocap/`: a Blender extension that imports recordings (with their audio), retargets onto Rigify,
  Mixamo, VRM or any humanoid, receives live VMC and cleans up curves. See [blender/README.md](../blender/README.md).

## Recording a good take

- **Stand 2-4 m from the Kinect, the whole body in view**, head to feet, with some floor around the feet. Nearer than
  about 1.8 m the feet leave the image; beyond 4.5 m there is no depth (the start of a walk from 4.3 m was unusable
  in the synthetic test).
- **Let the floor be seen.** The Kinect at 0.8-1.2 m height, tilted slightly down. The floor plane gives "up" and
  y = 0 (the character stands on the floor). Without a floor the person's mean spine direction is taken as up and the
  floor is put under the lowest ankles (or under standing hips when the legs are hidden).
- **Move at the start.** The tracker reports a person once they move; someone standing perfectly still for the first
  3 s is learned as background.
- **A T-pose (or any pose with arms and legs clearly in view) at the start** gives good bone lengths (medians of
  well-seen measurements over the take; live: over the first 3 s, then fixed).
- Face the sensor within about +-60 degrees; turned further, the far arm and leg are hidden and guessed.
- Tight clothes beat a long coat or a skirt (the network has to see the knees). Lighting does not matter (IR).
- Fingers: only near the sensor (hands are 10-20 pixels at 2-3 m); `--fingers` is off by default for the BVH.
- **Seated at a desk** (the usual setup here): the legs are hidden, so they hold the rest pose (straight, standing)
  and the hips are placed from the shoulders through the spine; there is no floor in view, so the character stands
  on an estimated floor. Head, torso and arms are captured; the arm turned away from the sensor (behind the body)
  is uncertain and can pop. For full-body takes, stand up and step back.

Recordings are made with Stipple (`Raw_*/session.lf2r`, with `audio.wav`) or `kinect_record`.

## kinect_mocap

    kinect_mocap <session.lf2r | -live | frames/> <out.bvh | out.json> [--names generic|mixamo] [--fingers]
                 [--from N] [--to M] [--person auto|ID] [--no-smooth] [--causal] [--json file] [--seconds S]
                 [--ir dir [every]]

- Runs the tracker and the pose network over every depth frame of the recording (`RecordingReader`, frame exact,
  CUDA RTC depth pipeline). `--from/--to` are depth frame numbers (0-based, inclusive); tracking starts 90 frames
  earlier so the person is already confirmed at N. stderr says when output frame 0 is in the recording (for syncing
  with `audio.wav`).
- Output: 30 fps on the device's depth clock; frames the recording dropped are interpolated, frames without the
  person hold the nearest pose (`valid: false` in the JSON).
- `--person auto`: the person tracked longest, followed to the nearest body if their track is lost and found again;
  or a tracking ID (the list is printed when it is wrong).
- Default: whole-take solve (`RigSolver::solveTake`). `--no-smooth`: no smoothing. `--causal`: the live solver frame
  by frame (what an app streaming to an avatar gets). `--json`: also the rig JSON. `-live`: the Kinect until Ctrl-C
  or `--seconds`. `--ir`: true-view IR images of every n-th output frame (for comparing).
- `frames/`: a folder of raw frames instead of a recording: `params.txt` ("fx fy cx cy" of an undistorted 512x424
  depth camera) and `NNNNNNN_depth.f32` (mm) + `NNNNNNN_ir.f32`, float32, raw (mirrored) orientation.

Speed (RTX 3060, RTMW-m FP32): about 90 frames/s of recording.

## Conventions

- **Rig space**: right-handed, metres, +Y up (the floor's normal), floor at y = 0, origin on the floor below the
  sensor, +Z horizontal towards the sensor. A person facing the sensor faces +Z, and **the character's left is the
  person's left** (+X). The Kinect's camera space is not mirrored (only its images are) and the network's left and
  right are anatomical, so the mapping is a rotation of 180 degrees about +Y plus the floor's tilt and height
  (`rigFromCamera()`); `RigPose::sensor` / `sensorRotation` give the Kinect's pose in rig space.
- **Rest pose**: T-pose facing +Z, every rest rotation the identity (BVH and VRM "normalized" convention): spine and
  neck up, arms along +-X palms down, fingers along the arms, thumbs 45 degrees forward, legs down, feet flat and
  forward. Bone lengths are the person's (medians over the take, left and right averaged).
- **Rotations**: local quaternions (x, y, z, w), relative to the parent (global = parent global * local).
- **To Unity** (left-handed, +X right, +Z forward): position (-x, y, z), rotation (x, -y, -z, w). The bone names
  (`rigBoneName`) are Unity's `HumanBodyBones` names, which the VMC protocol and VRM use.

## The solver

| Bones | From |
|---|---|
| Hips | spine direction (SpineBase -> SpineShoulder) and the hip line; hidden hips lean on the shoulder line |
| Spine, Chest, UpperChest | a third each of the turn between the hip frame and the chest frame (shoulder line) |
| Neck, Head | the head's rotation from the face keypoints (nose, eyes, ears) by a weak-perspective fit of a face model to their *image* positions (their depths are too rough), half to the neck; else the Neck -> Head line |
| Shoulders (clavicles) | swing from the chest to the shoulder joint, at most 30 degrees |
| Upper arms, thighs | along the bone, twisted by the bend plane of the elbow / knee; a nearly straight limb keeps last frame's twist (the knee: also where the toes point) |
| Forearms, shins | hinges, 0-150 / 0-155 degrees (never hyperextended), up to 15 / 10 degrees out of plane; forearm twist (pronation) from the hand (index - little knuckle) |
| Hands | wrist -> middle knuckle and the knuckle line; swing at most 85, twist 25 degrees |
| Feet | heel -> toes and big toe - small toe (`Body::bodyKeypoints`), else ankle -> foot; swing 60, twist 40 degrees |
| Toes | rest (no ball-of-foot keypoint) |
| Fingers | knuckles and the thumb swing (90 / 80 degrees); finger middle and end joints are hinges (-10..110 / 90 degrees) |

Bones whose joints are not seen fade back to the rest pose (legs under a desk), the forearm twist and fingers fade
with the hand's confidence. The hips are placed from SpineBase and from SpineShoulder through the spine, by their
confidence.

**Whole take** (`solveTake`, `kinect_mocap` default): joints and keypoints smoothed with past and future frames
(confidence-weighted, robust local quadratic fit, +-5 frames: a Savitzky-Golay filter that skips unsure frames and
jumps); bone lengths = medians over the take; solve; rotations smoothed (confidence-weighted Gaussian window, robust
to single-frame flips); floor; **foot contacts** (sole within 8 cm of the floor and the ankle slower than 0.5 m/s, or
much slower than the other foot; short gaps closed) **locked** at the median position of each contact with two-bone
leg IK, eased in and out over 3 frames.

**Live** (`RigSolver::solve`): the same solve per frame with last frame's twist for continuity, a One-Euro filter on
rotations (slerp; unsure bones smoothed more; at most 12 rad/s per bone, so a flipped measurement is taken in over
several frames) and on the hips, and causal foot locking. Use either `PoseJointEstimator`'s filter or the rig filter,
not both (double lag): `kinect_mocap --causal` runs the estimator unfiltered.

## Output formats

**BVH**: the rest pose (T-pose, the person's lengths, centimetres) as the hierarchy; the root (Hips) has
`Xposition Yposition Zposition Zrotation Xrotation Yrotation`, the other joints `Zrotation Xrotation Yrotation`
(degrees, Euler angles kept continuous); Y up, the character faces +Z; 30 fps. Generic names (`Hips`, `Spine`,
`Chest`, `UpperChest`, `Neck`, `Head`, `LeftShoulder`, `LeftUpperArm`, `LeftLowerArm`, `LeftHand`, `LeftUpperLeg`,
`LeftLowerLeg`, `LeftFoot`, `LeftToes`, fingers `LeftThumbProximal` ... `LeftLittleDistal`) or, with
`--names mixamo`, Mixamo's (`mixamorig:Hips`, `Spine`, `Spine1`, `Spine2`, `Neck`, `Head`, `LeftShoulder`, `LeftArm`,
`LeftForeArm`, `LeftHand`, `LeftUpLeg`, `LeftLeg`, `LeftFoot`, `LeftToeBase`, `LeftHandThumb1` ... `LeftHandPinky3`).

**Rig JSON** (`--json`, `writeRigJson`):

    { "format": "libfreenect2 rig 1", "fps": 30, "space": ..., "rotations": ...,
      "bones": [52 names], "parents": [52 indices, -1 for Hips],
      "rest": {"offsets": [52 x [x, y, z]], "tails": [52 x [x, y, z]]},   // metres, bone head from the parent's head
      "sensor": {"position": [x, y, z], "rotation": [x, y, z, w]},       // the Kinect in rig space
      "frames": [{"valid": true, "hips": [x, y, z], "contact": [left, right],
                  "rot": [52 x [x, y, z, w]], "conf": [52 x 0..1]}, ...] }

## Importing

- **Blender**: the **Kinect Mocap extension** ([blender/README.md](../blender/README.md)) imports a Stipple session or
  `.lf2r` directly (runs `kinect_mocap`, audio in sync) and retargets it onto your character, also live over VMC.
  Without it: File > Import > Motion Capture (.bvh), Scale 0.01 (the file is in centimetres), Forward -Z, Up Y,
  "Scale FPS" off (30 fps). The armature is the person in a T-pose. To drive a character, retarget (e.g. Rokoko's free
  retargeting add-on, Auto-Rig Pro, or bone constraints); with `--names mixamo` the names already match a Mixamo rig.
  `tools/mocap/blender_check.py` does such an import headless and renders a mannequin.
- **Unity**: Unity does not import BVH; import it in Blender and export FBX (Armature only, "Add Leaf Bones" off,
  Apply Transform), then set the FBX's Rig to Humanoid; the T-pose rest makes the avatar definition straightforward,
  and the clip then retargets onto any humanoid. For live avatars use VMC with the `RigSolver` rotations (see
  Conventions for the axis change).
- **Unreal**: the same FBX; import as a skeletal mesh + animation, then an IK Rig for it and the target character and
  an IK Retargeter (both in T-pose, so no retarget pose is needed for the source).
- **Mixamo characters**: `--names mixamo` gives the Mixamo bone names and a T-pose like Mixamo's (arms horizontal,
  palms down). Import the Mixamo character (FBX) and the BVH into Blender, scale them alike, then constrain each
  `mixamorig:` bone to the BVH bone of the same name (Copy Rotation, world space works because both rest in a T-pose
  facing the same way) plus Copy Location on the hips; bake. Finger bones need `--fingers`.

## Live use (an app, e.g. VMC avatar output)

```cpp
#include <libfreenect2/body_rig.h>
RigSolver solver;                                   // one per person; a new trackingId resets it
RigPose pose;
// per depth frame, after tracker.process(depth, bodies, ...):
if (solver.solve(bodies.bodies[slot], bodies.floorClipPlane, dt, pose))
  for (int b = 0; b < RIG_BONE_COUNT; ++b)
    sendBone(rigBoneName(b), pose.rotation[b]);    // + pose.hips for the root position
```

`RigSolver::skeleton()` has the rest offsets (final once `calibrated`); `rigForwardKinematics()` and
`rigJointPositions()` give positions. `RigPose::confidence` tells how well each bone was seen.

## Verification

All numbers from this branch; scripts in `tools/mocap/`.

**Solver alone, synthetic ground truth** (`body/synth` seed 1, samples 1000-1999: 1618 MakeHuman people in CMU
poses, exact 25 joints, body and hand keypoints; `synth_to_txt.py`, `body_rig_test synth`). Each person solved,
forward kinematics of the solved rig compared with the input joints (hips aligned): 25 joints mean 6.4 mm (median
0.9, p95 30); limb joints mean 4.1 mm (p95 16); hand keypoints from the wrist 0.5 mm (p95 3.8). Bone directions:
upper arms and thighs exact, forearms 0.2 and shins 0.1 degrees mean (the hinge limits); forearm twist (hand across
axis) 0.2 degrees, feet 0.6, head 5.8 degrees (one face model for all heads). The largest residuals are SpineMid
(49 mm: the solver's spine is straight; the tracker interpolates SpineMid anyway) and Head (21 mm).

**Whole pipeline, synthetic walk** (`synth_sequence.py`: CMU clip 02_01, walking from 4 m to 1.8 m diagonally towards
a Kinect 0.9 m high, rendered with the sensor model; through `kinect_mocap frames/`; `eval_take.py`):

| | joints mean / median / p95 | planted feet: solved ankle speed | contacts found (correct) |
|---|---|---|---|
| whole take (default) | 37 / 29 / 83 mm | 0.32-0.35 m/s (truth 0) | 55 of 89 frames (51) |
| `--no-smooth` | 42 / 27 / 148 mm | 0.5-0.6 m/s | 64 (60) |
| `--causal` (live) | 51 / 39 / 145 mm | 1-3 m/s | 21 (21) |

Per joint (whole take, median): head 20, neck 22, hips 29, elbows 17-20, wrists 30, knees 24-53, ankles 50-64 mm
(the far leg is hidden behind the near one on a diagonal walk). Frame-to-frame turn of a body bone, p99: 13 degrees
(whole take), 23 (live, at its rate limit), 118 (`--no-smooth`: raw flips, for debugging only).

**Real data, seated at the desk** (`kinect-recordings/desk1.lf2r`, 240 frames): renders from the Kinect's viewpoint
laid over the IR image match head, torso and the right arm on the mouse; the left arm (turned away, behind the body)
is uncertain. Body-bone turns p99 5.5 degrees/frame. Live capture (`-live`) was run as well; nobody was at the desk.

**Blender** (`blender -b --factory-startup`, `blender_check.py` + `sheet.py`): mannequin from the Kinect over the IR
image, front and side views; checked by eye that elbows and knees bend the right way, left is left, and nothing flips
on the sampled frames. ctest `body_rig`: random poses round trip (exact), joint limits, live = whole take, foot
lock on a standing person (no drift), BVH parse-back (hierarchy, offsets, every channel).

Reproduce:

    blender -b --factory-startup --python tools/mocap/synth_sequence.py -- --out walk --clip 02_01 --distance 2.7
    python3 tools/mocap/synth_to_txt.py walk walk_gt.txt --from 0 --to 100 --frames walk_frames
    kinect_mocap walk_frames/ walk.bvh --json walk.json --ir walk_ir 8
    python3 tools/mocap/eval_take.py walk.json walk_gt.txt; python3 tools/mocap/jumps.py walk.json
    blender -b --factory-startup --python tools/mocap/blender_check.py -- walk.bvh render --every 8 --json walk.json
    python3 tools/mocap/sheet.py render walk_ir sheet.png

## Limitations

- Depth noise at 2-4 m makes the legs the least accurate part (ankles 5-6 cm); feet are planted and locked in about
  60 % of the truly planted frames; between contacts they can still slide a little. Live (causal) foot locking is
  much weaker than the whole-take one.
- One face model for all heads (head orientation about 6 degrees off on exact data); the spine is straight between
  the hip and shoulder frames (the tracker has no spine points between them); toes are never bent.
- The forearm twist follows the hand keypoints: when a hand is small, occluded or its keypoints flip, the palm turns
  quickly (one 45 degree step per frame seen in the walk). Unseen bones fade to rest.
- No retargeting to other proportions in the library: the BVH is the person's own skeleton (use the DCC's
  retargeting, or the Blender extension's).
- Fingers are rough beyond about 1.5 m.
