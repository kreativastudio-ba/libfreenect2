# Body tracking (freenect2_body)

Skeleton tracking on the Kinect v2 depth stream, in the spirit of the Kinect for Windows SDK v2 body source: up to
six bodies, 25 joints, a body index image and the floor plane. Library `freenect2_body` (CMake option `BUILD_BODY`,
on by default), header `include/libfreenect2/body.h`. It depends only on `freenect2` and the C++ standard library.

Status: the body index (person segmentation), floor plane, body slots and tracking IDs work. Joints come from
`PoseJointEstimator` (`include/libfreenect2/body_pose.h`, see [Joint estimator](#joint-estimator-posejointestimator));
without it, placeholders (Head and SpineBase only, `Inferred`).

## How Microsoft does it

Kinect body tracking (Shotton et al., *Real-Time Human Pose Recognition in Parts from Single Depth Images*, CVPR 2011)
works on depth alone:

1. **Segmentation.** The person is separated from the background, giving the "player index" / body index image.
2. **Per-pixel body-part classification.** A randomized decision forest (3 trees, depth 20) labels every body pixel
   with one of 31 body parts. Each split compares the depth at two offsets from the pixel, scaled by 1/depth so the
   features are depth invariant. The forest is trained on about a million synthetic depth images: motion capture poses
   retargeted onto varied body models, rendered with the sensor's geometry.
3. **Joint proposals.** Mean shift over the 3-D points of each part, weighted by the part probability, gives a
   confidence-weighted position per joint, pushed back by a learned offset from the surface to the joint's inside.
4. **Kinect v2 additions** (SDK 2.0): offset regression (pixels vote for joint positions directly), a skeleton fit
   that enforces bone lengths and plausible poses, temporal filtering, 25 joints (adds hand tip, thumb, neck and spine
   shoulder), hand states (open / closed / lasso) and lean.

## Plan

| Phase | What | Status |
|---|---|---|
| 1 | API, module, body index (segmentation), floor plane, slots and IDs, viewer, tests | done |
| 2 | Joint estimator: a whole-body 2-D pose model (RTMW, 133 keypoints) on the IR image (and colour when it is bright), lifted to 3-D with the depth, instead of the decision forest. `PoseJointEstimator`. | done |
| 2b | Synthetic data (Blender): depth + body index + joints + part labels with the Kinect geometry, for evaluation and fine-tuning (and a forest, if we ever want the depth-only route) | in progress (other agent) |
| 3 | Skeleton fitting (bone lengths per tracked body), temporal filtering (per joint, by state), joint orientations; in `PoseJointEstimator`. Joint limits and lean are not done. | done, except lean and limits |
| 4 | Hand states from the hand keypoints (21 per hand) | done (from the keypoints only) |
| 5 | CUDA (runtime compiled, NVRTC like `src/cuda_rtc_depth_packet_processor.cpp`) for the per-pixel stages if the CPU cost matters | optional |

## API

```cpp
#include <libfreenect2/body.h>

BodyTracker tracker(dev->getIrCameraParams(), dev->getColorCameraParams());
Frame bodyIndex(512, 424, 1);
BodyFrame bodies;
// for every depth frame, in order (segmentation and IDs are temporal):
tracker.process(depth, bodies, &bodyIndex, ir /* optional */, color /* optional */);
for (int i = 0; i < BODY_COUNT; ++i)
  if (bodies.bodies[i].isTracked)
  {
    const Joint &head = bodies.bodies[i].joints[JointType_Head];
    // head.position (camera space, m), head.depthPosition, head.colorPosition, head.state
  }
```

- `JointType` (the SDK's 25 joints in the SDK's order), `TrackingState` (NotTracked / Inferred / Tracked),
  `HandState`, `TrackingConfidence`, `FrameEdge`.
- `Joint`: camera-space position (m), depth-pixel and colour-pixel position, state, confidence.
  `JointOrientation`: absolute quaternion as in the SDK (see step 8 of the joint estimator), identity without it.
- `Body`: `trackingId` (unique, never reused), `isTracked`, joints, orientations, hand states and confidences, lean,
  clipped edges; the body's segmentation (`boxLeft..boxBottom` in depth pixels, `pixelCount`, `centroid`, `height`
  above the floor); extended keypoints `handLeftKeypoints`, `handRightKeypoints` (21 each when present) and
  `faceKeypoints`, and `bodyKeypoints` (COCO-WholeBody 0..22: nose, eyes, ears, the body keypoints, big and small toes,
  heels; with their own depth, not fitted).
- `BodyFrame`: `bodies[6]` (slot i = body index value i), `floorClipPlane` (a, b, c, w: unit up normal and the
  sensor's height in m; all zero while no floor is known), depth timestamp and sequence.
- Body index: 512x424, 1 byte per pixel, `BODY_INDEX_NONE` (255) or the slot 0..5, aligned with the depth and IR
  images (the raw sensor grid, like the SDK).
- `BodyTracker::depthToCamera`, `cameraToDepth`, `cameraToColor` map between the spaces. Camera space: +Z forward,
  +Y up, +X towards the right of the depth image (the images are mirrored, so this is the sensor's left, as in the SDK).
- `BodyTracker::Config`: `minDepth` 0.5 m, `maxDepth` 4.5 m (the SDK's range), `backgroundModel` on.
- `BodyJointEstimator`: `estimate(const BodyEstimatorInput &, BodyFrame &)`, set with `setJointEstimator()`. The input
  has the depth, IR and colour frames, the undistorted depth (pinhole grid, from `Registration::undistortDepth`), the
  `Registration`, the camera-space point cloud (depth grid), the body index and the tracker for mapping. The bodies are
  already segmented (ID, box, centroid, height); the estimator writes joint positions, confidences and states, and may
  fill the extended keypoints and hand states. The tracker then fills the depth and colour positions.

## Segmentation (phase 1)

Per depth frame, all on the CPU, in the raw depth grid:

1. **Point cloud.** Each depth pixel's ray is undistorted once (inverse of the IR camera's Brown model, the same model
   `Registration` uses), so a frame costs one multiply per coordinate. Depth outside 0.5-4.5 m is invalid.
2. **Floor.** RANSAC over every 4th pixel for planes facing the camera from below (tilt up to 40 degrees, camera
   0.2-3 m above). A candidate needs 3 % of the samples within 3 cm, fewer than 2 % of all points more than 10 cm below
   it, and at least half of the points within 15 cm of it on it; this rejects planes that slice through a chest, a wall
   or a corner, which happened on real data. Among candidates, a level at least 30 cm lower wins (floor beside a
   table); otherwise more inliers win. Three least-squares refits, and the found inliers must span more than 1 m. While
   a floor is known it is refit every frame on the pixels near it and smoothed (10 % per frame); RANSAC runs again every
   30 frames (every 10 while there is none) and takes a lower plane if it finds one. A floor that is not seen for 90
   frames is dropped. The floor gives `floorClipPlane`, removes floor pixels (3 cm + 1 % of the depth) and defines
   "up" and body heights. Without a floor, the camera's up axis is used.
3. **Background model** (default on). Per pixel, the farthest depth seen while the pixel was outside reported bodies
   for 3 s (people only ever occlude the background, so the farthest surface is it; this also absorbs the flying
   pixels between a body and the wall). What a body uncovers by moving away (now 30 cm+ behind where the body was) is
   learned after 2 frames, so a moving person leaves no ghost. Something put down and left for 10 s becomes
   background. Pixels within 4 cm + 1 % of the background are dropped. This is what removes walls and furniture that
   touch a person (a person leaning on a wall, feet on a rug), which depth discontinuities cannot separate.
   *Why on by default:* without it, anything depth-continuous with a person (wall, chair, sofa) is part of their blob
   and inflates or rejects it. Reported bodies are never learned, so a tracked person who stands still stays tracked.
   The cost is the risk below (a person perfectly still from start-up), which is rare; it can be turned off with
   `Config::backgroundModel = false` and reset with `reset()`.
4. **Segments.** Connected components of the remaining pixels, 4-neighbours joined when their depth differs by less
   than 2 cm + 3 % of the depth. Segments smaller than 0.06 m^2 (a hand or a head cut off by a depth jump, hair) join a
   neighbouring segment across a jump of up to 30 cm. Segments under 0.01 m^2 are noise.
5. **Association.** Each track takes the segment with the largest overlap with its pixels of the previous frame,
   counting only pixels whose depth did not jump (so the wall a person uncovers is not theirs). A segment taken by two or
   more tracks (people who touch) is split between them by nearest predicted ground position. Further segments mostly
   covered by one track (a body cut by an occluder) join it. Tracks without overlap take the nearest new person-like
   segment within 0.5-1 m on the ground (fast motion, re-acquisition).
6. **Person-like test** for new segments: area 0.05-2.5 m^2, height extent 0.35-2.4 m, width 0.12-2.4 m, height at
   least 0.35 x width, not flat (thickness above 1.2 cm: doors, screens, cupboard fronts are flat), not ragged (60 % of
   pixels interior: flying pixels, edges of surfaces), top 0.6-2.5 m above the floor, and standing on the floor (lowest
   point under 0.5 m) or cut off at the bottom by something nearer or by the image edge (a person behind a desk).
   Without a floor: cut off at the bottom or taller than 1 m. Tracked bodies only need area 0.02-3 m^2, so a partly
   hidden person is kept. A new segment wider than 0.55 m with two head-like height peaks (at least 16 cm wide, 22 cm or
   more apart, shoulders 15 cm or more below both) is split at the lowest point between them: people standing together
   from the start.
7. **Tracks, slots, IDs.** A track is reported after 3 frames, two of them with motion (at least 20 interior pixels
   that moved by more than 1.5 cm + 1 % of the depth from a running average). Furniture never moves, so a chair that
   passes the shape test is never reported and soon becomes background. A reported track gets the lowest free slot and
   a new ID. It keeps both for 45 frames (1.5 s) without being seen, so a person who is briefly hidden comes back with
   the same ID and slot.
8. **Body index.** Pixels of reported bodies, held through up to 2 frames of dropout (same depth, still foreground),
   isolated pixels removed, pinholes filled.

## Results

Real recordings with the Kinect on the desk looking slightly up at the user sitting at it (no floor in view; arms and
the desk closer than 0.5 m; three recordings of 8-12 s and three live runs): the user is one body from frame 2-7 on
(as soon as they move), slot 0, ID 1, for the whole session; no other body, also after the background is learned; no
floor reported. Problems found this way and fixed: RANSAC took a plane through the user's chest (and once a line on the
wall) as the floor and cut the body in half; the wall a moving head uncovered became a second body; the top corner of
the office chair behind the user passed as a second head and split them in two. The chair back itself stays part of
the user's body index (see limitations).

Synthetic test (ray-cast room: floor, wall, a chair, two cylinder-and-sphere people, camera 1.2 m high and tilted down
10 degrees): floor within 3 cm and 0.6 degrees, two bodies with stable IDs and slots while they walk together, stand
touching for a second and part, the same ID after one is gone for 20 frames, the chair never tracked, and two people
standing together from the start split by their heads.

Timing: 5-6 ms per frame on one core (desktop CPU, Release) measured with `body_viewer` over the recordings on an idle
machine, 8-11 ms while other jobs loaded all cores. Roughly: segmentation 40 %, output and body index 25 %,
association 15 %, point cloud 15 %, background 5 %; the floor RANSAC runs every 10-30 frames.

## Tools and tests

- `body_viewer [-replay <file>] [-frames n] [-noviewer] [-dump <prefix>] [-every n] [-nobackground] [-pose]`: body
  index coloured per slot over the depth image (floor tinted blue, joints as crosses, bones and hand keypoints with
  `-pose`), live or from a recording (every frame, in order). `-pose` uses `PoseJointEstimator` on the IR image.
  `-dump` writes PPM images. Prints the bodies and the time per frame.
- `kinect_skeleton <recording> <skeleton.json> [-source ir|color|fused|auto] [-unmirror] [-hands] [-face] [-nofilter]
  [-overlay <dir> [every]]`: tracks a recording frame by frame and writes `skeleton.json` in the Windows recorder's
  format (kinect-resolve `KinectRecorder.cs`, `WriteSkeleton`): 25 joints `[x, y, z, px, py, tracking]` with colour
  pixels, hand states; `-hands` / `-face` add `handLeft21`, `handRight21`, `face68`. `-overlay` writes PPMs of the IR
  image (true view) with the skeletons. Prints timings.
- `kinect_mocap <recording | -live | frames/> <out.bvh | out.json> [...]`: motion capture for animating characters:
  the tracker and `PoseJointEstimator` over a recording, then `RigSolver` (`include/libfreenect2/body_rig.h`) solves
  a humanoid rig and writes BVH (generic or Mixamo bone names) and/or rig JSON. See [mocap.md](mocap.md).
- Record test sessions with `kinect_record <file> [seconds] [depth packets] [colour packets]`; recordings are about
  3 MB per depth frame, so keep them out of git.
- `ctest`: `body_synthetic` (the scene above, run twice: results must be identical) and `body_replay` (the tracker
  over `tests/data/kinect.lf2r.tar.xz`, twice, deterministic, no crash). `BODY_TEST_DUMP=<prefix> body_test synthetic`
  writes images of the synthetic run.

## Joint estimator (PoseJointEstimator)

```cpp
#include <libfreenect2/body_pose.h>
PoseJointEstimator pose;                // loads ONNX Runtime and the model; pose.ready(), pose.status()
tracker.setJointEstimator(&pose);
tracker.process(depth, bodies, &bodyIndex, ir, color /* only for Source_Color / Fused / Auto */);
```

Per frame, for every tracked body:

1. **Crop.** The body's box (grown to last frame's keypoints, for an arm the segmentation missed) padded 1.25x to the
   network's 3:4 aspect. The crop is taken from the **true (un-mirrored) view**: the model was trained on photos, and
   only then are its left and right the person's anatomical left and right.
2. **IR tone mapping.** `log(1 + IR)`, stretched between the 1st and 99.5th percentile of this body's pixels, grey
   copied to three channels. Near and far people (IR falls with distance squared) both look like an evenly lit
   photo. Colour crops (optional) are sampled from the 1920x1080 image through an affine map from depth pixels fitted
   to this body's pixels with the registration; keypoints are then moved to the depth pixel whose colour pixel the
   network saw (parallax).
3. **Network.** RTMW (MMPose) whole-body, 256x192, 133 COCO-WholeBody keypoints, all crops in one batch on the GPU.
   SimCC decoding with sub-bin refinement; confidence = the smaller of the two peaks.
4. **3-D.** Median depth of the body's own pixels around each keypoint (7x7, 3x3 for hands and face); a keypoint
   mostly off the body index (a hand the segmentation missed) takes the median of whatever is seen there, trusted
   less. Joints: SpineShoulder, SpineMid, SpineBase, Neck interpolated (ratios and the surface-to-joint-centre offsets
   of hips, shoulders and head measured on the synthetic ground truth); Hand = palm centre, HandTip = middle fingertip,
   Thumb = thumb tip, Foot = between big and small toe.
5. **Skeleton fit.** Bone lengths learned per person (median of well-seen measurements; prior: an adult scaled by the
   torso). Each limb chain (elbow, wrist, hand; knee, ankle, foot) gets its depths along the keypoint rays from a small
   damped Gauss-Newton problem: sure joints near their measured depth, every joint not in front of the surface seen at
   its pixel (an occluded joint is behind its occluder), bones near their lengths, joints near last frame.
6. **States.** Tracked: confidence >= 0.5 and its own depth; Inferred: >= 0.2, or depth from the fit, or outside the
   image; NotTracked below (positions are still filled).
7. **Filtering.** One-Euro per joint (Tracked: min cutoff 1.5 Hz, beta 2; others 0.7 Hz, beta 1); hand and face
   keypoints too. `Config::filter = false` for raw output. The tracker does not filter again.
8. **Orientations** as in the SDK: per joint, Y along the bone to its child, absolute, leaves (Head, HandTip, Thumb,
   Foot) zero; X across the body for the spine, carried down the limbs with minimal twist, from the thumb for wrists
   and hands. An upright person facing the sensor has identity quaternions along the spine.
9. **Hand states** from the 21 hand keypoints: a finger is extended when its tip is more than 1.15x farther from the
   wrist than its middle joint. Open: 3+ fingers; Lasso: index out, ring and pinky in (pointing counts); Closed: none
   (or one other than the index); else Unknown; majority of the last 5 frames.

**Model and licences.** RTMW-m 256x192 (`rtmw-dw-l-m`, COCO-WholeBody AP 58.2) by default, RTMW-l 256x192
(`rtmw-dw-x-l`, AP 66.0) with `-DBODY_POSE_MODEL_SIZE=l`, both ONNX exports from download.openmmlab.com, pinned by
SHA256 in `src/body/pose.cmake`. MMPose (code and released weights) is Apache-2.0. The training data ("Cocktail14":
COCO-WholeBody, UBody, Halpe, AI Challenger, CrowdPose, MPII, PoseTrack18, Human-Art, WFLW, 300W, COFW, LaPa,
InterHand2.6M, sub-JHMDB) includes sets licensed for research only; whether that limits commercial use of the
weights is not settled. ONNX Runtime 1.31.1 is MIT. Nothing is committed: the build downloads the three ONNX Runtime
C API headers (always, to compile), the model and the ONNX Runtime GPU build (unless `-DBODY_POSE_DOWNLOAD=OFF` or
`-DBODY_POSE_ORT=<libonnxruntime.so>`).

**Loading.** ONNX Runtime is `dlopen`ed by `PoseJointEstimator` (in-process, `RTLD_LOCAL`), so neither libfreenect2
nor `freenect2_body` links it. In-process rather than a helper process: no copy of six 256x192 crops and their outputs
per frame through a pipe, no extra executable to install and find, and errors stay ordinary return values. A host that
cannot have ONNX Runtime's C++ runtime in its process (Resolve plugins, whose libstdc++ and allocator clashed with it
in Bleed's Pose Rig) should run the tracker in a helper of its own, as kinect-recorder does with its segmentation.
Paths, first found wins:

- ONNX Runtime: `$LIBFREENECT2_ONNXRUNTIME`, `Config::onnxruntime`, the installed copy
  (`<prefix>/lib/libfreenect2/onnxruntime/`), the build's copy or `BODY_POSE_ORT`.
- Model: `$LIBFREENECT2_POSE_MODEL`, `Config::model`, `<prefix>/share/libfreenect2/body/`, the build's copy. A
  `-fp16.onnx` file next to it is used on the GPU (made at configure time when the Python found, or
  `BODY_POSE_PYTHON`, has `onnx` and `onnxconverter_common`; `tools/body_pose_fp16.py`). FP16 is about twice as fast.
- CUDA libraries (cudart 12, cuBLAS 12, cuDNN 9) are loaded by absolute path from `$LIBFREENECT2_CUDA_LIBS`,
  `Config::cudaLibs` or `/opt/resolve/libs` (DaVinci Resolve ships them), so the CUDA provider finds them by soname
  without `LD_LIBRARY_PATH`. **Without Resolve:** install NVIDIA's CUDA 12 runtime, cuBLAS 12 and cuDNN 9 (distribution
  packages, or `pip install --user nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cudnn-cu12` and set
  `LIBFREENECT2_CUDA_LIBS` to their `lib` folders separated by `:`, or put them on `LD_LIBRARY_PATH`). The CUDA provider
  also lists cuRAND, which it does not use; the build removes that entry with `patchelf` when it can.
- `$LIBFREENECT2_POSE_EP=cpu` forces the CPU provider (tens of milliseconds per person: for testing, not for live use).

On the GPU there is one ONNX Runtime session per batch size (1, 2, 4, 6, and 12 for two sources) and batches are
padded up: the CUDA provider plans its convolutions again whenever the input shape changes, which took 0.5 s every
time the number of people changed. All sessions are planned at start-up (a few seconds), about 0.7 GB of GPU memory.

**Accuracy** on the synthetic set (body/synth, seed 1, held-out samples 1000-1999: 1202 people, 1-3 per frame,
standing, walking, sitting, behind desks; depth with the sensor noise model; single frames, so no filtering and
default bone lengths), RTMW-m, ground-truth body index:

| | mean | median | < 10 cm |
|---|---|---|---|
| visible joints (25 joints) | 78 mm | 43 mm | 82 % |
| joints reported Tracked | 51 mm | 36 mm | 91 % |
| occluded joints | 287 mm | 178 mm | 32 % |
| hand keypoints (visible) | 62 mm | 30 mm | |

Visible, median: wrists 23-25 mm, shoulders 31-32, head 43, elbows 44-46, knees 63-66, SpineMid 73 (the worst
torso joint). RTMW-l: 75 / 41 mm. 2-D error of visible joints: median 3.7 px. Hand states (visible hands): open
85 % Open, fist 75 % Closed, pointing 31 % Lasso (hands are 10-20 pixels at 2-3 m; the curled fingers are often not
seen as curled). Joints the network cannot see (legs under a desk) are guesses and are mostly reported Inferred or
NotTracked; their errors are large.

**IR or colour.** On real recordings at a desk (lamp-lit room, the user 0.6-1 m away) IR and colour find the same
2-D joints where both see them; the frame-to-frame jitter of raw (unfiltered) 3-D joints was lower with IR on one
recording (neck 2.2 vs 4.5 mm, shoulders 2.4-5.1 vs 6.0-11.8 mm) and similar on the other. Colour fails where the
registration has no depth (hands nearer than 0.5 m) and in the dark; fusing both by confidence switched between the
sources and jittered more than either. IR is the default; colour and fusion are options.

**Speed** (RTX 3060, FP16, Release; the machine was shared with other jobs): RTMW-m, 1 person 3.8 ms, 6 people
9.5-9.8 ms (crops 0.8 ms, network 7-8 ms, skeleton 0.6 ms), on top of the segmentation. RTMW-l: 4.6 ms and 13.4 ms.
On real IR, RTMW-l's raw joints jitter 2-3x less on the upper body; for up to three people it fits in 10 ms.

## Synthetic data for later phases

The joint estimator on `body-joints` uses a pretrained 2-D model, so synthetic data is for evaluation, fine-tuning on
IR, and a depth-only forest if that is ever wanted. Proposed format per rendered frame (Kinect v2 depth camera:
512x424, fx = fy = 365.5, cx = 256, cy = 212, no distortion or the device's own parameters, saved alongside):

- `depth_NNNNNN.png`: 16-bit PNG, depth along the optical axis in millimetres (z, not ray length), 0 = no return.
  Add Kinect-like noise and invalid pixels (flying pixels at edges, dropouts on dark and grazing surfaces, nothing
  under 0.5 m or over 4.5 m) as a separate variant so both clean and noisy data exist.
- `ir_NNNNNN.png` (optional): 16-bit PNG, active IR intensity (approximately albedo x cos(angle) / depth^2).
- `index_NNNNNN.png`: 8-bit body index, 0..5 per person, 255 = none (same as the SDK and this module).
- `parts_NNNNNN.png`: 8-bit body-part label, 0 = background, 1..31 as below.
- `joints_NNNNNN.json`: per person, the 25 SDK joints in camera space (metres, +Y up, +X to the right of the image as
  seen in the mirrored depth image), their pixel positions, a visibility flag per joint; plus the 21 keypoints per hand
  if the rig has fingers; camera pose and the floor plane.

The 31 parts (Shotton et al.), with IDs and an sRGB colour for viewing:

| ID | Part | Colour | ID | Part | Colour |
|---|---|---|---|---|---|
| 1 | head upper left | #FF0000 | 17 | hand right | #800000 |
| 2 | head upper right | #FF8000 | 18 | torso upper left | #008000 |
| 3 | head lower left | #FFFF00 | 19 | torso upper right | #000080 |
| 4 | head lower right | #80FF00 | 20 | torso lower left | #808000 |
| 5 | neck | #00FF00 | 21 | torso lower right | #800080 |
| 6 | shoulder left | #00FF80 | 22 | leg upper left | #008080 |
| 7 | shoulder right | #00FFFF | 23 | leg upper right | #FF8080 |
| 8 | arm upper left | #0080FF | 24 | leg lower left | #80FF80 |
| 9 | arm upper right | #0000FF | 25 | leg lower right | #8080FF |
| 10 | arm lower left | #8000FF | 26 | knee left | #FFFF80 |
| 11 | arm lower right | #FF00FF | 27 | knee right | #FF80FF |
| 12 | elbow left | #FF0080 | 28 | ankle left | #80FFFF |
| 13 | elbow right | #C0C0C0 | 29 | ankle right | #404040 |
| 14 | wrist left | #808080 | 30 | foot left | #C08040 |
| 15 | wrist right | #FFC0C0 | 31 | foot right | #40C080 |
| 16 | hand left | #C0FFC0 | | | |

Left and right are the person's own. Parts follow the skeleton's bones: a vertex takes the part of its strongest
skinning bone, with the upper/lower and left/right halves of head, torso and limbs split at the bone's midpoint and
the body's sagittal plane.

## Limitations

- Without `PoseJointEstimator`, joints are placeholders (Head = top of the body, SpineBase = centroid, both
  `Inferred`). Lean is not estimated.
- Furniture that touches a person who has been there since start-up (an office chair behind a seated user) stays in
  their body index until they leave it once; the background model cannot learn what it never sees uncovered. The pose
  model in phase 2 can trim the body index to pixels near the skeleton.
- A person who does not move at all for the first 3 s is learned as background (they are not reported before they
  move) and is only partly segmented when they do move, until they leave. `reset()` clears the background.
- The head-peak split only acts on new segments; people who arrive already merged and have no clear head peaks (one
  behind the other, a child in front of an adult) stay one body.
- Without a visible floor, heights are relative and the support test is weaker.
- Hands or arms closer than 0.5 m have no depth and are not part of the body; a hand separated from the arm by
  missing depth is dropped.
- CPU only; 5-6 ms per frame.
