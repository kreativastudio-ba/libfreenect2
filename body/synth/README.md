# body/synth: synthetic Kinect v2 body data

This tool renders synthetic Kinect v2 frames of people with exact ground truth. Each sample has:

* depth (noisy and clean)
* IR
* a 31-part body-part map
* a person-instance map
* the 25 Kinect SDK joints in 3D and 2D
* 65 COCO-WholeBody keypoints (body, feet and hands)

It follows the recipe of Shotton et al. 2011 (*Real-Time Human Pose Recognition in Parts from Single Depth
Images*): CC0 MakeHuman bodies, posed with CMU motion capture, with varied shape, clothing and hair. The current
tracker plan (joints from a whole-body pose model on IR, lifted with depth) uses it as the ground-truth
**evaluation set**. It can also train a depth or IR model later.

Everything is original code. No assets are committed; they are downloaded, pinned by SHA256, to
`~/.cache/kreativa-body/`.

## Usage

```sh
python3 fetch_assets.py              # ~690 MB download into ~/.cache/kreativa-body, verified, then preprocessed
python3 generate.py --count 2000 --seed 1 --out ~/Videos/kreativa/body-data/synth_seed1 --workers 4
python3 sheet.py   ~/Videos/kreativa/body-data/synth_seed1 sheet.png --n 8          # contact sheet
python3 compare_real.py --real-depth depth_und.f32 --real-ir ir_und.f32 --synth DIR --out cmp.png
python3 noise.py                     # self-check of the sensor model
```

* `generate.py` starts K `blender -b --factory-startup` processes (Blender 5.2, Cycles on the CPU). They never
  touch a running Blender or its preferences.
* The output depends only on the seed. Sample `i` is a pure function of `(seed, i)`, whatever the worker count
  (checked byte-for-byte).
* Runs are resumable. A sample is finished once its `joints.json` exists, so re-running the same command
  continues where it stopped.
* Mixing seeds in one directory is refused.
* `KINECT_PARAMS=path/params.txt` selects another device's IR intrinsics (the format of a kinect-recorder take's
  `raw/params.txt`). The default is the user's device (fx = fy = 366.408, cx = 260.366, cy = 202.096,
  k1..k3 = 0.0878 / -0.2724 / 0.0977).
* Requirements: Blender ≥ 5.0 with its bundled numpy and OpenImageIO. The tools need system Python 3 with numpy
  and Pillow. Nothing is installed.

## Assets and licences

| Asset | Source (pinned in `assets.json`) | Licence |
|---|---|---|
| MakeHuman base mesh `hm08` (`base.obj`), macro targets (gender, age, muscle, weight, height, proportions, African/Asian/Caucasian), default rig (163 bones, with fingers) and its skin weights | MPFB 2.0.18 extension zip from extensions.blender.org, sha256 `c075b3e9…2dad` | **CC0 1.0**. `base.obj` carries the CC0 header and the weights JSON says `"license": "CC0"`. Since 2020 all MakeHuman core assets (base mesh, targets, rigs, weights) are CC0, see the [MakeHuman FAQ on the 2020 licence change](https://static.makehumancommunity.org/oldsite/faq/what_changed_regarding_the_license_in_2020.html) and the [MPFB FAQ](https://static.makehumancommunity.org/mpfb/faq/can_i_sell_models.html). The MPFB *code* is GPL-3.0; only data files are extracted and none of its code is used or redistributed. |
| CMU Graphics Lab Motion Capture Database, 426 clips (selection below), in B. Hahne's (cgspeed) MotionBuilder-friendly BVH conversion | GitHub mirror `sfd158/cmu-mocap` at commit `09a07f5`, each file pinned by SHA256 | CMU terms, quoted in the conversion's READMEFIRST: *"This data is free for use in research and commercial projects worldwide."* The data may not be resold, and CMU asks for this acknowledgement: "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217." Training and evaluating models is allowed, and redistributing the generated renders (not the mocap files) is fine. |

Not used:

* **SMPL / SMPL-X**: non-commercial licence.
* **Mixamo**: Adobe's terms restrict using or redistributing the animations outside their own projects, and they
  are unclear for ML training.

**Clip selection** (`assets.json`) has 426 clips, ~1.9 h at 30 fps. It covers:

* everyday behaviour (subjects 2, 13–15, 79, 80, 86, 104–106, 111, 113, 115, 141, 143)
* gestures and stylised motions (56, 62, 131, 135, 137–139)
* dance and stretching (5, 15, 42, 49, 60, 93, 94)
* sport, kicks and punches (124, 144)
* sitting and getting up (75, 77, 140)
* a few clips per walking and running subject

Clips about climbing, swinging, hanging, ladders, stools, swimming, flips, suitcases and lying down are
excluded, and each subject is capped at 12 clips.

## What a sample contains

Files: `DIR/NNNNN/IIIIIII_*.png|json`, sharded 1000 per folder.

| File | Format |
|---|---|
| `_depth.png` | uint16 mm, 0 = invalid. Kinect-like: noisy, with holes and flying pixels (sensor model below). |
| `_depth_clean.png` | uint16 mm, exact planar depth (0 = no surface). Use it to re-noise with other `noise.py` settings. |
| `_ir.png` | uint16, libfreenect2 `Frame::Ir` scale (0..65535, saturates). Same geometry as depth. |
| `_parts.png` | uint8 part id (0 = background or not a person). One ray per pixel centre, no anti-aliasing. |
| `_person.png` | uint8 person index 1..3 (0 = not a person); matches `people[k].person`. |
| `_joints.json` | camera, floor plane and per-person joints, keypoints and metadata (below). |

`manifest.jsonl` has one line per sample: files, number of people, desk flag, seated flags and visible-joint
counts. `info.json` holds the run settings, part and joint name tables, bytes per sample and throughput.

**Image geometry.** Images are in the geometry of libfreenect2 `Registration::undistortDepth` output, in the
Kinect's raw **mirrored** orientation, the same as libfreenect2 frames and the Kinect SDK depth frame:

* A Kinect camera-space point (X, Y, Z) (metres; +X to the sensor's left, +Y up, +Z out of the lens: the SDK's
  `CameraSpacePoint`) lands on pixel `u = cx + fx·X/Z`, `v = cy − fy·Y/Z`, with pixel centres at integers.
* Pixels that undistortDepth cannot fill (outside the distorted sensor, at the corners) are 0, computed with the
  same formula as `RegistrationImpl::distort`.
* The tracker should therefore run on undistorted depth, and on IR passed through the same `undistortDepth` call.
* libfreenect2's `getPointXYZ` adds +0.5 to (c, r). That half-pixel (≈ 1 mm at 2 m) is ignored here.
* Rendering is undistorted; no lens distortion is simulated.

Checks:

* The clean depth fits the floor plane in `joints.json` to a median 0.09 mm over the image, which confirms the
  planar depth, the intrinsics and the mirroring.
* For people facing the camera, `ShoulderLeft` is always at smaller u than `ShoulderRight`, as in a mirror
  (97/97 people).

**`joints.json` layout:**

```
{ id, camera: {height, pitch_deg, roll_deg, desk, kinect_on_desk, fx, fy, cx, cy,
               floor: [a,b,c,w]},  # a·X+b·Y+c·Z+w = 0 for floor points (like the SDK's FloorClipPlane)
  people: [ { person: 1..3, pixels, bbox: [u0,v0,u1,v1] | null,
              kinect_joints: {xyz: 25×[X,Y,Z] (m, Kinect camera space), uv: 25×[u,v], vis: 25×(0|1|2)},
              wholebody:     {xyz: 65×3, uv: 65×2, vis: 65},
              seated, hands: [left_state, right_state] (open|relaxed|fist|point),
              mocap: {clip, frame, desc},
              body: {gender, age, muscle, weight, height, proportions (MakeHuman slider values), outfit} } ] }
```

Visibility values:

* **2**: inside the image, and the joint's pixel shows this person's body part adjacent to the joint
  (`common.VIS_PARTS`; for example HandLeft counts hand_L or wrist_L), less than 35 cm in front of the joint.
* **1**: inside the image but occluded, by another object or person, or by the person's own limb (for example an
  arm across the torso hides SpineMid).
* **0**: outside the image or behind the camera.

### 25 Kinect joints

The joints follow SDK `JointType` order and are defined on the posed MakeHuman default rig. "head" and "tail"
mean the two ends of a bone.

| # | Joint | Definition | # | Joint | Definition |
|---|---|---|---|---|---|
| 0 | SpineBase | midpoint of the hip joints (upperleg01.L/R head) | 13 | KneeLeft | lowerleg01.L head |
| 1 | SpineMid | spine03 head (lower thoracic) | 14 | AnkleLeft | foot.L head |
| 2 | Neck | neck02 head | 15 | FootLeft | toe3-1.L head (ball of the foot) |
| 3 | Head | midpoint of head bone (base of skull → crown) | 16–19 | HipRight … FootRight | mirror of 12–15 |
| 4 | ShoulderLeft | upperarm01.L head | 20 | SpineShoulder | neck01 head (base of the neck) |
| 5 | ElbowLeft | lowerarm01.L head | 21 | HandTipLeft | finger3-3.L tail (middle fingertip) |
| 6 | WristLeft | wrist.L head | 22 | ThumbLeft | finger1-3.L tail (thumb tip) |
| 7 | HandLeft | midpoint of wrist and middle-finger knuckle | 23 | HandTipRight | finger3-3.R tail |
| 8–11 | ShoulderRight … HandRight | mirror of 4–7 | 24 | ThumbRight | finger1-3.R tail |
| 12 | HipLeft | upperleg01.L head | | | |

### COCO-WholeBody keypoints

65 keypoints are produced: indices 0–22 (body and feet) and 91–132 (hands) of the 133-point layout. The mapping
is in `info.json:wholebody_index`.

* **From the rig:** shoulders, elbows, wrists, hips, knees and ankles come from the same bones as above. The hand
  points use the thumb CMC/MCP/IP/tip and the MCP/PIP/DIP/tip of each finger.
* **Fixed mesh vertices**, picked geometrically on the neutral mesh (`human.landmarks`): nose tip, eye (front of
  the eyeball), ear (most lateral head point at tragus height), big toe, small toe and heel.
* **Not produced:** the 68 face points. They would need hand-picked mesh landmarks.

Fingers come from the mocap's static hands plus a random state per hand: open, relaxed, fist, or pointing with
the index finger.

## 31 body parts

L and R are the person's own left and right. Each part is assigned **per vertex** on the neutral mesh, and the
labels follow the skinned mesh because vertex indices are shared by all body shapes. Each face takes the
majority label of its vertices.

The method:

1. Each vertex goes to a region by its strongest skin weight: head (all face bones), neck, shoulder
   (clavicle/shoulder01), upper arm, forearm, hand (wrist, metacarpals, fingers), torso (root, spine, pelvis,
   breast), upper leg, lower leg, foot (incl. toes).
2. Joint zones are carved out:
   * elbow: band ±4.5 cm along the arm axis around the elbow joint
   * wrist: ±2.8 cm
   * knee: ±5.5 cm along the leg
   * ankle: sphere of 6.5 cm
   * shoulder: also takes upper-arm vertices within 6 cm along the arm and 11 cm of the shoulder joint
3. The head is split left/right at x = 0 and upper/lower at eye height. The torso is split left/right at x = 0
   and upper/lower halfway between the hip and shoulder joints.

Clothing, hair and the skirt carry the label of the body under them; a ponytail is lower head.

| id | part | colour | id | part | colour |
|---|---|---|---|---|---|
| 0 | background | #000000 | 16 | hand_L | #ffe678 |
| 1 | head_LU | #ff6a4d | 17 | hand_R | #78aaff |
| 2 | head_RU | #ffc400 | 18 | torso_LU | #c828ff |
| 3 | head_LW | #ba78ff | 19 | torso_RU | #2878ff |
| 4 | head_RW | #00d6ff | 20 | torso_LW | #ff9628 |
| 5 | neck | #ffffff | 21 | torso_RW | #3cc8dc |
| 6 | shoulder_L | #ff008c | 22 | upper_leg_L | #e6e600 |
| 7 | shoulder_R | #00a050 | 23 | upper_leg_R | #0078e6 |
| 8 | upper_arm_L | #ff8cc8 | 24 | knee_L | #828200 |
| 9 | upper_arm_R | #6ee66e | 25 | knee_R | #00328c |
| 10 | elbow_L | #96003c | 26 | lower_leg_L | #ff7800 |
| 11 | elbow_R | #005a28 | 27 | lower_leg_R | #6450ff |
| 12 | forearm_L | #ff5050 | 28 | ankle_L | #8c3200 |
| 13 | forearm_R | #50ffc8 | 29 | ankle_R | #32008c |
| 14 | wrist_L | #783c00 | 30 | foot_L | #ff3c1e |
| 15 | wrist_R | #004678 | 31 | foot_R | #1e64ff |

(Paper names: head LU/RU/LW/RW, neck, L/R shoulder, LU/RU arm = upper arms, L/R elbow, LW/RW arm = forearms,
L/R wrist, L/R hand, torso LU/RU/LW/RW, LU/RU leg = upper legs, L/R knee, LW/RW leg = lower legs, L/R ankle,
L/R foot.)

## Variation

* **Bodies.** MakeHuman macros as in MakeHuman 1.1's macro modifier:
  * gender is bimodal, with 15% in between
  * age 12–83 (12% aged 12–18)
  * muscle, weight, height and proportions drawn from Beta or uniform distributions
  * random African/Asian/Caucasian mix
  * a pool of 3 new people per block of 20 samples, so 2000 samples have 300 distinct bodies
* **Clothing** is geometry only, since depth sees volume rather than texture. The skin is offset along its
  normals by garment thickness and smoothed over the mesh:
  * tops: bare, tight, t-shirt, shirt, loose (hem flares 2 cm), jacket (3.5 cm)
  * bottoms: shorts, tight, trousers, loose, skirt, dress (the MakeHuman skirt helper, flared and shortened)
  * shoes (+1.2 cm)
* **Hair:** none, short, bulky (2–5 cm volume on the scalp), ponytail (a tapered tube on the head bone) or long
  (a sheet down the back).
* **IR albedo at 850 nm:**
  * skin 0.45–0.7
  * clothing mostly 0.18–0.85, with 12% dark absorbing synthetics at 0.04–0.15
  * hair 0.06–0.45 (dark hair gives the real Kinect's holes)
  * shoes 0.05–0.5
  * furniture 0.02–0.9, walls and ceiling 0.3–0.9, floor 0.1–0.7
* **Poses.** Random clip and frame, retargeted by world-space rotation deltas against Hahne's T-pose frame.
  Heading is randomised: 60% roughly face the sensor, the rest are uniform.
* **Seated people.** 20% of all people, and the main person in every desk scene. The pelvis is uprighted
  (lean −14..+17°), the legs are set to sitting (thigh angle, knee angle 72–112°, splay) and the upper body keeps
  the mocap. A chair (four-legged or office chair) is placed under the buttocks.
* **Scenes.** 1–3 people (55/30/15%), allowed to occlude each other. A floor is always present. Optional
  elements:
  * a back wall at 0.4–2.5 m behind the farthest person, side walls and a ceiling
  * 0–4 boxes and loose chairs
  * a 30% chance of a box occluder between the camera and the main person
* **Desk scenes (35%).** A seated person behind a desk with clutter. In half of them the Kinect stands *on the
  desk* 0.8–1.3 m from the person, 3–35 cm above the desk top, as in the user's setup. The desk surface then
  fills the bottom of the image, too close to measure and saturated in IR, just like the real take.
* **Camera.**
  * height 0.5–2.0 m (desk scenes 0.8–1.7 m, or on the desk)
  * aimed at the main person with ±7° yaw jitter, ±4° pitch jitter and ±3° roll
  * main person at 0.8–4.5 m and ±26° azimuth; others at ±43°, so people are often cut by the frame

## Sensor model (`noise.py`, all knobs in `DEFAULTS`)

The Kinect lights the scene with its own emitter next to the lens, so the amplitude is

`A = gain · albedo · cos(incidence) · cos(off-axis)^4 / r²`

computed from Cycles' albedo and normal passes. Everything else follows from A:

* **IR image** = A + noise with σ = √(40² + 0.8·A), clipped to 0..65535.
* **Depth noise.** σ = 0.5 mm + 4.6 mm · (A/1000)^−0.75 (≈ 1 mm at 1 m and 2 mm at 2 m on a grey wall; 5–9 mm on
  dark or far surfaces). It is spatially correlated: a Gaussian-blurred field (1.05 px) gives a lag-1 correlation
  of 0.79, like libfreenect2's bilateral-filtered output.
* **Invalid (0)** where:
  * A < 380, with log-normal jitter, which gives speckled hole borders on dark materials, far walls and the
    image corners
  * incidence is grazing (cos < 0.12)
  * Z is outside 0.5–4.5 m
  * the pixel is outside the undistortDepth footprint
* **Edges** (neighbour jump > 5 cm):
  * a 1-px band around them is dropped in short runs with p = 0.55, which gives the ~2 px dark outlines
    libfreenect2's edge-aware filter leaves
  * remaining edge pixels become flying pixels (a random mix of foreground and background depth) with p = 0.15
* **Not modelled:** multipath bias in concave corners, motion blur, and the emitter–lens baseline shadow.

**Real versus synthetic.** The real data is 93 undistorted frames of the user at the desk, recorded with
`kinect_record` and decoded with the CPU pipeline. The synthetic data is 8 samples, each re-noised 20 times.
Columns per IR-amplitude bin: valid fraction (real / synth), depth temporal std in mm (real / synth) and IR
temporal std (real / synth).

| IR bin | valid, real / synth | depth std mm, real / synth | IR std, real / synth |
|---|---|---|---|
| 300–450 | 0.27 / 0.31 | 12.0 / – | 39.5 / 41.7 |
| 450–600 | 0.71 / 0.60 | 9.2 / 7.2 | 43.5 / 43.0 |
| 600–1000 | 0.90 / 0.86 | 6.3 / 5.4 | 46.5 / 45.1 |
| 1000–2000 | 0.83 / 0.95 | 4.0 / 3.9 | 50.5 / 50.0 |
| 2000–4000 | 0.74 / 0.85 | 2.3 / 2.6 | 60.1 / 59.1 |
| 4000–8000 | (moving person) | | 80.2 / 74.8 |

The depth-noise lag-1 spatial correlation is 0.77 real and 0.79 synthetic. The real take's static walls at
2–4 m have a temporal std of 4–5 mm. Bright surfaces closer than 1 m saturate the IR in both. `compare_real.py`
reprints this table and draws real and synthetic depth and IR side by side.

## Throughput and disk

These figures are for the CPU only: Ryzen 5 5600 (12 threads), 4 workers.

* **Speed:** 2000 samples in 215 s, **9.3 samples/s** (`info.json:last_run`); each Blender process needs ~5 s to
  start up.
* **Disk:** ≈ 440 KiB per sample. Of that, IR is ~300 KiB (its noise does not compress), noisy depth ~95 KiB, and
  clean depth, parts, person and json ~35 KiB together.

The Fedora Blender package has no precompiled CUDA kernels and there is no nvcc, so Cycles runs on the CPU. With
1 sample, no bounces and 512×424 pixels, rendering is cheap anyway: the time goes into scene and BVH sync and
the Python post-processing. An official blender.org build (portable tarball, includes CUDA/OptiX kernels) would
move only the small render part to the GPU.

**Scaling to 500k samples:** ≈ 500 000 / 9.3 per s ≈ 15 h on this machine and ≈ 210 GiB, or ≈ 70 GiB without the IR
and clean-depth files. Both could be made optional, or IR stored as 8-bit, if a depth-only training set is
wanted. Workers are independent, so more machines scale linearly, using disjoint `--count` ranges with the same
seed, or separate seeds and directories.

## Files

| File | What it does |
|---|---|
| `fetch_assets.py` | Downloads, verifies and unpacks the assets; converts BVH to `motion.npz` (30 fps). |
| `common.py` | Camera and undistort footprint, part, joint and keypoint tables, PNG writer, paths. |
| `human.py` | MakeHuman body: targets, rig, weights, parts, landmarks, clothing, hair (runs in Blender). |
| `motion.py` | BVH forward kinematics, retargeting, seated legs, finger states. |
| `worker.py` | Blender worker: scene randomisation, Cycles passes (Z, normal, object index, diffuse colour, `part` AOV), outputs. |
| `noise.py` | Kinect v2 sensor model, with a self-check (`python3 noise.py`). |
| `generate.py` | CLI and orchestration, manifest. |
| `sheet.py` | Contact sheet. |
| `compare_real.py` | Real versus synthetic statistics. |

## Known limitations

* Clothing is volume only: no wrinkles, loose cloth simulation or hoods.
* Hands are rigid except for the four finger states.
* Arms can pass through the desk; mocap and desk do not interact.
* There is no face keypoint ground truth.
* Bodies stand on the floor by their lowest vertex, so jumps are grounded.
