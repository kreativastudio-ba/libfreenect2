/*
 * This file is part of the OpenKinect Project. http://www.openkinect.org
 *
 * Copyright (c) 2026 individual OpenKinect contributors. See the CONTRIB file
 * for details.
 *
 * This code is licensed to you under the terms of the Apache License, version
 * 2.0, or, at your option, the terms of the GNU General Public License,
 * version 2.0. See the APACHE20 and GPL2 files for the text of the licenses,
 * or the following URLs:
 * http://www.apache.org/licenses/LICENSE-2.0
 * http://www.gnu.org/licenses/gpl-2.0.txt
 *
 * If you redistribute this file in source form, modified or unmodified, you
 * may:
 *   1) Leave this header intact and distribute it under the same terms,
 *      accompanying it with the APACHE20 and GPL20 files, or
 *   2) Delete the Apache 2.0 clause and accompany it with the GPL2 file, or
 *   3) Delete the GPL v2 clause and accompany it with the APACHE20 file
 * In all cases you must keep the copyright notice intact and include a copy
 * of the CONTRIB file.
 *
 * Binary distributions must follow the binary distribution requirements of
 * either License.
 */

/** @file body_rig.h Motion capture: a humanoid rig (bone rotations of a T-pose skeleton) from tracked bodies.
 * Library freenect2_body. See doc/mocap.md.
 *
 * RigSolver turns a Body (25 joints, hand keypoints, body keypoints) into the local rotations of a humanoid skeleton
 * and the position of its hips, live (one frame at a time, low latency) or for a whole take (zero-phase smoothing,
 * foot locking). writeBvh() and writeRigJson() export a take.
 *
 * **Rig space**, used for every position and rotation here: right-handed, metres, +Y up (the floor's normal), floor
 * at y = 0, origin on the floor below the sensor, +Z horizontal towards the sensor. A person facing the sensor faces
 * +Z and their left is +X: the character's left is the person's own left (the Kinect's camera space is not
 * mirrored; the network's left and right are anatomical). Camera space maps to it by a rotation of 180 degrees about
 * +Y (x, y, z -> -x, y, -z), then the floor's tilt and height (rigFromCamera()). Without a floor the camera's +Y is up
 * and the floor height is estimated (see RigSolver).
 * To Unity (left-handed, +X right, +Z forward): position (-x, y, z), rotation (x, -y, -z, w).
 *
 * **Rest pose**: a T-pose facing +Z, every bone's rest rotation the identity (as in BVH and VRM's normalized
 * humanoid): spine and neck straight up, arms along +X (left) and -X (right) with the palms down, fingers straight
 * along the arms, thumbs 45 degrees forward, legs straight down, feet flat and pointing +Z. Bone lengths are the
 * person's own (RigSkeleton).
 *
 * **Rotations** are quaternions (x, y, z, w), local: relative to the parent bone, in the parent's frame
 * (global = parent global * local; the identity is the rest pose).
 *
 *     RigSolver solver;                          // live, one person
 *     RigPose pose;
 *     if (solver.solve(bodyFrame.bodies[i], bodyFrame.floorClipPlane, dt, pose))
 *       for (int b = 0; b < RIG_BONE_COUNT; ++b) send(rigBoneName(b), pose.rotation[b]);   // + pose.hips
 */

#ifndef LIBFREENECT2_BODY_RIG_H_
#define LIBFREENECT2_BODY_RIG_H_

#include <libfreenect2/body.h>
#include <string>
#include <vector>

namespace libfreenect2
{

/** Bones of the humanoid, parents before children. Names (rigBoneName) are Unity's HumanBodyBones names, which
 * VMC and VRM use as well. @ingroup body */
enum RigBone
{
  RigBone_Hips = 0, RigBone_Spine, RigBone_Chest, RigBone_UpperChest, RigBone_Neck, RigBone_Head,
  RigBone_LeftShoulder, RigBone_LeftUpperArm, RigBone_LeftLowerArm, RigBone_LeftHand,
  RigBone_RightShoulder, RigBone_RightUpperArm, RigBone_RightLowerArm, RigBone_RightHand,
  RigBone_LeftUpperLeg, RigBone_LeftLowerLeg, RigBone_LeftFoot, RigBone_LeftToes,
  RigBone_RightUpperLeg, RigBone_RightLowerLeg, RigBone_RightFoot, RigBone_RightToes,
  /// Fingers: thumb, index, middle, ring, little; proximal, intermediate, distal each (thumb: from the CMC joint).
  RigBone_LeftThumbProximal, RigBone_LeftThumbIntermediate, RigBone_LeftThumbDistal,
  RigBone_LeftIndexProximal, RigBone_LeftIndexIntermediate, RigBone_LeftIndexDistal,
  RigBone_LeftMiddleProximal, RigBone_LeftMiddleIntermediate, RigBone_LeftMiddleDistal,
  RigBone_LeftRingProximal, RigBone_LeftRingIntermediate, RigBone_LeftRingDistal,
  RigBone_LeftLittleProximal, RigBone_LeftLittleIntermediate, RigBone_LeftLittleDistal,
  RigBone_RightThumbProximal, RigBone_RightThumbIntermediate, RigBone_RightThumbDistal,
  RigBone_RightIndexProximal, RigBone_RightIndexIntermediate, RigBone_RightIndexDistal,
  RigBone_RightMiddleProximal, RigBone_RightMiddleIntermediate, RigBone_RightMiddleDistal,
  RigBone_RightRingProximal, RigBone_RightRingIntermediate, RigBone_RightRingDistal,
  RigBone_RightLittleProximal, RigBone_RightLittleIntermediate, RigBone_RightLittleDistal,
  RigBone_Count
};

static const int RIG_BONE_COUNT = RigBone_Count;         ///< 52
static const int RIG_BODY_BONE_COUNT = RigBone_LeftThumbProximal; ///< 22: the bones without fingers.

/** Parent bone, -1 for the hips. Always smaller than the bone. */
LIBFREENECT2_BODY_EXPORT int rigBoneParent(int bone);
/** Unity HumanBodyBones name, e.g. "LeftUpperArm" (also the VMC protocol's bone names). */
LIBFREENECT2_BODY_EXPORT const char *rigBoneName(int bone);

struct RigVector { float x, y, z; }; ///< Rig space, metres.

/** The person's skeleton in the rest pose (T-pose), from their measured bone lengths. */
struct RigSkeleton
{
  RigVector offset[RIG_BONE_COUNT]; ///< Bone head relative to the parent's head; the hips: relative to the origin.
  RigVector tail[RIG_BONE_COUNT];   ///< Bone tip relative to its head (the next bone's head, or an end site).
  int jointBone[JointType_Count];   ///< Bone each of the 25 SDK joints moves with.
  RigVector joint[JointType_Count]; ///< SDK joint relative to the head of jointBone, in the rest pose.
  bool calibrated;                  ///< The lengths are final (enough measurements); before, they may still change.
};

/** One frame of the rig. */
struct RigPose
{
  bool valid;                          ///< False: no person (rotations are the rest pose).
  uint64_t trackingId;                 ///< Body::trackingId it was solved from.
  RigVector hips;                      ///< Position of the hips (head of RigBone_Hips), rig space.
  Vector4 rotation[RIG_BONE_COUNT];    ///< Local rotations, quaternions (x, y, z, w); identity = rest pose.
  float confidence[RIG_BONE_COUNT];    ///< 0..1, how well the bone was seen (0: held at rest or interpolated).
  bool footContact[2];                 ///< Left, right foot planted on the floor (and locked).
  RigVector sensor;                    ///< The Kinect's position in rig space.
  Vector4 sensorRotation;              ///< The Kinect's camera space axes in rig space (camera -> rig rotation).
};

/** Forward kinematics: rig-space positions of the bone heads and global rotations (either may be 0). */
LIBFREENECT2_BODY_EXPORT void rigForwardKinematics(const RigSkeleton &skeleton, const RigPose &pose,
                                                   RigVector *heads, Vector4 *globals);
/** Rig-space positions of the 25 SDK joints of a solved pose (forward kinematics). */
LIBFREENECT2_BODY_EXPORT void rigJointPositions(const RigSkeleton &skeleton, const RigPose &pose, RigVector *joints);
/** Camera space to rig space with a BodyFrame::floorClipPlane (all zero: only the 180 degree turn). */
LIBFREENECT2_BODY_EXPORT RigVector rigFromCamera(const Vector4 &floorClipPlane, const CameraSpacePoint &p);

class RigSolverImpl;

/** Body -> rig. Bone lengths are learned per person: medians of well-seen measurements, frozen once
 * Config::calibrationFrames frames had them (a T-pose or any pose with the limbs in view at the start helps). Joint
 * limits: elbows and knees are hinges that do not hyperextend, finger middle and end joints are hinges, other joints
 * are limited in swing and twist. Bones whose joints are not seen (legs under a desk) return to the rest pose. */
class LIBFREENECT2_BODY_EXPORT RigSolver
{
public:
  struct Config
  {
    bool fingers;          ///< Solve the fingers from the hand keypoints; else they stay straight. Default true.
    bool footLock;         ///< Detect planted feet and keep them from sliding. Default true.
    bool filter;           ///< Live: One-Euro filter on the rotations and the hips. Default true.
    float minCutoff;       ///< Live filter: Hz at rest. Default 1.5.
    float beta;            ///< Live filter: cutoff increase per rad/s (the hips: 4 x beta per m/s). Default 0.8.
    bool smooth;           ///< solveTake(): zero-phase smoothing of the joints and rotations. Default true.
    int calibrationFrames; ///< Frames with measurements before the bone lengths freeze. Default 90 (3 s).

    Config();
  };

  explicit RigSolver(const Config &config = Config());
  ~RigSolver();

  /** Live: one frame of one person, frames in order. A different trackingId starts a new person (reset()).
   * Use the BodyTracker with PoseJointEstimator (its own filter on or off).
   * @param floorClipPlane BodyFrame::floorClipPlane of the frame.
   * @param dt Seconds since the previous frame.
   * @return false if the body is not tracked (pose.valid false).
   */
  bool solve(const Body &body, const Vector4 &floorClipPlane, float dt, RigPose &pose);

  /** The skeleton so far (lengths change until calibrated). */
  const RigSkeleton &skeleton() const;

  /** Forget the person (bone lengths, filters, floor). */
  void reset();

  /** Offline: a whole take of one person. frames[i] is frame i at a fixed rate (isTracked false = missing; it is
   * interpolated or held), floors[i] its floor plane. Bone lengths are the medians over the whole take; joints and
   * rotations are smoothed with past and future frames (Config::smooth), feet are locked while planted, the floor is
   * levelled to y = 0. poses gets one pose per frame. */
  static void solveTake(const std::vector<Body> &frames, const std::vector<Vector4> &floors, float fps,
                        const Config &config, RigSkeleton &skeleton, std::vector<RigPose> &poses);

private:
  RigSolverImpl *impl_;

  RigSolver(const RigSolver &);
  RigSolver &operator=(const RigSolver &);
};

/** BVH export options. */
struct RigBvhOptions
{
  bool mixamoNames; ///< "mixamorig:LeftArm" ... instead of the generic names (rigBoneName). Default false.
  bool fingers;     ///< Write the finger bones. Default false.
  float scale;      ///< Units per metre. Default 100 (centimetres).
  RigBvhOptions(): mixamoNames(false), fingers(false), scale(100) {}
};

/** Writes a BVH: the rest pose as the hierarchy (T-pose, the person's lengths), one motion frame per pose. Root:
 * position and rotation channels, other joints rotations (Zrotation Xrotation Yrotation), Y up. */
LIBFREENECT2_BODY_EXPORT bool writeBvh(const std::string &path, const RigSkeleton &skeleton,
                                       const std::vector<RigPose> &poses, float fps,
                                       const RigBvhOptions &options = RigBvhOptions());

/** Writes the take as JSON: bone names, parents, rest offsets, and per frame the hips position and the local
 * rotations (quaternions x, y, z, w) of all RIG_BONE_COUNT bones, confidences and foot contacts. See doc/mocap.md. */
LIBFREENECT2_BODY_EXPORT bool writeRigJson(const std::string &path, const RigSkeleton &skeleton,
                                           const std::vector<RigPose> &poses, float fps);

} /* namespace libfreenect2 */
#endif /* LIBFREENECT2_BODY_RIG_H_ */
