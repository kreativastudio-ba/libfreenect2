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

/** @file pose_skeleton.h Internal: 133 whole-body keypoints with depth -> the 25 SDK joints of one person.
 * Pure geometry, no network; tested by tests/body_pose_test.cpp. */

#ifndef LIBFREENECT2_POSE_SKELETON_H_
#define LIBFREENECT2_POSE_SKELETON_H_

#include <libfreenect2/body.h>
#include <deque>
#include <vector>

namespace libfreenect2
{
namespace pose
{

/** COCO-WholeBody layout: 0..16 body, 17..22 feet, 23..90 face, 91..111 left hand, 112..132 right hand. */
enum
{
  KP_COUNT = 133,
  KP_NOSE = 0, KP_LEYE = 1, KP_REYE = 2, KP_LEAR = 3, KP_REAR = 4,
  KP_LSHOULDER = 5, KP_RSHOULDER = 6, KP_LELBOW = 7, KP_RELBOW = 8, KP_LWRIST = 9, KP_RWRIST = 10,
  KP_LHIP = 11, KP_RHIP = 12, KP_LKNEE = 13, KP_RKNEE = 14, KP_LANKLE = 15, KP_RANKLE = 16,
  KP_LBIGTOE = 17, KP_LSMALLTOE = 18, KP_LHEEL = 19, KP_RBIGTOE = 20, KP_RSMALLTOE = 21, KP_RHEEL = 22,
  KP_FACE = 23, KP_LHAND = 91, KP_RHAND = 112
};

/** One keypoint as measured in one frame. */
struct Keypoint
{
  float u, v;   ///< Depth image pixel (the raw, mirrored image).
  float rx, ry; ///< Camera-space ray through the pixel at z = 1 m (x = rx * z, y = ry * z).
  float conf;   ///< Network confidence, 0..1.
  float z;      ///< Depth of the body surface at the keypoint in metres, 0 if the keypoint is not on the body.
  float zAny;   ///< Depth of whatever is seen there when z is 0 (a hand the segmentation missed), 0 if none.
};

/** One-Euro filter (Casiez et al. 2012) for a 3D point. */
struct OneEuro
{
  float x[3], dx[3];
  bool init;
  OneEuro(): init(false) {}
  void reset() { init = false; }
  void apply(float p[3], float dt, float mincutoff, float beta, float dcutoff = 1.0f);
};

/** Per-person state: bone lengths, filters, hand state history. Feed it every frame the person is tracked. */
class Skeleton
{
public:
  Skeleton();

  /** Turn this frame's keypoints into body.joints (position, confidence, state), jointOrientations, the hand states
   * and the extended keypoints (position, confidence, state; pixel positions are left to the caller).
   * @param fallbackZ Depth in metres used when nothing else is known (e.g. the body's centroid).
   * @param dt Seconds since the previous frame of this person. */
  void update(const Keypoint *kp, float fallbackZ, float dt, bool filter, bool face, Body &body);

  /** Current bone length estimate in metres (for tests and tools). */
  float boneLength(int bone) const;

  enum Bone { UpperArm, Forearm, Hand, Thigh, Shin, Foot, ShoulderHalf, HipHalf, Torso, NeckHead, BONE_COUNT };

private:
  std::vector<float> samples_[BONE_COUNT]; // recent length measurements
  size_t next_[BONE_COUNT];
  float length_[BONE_COUNT];
  float scale_;                            // body size relative to the default lengths, from the torso
  OneEuro joints_[JointType_Count];
  std::vector<OneEuro> extra_;
  std::deque<int> handHistory_[2];
  float lastZ_[JointType_Count];
  float up_[3];                            // smoothed spine direction (0 = none yet)

  void addSample(int bone, float len);
  void updateLengths();
};

/** Hand state from the 21 keypoints of one hand (u, v, conf used). Exposed for tests. */
HandState classifyHand(const Keypoint *hand, float minConf, TrackingConfidence &confidence);

} /* namespace pose */
} /* namespace libfreenect2 */
#endif
