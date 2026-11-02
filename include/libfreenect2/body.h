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

/** @file body.h Body tracking: body index (person segmentation), skeletons, floor plane. Library freenect2_body.
 *
 * Modelled on the concepts of the Kinect for Windows SDK v2 body source (25 joints, 6 body slots, body index image,
 * floor clip plane), not on its code. See doc/body_tracking.md.
 *
 * Coordinate systems, all aligned with the depth frame as it comes from the pipeline (512x424, raw sensor grid):
 * - depth space: pixel (x right, y down) of the depth / IR / body index images.
 * - camera space: metres, origin at the depth camera, +Z along the optical axis into the scene, +Y up,
 *   +X towards the right edge of the depth image (the images are mirrored, so this is the sensor's left, as in the SDK).
 * - colour space: pixel of the 1920x1080 colour image.
 *
 *     BodyTracker tracker(dev->getIrCameraParams(), dev->getColorCameraParams());
 *     Frame bodyIndex(512, 424, 1);
 *     BodyFrame bodies;
 *     tracker.process(depth, bodies, &bodyIndex);   // per depth frame, in order
 *     for (int i = 0; i < BODY_COUNT; ++i) if (bodies.bodies[i].isTracked) ...
 */

#ifndef LIBFREENECT2_BODY_H_
#define LIBFREENECT2_BODY_H_

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/frame_listener.hpp>
#include <libfreenect2/body_export.h>
#include <stdint.h>
#include <vector>

namespace libfreenect2
{

class Registration;

/** @defgroup body Body tracking */
///@{

static const int BODY_COUNT = 6;          ///< Body slots; body index values 0..5.
static const unsigned char BODY_INDEX_NONE = 255; ///< Body index value of a pixel that belongs to no body.
static const int HAND_KEYPOINT_COUNT = 21; ///< Keypoints per hand (wrist + 4 per finger, COCO-WholeBody / OpenPose order).
/** Body::bodyKeypoints: COCO-WholeBody keypoints 0..22 (body and feet), in that order: nose, left eye, right eye, left
 * ear, right ear, shoulders, elbows, wrists, hips, knees, ankles (left then right each), left big toe, left small toe,
 * left heel, right big toe, right small toe, right heel. */
static const int BODY_KEYPOINT_COUNT = 23;

struct CameraSpacePoint { float x, y, z; }; ///< Metres, see body.h for the axes.
struct DepthSpacePoint { float x, y; };     ///< Depth image pixel.
struct ColorSpacePoint { float x, y; };     ///< Colour image pixel.
struct Vector4 { float x, y, z, w; };
struct PointF { float x, y; };

/** The 25 joints, in the SDK's order. */
enum JointType
{
  JointType_SpineBase = 0,
  JointType_SpineMid = 1,
  JointType_Neck = 2,
  JointType_Head = 3,
  JointType_ShoulderLeft = 4,
  JointType_ElbowLeft = 5,
  JointType_WristLeft = 6,
  JointType_HandLeft = 7,
  JointType_ShoulderRight = 8,
  JointType_ElbowRight = 9,
  JointType_WristRight = 10,
  JointType_HandRight = 11,
  JointType_HipLeft = 12,
  JointType_KneeLeft = 13,
  JointType_AnkleLeft = 14,
  JointType_FootLeft = 15,
  JointType_HipRight = 16,
  JointType_KneeRight = 17,
  JointType_AnkleRight = 18,
  JointType_FootRight = 19,
  JointType_SpineShoulder = 20,
  JointType_HandTipLeft = 21,
  JointType_ThumbLeft = 22,
  JointType_HandTipRight = 23,
  JointType_ThumbRight = 24,
  JointType_Count = 25
};

enum TrackingState
{
  TrackingState_NotTracked = 0,
  TrackingState_Inferred = 1, ///< Estimated from other evidence (occluded, low confidence, or a heuristic).
  TrackingState_Tracked = 2
};

enum HandState
{
  HandState_Unknown = 0,
  HandState_NotTracked = 1,
  HandState_Open = 2,
  HandState_Closed = 3,
  HandState_Lasso = 4
};

enum TrackingConfidence
{
  TrackingConfidence_Low = 0,
  TrackingConfidence_High = 1
};

/** Body::clippedEdges flags: the body touches that edge of the depth image (or the near/far range limit). */
enum FrameEdge
{
  FrameEdge_None = 0,
  FrameEdge_Right = 1,
  FrameEdge_Left = 2,
  FrameEdge_Top = 4,
  FrameEdge_Bottom = 8
};

/** A joint or keypoint. The estimator sets position, confidence and state; the tracker fills depth and colour positions. */
struct Joint
{
  int type;                     ///< JointType for joints, the keypoint's index for extended keypoints.
  CameraSpacePoint position;    ///< Metres.
  DepthSpacePoint depthPosition;
  ColorSpacePoint colorPosition;
  TrackingState state;
  float confidence;             ///< 0..1.
};

/** Joint orientation as a quaternion (x, y, z, w), absolute (camera space), as in the SDK: Y along the bone to the
 * child joint; zero for the leaf joints (Head, hand tips, thumbs, feet). PoseJointEstimator fills it; else identity.
 * For animating a character, body_rig.h gives local rotations of a humanoid skeleton instead. */
struct JointOrientation
{
  JointType type;
  Vector4 orientation;
};

/** One body slot. Slot i of BodyFrame::bodies is body index value i. */
struct LIBFREENECT2_BODY_EXPORT Body
{
  uint64_t trackingId;     ///< Unique while the person is tracked, never reused; 0 when not tracked.
  bool isTracked;
  Joint joints[JointType_Count];
  JointOrientation jointOrientations[JointType_Count];
  HandState handLeftState, handRightState;
  TrackingConfidence handLeftConfidence, handRightConfidence;
  PointF lean;                   ///< -1..1 left/right and forward/back. Not estimated yet.
  TrackingState leanTrackingState;
  uint32_t clippedEdges;         ///< FrameEdge flags.

  // Segmentation of this body (from the body index), for joint estimators and applications.
  int boxLeft, boxTop, boxRight, boxBottom; ///< Depth-pixel bounding box of the body's pixels, inclusive.
  uint32_t pixelCount;
  CameraSpacePoint centroid;     ///< Mean of the body's points.
  float height;                  ///< Top of the body above the floor in metres (above the lowest point if no floor).

  // Extended keypoints; empty unless the joint estimator provides them.
  std::vector<Joint> handLeftKeypoints;  ///< HAND_KEYPOINT_COUNT when present.
  std::vector<Joint> handRightKeypoints; ///< HAND_KEYPOINT_COUNT when present.
  std::vector<Joint> faceKeypoints;      ///< Estimator-defined layout (e.g. 68 face landmarks).
  /** BODY_KEYPOINT_COUNT when present: the network's own body and foot keypoints with their depth (not fitted like the
   * joints), for what the 25 joints leave out: eyes, ears and nose (head orientation), heels and toes (feet). */
  std::vector<Joint> bodyKeypoints;

  Body();
  void clear(); ///< Untracked, all joints NotTracked at the origin.
};

/** Result of BodyTracker::process() for one depth frame. */
struct LIBFREENECT2_BODY_EXPORT BodyFrame
{
  Body bodies[BODY_COUNT];
  /** Floor plane ax + by + cz + w = 0 in camera space, (a, b, c) the unit up normal, w the sensor's height above the
   * floor in metres. All zero while no floor has been found. */
  Vector4 floorClipPlane;
  uint32_t timestamp;  ///< Copied from the depth frame.
  uint32_t sequence;   ///< Copied from the depth frame.
};

class BodyTracker;

/** Everything a joint estimator gets for one frame. Images are in depth space unless noted. */
struct BodyEstimatorInput
{
  const Frame *depth;        ///< Depth in millimetres (Float), as from the pipeline.
  const Frame *ir;           ///< IR (Float) or 0 if not passed to process().
  const Frame *color;        ///< 1920x1080 BGRX or 0 if not passed to process().
  const Frame *undistorted;  ///< Depth undistorted to a pinhole image (Registration::undistortDepth), NOT depth space.
  const Registration *registration;
  const float *points;       ///< 512x424 camera-space points (x, y, z interleaved, metres), NaN where invalid.
  const unsigned char *bodyIndex; ///< 512x424, slot 0..5 or BODY_INDEX_NONE.
  const BodyTracker *tracker; ///< For coordinate mapping.
};

/** Pluggable joint estimator.
 * Called once per frame after segmentation. The bodies of the frame already have isTracked, trackingId, the box,
 * pixel count, centroid and height; the estimator writes Joint::position, confidence and state for the joints it
 * finds (others stay NotTracked) and may fill the extended keypoints and hand states. The tracker then fills depth
 * and colour positions and applies temporal filtering.
 */
class LIBFREENECT2_BODY_EXPORT BodyJointEstimator
{
public:
  virtual ~BodyJointEstimator();
  virtual void estimate(const BodyEstimatorInput &input, BodyFrame &frame) = 0;
};

class BodyTrackerImpl;

/** Person segmentation and skeleton tracking on the depth stream. Not thread-safe; call from one thread. */
class LIBFREENECT2_BODY_EXPORT BodyTracker
{
public:
  struct Config
  {
    float minDepth;       ///< Metres; nearer pixels are ignored. Default 0.5.
    float maxDepth;       ///< Metres; farther pixels are background. Default 4.5.
    bool backgroundModel; ///< Learn the static scene and drop it (furniture touching people). Default true.

    Config();
  };

  BodyTracker(const Freenect2Device::IrCameraParams &ir, const Freenect2Device::ColorCameraParams &color,
              const Config &config = Config());
  ~BodyTracker();

  /** Process one depth frame. Call for every depth frame in order: segmentation and IDs are temporal.
   * @param depth 512x424 Float depth in millimetres.
   * @param[out] frame Bodies and floor plane.
   * @param[out] bodyIndex 512x424 with bytes_per_pixel 1 (format set to Gray), or 0.
   * @param ir IR frame passed to the joint estimator, or 0.
   * @param color Colour frame passed to the joint estimator, or 0.
   * @return false if a frame has the wrong size.
   */
  bool process(const Frame *depth, BodyFrame &frame, Frame *bodyIndex = 0, const Frame *ir = 0, const Frame *color = 0);

  /** Use this estimator for joints (not owned, 0 = built-in placeholder that only places Head and SpineBase). */
  void setJointEstimator(BodyJointEstimator *estimator);

  /** Forget the learned background, floor and tracks. */
  void reset();

  CameraSpacePoint depthToCamera(float x, float y, float depth_mm) const;
  DepthSpacePoint cameraToDepth(const CameraSpacePoint &p) const;
  ColorSpacePoint cameraToColor(const CameraSpacePoint &p) const;

private:
  BodyTrackerImpl *impl_;

  BodyTracker(const BodyTracker &);
  BodyTracker &operator=(const BodyTracker &);
};

///@}
} /* namespace libfreenect2 */
#endif /* LIBFREENECT2_BODY_H_ */
