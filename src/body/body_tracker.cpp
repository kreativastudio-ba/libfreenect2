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

/** @file body_tracker.cpp Body index (person segmentation), floor plane, body slots. See doc/body_tracking.md. */

#include <libfreenect2/body.h>
#include <libfreenect2/registration.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace libfreenect2
{

static const int W = 512, H = 424, N = W * H;

Body::Body() { clear(); }

void Body::clear()
{
  trackingId = 0;
  isTracked = false;
  for (int j = 0; j < JointType_Count; ++j)
  {
    Joint &jt = joints[j];
    memset(&jt, 0, sizeof(jt));
    jt.type = j;
    jt.state = TrackingState_NotTracked;
    jointOrientations[j].type = (JointType)j;
    Vector4 identity = {0, 0, 0, 1};
    jointOrientations[j].orientation = identity;
  }
  handLeftState = handRightState = HandState_Unknown;
  handLeftConfidence = handRightConfidence = TrackingConfidence_Low;
  lean.x = lean.y = 0;
  leanTrackingState = TrackingState_NotTracked;
  clippedEdges = FrameEdge_None;
  boxLeft = boxTop = boxRight = boxBottom = 0;
  pixelCount = 0;
  centroid.x = centroid.y = centroid.z = 0;
  height = 0;
  handLeftKeypoints.clear();
  handRightKeypoints.clear();
  faceKeypoints.clear();
}

BodyJointEstimator::~BodyJointEstimator() {}

BodyTracker::Config::Config(): minDepth(0.5f), maxDepth(4.5f), backgroundModel(true) {}

class BodyTrackerImpl
{
public:
  Freenect2Device::IrCameraParams ir;
  BodyTracker::Config config;
  Registration registration;
  BodyJointEstimator *estimator;
  const BodyTracker *owner;

  std::vector<float> rays;   // per depth pixel: undistorted x/z, y/z (camera space, y up)
  std::vector<float> points; // per depth pixel: x, y, z
  std::vector<unsigned char> index;
  Frame undistorted;

  BodyTrackerImpl(const Freenect2Device::IrCameraParams &ir, const Freenect2Device::ColorCameraParams &color,
                  const BodyTracker::Config &config):
    ir(ir), config(config), registration(ir, color), estimator(0), owner(0), rays(N * 2), points(N * 3), index(N),
    undistorted(W, H, 4)
  {
    for (int v = 0; v < H; ++v)
      for (int u = 0; u < W; ++u)
      {
        float x, y;
        undistort(u, v, x, y);
        rays[(v * W + u) * 2] = x;
        rays[(v * W + u) * 2 + 1] = -y;
      }
  }

  // Inverse of the distortion model in Registration (Brown, k1 k2 k3 p1 p2): distorted pixel -> normalized pinhole ray (y down).
  void undistort(float u, float v, float &x, float &y) const
  {
    const float xd = (u - ir.cx) / ir.fx, yd = (v - ir.cy) / ir.fy;
    x = xd;
    y = yd;
    for (int i = 0; i < 20; ++i)
    {
      float r2 = x * x + y * y;
      float kr = 1 + ((ir.k3 * r2 + ir.k2) * r2 + ir.k1) * r2;
      float tx = ir.p2 * (r2 + 2 * x * x) + 2 * ir.p1 * x * y;
      float ty = ir.p1 * (r2 + 2 * y * y) + 2 * ir.p2 * x * y;
      x = (xd - tx) / kr;
      y = (yd - ty) / kr;
    }
  }

  void distort(float x, float y, float &u, float &v) const
  {
    float r2 = x * x + y * y;
    float kr = 1 + ((ir.k3 * r2 + ir.k2) * r2 + ir.k1) * r2;
    u = ir.fx * (x * kr + ir.p2 * (r2 + 2 * x * x) + 2 * ir.p1 * x * y) + ir.cx;
    v = ir.fy * (y * kr + ir.p1 * (r2 + 2 * y * y) + 2 * ir.p2 * x * y) + ir.cy;
  }

  bool process(const Frame *depth, BodyFrame &frame, Frame *bodyIndex, const Frame *irFrame, const Frame *color);
  void reset() {}
};

bool BodyTrackerImpl::process(const Frame *depth, BodyFrame &frame, Frame *bodyIndex, const Frame *irFrame, const Frame *color)
{
  if (!depth || depth->width != (size_t)W || depth->height != (size_t)H || depth->bytes_per_pixel != 4 ||
      (bodyIndex && (bodyIndex->width != (size_t)W || bodyIndex->height != (size_t)H || bodyIndex->bytes_per_pixel != 1)))
    return false;

  const float *d = (const float *)depth->data;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (int i = 0; i < N; ++i)
  {
    float z = d[i] * 0.001f;
    bool ok = z >= config.minDepth && z <= config.maxDepth;
    points[i * 3] = ok ? rays[i * 2] * z : nan;
    points[i * 3 + 1] = ok ? rays[i * 2 + 1] * z : nan;
    points[i * 3 + 2] = ok ? z : nan;
  }

  // shortcut: segmentation not implemented yet, no bodies.
  for (int b = 0; b < BODY_COUNT; ++b)
    frame.bodies[b].clear();
  memset(&index[0], BODY_INDEX_NONE, N);
  memset(&frame.floorClipPlane, 0, sizeof(frame.floorClipPlane));
  frame.timestamp = depth->timestamp;
  frame.sequence = depth->sequence;

  if (estimator)
  {
    registration.undistortDepth(depth, &undistorted);
    BodyEstimatorInput in = {depth, irFrame, color, &undistorted, &registration, &points[0], &index[0], owner};
    estimator->estimate(in, frame);
  }

  if (bodyIndex)
  {
    memcpy(bodyIndex->data, &index[0], N);
    bodyIndex->format = Frame::Gray;
    bodyIndex->timestamp = depth->timestamp;
    bodyIndex->sequence = depth->sequence;
  }
  return true;
}

BodyTracker::BodyTracker(const Freenect2Device::IrCameraParams &ir, const Freenect2Device::ColorCameraParams &color,
                         const Config &config):
  impl_(new BodyTrackerImpl(ir, color, config))
{
  impl_->owner = this;
}

BodyTracker::~BodyTracker() { delete impl_; }

bool BodyTracker::process(const Frame *depth, BodyFrame &frame, Frame *bodyIndex, const Frame *ir, const Frame *color)
{
  return impl_->process(depth, frame, bodyIndex, ir, color);
}

void BodyTracker::setJointEstimator(BodyJointEstimator *estimator) { impl_->estimator = estimator; }

void BodyTracker::reset() { impl_->reset(); }

CameraSpacePoint BodyTracker::depthToCamera(float x, float y, float depth_mm) const
{
  float rx, ry;
  impl_->undistort(x, y, rx, ry);
  float z = depth_mm * 0.001f;
  CameraSpacePoint p = {rx * z, -ry * z, z};
  return p;
}

DepthSpacePoint BodyTracker::cameraToDepth(const CameraSpacePoint &p) const
{
  DepthSpacePoint d = {-1, -1};
  if (p.z > 0)
    impl_->distort(p.x / p.z, -p.y / p.z, d.x, d.y);
  return d;
}

ColorSpacePoint BodyTracker::cameraToColor(const CameraSpacePoint &p) const
{
  ColorSpacePoint c = {-1, -1};
  if (!(p.z > 0))
    return c;
  // Registration::apply() takes undistorted depth pixel coordinates.
  const Freenect2Device::IrCameraParams &ir = impl_->ir;
  int x = (int)floorf(p.x / p.z * ir.fx + ir.cx + 0.5f), y = (int)floorf(-p.y / p.z * ir.fy + ir.cy + 0.5f);
  if (x >= 0 && x < W && y >= 0 && y < H)
    impl_->registration.apply(x, y, p.z * 1000, c.x, c.y);
  return c;
}

} /* namespace libfreenect2 */
