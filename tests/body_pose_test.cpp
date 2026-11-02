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

/** @file body_pose_test.cpp The skeleton stage of PoseJointEstimator on made-up keypoints (no network, no Kinect):
 * joint placement, bone fitting under occlusion, tracking states, filtering, orientations and hand states. */

#include "pose_skeleton.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace libfreenect2;
using namespace libfreenect2::pose;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); ++failures; } } while (0)

struct P { float x, y, z; };

// A person standing 2.5 m away, facing the sensor, arms hanging slightly out. +X is the sensor's left, which is the
// person's right when they face it, so their left side is at -X.
static void person(P *kp)
{
  for (int k = 0; k < KP_COUNT; ++k)
    kp[k].x = kp[k].y = 0, kp[k].z = 2.5f;
  P set[][2] = {
    {{-0.19f, 0.45f, 2.5f}, {0.19f, 0.45f, 2.5f}},  // shoulders (L, R)
    {{-0.25f, 0.17f, 2.5f}, {0.25f, 0.17f, 2.5f}},  // elbows: upper arm 0.2862
    {{-0.28f, -0.08f, 2.45f}, {0.28f, -0.08f, 2.45f}}, // wrists
    {{-0.10f, -0.05f, 2.5f}, {0.10f, -0.05f, 2.5f}},  // hips
    {{-0.11f, -0.47f, 2.5f}, {0.11f, -0.47f, 2.5f}},  // knees
    {{-0.11f, -0.88f, 2.5f}, {0.11f, -0.88f, 2.5f}},  // ankles
  };
  int idx[] = {KP_LSHOULDER, KP_LELBOW, KP_LWRIST, KP_LHIP, KP_LKNEE, KP_LANKLE};
  for (int i = 0; i < 6; ++i)
    kp[idx[i]] = set[i][0], kp[idx[i] + 1] = set[i][1];
  P head = {0, 0.68f, 2.45f};
  for (int k = 0; k <= KP_REAR; ++k)
    kp[k] = head;
  for (int s = 0; s < 2; ++s)
  {
    float sx = s ? 1.0f : -1.0f;
    P toe = {sx * 0.11f, -0.95f, 2.4f};
    kp[s ? KP_RBIGTOE : KP_LBIGTOE] = kp[s ? KP_RSMALLTOE : KP_LSMALLTOE] = toe;
    // An open hand hanging down from the wrist: fingers straight down.
    int hb = s ? KP_RHAND : KP_LHAND;
    P w = kp[KP_LWRIST + s];
    kp[hb] = w;
    for (int f = 0; f < 5; ++f)
      for (int j = 0; j < 4; ++j)
      {
        P q = {w.x + sx * (f - 2) * 0.012f, w.y - 0.04f - 0.03f * j - (f ? 0.03f : 0), w.z};
        kp[hb + 1 + 4 * f + j] = q;
      }
  }
}

// Keypoints as the estimator would make them: ray through the point, surface depth a bit in front of the joint.
static void observe(const P *pt, Keypoint *kp, float conf)
{
  for (int k = 0; k < KP_COUNT; ++k)
  {
    kp[k].rx = pt[k].x / pt[k].z;
    kp[k].ry = pt[k].y / pt[k].z;
    kp[k].u = 256 + 365 * kp[k].rx;
    kp[k].v = 212 - 365 * kp[k].ry;
    kp[k].conf = conf;
    float off = k == KP_LSHOULDER || k == KP_RSHOULDER ? 0.045f : k == KP_LELBOW || k == KP_RELBOW ? 0.035f
              : k == KP_LWRIST || k == KP_RWRIST ? 0.025f : k == KP_LHIP || k == KP_RHIP ? 0.07f
              : k == KP_LKNEE || k == KP_RKNEE ? 0.045f : k == KP_LANKLE || k == KP_RANKLE ? 0.035f
              : k >= KP_LHAND ? 0.01f : 0.02f;
    kp[k].z = pt[k].z - off;
    kp[k].zAny = 0;
  }
}

static float dist(const Joint &j, const P &p)
{
  return std::sqrt((j.position.x - p.x) * (j.position.x - p.x) + (j.position.y - p.y) * (j.position.y - p.y) +
                   (j.position.z - p.z) * (j.position.z - p.z));
}

static void testPlacement()
{
  P pt[KP_COUNT];
  person(pt);
  Keypoint kp[KP_COUNT];
  observe(pt, kp, 0.9f);
  Skeleton sk;
  Body body;
  for (int i = 0; i < 30; ++i)
    sk.update(kp, 2.5f, 1 / 30.0f, true, false, body);
  // Expected: the keypoints, except that shoulders sit 2 cm further out and hips 6 cm lower, 4.5 cm deeper and 1.5 cm
  // further in than the landmarks (the corrections measured on the synthetic data); the person faces the sensor.
  struct { int joint, kp; float dx, dy, dz; } direct[] = {
    {JointType_ShoulderLeft, KP_LSHOULDER, -0.02f, 0, 0}, {JointType_ElbowRight, KP_RELBOW, 0, 0, 0},
    {JointType_WristLeft, KP_LWRIST, 0, 0, 0}, {JointType_KneeRight, KP_RKNEE, 0, 0, 0},
    {JointType_AnkleLeft, KP_LANKLE, 0, 0, 0}, {JointType_HipRight, KP_RHIP, -0.015f, -0.06f, 0.045f}};
  for (size_t i = 0; i < sizeof(direct) / sizeof(direct[0]); ++i)
  {
    P want = {pt[direct[i].kp].x + direct[i].dx, pt[direct[i].kp].y + direct[i].dy, pt[direct[i].kp].z + direct[i].dz};
    float d = dist(body.joints[direct[i].joint], want);
    CHECK(d < 0.02f, "joint %d is %.3f m off", direct[i].joint, d);
    CHECK(body.joints[direct[i].joint].state == TrackingState_Tracked, "joint %d not tracked", direct[i].joint);
  }
  P mid = {0, 0.45f + 0.055f, 2.5f + 0.02f};
  CHECK(dist(body.joints[JointType_SpineShoulder], mid) < 0.02f, "SpineShoulder off");
  CHECK(std::fabs(sk.boneLength(Skeleton::UpperArm) - 0.2862f) < 0.01f, "upper arm learned %.3f", sk.boneLength(Skeleton::UpperArm));
  CHECK(body.handLeftState == HandState_Open && body.handRightState == HandState_Open, "hands not open: %d %d",
        body.handLeftState, body.handRightState);
  CHECK(body.handLeftKeypoints.size() == 21 && body.faceKeypoints.empty() && body.bodyKeypoints.size() == 23,
        "extended keypoint counts");
  // Upright, facing the sensor: the spine's orientation is the identity.
  Vector4 q = body.jointOrientations[JointType_SpineMid].orientation;
  CHECK(std::fabs(std::fabs(q.w) - 1) < 0.02f, "SpineMid orientation (%.3f %.3f %.3f %.3f)", q.x, q.y, q.z, q.w);
  Vector4 leaf = body.jointOrientations[JointType_Head].orientation;
  CHECK(leaf.x == 0 && leaf.y == 0 && leaf.z == 0 && leaf.w == 0, "leaf orientation not zero");
  // Elbow orientation: Y along the forearm (pointing down), unit quaternion.
  Vector4 e = body.jointOrientations[JointType_ElbowLeft].orientation;
  CHECK(std::fabs(e.x * e.x + e.y * e.y + e.z * e.z + e.w * e.w - 1) < 1e-3f, "elbow quaternion not unit");
}

// The elbow goes behind the torso: the network still finds it (lower confidence) but the depth at its pixel is the
// chest, 15 cm in front. The bone lengths learned before must keep it in place.
static void testOcclusion()
{
  P pt[KP_COUNT];
  person(pt);
  pt[KP_LELBOW].x = -0.15f, pt[KP_LELBOW].y = 0.20f, pt[KP_LELBOW].z = 2.62f; // upper arm still 0.28
  P w = {-0.15f, -0.04f, 2.55f}; // forearm 0.25; the hand moves with the wrist
  for (int k = KP_LHAND; k < KP_RHAND; ++k)
    pt[k].x += w.x - pt[KP_LWRIST].x, pt[k].y += w.y - pt[KP_LWRIST].y, pt[k].z += w.z - pt[KP_LWRIST].z;
  pt[KP_LWRIST] = w;
  Keypoint kp[KP_COUNT];
  Skeleton sk;
  Body body;
  P clean[KP_COUNT];
  person(clean);
  observe(clean, kp, 0.9f);
  for (int i = 0; i < 30; ++i)
    sk.update(kp, 2.5f, 1 / 30.0f, false, false, body);
  // Move there smoothly, seen properly, then occlude.
  for (int i = 1; i <= 20; ++i)
  {
    P mix[KP_COUNT];
    for (int k = 0; k < KP_COUNT; ++k)
    {
      float t = i / 20.0f;
      mix[k].x = clean[k].x + (pt[k].x - clean[k].x) * t;
      mix[k].y = clean[k].y + (pt[k].y - clean[k].y) * t;
      mix[k].z = clean[k].z + (pt[k].z - clean[k].z) * t;
    }
    observe(mix, kp, 0.9f);
    sk.update(kp, 2.5f, 1 / 30.0f, false, false, body);
  }
  observe(pt, kp, 0.9f);
  kp[KP_LELBOW].conf = 0.35f;
  kp[KP_LELBOW].z = 2.5f - 0.02f; // the chest surface
  for (int i = 0; i < 90; ++i) // three seconds hidden
    sk.update(kp, 2.5f, 1 / 30.0f, false, false, body);
  float d = dist(body.joints[JointType_ElbowLeft], pt[KP_LELBOW]);
  CHECK(d < 0.06f, "occluded elbow %.3f m off (z %.3f, want %.3f)", d, body.joints[JointType_ElbowLeft].position.z, pt[KP_LELBOW].z);
  CHECK(body.joints[JointType_ElbowLeft].state == TrackingState_Inferred, "occluded elbow state %d", body.joints[JointType_ElbowLeft].state);
  // Below the Inferred threshold: NotTracked.
  kp[KP_LKNEE].conf = 0.05f;
  sk.update(kp, 2.5f, 1 / 30.0f, false, false, body);
  CHECK(body.joints[JointType_KneeLeft].state == TrackingState_NotTracked, "knee state %d", body.joints[JointType_KneeLeft].state);
}

static void testFilter()
{
  P pt[KP_COUNT];
  person(pt);
  Keypoint kp[KP_COUNT];
  Skeleton sk;
  Body body;
  srand(1);
  double raw = 0, filtered = 0;
  float last = 0;
  for (int i = 0; i < 200; ++i)
  {
    observe(pt, kp, 0.9f);
    float n = ((rand() % 2001) - 1000) / 1000.0f * 0.01f; // +-1 cm depth noise on the head
    for (int k = 0; k <= KP_REAR; ++k)
      kp[k].z += n;
    sk.update(kp, 2.5f, 1 / 30.0f, true, false, body);
    float z = body.joints[JointType_Head].position.z;
    if (i > 50)
      raw += n * n, filtered += (z - last) * (z - last);
    last = z;
  }
  CHECK(filtered < 0.25 * raw, "filter barely smooths: %.2e vs %.2e", filtered, raw);
}

static void hand(Keypoint *h, const bool ext[4])
{
  // 2D hand, wrist at the origin, fingers up (-v). Curled fingers fold back towards the palm.
  memset(h, 0, sizeof(Keypoint) * HAND_KEYPOINT_COUNT);
  for (int i = 0; i < HAND_KEYPOINT_COUNT; ++i)
    h[i].conf = 0.8f;
  for (int j = 0; j < 4; ++j)
    h[1 + j].u = -20 - 6.0f * j, h[1 + j].v = -10 - 6.0f * j;
  for (int f = 0; f < 4; ++f)
  {
    float x = -12 + 8.0f * f;
    int b = 5 + 4 * f;
    h[b].u = x, h[b].v = -40;                          // MCP
    h[b + 1].u = x, h[b + 1].v = -55;                  // PIP
    if (ext[f])
      h[b + 2].u = x, h[b + 2].v = -65, h[b + 3].u = x, h[b + 3].v = -73;
    else
      h[b + 2].u = x, h[b + 2].v = -45, h[b + 3].u = x, h[b + 3].v = -35;
  }
}

static void testHands()
{
  Keypoint h[HAND_KEYPOINT_COUNT];
  TrackingConfidence c;
  bool open[4] = {true, true, true, true}, fist[4] = {false, false, false, false}, lasso[4] = {true, true, false, false},
       point[4] = {true, false, false, false};
  hand(h, open);
  CHECK(classifyHand(h, 0.3f, c) == HandState_Open, "open");
  hand(h, fist);
  CHECK(classifyHand(h, 0.3f, c) == HandState_Closed, "closed");
  hand(h, lasso);
  CHECK(classifyHand(h, 0.3f, c) == HandState_Lasso, "lasso");
  hand(h, point);
  CHECK(classifyHand(h, 0.3f, c) == HandState_Lasso, "pointing counts as lasso");
  for (int i = 0; i < HAND_KEYPOINT_COUNT; ++i)
    h[i].conf = 0.1f;
  CHECK(classifyHand(h, 0.3f, c) == HandState_Unknown, "unsure hand");
}

int main()
{
  testPlacement();
  testOcclusion();
  testFilter();
  testHands();
  printf(failures ? "%d failure(s)\n" : "ok\n", failures);
  return failures ? 1 : 0;
}
