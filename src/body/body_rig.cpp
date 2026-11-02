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

/** @file body_rig.cpp RigSolver: Body joints -> local bone rotations of a T-pose humanoid; BVH and JSON export. */

#include <libfreenect2/body_rig.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace libfreenect2
{

namespace
{

const float PI = 3.14159265f;
const float DEG = PI / 180;

// ---------------------------------------------------------------------------------------------------------------
// Vectors and quaternions.

struct V
{
  float x, y, z;
};
V v3(float x, float y, float z) { V v = {x, y, z}; return v; }
V operator+(V a, V b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
V operator-(V a, V b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
V operator*(V a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V cross(V a, V b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
float len(V a) { return std::sqrt(dot(a, a)); }
V norm(V a, V fallback = v3(0, 1, 0))
{
  float l = len(a);
  return l > 1e-6f ? a * (1 / l) : fallback;
}
V lerp(V a, V b, float t) { return a + (b - a) * t; }
V mirror(V a) { return v3(-a.x, a.y, a.z); }
// Component of a perpendicular to unit n.
V perp(V a, V n) { return a - n * dot(a, n); }
float clampf(float v, float lo, float hi) { return std::min(hi, std::max(lo, v)); }
float angle(V a, V b) { return std::atan2(len(cross(a, b)), dot(a, b)); }

struct Q
{
  float x, y, z, w;
};
const Q QI = {0, 0, 0, 1};
Q q4(float x, float y, float z, float w) { Q q = {x, y, z, w}; return q; }
Q operator*(Q a, Q b)
{
  return q4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}
Q conj(Q q) { return q4(-q.x, -q.y, -q.z, q.w); }
float qdot(Q a, Q b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
Q qnorm(Q q)
{
  float l = std::sqrt(qdot(q, q));
  return l > 1e-9f ? q4(q.x / l, q.y / l, q.z / l, q.w / l) : QI;
}
V rot(Q q, V v)
{
  V u = v3(q.x, q.y, q.z);
  V t = cross(u, v) * 2;
  return v + t * q.w + cross(u, t);
}
Q axisAngle(V axis, float a)
{
  float s = std::sin(a / 2);
  return q4(axis.x * s, axis.y * s, axis.z * s, std::cos(a / 2));
}
// Smallest rotation taking unit a to unit b.
Q fromTo(V a, V b)
{
  float d = dot(a, b);
  if (d < -0.99999f)
  {
    V axis = norm(cross(v3(1, 0, 0), a), v3(0, 0, 1));
    if (len(cross(v3(1, 0, 0), a)) < 1e-3f)
      axis = norm(cross(v3(0, 1, 0), a));
    return axisAngle(axis, PI);
  }
  V c = cross(a, b);
  return qnorm(q4(c.x, c.y, c.z, 1 + d));
}
Q slerp(Q a, Q b, float t)
{
  float d = qdot(a, b);
  if (d < 0)
    b = q4(-b.x, -b.y, -b.z, -b.w), d = -d;
  if (d > 0.9995f)
    return qnorm(q4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t));
  float th = std::acos(d), s = std::sin(th);
  float wa = std::sin((1 - t) * th) / s, wb = std::sin(t * th) / s;
  return q4(a.x * wa + b.x * wb, a.y * wa + b.y * wb, a.z * wa + b.z * wb, a.w * wa + b.w * wb);
}
float qangle(Q a, Q b) { return 2 * std::acos(std::min(1.0f, std::fabs(qdot(a, b)))); }

// Rotation matrix with columns x, y, z (orthonormal) to quaternion.
Q fromColumns(V x, V y, V z)
{
  float m00 = x.x, m01 = y.x, m02 = z.x, m10 = x.y, m11 = y.y, m12 = z.y, m20 = x.z, m21 = y.z, m22 = z.z;
  float tr = m00 + m11 + m22;
  Q q;
  if (tr > 0)
  {
    float s = std::sqrt(tr + 1) * 2;
    q = q4((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
  }
  else if (m00 > m11 && m00 > m22)
  {
    float s = std::sqrt(1 + m00 - m11 - m22) * 2;
    q = q4(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
  }
  else if (m11 > m22)
  {
    float s = std::sqrt(1 + m11 - m00 - m22) * 2;
    q = q4((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
  }
  else
  {
    float s = std::sqrt(1 + m22 - m00 - m11) * 2;
    q = q4((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
  }
  return qnorm(q);
}

// The rotation that takes the rest axes (primary a, secondary s) to the observed ones (primary p exactly, secondary
// h as far as it is perpendicular to p). a, s unit; s need not be perpendicular to a.
Q frameRot(V a, V s, V p, V h)
{
  V e2 = norm(perp(s, a)), e3 = cross(a, e2);
  V f1 = norm(p, a), f2 = perp(h, f1);
  if (len(f2) < 1e-4f)
    return fromTo(a, f1);
  f2 = norm(f2);
  V f3 = cross(f1, f2);
  // R = F E^T: columns of R are F applied to the unit axes.
  V c0 = f1 * a.x + f2 * e2.x + f3 * e3.x, c1 = f1 * a.y + f2 * e2.y + f3 * e3.y, c2 = f1 * a.z + f2 * e2.z + f3 * e3.z;
  return fromColumns(c0, c1, c2);
}

// Global rotation that turns the parent's frame minimally so that rest axis a points along p.
Q swingFrom(Q parent, V a, V p) { return fromTo(rot(parent, a), norm(p, rot(parent, a))) * parent; }

// q = swing * twist about unit axis a; limit both angles.
Q limitSwingTwist(Q q, V a, float maxSwing, float maxTwist)
{
  V u = v3(q.x, q.y, q.z);
  V pr = a * dot(u, a);
  Q twist = qnorm(q4(pr.x, pr.y, pr.z, q.w));
  if (std::fabs(pr.x) + std::fabs(pr.y) + std::fabs(pr.z) + std::fabs(q.w) < 1e-6f)
    twist = QI;
  Q swing = q * conj(twist);
  if (swing.w < 0)
    swing = q4(-swing.x, -swing.y, -swing.z, -swing.w);
  if (twist.w < 0)
    twist = q4(-twist.x, -twist.y, -twist.z, -twist.w);
  float sa = 2 * std::acos(std::min(1.0f, swing.w)), ta = 2 * std::acos(std::min(1.0f, twist.w));
  if (sa > maxSwing)
    swing = slerp(QI, swing, maxSwing / sa);
  if (ta > maxTwist)
    twist = slerp(QI, twist, maxTwist / ta);
  return swing * twist;
}

Vector4 toV4(Q q) { Vector4 v = {q.x, q.y, q.z, q.w}; return v; }
Q fromV4(const Vector4 &v) { return q4(v.x, v.y, v.z, v.w); }
RigVector toRV(V v) { RigVector r = {v.x, v.y, v.z}; return r; }
V fromRV(const RigVector &r) { return v3(r.x, r.y, r.z); }

// ---------------------------------------------------------------------------------------------------------------
// Bones.

const int PARENT[RIG_BONE_COUNT] = {
  -1, RigBone_Hips, RigBone_Spine, RigBone_Chest, RigBone_UpperChest, RigBone_Neck,
  RigBone_UpperChest, RigBone_LeftShoulder, RigBone_LeftUpperArm, RigBone_LeftLowerArm,
  RigBone_UpperChest, RigBone_RightShoulder, RigBone_RightUpperArm, RigBone_RightLowerArm,
  RigBone_Hips, RigBone_LeftUpperLeg, RigBone_LeftLowerLeg, RigBone_LeftFoot,
  RigBone_Hips, RigBone_RightUpperLeg, RigBone_RightLowerLeg, RigBone_RightFoot,
  RigBone_LeftHand, 22, 23, RigBone_LeftHand, 25, 26, RigBone_LeftHand, 28, 29, RigBone_LeftHand, 31, 32,
  RigBone_LeftHand, 34, 35,
  RigBone_RightHand, 37, 38, RigBone_RightHand, 40, 41, RigBone_RightHand, 43, 44, RigBone_RightHand, 46, 47,
  RigBone_RightHand, 49, 50};

const char *const NAMES[RIG_BONE_COUNT] = {
  "Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
  "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand", "RightShoulder", "RightUpperArm", "RightLowerArm",
  "RightHand", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes", "RightUpperLeg", "RightLowerLeg", "RightFoot",
  "RightToes",
  "LeftThumbProximal", "LeftThumbIntermediate", "LeftThumbDistal", "LeftIndexProximal", "LeftIndexIntermediate",
  "LeftIndexDistal", "LeftMiddleProximal", "LeftMiddleIntermediate", "LeftMiddleDistal", "LeftRingProximal",
  "LeftRingIntermediate", "LeftRingDistal", "LeftLittleProximal", "LeftLittleIntermediate", "LeftLittleDistal",
  "RightThumbProximal", "RightThumbIntermediate", "RightThumbDistal", "RightIndexProximal", "RightIndexIntermediate",
  "RightIndexDistal", "RightMiddleProximal", "RightMiddleIntermediate", "RightMiddleDistal", "RightRingProximal",
  "RightRingIntermediate", "RightRingDistal", "RightLittleProximal", "RightLittleIntermediate", "RightLittleDistal"};

const char *const MIXAMO[RIG_BONE_COUNT] = {
  "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
  "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "RightShoulder", "RightArm", "RightForeArm", "RightHand",
  "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
  "LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3", "LeftHandIndex1", "LeftHandIndex2", "LeftHandIndex3",
  "LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3", "LeftHandRing1", "LeftHandRing2", "LeftHandRing3",
  "LeftHandPinky1", "LeftHandPinky2", "LeftHandPinky3",
  "RightHandThumb1", "RightHandThumb2", "RightHandThumb3", "RightHandIndex1", "RightHandIndex2", "RightHandIndex3",
  "RightHandMiddle1", "RightHandMiddle2", "RightHandMiddle3", "RightHandRing1", "RightHandRing2", "RightHandRing3",
  "RightHandPinky1", "RightHandPinky2", "RightHandPinky3"};

int fingerBone(int side, int finger, int seg) { return RigBone_LeftThumbProximal + side * 15 + finger * 3 + seg; }

// Rest direction of a bone's primary axis (side 0 = left, +X).
V fingerRest(int side, int finger)
{
  float s = side ? -1.0f : 1.0f;
  return finger == 0 ? norm(v3(s, 0, 1)) : v3(s, 0, 0);
}

// Nose, eyes (left, right), ears (left, right) relative to the Head joint in the head's rest frame (x left, y along
// Neck -> Head, z forward): medians of the synthetic ground truth (body/synth, MakeHuman bodies).
const float FACE_MODEL[5][3] = {{0, -0.086f, 0.108f}, {0.0285f, -0.045f, 0.087f}, {-0.0285f, -0.045f, 0.087f},
                                {0.092f, -0.036f, -0.018f}, {-0.092f, -0.036f, -0.018f}};
const float SURE = 0.5f;  // confidence of a measurement good enough for bone lengths

// ---------------------------------------------------------------------------------------------------------------
// Camera space -> rig space.

struct Xf
{
  V r[3]; // rows
  V t;
  V apply(V p) const { return v3(dot(r[0], p), dot(r[1], p), dot(r[2], p)) + t; }
};

Xf floorXf(const Vector4 &f)
{
  Xf x;
  V n = v3(f.x, f.y, f.z);
  float w = f.w;
  if (len(n) < 0.5f)
    n = v3(0, 1, 0), w = 0;
  n = norm(n);
  V z = norm(perp(v3(0, 0, -1), n), v3(0, 0, -1));
  x.r[0] = cross(n, z);
  x.r[1] = n;
  x.r[2] = z;
  x.t = v3(0, w, 0);
  return x;
}

// One frame of measurements in rig space; c* are confidences 0..1 (0 = not seen).
struct Obs
{
  V j[JointType_Count];
  float cj[JointType_Count];
  V k[BODY_KEYPOINT_COUNT];
  float ck[BODY_KEYPOINT_COUNT];
  V h[2][HAND_KEYPOINT_COUNT];
  float ch[2][HAND_KEYPOINT_COUNT];
  V camO, camX, camY, camZ; // the sensor's origin and axes (camera space x, y, z) in rig space
  bool any;
};

float confOf(const Joint &j)
{
  return j.state == TrackingState_NotTracked ? 0 : j.state == TrackingState_Tracked ? std::max(j.confidence, SURE)
                                                                                    : std::min(j.confidence, 0.45f) * 0.5f;
}

void toObs(const Body &b, const Xf &x, Obs &o)
{
  memset(&o, 0, sizeof(o));
  o.camO = x.apply(v3(0, 0, 0));
  o.camX = x.apply(v3(1, 0, 0)) - o.camO, o.camY = x.apply(v3(0, 1, 0)) - o.camO, o.camZ = x.apply(v3(0, 0, 1)) - o.camO;
  o.any = b.isTracked;
  if (!b.isTracked)
    return;
  for (int i = 0; i < JointType_Count; ++i)
  {
    const Joint &j = b.joints[i];
    o.j[i] = x.apply(v3(j.position.x, j.position.y, j.position.z));
    o.cj[i] = confOf(j);
  }
  if (b.bodyKeypoints.size() == (size_t)BODY_KEYPOINT_COUNT)
    for (int i = 0; i < BODY_KEYPOINT_COUNT; ++i)
    {
      const Joint &j = b.bodyKeypoints[i];
      o.k[i] = x.apply(v3(j.position.x, j.position.y, j.position.z));
      o.ck[i] = confOf(j);
    }
  const std::vector<Joint> *hands[2] = {&b.handLeftKeypoints, &b.handRightKeypoints};
  for (int s = 0; s < 2; ++s)
    if (hands[s]->size() == (size_t)HAND_KEYPOINT_COUNT)
      for (int i = 0; i < HAND_KEYPOINT_COUNT; ++i)
      {
        const Joint &j = (*hands[s])[i];
        o.h[s][i] = x.apply(v3(j.position.x, j.position.y, j.position.z));
        o.ch[s][i] = confOf(j);
      }
}

// Rotate (about the origin) and lift every point of an observation.
void transformObs(Obs &o, Q r, float dy)
{
  for (int i = 0; i < JointType_Count; ++i)
    o.j[i] = rot(r, o.j[i]) - v3(0, dy, 0);
  for (int i = 0; i < BODY_KEYPOINT_COUNT; ++i)
    o.k[i] = rot(r, o.k[i]) - v3(0, dy, 0);
  for (int s = 0; s < 2; ++s)
    for (int i = 0; i < HAND_KEYPOINT_COUNT; ++i)
      o.h[s][i] = rot(r, o.h[s][i]) - v3(0, dy, 0);
  o.camO = rot(r, o.camO) - v3(0, dy, 0);
  o.camX = rot(r, o.camX), o.camY = rot(r, o.camY), o.camZ = rot(r, o.camZ);
}

enum Kp { K_NOSE = 0, K_LEYE, K_REYE, K_LEAR, K_REAR, K_LBIGTOE = 17, K_LSMALLTOE, K_LHEEL, K_RBIGTOE, K_RSMALLTOE, K_RHEEL };

// Frames derived from the measurements, shared by calibration and solving.
struct Frames
{
  Q hips, chest;
  float torsoConf;
};

Frames torsoFrames(const Obs &o)
{
  Frames f;
  V up = o.j[JointType_SpineShoulder] - o.j[JointType_SpineBase];
  V shX = o.j[JointType_ShoulderLeft] - o.j[JointType_ShoulderRight];
  V hipX = o.j[JointType_HipLeft] - o.j[JointType_HipRight];
  // Hidden hips (a desk) are guesses: lean on the shoulder line.
  float wh = clampf((std::min(o.cj[JointType_HipLeft], o.cj[JointType_HipRight]) - 0.1f) / 0.3f, 0, 1);
  hipX = norm(hipX, v3(1, 0, 0)) * wh + norm(shX, v3(1, 0, 0)) * (1 - wh);
  f.hips = frameRot(v3(0, 1, 0), v3(1, 0, 0), up, hipX);
  f.chest = frameRot(v3(0, 1, 0), v3(1, 0, 0), up, shX);
  f.torsoConf = std::min(std::min(o.cj[JointType_SpineShoulder], o.cj[JointType_SpineBase]),
                         std::min(o.cj[JointType_ShoulderLeft], o.cj[JointType_ShoulderRight]));
  return f;
}

// Hand frame from the hand keypoints: primary wrist -> middle knuckle, secondary index knuckle - little knuckle
// (rest +Z: palms down, thumbs forward). Falls back on the SDK joints.
bool handFrame(const Obs &o, int s, Q &g, float &conf)
{
  const V *h = o.h[s];
  const float *c = o.ch[s];
  V a = s ? v3(-1, 0, 0) : v3(1, 0, 0);
  float ck = std::min(std::min(c[0], c[9]), std::min(c[5], c[17]));
  // Any confidence: callers fade the hand in by it (a threshold here would make the forearm's twist jump).
  if (ck > 0.02f)
  {
    g = frameRot(a, v3(0, 0, 1), h[9] - h[0], h[5] - h[17]);
    conf = ck;
    return true;
  }
  int o4 = s ? 4 : 0;
  float cs = std::min(std::min(o.cj[JointType_WristLeft + o4], o.cj[JointType_HandLeft + o4]),
                      o.cj[s ? JointType_ThumbRight : JointType_ThumbLeft]);
  if (cs > 0.25f)
  {
    V p = o.j[JointType_HandLeft + o4] - o.j[JointType_WristLeft + o4];
    g = frameRot(a, v3(0, 0, 1), p, o.j[s ? JointType_ThumbRight : JointType_ThumbLeft] - o.j[JointType_HandLeft + o4]);
    conf = cs * 0.5f;
    return true;
  }
  return false;
}

// Foot frame from heel and toes: primary heel -> toes (rest +Z), secondary big toe - small toe (rest towards the
// body's middle: -X for the left foot).
bool footFrame(const Obs &o, int s, Q &g, float &conf)
{
  int b = s ? K_RBIGTOE : K_LBIGTOE;
  float c = std::min(std::min(o.ck[b], o.ck[b + 1]), o.ck[b + 2]);
  if (c < 0.25f)
    return false;
  V toe = (o.k[b] + o.k[b + 1]) * 0.5f;
  g = frameRot(v3(0, 0, 1), v3(s ? 1.0f : -1.0f, 0, 0), toe - o.k[b + 2], o.k[b] - o.k[b + 1]);
  conf = c;
  return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Calibration: medians of measurements; the skeleton from them.

enum Scalar { S_TORSO, S_NECK, S_HEAD, S_UARM, S_FARM, S_HAND, S_THIGH, S_SHIN, S_FOOT, S_FINGER, S_COUNT = S_FINGER + 15 };
enum Vec { V_SHOULDER, V_HIP, V_TOE, V_HEEL, V_PALM, V_MCP, V_COUNT = V_MCP + 5 };

// Defaults of a 1.75 m adult (torso 0.5 m), scaled by the measured torso.
const float DEF_S[S_FINGER] = {0.50f, 0.10f, 0.14f, 0.29f, 0.25f, 0.09f, 0.42f, 0.41f, 0.17f};
const float DEF_FINGER[15] = {0.045f, 0.035f, 0.03f, 0.042f, 0.025f, 0.02f, 0.046f, 0.03f, 0.022f,
                              0.043f, 0.028f, 0.02f, 0.034f, 0.02f, 0.018f};
const float DEF_V[V_COUNT][3] = {{0.18f, -0.055f, -0.02f}, {0.09f, 0, 0}, {0, -0.05f, 0.16f}, {0, -0.05f, -0.06f},
                                 {0.045f, 0, 0}, {0.03f, -0.01f, 0.025f}, {0.09f, 0, 0.025f}, {0.09f, 0, 0},
                                 {0.085f, 0, -0.02f}, {0.075f, 0, -0.04f}};

struct Calib
{
  std::vector<float> s[S_COUNT];
  std::vector<float> v[V_COUNT][3];
  std::vector<float> ankleY; // ankle heights above the floor (when it is known)
  int frames;
  bool floorKnown;
  Calib(): frames(0), floorKnown(false) {}

  void add(int i, float x)
  {
    if (x > 0.005f && x < 1.5f)
      s[i].push_back(x);
  }
  void addV(int i, V a)
  {
    v[i][0].push_back(a.x), v[i][1].push_back(a.y), v[i][2].push_back(a.z);
  }
  static float median(std::vector<float> m, float fallback, size_t minCount = 5)
  {
    if (m.size() < minCount)
      return fallback;
    std::nth_element(m.begin(), m.begin() + m.size() / 2, m.end());
    return m[m.size() / 2];
  }

  void measure(const Obs &o)
  {
    if (!o.any)
      return;
    const V *j = o.j;
    const float *c = o.cj;
    Frames f = torsoFrames(o);
    bool counted = false;
    if (f.torsoConf >= SURE)
    {
      add(S_TORSO, len(j[JointType_SpineShoulder] - j[JointType_SpineBase]));
      addV(V_SHOULDER, rot(conj(f.chest), j[JointType_ShoulderLeft] - j[JointType_SpineShoulder]));
      addV(V_SHOULDER, mirror(rot(conj(f.chest), j[JointType_ShoulderRight] - j[JointType_SpineShoulder])));
      counted = true;
    }
    if (std::min(c[JointType_HipLeft], c[JointType_HipRight]) >= SURE && f.torsoConf >= SURE)
    {
      addV(V_HIP, rot(conj(f.hips), j[JointType_HipLeft] - j[JointType_SpineBase]));
      addV(V_HIP, mirror(rot(conj(f.hips), j[JointType_HipRight] - j[JointType_SpineBase])));
    }
    if (std::min(c[JointType_Neck], c[JointType_SpineShoulder]) >= SURE)
      add(S_NECK, len(j[JointType_Neck] - j[JointType_SpineShoulder]));
    if (std::min(c[JointType_Neck], c[JointType_Head]) >= SURE)
      add(S_HEAD, len(j[JointType_Head] - j[JointType_Neck]));
    const int pairs[][3] = {{JointType_ShoulderLeft, JointType_ElbowLeft, S_UARM}, {JointType_ElbowLeft, JointType_WristLeft, S_FARM},
                            {JointType_HipLeft, JointType_KneeLeft, S_THIGH}, {JointType_KneeLeft, JointType_AnkleLeft, S_SHIN}};
    for (int s = 0; s < 2; ++s)
    {
      int o4 = s * 4;
      for (int p = 0; p < 4; ++p)
        if (std::min(c[pairs[p][0] + o4], c[pairs[p][1] + o4]) >= SURE)
          add(pairs[p][2], len(j[pairs[p][1] + o4] - j[pairs[p][0] + o4]));
      Q g;
      float conf;
      if (handFrame(o, s, g, conf) && conf >= SURE)
      {
        const V *h = o.h[s];
        if (o.ch[s][0] > 0) // hand keypoints, not the SDK fallback
        {
          add(S_HAND, len(h[9] - h[0]));
          for (int fi = 0; fi < 5; ++fi)
          {
            int b = 1 + 4 * fi;
            if (std::min(o.ch[s][b], o.ch[s][0]) >= SURE)
            {
              V m = rot(conj(g), h[b] - h[0]);
              addV(V_MCP + fi, s ? mirror(m) : m);
            }
            for (int k = 0; k < 3; ++k)
              if (std::min(o.ch[s][b + k], o.ch[s][b + k + 1]) >= SURE)
                add(S_FINGER + fi * 3 + k, len(h[b + k + 1] - h[b + k]));
          }
        }
        if (std::min(c[JointType_WristLeft + o4], c[JointType_HandLeft + o4]) >= SURE)
        {
          V m = rot(conj(g), j[JointType_HandLeft + o4] - j[JointType_WristLeft + o4]);
          addV(V_PALM, s ? mirror(m) : m);
        }
      }
      int a = s ? JointType_AnkleRight : JointType_AnkleLeft;
      if (floorKnown && c[a] >= SURE)
        ankleY.push_back(j[a].y);
      if (footFrame(o, s, g, conf) && conf >= SURE && c[a] >= SURE)
      {
        int b = s ? K_RBIGTOE : K_LBIGTOE;
        V toe = rot(conj(g), (o.k[b] + o.k[b + 1]) * 0.5f - j[a]), heel = rot(conj(g), o.k[b + 2] - j[a]);
        addV(V_TOE, s ? mirror(toe) : toe);
        addV(V_HEEL, s ? mirror(heel) : heel);
      }
      else if (std::min(c[a], c[a + 1]) >= SURE)
        add(S_FOOT, len(j[a + 1] - j[a]));
    }
    frames += counted;
  }

  void build(RigSkeleton &sk) const
  {
    // Body size: from the torso, else (hips hidden at a desk) from the upper arms.
    float k = s[S_TORSO].size() >= 5 ? median(s[S_TORSO], 0) / DEF_S[S_TORSO]
            : s[S_UARM].size() >= 5 ? median(s[S_UARM], 0) / DEF_S[S_UARM] : 1;
    k = clampf(k, 0.6f, 1.3f);
    float torso = median(s[S_TORSO], DEF_S[S_TORSO] * k);
    float L[S_COUNT];
    for (int i = 0; i < S_COUNT; ++i)
      L[i] = median(s[i], (i < S_FINGER ? DEF_S[i] : DEF_FINGER[i - S_FINGER]) * k);
    V M[V_COUNT];
    for (int i = 0; i < V_COUNT; ++i)
      M[i] = v3(median(v[i][0], DEF_V[i][0] * k), median(v[i][1], DEF_V[i][1] * k), median(v[i][2], DEF_V[i][2] * k));
    // Feet: without heel and toes, the SDK foot length along the default direction.
    if (v[V_TOE][0].size() < 5)
    {
      M[V_TOE] = norm(v3(DEF_V[V_TOE][0], DEF_V[V_TOE][1], DEF_V[V_TOE][2])) * L[S_FOOT];
      M[V_HEEL] = v3(0, M[V_TOE].y, -0.35f * M[V_TOE].z);
    }
    // Ankle height: where the ankles are when they are lowest (standing on the floor), if the floor is known; the
    // heel and toe keypoints are too rough for it.
    float ankleHeight = 0.07f * k;
    if (ankleY.size() >= 10)
    {
      std::vector<float> y = ankleY;
      std::nth_element(y.begin(), y.begin() + y.size() / 5, y.end());
      ankleHeight = clampf(y[y.size() / 5], 0.04f * k, 0.12f * k);
    }
    M[V_SHOULDER].x = std::max(M[V_SHOULDER].x, 0.08f);
    M[V_HIP].x = std::max(M[V_HIP].x, 0.04f);

    RigVector z = {0, 0, 0};
    for (int b = 0; b < RIG_BONE_COUNT; ++b)
      sk.offset[b] = sk.tail[b] = z;
    float hipY = L[S_THIGH] + L[S_SHIN] + ankleHeight - M[V_HIP].y;
    sk.offset[RigBone_Hips] = toRV(v3(0, hipY, 0));
    sk.tail[RigBone_Hips] = sk.offset[RigBone_Spine] = toRV(v3(0, 0.10f * torso, 0));
    sk.tail[RigBone_Spine] = sk.offset[RigBone_Chest] = toRV(v3(0, 0.28f * torso, 0));
    sk.tail[RigBone_Chest] = sk.offset[RigBone_UpperChest] = toRV(v3(0, 0.31f * torso, 0));
    sk.tail[RigBone_UpperChest] = sk.offset[RigBone_Neck] = toRV(v3(0, 0.31f * torso, 0));
    sk.tail[RigBone_Neck] = sk.offset[RigBone_Head] = toRV(v3(0, L[S_NECK], 0));
    sk.tail[RigBone_Head] = toRV(v3(0, 1.7f * L[S_HEAD], 0));
    for (int s = 0; s < 2; ++s)
    {
      float sx = s ? -1.0f : 1.0f;
      int o = s * 4, legs = s * 4;
      V ms = M[V_SHOULDER];
      sk.offset[RigBone_LeftShoulder + o] = toRV(v3(sx * 0.2f * ms.x, 0.31f * torso + ms.y, ms.z));
      sk.tail[RigBone_LeftShoulder + o] = sk.offset[RigBone_LeftUpperArm + o] = toRV(v3(sx * 0.8f * ms.x, 0, 0));
      sk.tail[RigBone_LeftUpperArm + o] = sk.offset[RigBone_LeftLowerArm + o] = toRV(v3(sx * L[S_UARM], 0, 0));
      sk.tail[RigBone_LeftLowerArm + o] = sk.offset[RigBone_LeftHand + o] = toRV(v3(sx * L[S_FARM], 0, 0));
      sk.tail[RigBone_LeftHand + o] = toRV(v3(sx * L[S_HAND], 0, 0));
      V mh = M[V_HIP];
      sk.offset[RigBone_LeftUpperLeg + legs] = toRV(v3(sx * mh.x, mh.y, mh.z));
      sk.tail[RigBone_LeftUpperLeg + legs] = sk.offset[RigBone_LeftLowerLeg + legs] = toRV(v3(0, -L[S_THIGH], 0));
      sk.tail[RigBone_LeftLowerLeg + legs] = sk.offset[RigBone_LeftFoot + legs] = toRV(v3(0, -L[S_SHIN], 0));
      V toe = M[V_TOE];
      toe.x *= sx;
      sk.tail[RigBone_LeftFoot + legs] = sk.offset[RigBone_LeftToes + legs] = toRV(toe * 0.7f);
      sk.tail[RigBone_LeftToes + legs] = toRV(toe * 0.3f);
      for (int f = 0; f < 5; ++f)
      {
        V d = fingerRest(s, f), m = M[V_MCP + f];
        m.x *= sx;
        sk.offset[fingerBone(s, f, 0)] = toRV(m);
        for (int g = 0; g < 3; ++g)
        {
          sk.tail[fingerBone(s, f, g)] = toRV(d * L[S_FINGER + f * 3 + g]);
          if (g < 2)
            sk.offset[fingerBone(s, f, g + 1)] = sk.tail[fingerBone(s, f, g)];
        }
      }
      // SDK joints.
      const int jb[][2] = {{JointType_ShoulderLeft, RigBone_LeftUpperArm}, {JointType_ElbowLeft, RigBone_LeftLowerArm},
                           {JointType_WristLeft, RigBone_LeftHand}};
      for (int i = 0; i < 3; ++i)
        sk.jointBone[jb[i][0] + o] = jb[i][1] + o, sk.joint[jb[i][0] + o] = z;
      V palm = M[V_PALM];
      palm.x *= sx;
      sk.jointBone[JointType_HandLeft + o] = RigBone_LeftHand + o, sk.joint[JointType_HandLeft + o] = toRV(palm);
      int tip = s ? JointType_HandTipRight : JointType_HandTipLeft, th = s ? JointType_ThumbRight : JointType_ThumbLeft;
      sk.jointBone[tip] = fingerBone(s, 2, 2), sk.joint[tip] = sk.tail[fingerBone(s, 2, 2)];
      sk.jointBone[th] = fingerBone(s, 0, 2), sk.joint[th] = sk.tail[fingerBone(s, 0, 2)];
      const int lb[][2] = {{JointType_HipLeft, RigBone_LeftUpperLeg}, {JointType_KneeLeft, RigBone_LeftLowerLeg},
                           {JointType_AnkleLeft, RigBone_LeftFoot}};
      for (int i = 0; i < 3; ++i)
        sk.jointBone[lb[i][0] + legs] = lb[i][1] + legs, sk.joint[lb[i][0] + legs] = z;
      sk.jointBone[JointType_FootLeft + legs] = RigBone_LeftToes + legs;
      sk.joint[JointType_FootLeft + legs] = sk.tail[RigBone_LeftToes + legs];
    }
    const int sb[][2] = {{JointType_SpineBase, RigBone_Hips}, {JointType_SpineMid, RigBone_Chest},
                         {JointType_SpineShoulder, RigBone_Neck}, {JointType_Neck, RigBone_Head}};
    for (int i = 0; i < 4; ++i)
      sk.jointBone[sb[i][0]] = sb[i][1], sk.joint[sb[i][0]] = z;
    sk.jointBone[JointType_Head] = RigBone_Head, sk.joint[JointType_Head] = toRV(v3(0, L[S_HEAD], 0));
  }
};

// ---------------------------------------------------------------------------------------------------------------
// One frame: measurements -> global rotations -> local rotations.

struct Solved
{
  Q g[RIG_BONE_COUNT]; // global
  float conf[RIG_BONE_COUNT];
  V hips;
  float twist[2]; // forearm twist (radians), for the next frame's continuity
};

float hingeAngle(V d, V a, V s) { return std::atan2(dot(d, s), dot(d, a)); }

// Upper bone of a two-bone limb (upper arm, thigh): primary along the bone; twist from the bend plane of the lower
// bone when the limb is bent, else from `fallback` (the previous frame's rotation of this bone, or its parent's) and
// `hint` (a direction that the rest secondary `s` should follow). A small bend that disagrees with the fallback by
// more than 100 degrees is noise (a straight limb bent slightly backwards), not a half turn of the limb.
Q limbUpper(V a, V s, V p, V lower, Q fallback, V hint, float hintWeight, float lowerConf)
{
  float bend = angle(p, lower);
  // An unsure lower joint (a wrist behind the body) does not turn the limb.
  float w = clampf((bend - 20 * DEG) / (25 * DEG), 0, 1) * clampf((lowerConf - 0.25f) / 0.25f, 0, 1);
  V pn = norm(p, a);
  V h1 = norm(perp(lower, pn), v3(0, 0, 0));
  V h0 = norm(perp(rot(swingFrom(fallback, a, p), s), pn), v3(0, 0, 0));
  if (dot(h1, h0) < -0.17f && bend < 35 * DEG)
    w = 0;
  if (hintWeight > 0)
  {
    V hh = norm(perp(hint, pn), v3(0, 0, 0));
    if (len(hh) > 0.5f)
      h0 = norm(h0 * (1 - hintWeight) + hh * hintWeight, h0);
  }
  V h = h1 * w + h0 * (1 - w);
  if (len(h) < 0.2f)
    h = w > 0.5f ? h1 : h0;
  return frameRot(a, s, p, h);
}

// Hinge child (forearm, shin, finger joints): the parent's rotation bent about the hinge (lo..hi), plus at most
// `side` out of the hinge's plane (an elbow's carrying angle, a knee's play; it also keeps a nearly straight limb,
// whose plane is unknown, on its measured direction).
Q hingeChild(Q parent, V a, V s, V p, float lo, float hi, float side = 0)
{
  V d = rot(conj(parent), norm(p, rot(parent, a)));
  V h = norm(cross(a, s));
  float t = clampf(hingeAngle(d, a, s), lo, hi);
  Q bend = axisAngle(h, t);
  if (side > 0)
  {
    float out = clampf(std::asin(clampf(dot(d, h), -1, 1)), -side, side);
    V inPlane = rot(bend, a);
    bend = fromTo(inPlane, inPlane * std::cos(out) + h * std::sin(out)) * bend;
  }
  return parent * bend;
}

// Head rotation from the face keypoints (nose, eyes, ears) by a weak-perspective fit of FACE_MODEL to their image
// positions, scaled to metres at the head's depth: 2D positions are precise where the depth of a nose or an ear is
// not. Needs four keypoints (the model is not flat: the ears are behind the face).
bool faceFrame(const Obs &o, Q &g, float &conf)
{
  float w[5], sw = 0;
  int n = 0;
  for (int i = 0; i < 5; ++i)
  {
    w[i] = o.ck[i] >= 0.3f ? o.ck[i] : 0;
    n += w[i] > 0, sw += w[i];
  }
  // A virtual camera looking straight at the head: weak perspective is then nearly exact.
  V vz = o.j[JointType_Head] - o.camO;
  float z0 = len(vz);
  if (n < 4 || w[K_NOSE] == 0 || z0 < 0.3f)
    return false;
  vz = vz * (1 / z0);
  V vx = norm(perp(o.camX, vz)), vy = cross(vz, vx);
  float ix[5], iy[5];
  V m[5];
  for (int i = 0; i < 5; ++i)
  {
    V d = o.k[i] - o.camO;
    float z = std::max(dot(d, vz), 0.1f);
    ix[i] = dot(d, vx) / z * z0, iy[i] = dot(d, vy) / z * z0;
    m[i] = v3(FACE_MODEL[i][0], FACE_MODEL[i][1], FACE_MODEL[i][2]);
  }
  // POSIT-style: refit with each point's image position corrected for its depth in front of / behind the head.
  V r1, r2, r3 = v3(0, 0, 0);
  for (int pass = 0; pass < 3; ++pass)
  {
    float px[5], py[5], cx = 0, cy = 0;
    V cm = v3(0, 0, 0);
    for (int i = 0; i < 5; ++i)
    {
      float e = 1 + dot(r3, m[i]) / z0;
      px[i] = ix[i] * e, py[i] = iy[i] * e;
      cx += w[i] * px[i], cy += w[i] * py[i], cm = cm + m[i] * w[i];
    }
    cx /= sw, cy /= sw, cm = cm * (1 / sw);
    // A (2x3) = B S^-1 with S = sum w m m^T, B = sum w p m^T (centred).
    double S[3][3] = {{0}}, B[2][3] = {{0}};
    for (int i = 0; i < 5; ++i)
    {
      V d = m[i] - cm;
      double dv[3] = {d.x, d.y, d.z}, pv[2] = {px[i] - cx, py[i] - cy};
      for (int r = 0; r < 3; ++r)
      {
        for (int c = 0; c < 3; ++c)
          S[r][c] += w[i] * dv[r] * dv[c];
        for (int q = 0; q < 2; ++q)
          B[q][r] += w[i] * pv[q] * dv[r];
      }
    }
    double det = S[0][0] * (S[1][1] * S[2][2] - S[1][2] * S[2][1]) - S[0][1] * (S[1][0] * S[2][2] - S[1][2] * S[2][0]) +
                 S[0][2] * (S[1][0] * S[2][1] - S[1][1] * S[2][0]);
    if (std::fabs(det) < 1e-14)
      return false;
    double I[3][3];
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
      {
        int ra = (c + 1) % 3, rb = (c + 2) % 3, ca = (r + 1) % 3, cb = (r + 2) % 3;
        I[r][c] = (S[ra][ca] * S[rb][cb] - S[ra][cb] * S[rb][ca]) / det;
      }
    V row[2];
    for (int q = 0; q < 2; ++q)
    {
      double a[3] = {0, 0, 0};
      for (int c = 0; c < 3; ++c)
        for (int k = 0; k < 3; ++k)
          a[c] += B[q][k] * I[k][c];
      row[q] = v3((float)a[0], (float)a[1], (float)a[2]);
    }
    // Rows of a rotation (scale 1 at the head's depth): reject fits far from that.
    float l0 = len(row[0]), l1 = len(row[1]);
    if (l0 < 0.6f || l0 > 1.6f || l1 < 0.6f || l1 > 1.6f)
      return false;
    r1 = row[0] * (1 / l0), r2 = norm(perp(row[1], r1)), r3 = cross(r1, r2);
  }
  Q inCamera = fromColumns(v3(r1.x, r2.x, r3.x), v3(r1.y, r2.y, r3.y), v3(r1.z, r2.z, r3.z));
  g = qnorm(fromColumns(vx, vy, vz) * inCamera);
  conf = sw / 5;
  return true;
}

// prev: the previous frame of this person, or 0: nearly straight limbs keep their twist from it.
void solveFrame(const Obs &o, const RigSkeleton &sk, const RigSolver::Config &cfg, const Solved *prev, Solved &out)
{
  const V *j = o.j;
  const float *c = o.cj;
  for (int b = 0; b < RIG_BONE_COUNT; ++b)
    out.g[b] = QI, out.conf[b] = 0;
  Frames f = torsoFrames(o);
  out.twist[0] = out.twist[1] = 0;
  out.g[RigBone_Hips] = f.hips;
  out.g[RigBone_Spine] = slerp(f.hips, f.chest, 1.0f / 3);
  out.g[RigBone_Chest] = slerp(f.hips, f.chest, 2.0f / 3);
  out.g[RigBone_UpperChest] = f.chest;
  // The hips: where SpineBase is seen, and where SpineShoulder puts them through the spine; weighted by how sure each
  // is (hips hidden behind a desk are a guess, the shoulders are not).
  V up = rot(out.g[RigBone_Hips], fromRV(sk.offset[RigBone_Spine])) + rot(out.g[RigBone_Spine], fromRV(sk.offset[RigBone_Chest])) +
         rot(out.g[RigBone_Chest], fromRV(sk.offset[RigBone_UpperChest])) + rot(out.g[RigBone_UpperChest], fromRV(sk.offset[RigBone_Neck]));
  float wb = c[JointType_SpineBase] * c[JointType_SpineBase], ws = c[JointType_SpineShoulder] * c[JointType_SpineShoulder];
  out.hips = wb + ws > 0 ? (j[JointType_SpineBase] * wb + (j[JointType_SpineShoulder] - up) * ws) * (1 / (wb + ws))
                         : j[JointType_SpineBase];
  for (int b = RigBone_Hips; b <= RigBone_UpperChest; ++b)
    out.conf[b] = f.torsoConf;

  // Head: from where the face keypoints are in the image (their depth is too rough at this size), else the neck line.
  Q head = swingFrom(f.chest, v3(0, 1, 0), j[JointType_Head] - j[JointType_Neck]);
  float headConf = std::min(c[JointType_Head], c[JointType_Neck]) * 0.5f;
  Q face;
  float faceConf;
  if (faceFrame(o, face, faceConf))
    head = face, headConf = faceConf;
  // Neck and head share the turn relative to the chest; each joint is limited.
  Q rel = limitSwingTwist(conj(f.chest) * head, v3(0, 1, 0), 100 * DEG, 100 * DEG);
  Q half = slerp(QI, rel, 0.5f);
  out.g[RigBone_Neck] = f.chest * half;
  out.g[RigBone_Head] = f.chest * rel;
  out.conf[RigBone_Neck] = out.conf[RigBone_Head] = headConf;

  for (int s = 0; s < 2; ++s)
  {
    float sx = s ? -1.0f : 1.0f;
    V ax = v3(sx, 0, 0), fwd = v3(0, 0, 1);
    int o4 = s * 4;
    V S = j[JointType_ShoulderLeft + o4], E = j[JointType_ElbowLeft + o4], W = j[JointType_WristLeft + o4];
    // Clavicle: from its rest head (relative to the chest) to the shoulder joint.
    V clavHead = j[JointType_SpineShoulder] +
                 rot(f.chest, fromRV(sk.offset[RigBone_LeftShoulder + o4]) - fromRV(sk.offset[RigBone_Neck]));
    Q clav = swingFrom(f.chest, ax, S - clavHead);
    clav = f.chest * limitSwingTwist(conj(f.chest) * clav, ax, 30 * DEG, 0);
    out.g[RigBone_LeftShoulder + o4] = clav;
    out.conf[RigBone_LeftShoulder + o4] = std::min(c[JointType_ShoulderLeft + o4], f.torsoConf);

    // Hand across direction (index knuckle - little knuckle; rest +Z), for the forearm's twist.
    Q hand;
    float handConf = 0;
    bool haveHand = handFrame(o, s, hand, handConf);

    Q upper = limbUpper(ax, fwd, E - S, W - E, prev ? prev->g[RigBone_LeftUpperArm + o4] : clav, v3(0, 0, 0), 0,
                        std::min(c[JointType_ElbowLeft + o4], c[JointType_WristLeft + o4]));
    out.g[RigBone_LeftUpperArm + o4] = upper;
    out.conf[RigBone_LeftUpperArm + o4] = std::min(c[JointType_ShoulderLeft + o4], c[JointType_ElbowLeft + o4]);
    // Elbow: a hinge, 0..150 degrees, no hyperextension; then the forearm's twist (pronation) from the hand.
    Q fore = hingeChild(upper, ax, fwd, W - E, 0, 150 * DEG, 15 * DEG);
    if (haveHand && handConf > 0.15f)
    {
      // The twist part (about the forearm) of the hand's rotation relative to the untwisted forearm.
      Q rel = conj(fore) * hand;
      float phi = 2 * std::atan2(dot(v3(rel.x, rel.y, rel.z), ax), rel.w);
      phi -= 2 * PI * std::floor(phi / (2 * PI) + 0.5f);
      // Range -200 (palm up and a little beyond, supination) .. 70 degrees (pronation). Around palm up both turns
      // are possible: take the one nearest last frame's.
      const float lo = -200 * DEG, hi = 70 * DEG;
      float alt = phi - 2 * PI;
      bool okA = phi >= lo && phi <= hi, okB = alt >= lo && alt <= hi;
      float ref = prev ? prev->twist[s] : 0;
      if (okA && okB)
        phi = std::fabs(alt - ref) < std::fabs(phi - ref) ? alt : phi;
      else if (!okA)
        phi = okB ? alt : std::fabs(lo - ref) < std::fabs(hi - ref) ? lo : hi;
      phi *= clampf((handConf - 0.15f) / 0.3f, 0, 1);
      fore = fore * axisAngle(ax, phi);
      out.twist[s] = phi;
    }
    out.g[RigBone_LeftLowerArm + o4] = fore;
    out.conf[RigBone_LeftLowerArm + o4] = std::min(std::min(c[JointType_ElbowLeft + o4], c[JointType_WristLeft + o4]),
                                                   std::max(handConf, 0.1f)); // its twist comes from the hand
    // Wrist: limited swing (flexion, deviation) and little twist (the forearm has it).
    Q handG = fore;
    if (haveHand)
      handG = fore * slerp(QI, limitSwingTwist(conj(fore) * hand, ax, 85 * DEG, 25 * DEG), clampf(handConf / 0.4f, 0, 1));
    out.g[RigBone_LeftHand + o4] = handG;
    out.conf[RigBone_LeftHand + o4] = handConf;

    // Fingers: proximal swing from the hand (limited), the middle and end joints hinges curling to the palm.
    for (int fi = 0; fi < 5; ++fi)
    {
      Q parent = handG;
      int base = 1 + 4 * fi;
      float cf = 0;
      for (int k = 0; k < 4; ++k)
        cf = k ? std::min(cf, o.ch[s][base + k]) : o.ch[s][base];
      float w = cfg.fingers ? clampf((cf - 0.2f) / 0.2f, 0, 1) : 0;
      V a = fingerRest(s, fi);
      for (int g = 0; g < 3; ++g)
      {
        V p = o.h[s][base + g + 1] - o.h[s][base + g];
        Q q = parent;
        if (w > 0)
        {
          // The thumb's joints and the knuckles swing; the other finger joints are hinges.
          if (g == 0 || fi == 0)
          {
            Q sw = swingFrom(parent, a, p);
            q = parent * limitSwingTwist(conj(parent) * sw, a, (fi ? 90 : 80) * DEG, 0);
          }
          else
            q = hingeChild(parent, a, v3(0, -1, 0), p, -10 * DEG, (g == 1 ? 110 : 90) * DEG, 10 * DEG);
          q = parent * slerp(QI, conj(parent) * q, w);
        }
        out.g[fingerBone(s, fi, g)] = q;
        out.conf[fingerBone(s, fi, g)] = w * cf;
        parent = q;
      }
    }

    // Legs: the thigh's twist from the knee's bend, or from where the foot points when the leg is straight.
    V H = j[JointType_HipLeft + o4], K = j[JointType_KneeLeft + o4], A = j[JointType_AnkleLeft + o4];
    V down = v3(0, -1, 0), back = v3(0, 0, -1);
    Q foot;
    float footConf = 0;
    bool haveFoot = footFrame(o, s, foot, footConf);
    V toes = haveFoot ? rot(foot, fwd) : j[JointType_FootLeft + o4] - A;
    float toesConf = haveFoot ? footConf : std::min(c[JointType_FootLeft + o4], c[JointType_AnkleLeft + o4]);
    float legConf = std::min(std::min(c[JointType_HipLeft + o4], c[JointType_KneeLeft + o4]), c[JointType_AnkleLeft + o4]);
    Q thigh = limbUpper(down, back, K - H, A - K, prev ? prev->g[RigBone_LeftUpperLeg + o4] : f.hips, toes * -1,
                        clampf((toesConf - 0.2f) / 0.3f, 0, 1),
                        std::min(c[JointType_KneeLeft + o4], c[JointType_AnkleLeft + o4]));
    Q shin = hingeChild(thigh, down, back, A - K, 0, 155 * DEG, 10 * DEG);
    Q footG = shin;
    if (haveFoot)
      footG = foot;
    else if (toesConf > 0.2f)
      footG = swingFrom(shin, norm(fromRV(sk.tail[RigBone_LeftFoot + o4 * 1])), j[JointType_FootLeft + o4] - A);
    footG = shin * limitSwingTwist(conj(shin) * footG, fwd, 60 * DEG, 40 * DEG);
    // Legs not seen (under a desk) go back to the rest pose, relative to the hips.
    float wl = clampf((legConf - 0.1f) / 0.25f, 0, 1);
    Q lt = slerp(QI, conj(f.hips) * thigh, wl), ls = slerp(QI, conj(thigh) * shin, wl);
    Q lf = slerp(QI, conj(shin) * footG, wl * clampf((std::max(toesConf, 0.0f) - 0.1f) / 0.25f, 0, 1));
    out.g[RigBone_LeftUpperLeg + o4] = f.hips * lt;
    out.g[RigBone_LeftLowerLeg + o4] = out.g[RigBone_LeftUpperLeg + o4] * ls;
    out.g[RigBone_LeftFoot + o4] = out.g[RigBone_LeftLowerLeg + o4] * lf;
    out.g[RigBone_LeftToes + o4] = out.g[RigBone_LeftFoot + o4];
    out.conf[RigBone_LeftUpperLeg + o4] = out.conf[RigBone_LeftLowerLeg + o4] = legConf * wl;
    out.conf[RigBone_LeftFoot + o4] = out.conf[RigBone_LeftToes + o4] = std::min(legConf, toesConf);
  }
}

void toLocal(const Solved &s, RigPose &p)
{
  for (int b = 0; b < RIG_BONE_COUNT; ++b)
  {
    Q l = PARENT[b] < 0 ? s.g[b] : conj(s.g[PARENT[b]]) * s.g[b];
    p.rotation[b] = toV4(qnorm(l));
    p.confidence[b] = s.conf[b];
  }
  p.hips = toRV(s.hips);
}

void fk(const RigSkeleton &sk, const RigPose &p, V *heads, Q *globals)
{
  for (int b = 0; b < RIG_BONE_COUNT; ++b)
  {
    Q l = fromV4(p.rotation[b]);
    if (PARENT[b] < 0)
    {
      globals[b] = l;
      heads[b] = fromRV(p.hips);
    }
    else
    {
      globals[b] = globals[PARENT[b]] * l;
      heads[b] = heads[PARENT[b]] + rot(globals[PARENT[b]], fromRV(sk.offset[b]));
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Feet: contact and locking.

// Two-bone IK of a leg so that its ankle reaches target; keeps the foot's global rotation. The knee bends in the
// thigh's own hinge plane, so the knee stays a hinge; a few passes settle the thigh's turn.
void legIk(const RigSkeleton &sk, RigPose &p, int s, V target)
{
  int t = RigBone_LeftUpperLeg + 4 * s, sh = t + 1, ft = t + 2;
  float L1 = len(fromRV(sk.offset[sh])), L2 = len(fromRV(sk.offset[ft]));
  for (int pass = 0; pass < 3; ++pass)
  {
    V heads[RIG_BONE_COUNT];
    Q g[RIG_BONE_COUNT];
    fk(sk, p, heads, g);
    V H = heads[t];
    V d = target - H;
    float dl = clampf(len(d), std::fabs(L1 - L2) + 1e-3f, L1 + L2 - 1e-3f);
    V dn = norm(d, rot(g[t], v3(0, -1, 0)));
    V pole = norm(perp(rot(g[t], v3(0, 0, 1)), dn), v3(0, 0, 1));
    float ca = clampf((L1 * L1 + dl * dl - L2 * L2) / (2 * L1 * dl), -1, 1);
    V knee = H + dn * (L1 * ca) + pole * (L1 * std::sqrt(1 - ca * ca));
    Q gt = fromTo(rot(g[t], v3(0, -1, 0)), norm(knee - H)) * g[t];
    Q gs = hingeChild(gt, v3(0, -1, 0), v3(0, 0, -1), H + dn * dl - knee, 0, 155 * DEG, 10 * DEG);
    p.rotation[t] = toV4(qnorm(conj(g[RigBone_Hips]) * gt));
    p.rotation[sh] = toV4(qnorm(conj(gt) * gs));
    p.rotation[ft] = toV4(qnorm(conj(gs) * g[ft]));
  }
}

const float CONTACT_HEIGHT = 0.08f, CONTACT_SPEED = 0.5f; // sole above the floor (m), horizontal speed (m/s)

// Height of the ankle above the floor in the rest pose.
float ankleHeight(const RigSkeleton &sk, int s)
{
  return sk.offset[RigBone_Hips].y + sk.offset[RigBone_LeftUpperLeg + 4 * s].y -
         len(fromRV(sk.offset[RigBone_LeftLowerLeg + 4 * s])) - len(fromRV(sk.offset[RigBone_LeftFoot + 4 * s]));
}

// ---------------------------------------------------------------------------------------------------------------
// Offline smoothing: confidence-weighted, robust local quadratic regression (Savitzky-Golay with weights) over time.

void smoothTrack(std::vector<V> &x, std::vector<float> &w, int K)
{
  size_t n = x.size();
  std::vector<V> out(n);
  std::vector<float> wo(n), rw(n, 1.0f);
  for (int pass = 0; pass < 2; ++pass)
  {
    for (size_t t = 0; t < n; ++t)
    {
      double S[5] = {0, 0, 0, 0, 0}, T[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, kw = 0;
      for (int d = -K; d <= K; ++d)
      {
        long i = (long)t + d;
        if (i < 0 || i >= (long)n)
          continue;
        double u = (double)d / (K + 1), tri = std::pow(1 - std::fabs(u * u * u), 3);
        kw += tri;
        double ww = tri * w[i] * rw[i];
        if (ww <= 0)
          continue;
        double pw = ww;
        for (int e = 0; e < 5; ++e, pw *= d)
          S[e] += pw;
        double xs[3] = {x[i].x, x[i].y, x[i].z};
        for (int c = 0; c < 3; ++c)
          T[c][0] += ww * xs[c], T[c][1] += ww * d * xs[c], T[c][2] += ww * d * d * xs[c];
      }
      wo[t] = kw > 0 ? (float)(S[0] / kw) : 0;
      if (S[0] <= 1e-9)
      {
        out[t] = x[t];
        wo[t] = 0;
        continue;
      }
      // Solve [S0 S1 S2; S1 S2 S3; S2 S3 S4] c = T for the value at 0 (Cramer); weighted mean if singular.
      double a = S[0], b = S[1], cc = S[2], dd = S[3], e = S[4];
      double det = a * (cc * e - dd * dd) - b * (b * e - dd * cc) + cc * (b * dd - cc * cc);
      double v[3];
      for (int c = 0; c < 3; ++c)
      {
        if (std::fabs(det) > 1e-9 * std::max(1.0, a * a * a))
          v[c] = (T[c][0] * (cc * e - dd * dd) - b * (T[c][1] * e - dd * T[c][2]) + cc * (T[c][1] * dd - cc * T[c][2])) / det;
        else
          v[c] = T[c][0] / a;
      }
      out[t] = v3((float)v[0], (float)v[1], (float)v[2]);
    }
    // Robust second pass: points far from the fit (a joint that jumped to the wrong limb) count less.
    for (size_t t = 0; t < n; ++t)
    {
      float r = len(x[t] - out[t]) / 0.05f;
      rw[t] = 1 / (1 + r * r);
    }
  }
  x.swap(out);
  w.swap(wo);
}

void smoothObs(std::vector<Obs> &obs, int K)
{
  size_t n = obs.size();
  std::vector<V> x(n);
  std::vector<float> w(n);
  struct Ref { V *p; float *c; };
  // Every tracked point, one track at a time.
  const int counts[4] = {JointType_Count, BODY_KEYPOINT_COUNT, HAND_KEYPOINT_COUNT, HAND_KEYPOINT_COUNT};
  for (int set = 0; set < 4; ++set)
    for (int i = 0; i < counts[set]; ++i)
    {
      for (size_t t = 0; t < n; ++t)
      {
        Obs &o = obs[t];
        V *p = set == 0 ? &o.j[i] : set == 1 ? &o.k[i] : &o.h[set - 2][i];
        float *c = set == 0 ? &o.cj[i] : set == 1 ? &o.ck[i] : &o.ch[set - 2][i];
        x[t] = *p;
        w[t] = o.any ? *c : 0;
      }
      smoothTrack(x, w, K);
      for (size_t t = 0; t < n; ++t)
      {
        Obs &o = obs[t];
        (set == 0 ? o.j[i] : set == 1 ? o.k[i] : o.h[set - 2][i]) = x[t];
        (set == 0 ? o.cj[i] : set == 1 ? o.ck[i] : o.ch[set - 2][i]) = w[t];
      }
    }
}

// Zero-phase smoothing of each bone's local rotations: a Gaussian window over past and future frames, weighted by
// the bone's confidence (an unsure frame takes its neighbours' rotation) and, in a second pass, by closeness to the
// first result (a one-frame flip is dropped). Quaternions in the window are put in the centre's hemisphere and averaged
// (fine for the small spread of a short window).
void smoothRotations(std::vector<RigPose> &poses, int K)
{
  size_t n = poses.size();
  std::vector<Q> in(n), first(n);
  for (int b = 0; b < RIG_BONE_COUNT; ++b)
  {
    for (size_t i = 0; i < n; ++i)
      in[i] = fromV4(poses[i].rotation[b]);
    for (int pass = 0; pass < 2; ++pass)
    {
      for (size_t t = 0; t < n; ++t)
      {
        Q c = in[t], sum = q4(0, 0, 0, 0);
        for (int d = -K; d <= K; ++d)
        {
          long i = (long)t + d;
          if (i < 0 || i >= (long)n)
            continue;
          Q q = in[i];
          if (qdot(q, c) < 0)
            q = q4(-q.x, -q.y, -q.z, -q.w);
          float w = std::exp(-2.0f * d * d / (float)(K * K)) * (poses[i].confidence[b] + 0.05f);
          if (pass)
          {
            float r = qangle(q, first[t]) / (20 * DEG);
            w /= 1 + r * r;
          }
          sum = q4(sum.x + q.x * w, sum.y + q.y * w, sum.z + q.z * w, sum.w + q.w * w);
        }
        if (pass)
          poses[t].rotation[b] = toV4(qnorm(sum));
        else
          first[t] = qnorm(sum);
      }
    }
  }
}

// One-Euro filter on a quaternion (slerp towards the measurement) and on a position.
struct QuatEuro
{
  Q q;
  float speed;
  bool init;
  QuatEuro(): q(QI), speed(0), init(false) {}
  // trust 0..1 scales the cutoff: unsure bones are smoothed more.
  Q apply(Q m, float dt, float minCutoff, float beta, float trust = 1)
  {
    if (!init || qdot(q, q) < 0.5f)
    {
      q = m, speed = 0, init = true;
      return q;
    }
    float ad = 1 / (1 + 1 / (2 * PI * 1.0f * dt));
    speed += ad * (qangle(q, m) / dt - speed);
    float cutoff = (minCutoff + beta * speed) * (0.15f + 0.85f * clampf(trust, 0, 1));
    float a = 1 / (1 + 1 / (2 * PI * cutoff * dt));
    // No joint turns faster than 12 rad/s: a bigger step is a measurement flipping, taken in over several frames.
    float step = qangle(q, m) * a, maxStep = 12 * dt;
    if (step > maxStep)
      a *= maxStep / step;
    q = qnorm(slerp(q, m, a));
    return q;
  }
};

struct PosEuro
{
  V x, dx;
  bool init;
  PosEuro(): init(false) {}
  V apply(V m, float dt, float minCutoff, float beta)
  {
    if (!init)
    {
      x = m, dx = v3(0, 0, 0), init = true;
      return x;
    }
    float ad = 1 / (1 + 1 / (2 * PI * 1.0f * dt));
    dx = dx + ((m - x) * (1 / dt) - dx) * ad;
    float cutoff = minCutoff + beta * len(dx);
    float a = 1 / (1 + 1 / (2 * PI * cutoff * dt));
    x = x + (m - x) * a;
    return x;
  }
};

} // namespace

// -------------------------------------------------------------------------------------------------------------------

int rigBoneParent(int bone) { return bone >= 0 && bone < RIG_BONE_COUNT ? PARENT[bone] : -1; }
const char *rigBoneName(int bone) { return bone >= 0 && bone < RIG_BONE_COUNT ? NAMES[bone] : ""; }

void rigForwardKinematics(const RigSkeleton &skeleton, const RigPose &pose, RigVector *heads, Vector4 *globals)
{
  V h[RIG_BONE_COUNT];
  Q g[RIG_BONE_COUNT];
  fk(skeleton, pose, h, g);
  for (int b = 0; b < RIG_BONE_COUNT; ++b)
  {
    if (heads)
      heads[b] = toRV(h[b]);
    if (globals)
      globals[b] = toV4(g[b]);
  }
}

void rigJointPositions(const RigSkeleton &skeleton, const RigPose &pose, RigVector *joints)
{
  V h[RIG_BONE_COUNT];
  Q g[RIG_BONE_COUNT];
  fk(skeleton, pose, h, g);
  for (int j = 0; j < JointType_Count; ++j)
  {
    int b = skeleton.jointBone[j];
    joints[j] = toRV(h[b] + rot(g[b], fromRV(skeleton.joint[j])));
  }
}

RigVector rigFromCamera(const Vector4 &floorClipPlane, const CameraSpacePoint &p)
{
  return toRV(floorXf(floorClipPlane).apply(v3(p.x, p.y, p.z)));
}

RigSolver::Config::Config(): fingers(true), footLock(true), filter(true), minCutoff(1.5f), beta(0.8f), smooth(true),
  calibrationFrames(90) {}

class RigSolverImpl
{
public:
  RigSolver::Config config;
  Calib calib;
  RigSkeleton skeleton;
  uint64_t id;
  QuatEuro rotFilter[RIG_BONE_COUNT];
  PosEuro hipsFilter;
  V up;        // no floor: the person's mean up direction (camera space turned)
  float floorY; // no floor: estimated floor height
  bool haveUp, haveFloorY, havePrev, havePrevSolved;
  Solved prevSolved;
  bool contact[2];
  V lock[2], prevAnkle[2];
  float footSpeed[2];
  float lockWeight[2];

  void reset()
  {
    calib = Calib();
    calib.build(skeleton);
    skeleton.calibrated = false;
    id = 0;
    for (int b = 0; b < RIG_BONE_COUNT; ++b)
      rotFilter[b] = QuatEuro();
    hipsFilter = PosEuro();
    haveUp = haveFloorY = havePrev = havePrevSolved = false;
    up = v3(0, 1, 0);
    floorY = 0;
    for (int s = 0; s < 2; ++s)
      contact[s] = false, lockWeight[s] = footSpeed[s] = 0, lock[s] = prevAnkle[s] = v3(0, 0, 0);
  }
};

RigSolver::RigSolver(const Config &config): impl_(new RigSolverImpl)
{
  impl_->config = config;
  impl_->reset();
}

RigSolver::~RigSolver() { delete impl_; }

const RigSkeleton &RigSolver::skeleton() const { return impl_->skeleton; }

void RigSolver::reset() { impl_->reset(); }

bool RigSolver::solve(const Body &body, const Vector4 &floorClipPlane, float dt, RigPose &pose)
{
  RigSolverImpl &m = *impl_;
  memset(&pose, 0, sizeof(pose));
  for (int b = 0; b < RIG_BONE_COUNT; ++b)
    pose.rotation[b] = toV4(QI);
  if (!body.isTracked)
    return false;
  if (body.trackingId != m.id)
  {
    m.reset();
    m.id = body.trackingId;
  }
  if (!(dt > 0 && dt < 1))
    dt = 1.0f / 30;
  bool floor = std::fabs(floorClipPlane.y) > 0.5f;
  Obs o;
  toObs(body, floorXf(floorClipPlane), o);
  if (!floor)
  {
    // No floor: the person's long-term mean up direction is up (a tilted sensor on a desk).
    V u = norm(o.j[JointType_SpineShoulder] - o.j[JointType_SpineBase]);
    float a = m.haveUp ? 1 - std::exp(-dt / 5.0f) : 1;
    if (std::min(o.cj[JointType_SpineShoulder], o.cj[JointType_SpineBase]) > 0.3f)
      m.up = norm(m.up * (1 - a) + u * a), m.haveUp = true;
    transformObs(o, fromTo(m.up, v3(0, 1, 0)), 0);
  }
  if (!m.skeleton.calibrated)
  {
    m.calib.floorKnown = floor;
    m.calib.measure(o);
    m.calib.build(m.skeleton);
    m.skeleton.calibrated = m.calib.frames >= m.config.calibrationFrames;
  }
  const RigSkeleton &sk = m.skeleton;
  Solved s;
  solveFrame(o, sk, m.config, m.havePrevSolved ? &m.prevSolved : 0, s);
  m.prevSolved = s;
  m.havePrevSolved = true;
  toLocal(s, pose);
  pose.valid = true;
  pose.trackingId = body.trackingId;
  pose.sensorRotation = toV4(fromColumns(o.camX, o.camY, o.camZ));
  pose.sensor = toRV(o.camO);
  if (m.config.filter)
  {
    for (int b = 0; b < RIG_BONE_COUNT; ++b)
      pose.rotation[b] = toV4(m.rotFilter[b].apply(fromV4(pose.rotation[b]), dt, m.config.minCutoff, m.config.beta,
                                                   pose.confidence[b] / SURE));
    pose.hips = toRV(m.hipsFilter.apply(fromRV(pose.hips), dt, m.config.minCutoff, 4 * m.config.beta));
  }
  V heads[RIG_BONE_COUNT];
  Q g[RIG_BONE_COUNT];
  fk(sk, pose, heads, g);
  if (!floor)
  {
    // Floor height: below the lowest ankle when the legs are seen, else below the hips of a standing person.
    float legs = std::min(pose.confidence[RigBone_LeftLowerLeg], pose.confidence[RigBone_RightLowerLeg]);
    float est = legs > 0.3f ? std::min(heads[RigBone_LeftFoot].y, heads[RigBone_RightFoot].y) - ankleHeight(sk, 0)
                            : pose.hips.y - sk.offset[RigBone_Hips].y;
    float a = m.haveFloorY ? 1 - std::exp(-dt / 2.0f) : 1;
    m.floorY += (est - m.floorY) * a;
    m.haveFloorY = true;
    pose.hips.y -= m.floorY;
    pose.sensor.y -= m.floorY;
    for (int b = 0; b < RIG_BONE_COUNT; ++b)
      heads[b].y -= m.floorY;
  }
  // Foot locking, causal: lock where the foot landed, release over a few frames. Speeds are smoothed a little.
  for (int f = 0; f < 2; ++f)
  {
    V a = heads[RigBone_LeftFoot + 4 * f];
    float v = m.havePrev ? len(v3(a.x - m.prevAnkle[f].x, 0, a.z - m.prevAnkle[f].z)) / dt : 0;
    m.footSpeed[f] = m.havePrev ? m.footSpeed[f] * 0.5f + v * 0.5f : 1e3f;
    m.prevAnkle[f] = a;
  }
  for (int f = 0; f < 2; ++f)
  {
    int foot = RigBone_LeftFoot + 4 * f;
    V a = heads[foot];
    float h = a.y - ankleHeight(sk, f);
    float speed = m.footSpeed[f], other = m.footSpeed[1 - f];
    float drift = len(v3(a.x - m.lock[f].x, 0, a.z - m.lock[f].z));
    bool seen = pose.confidence[RigBone_LeftLowerLeg + 4 * f] > 0.3f;
    // Hysteresis: a planted foot stays planted until it lifts or the measurement walks 10 cm away.
    bool on = seen && m.config.footLock &&
              (m.contact[f] ? h < CONTACT_HEIGHT * 1.5f && drift < 0.10f
                            : h < CONTACT_HEIGHT && (speed < CONTACT_SPEED || (speed < 3 * CONTACT_SPEED && speed < 0.4f * other)));
    if (on && !m.contact[f])
      m.lock[f] = a;
    m.contact[f] = on;
    m.lockWeight[f] = on ? std::min(1.0f, m.lockWeight[f] + 0.34f) : std::max(0.0f, m.lockWeight[f] - 0.25f);
    if (m.lockWeight[f] > 0)
      legIk(sk, pose, f, lerp(a, v3(m.lock[f].x, a.y, m.lock[f].z), m.lockWeight[f]));
    pose.footContact[f] = on;
  }
  m.havePrev = true;
  return true;
}

void RigSolver::solveTake(const std::vector<Body> &frames, const std::vector<Vector4> &floors, float fps,
                          const Config &config, RigSkeleton &skeleton, std::vector<RigPose> &poses)
{
  size_t n = frames.size();
  poses.assign(n, RigPose());
  if (!(fps > 0))
    fps = 30;
  // One floor for the take (the sensor does not move): the median plane of the frames that have one.
  std::vector<float> fl[4];
  for (size_t i = 0; i < n && i < floors.size(); ++i)
    if (std::fabs(floors[i].y) > 0.5f)
      fl[0].push_back(floors[i].x), fl[1].push_back(floors[i].y), fl[2].push_back(floors[i].z), fl[3].push_back(floors[i].w);
  Vector4 plane = {0, 0, 0, 0};
  bool floor = fl[0].size() > 0;
  if (floor)
  {
    plane.x = Calib::median(fl[0], 0, 1), plane.y = Calib::median(fl[1], 1, 1);
    plane.z = Calib::median(fl[2], 0, 1), plane.w = Calib::median(fl[3], 0, 1);
    float l = std::sqrt(plane.x * plane.x + plane.y * plane.y + plane.z * plane.z);
    plane.x /= l, plane.y /= l, plane.z /= l;
  }
  Xf xf = floorXf(plane);
  std::vector<Obs> obs(n);
  V upSum = v3(0, 0, 0);
  for (size_t i = 0; i < n; ++i)
  {
    toObs(frames[i], xf, obs[i]);
    const Obs &o = obs[i];
    if (o.any)
      upSum = upSum + norm(o.j[JointType_SpineShoulder] - o.j[JointType_SpineBase]) *
                          std::min(o.cj[JointType_SpineShoulder], o.cj[JointType_SpineBase]);
  }
  if (!floor && len(upSum) > 0)
  {
    Q r = fromTo(norm(upSum), v3(0, 1, 0));
    for (size_t i = 0; i < n; ++i)
      transformObs(obs[i], r, 0);
  }
  if (config.smooth)
    smoothObs(obs, std::max(2, (int)std::floor(fps / 6 + 0.5f)));

  Calib calib;
  calib.floorKnown = floor;
  for (size_t i = 0; i < n; ++i)
    calib.measure(obs[i]);
  calib.build(skeleton);
  skeleton.calibrated = true;

  std::vector<bool> have(n);
  std::vector<Solved> solved(n);
  for (size_t i = 0; i < n; ++i)
  {
    RigPose &p = poses[i];
    memset(&p, 0, sizeof(p));
    for (int b = 0; b < RIG_BONE_COUNT; ++b)
      p.rotation[b] = toV4(QI);
    have[i] = std::min(obs[i].cj[JointType_SpineBase], obs[i].cj[JointType_SpineShoulder]) > 0.05f;
    if (!have[i])
      continue;
    Solved &s = solved[i];
    solveFrame(obs[i], skeleton, config, i && have[i - 1] ? &solved[i - 1] : 0, s);
    toLocal(s, p);
    p.valid = frames[i].isTracked;
    p.trackingId = frames[i].trackingId;
  }
  // Frames without the person hold the nearest solved one.
  bool seen = false;
  for (size_t i = 0; i < n; ++i)
    if (have[i])
    {
      for (size_t k = 0; !seen && k < i; ++k)
        poses[k] = poses[i], poses[k].valid = false;
      seen = true;
    }
    else if (seen)
      poses[i] = poses[i - 1], poses[i].valid = false;

  if (config.smooth)
    smoothRotations(poses, std::max(2, (int)std::floor(fps / 6 + 0.5f)));

  // Floor: the tracker's floor is y = 0. Without one: below the ankles when they are lowest (20th percentile of the
  // lower ankle: one foot is down most of the time), or with the legs hidden the hips at standing height.
  std::vector<V> heads(n * RIG_BONE_COUNT);
  std::vector<float> soles, hipsUp;
  for (size_t i = 0; i < n; ++i)
  {
    Q g[RIG_BONE_COUNT];
    fk(skeleton, poses[i], &heads[i * RIG_BONE_COUNT], g);
    float lo = 1e9f;
    for (int s = 0; s < 2; ++s)
      if (poses[i].confidence[RigBone_LeftLowerLeg + 4 * s] > 0.3f)
        lo = std::min(lo, heads[i * RIG_BONE_COUNT + RigBone_LeftFoot + 4 * s].y - ankleHeight(skeleton, s));
    if (lo < 1e8f)
      soles.push_back(lo);
    if (have[i])
      hipsUp.push_back(poses[i].hips.y - skeleton.offset[RigBone_Hips].y);
  }
  float dy = 0;
  if (!floor && soles.size() > n / 3)
  {
    std::nth_element(soles.begin(), soles.begin() + soles.size() / 5, soles.end());
    dy = soles[soles.size() / 5];
  }
  else if (!floor && !hipsUp.empty())
    dy = Calib::median(hipsUp, 0, 1);
  for (size_t i = 0; i < n; ++i)
  {
    poses[i].hips.y -= dy;
    poses[i].sensor = toRV(obs[i].camO - v3(0, dy, 0));
    poses[i].sensorRotation = toV4(fromColumns(obs[i].camX, obs[i].camY, obs[i].camZ));
    for (int b = 0; b < RIG_BONE_COUNT; ++b)
      heads[i * RIG_BONE_COUNT + b].y -= dy;
  }

  if (!config.footLock)
    return;
  // Contacts: sole near the floor and the ankle slow (over +-2 frames), or (walking, noisy legs) clearly slower than
  // the other foot; gaps of up to 3 frames with the foot still low are closed, segments shorter than 3 frames dropped.
  std::vector<float> speed[2];
  for (int s = 0; s < 2; ++s)
  {
    int foot = RigBone_LeftFoot + 4 * s;
    speed[s].resize(n);
    for (size_t i = 0; i < n; ++i)
    {
      size_t i0 = i >= 2 ? i - 2 : 0, i1 = std::min(n - 1, i + 2);
      V p = heads[i0 * RIG_BONE_COUNT + foot], q = heads[i1 * RIG_BONE_COUNT + foot];
      speed[s][i] = i1 > i0 ? len(v3(q.x - p.x, 0, q.z - p.z)) * fps / (float)(i1 - i0) : 0;
    }
  }
  for (int s = 0; s < 2; ++s)
  {
    int foot = RigBone_LeftFoot + 4 * s;
    float ah = ankleHeight(skeleton, s);
    std::vector<char> on(n, 0), low(n, 0);
    for (size_t i = 0; i < n; ++i)
    {
      float v = speed[s][i];
      low[i] = have[i] && poses[i].confidence[RigBone_LeftLowerLeg + 4 * s] > 0.3f &&
               heads[i * RIG_BONE_COUNT + foot].y - ah < CONTACT_HEIGHT;
      on[i] = low[i] && (v < CONTACT_SPEED || (v < 3 * CONTACT_SPEED && v < 0.4f * speed[1 - s][i]));
    }
    for (size_t i = 1; i < n; ++i)
      if (on[i - 1] && !on[i])
      {
        size_t e = i;
        while (e < n && e < i + 4 && !on[e] && low[e])
          ++e;
        if (e < n && e < i + 4 && on[e])
          for (size_t k = i; k < e; ++k)
            on[k] = 1;
      }
    std::vector<float> w(n, 0);
    std::vector<V> target(n, v3(0, 0, 0));
    for (size_t i = 0; i < n;)
    {
      if (!on[i])
      {
        ++i;
        continue;
      }
      size_t e = i;
      while (e < n && on[e])
        ++e;
      if (e - i >= 3)
      {
        // Lock at the median of the segment, eased in and out over 3 frames on both sides.
        std::vector<float> xs, zs;
        for (size_t k = i; k < e; ++k)
          xs.push_back(heads[k * RIG_BONE_COUNT + foot].x), zs.push_back(heads[k * RIG_BONE_COUNT + foot].z);
        V lockPos = v3(Calib::median(xs, 0, 1), 0, Calib::median(zs, 0, 1));
        for (long k = (long)i - 3; k < (long)e + 3; ++k)
        {
          if (k < 0 || k >= (long)n)
            continue;
          float wk = k < (long)i ? 1 - (float)(i - k) / 4 : k >= (long)e ? 1 - (float)(k - e + 1) / 4 : 1;
          if (wk > w[k])
            w[k] = wk, target[k] = lockPos;
        }
        for (size_t k = i; k < e; ++k)
          poses[k].footContact[s] = true;
      }
      i = e;
    }
    for (size_t i = 0; i < n; ++i)
      if (w[i] > 0)
      {
        V a = heads[i * RIG_BONE_COUNT + foot];
        legIk(skeleton, poses[i], s, v3(a.x + (target[i].x - a.x) * w[i], a.y, a.z + (target[i].z - a.z) * w[i]));
      }
  }
}

// -------------------------------------------------------------------------------------------------------------------
// Export.

namespace
{

// R = Rz(z) Rx(x) Ry(y) (BVH "Zrotation Xrotation Yrotation"), degrees; the solution nearest prev.
void eulerZXY(Q q, float *prev, float out[3])
{
  V cx = rot(q, v3(1, 0, 0)), cy = rot(q, v3(0, 1, 0)), cz = rot(q, v3(0, 0, 1));
  // m[r][c]: column c is the image of axis c.
  float m20 = cx.z, m21 = cy.z, m22 = cz.z, m01 = cy.x, m11 = cy.y;
  float x = std::atan2(m21, std::sqrt(m20 * m20 + m22 * m22));
  float y = std::atan2(-m20, m22), z = std::atan2(-m01, m11);
  float sol[2][3] = {{z, x, y}, {z + PI, PI - x, y + PI}};
  float best = 1e30f;
  for (int s = 0; s < 2; ++s)
  {
    float a[3];
    float d = 0;
    for (int k = 0; k < 3; ++k)
    {
      a[k] = sol[s][k] / DEG;
      if (prev)
      {
        a[k] -= 360 * std::floor((a[k] - prev[k]) / 360 + 0.5f);
        d += (a[k] - prev[k]) * (a[k] - prev[k]);
      }
      else if (s == 1)
        d = 1e31f;
    }
    if (d < best)
      best = d, out[0] = a[0], out[1] = a[1], out[2] = a[2];
  }
}

bool include(int b, bool fingers) { return fingers || b < RIG_BODY_BONE_COUNT; }

void writeJoint(std::ostream &o, const RigSkeleton &sk, int b, int depth, const RigBvhOptions &opt)
{
  std::string ind(depth * 2, ' ');
  std::string name = opt.mixamoNames ? std::string("mixamorig:") + MIXAMO[b] : NAMES[b];
  V off = fromRV(sk.offset[b]) * opt.scale;
  o << ind << (PARENT[b] < 0 ? "ROOT " : "JOINT ") << name << "\n" << ind << "{\n";
  o << ind << "  OFFSET " << off.x << " " << off.y << " " << off.z << "\n";
  if (PARENT[b] < 0)
    o << ind << "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n";
  else
    o << ind << "  CHANNELS 3 Zrotation Xrotation Yrotation\n";
  bool child = false;
  for (int c = b + 1; c < RIG_BONE_COUNT; ++c)
    if (PARENT[c] == b && include(c, opt.fingers))
    {
      writeJoint(o, sk, c, depth + 1, opt);
      child = true;
    }
  if (!child)
  {
    V t = fromRV(sk.tail[b]) * opt.scale;
    o << ind << "  End Site\n" << ind << "  {\n" << ind << "    OFFSET " << t.x << " " << t.y << " " << t.z << "\n"
      << ind << "  }\n";
  }
  o << ind << "}\n";
}

void order(int b, bool fingers, std::vector<int> &out)
{
  out.push_back(b);
  for (int c = b + 1; c < RIG_BONE_COUNT; ++c)
    if (PARENT[c] == b && include(c, fingers))
      order(c, fingers, out);
}

} // namespace

bool writeBvh(const std::string &path, const RigSkeleton &skeleton, const std::vector<RigPose> &poses, float fps,
              const RigBvhOptions &options)
{
  std::ofstream o(path.c_str());
  if (!o)
    return false;
  o.precision(7);
  o << "HIERARCHY\n";
  writeJoint(o, skeleton, RigBone_Hips, 0, options);
  std::vector<int> bones;
  order(RigBone_Hips, options.fingers, bones);
  o << "MOTION\nFrames: " << poses.size() << "\nFrame Time: " << 1.0 / fps << "\n";
  std::vector<float> prev(RIG_BONE_COUNT * 3);
  for (size_t i = 0; i < poses.size(); ++i)
  {
    const RigPose &p = poses[i];
    V h = fromRV(p.hips) * options.scale;
    o << h.x << " " << h.y << " " << h.z;
    for (size_t k = 0; k < bones.size(); ++k)
    {
      float e[3];
      eulerZXY(qnorm(fromV4(p.rotation[bones[k]])), i ? &prev[bones[k] * 3] : 0, e);
      memcpy(&prev[bones[k] * 3], e, sizeof e);
      for (int c = 0; c < 3; ++c)
        o << " " << (std::fabs(e[c]) < 5e-5f ? 0.0f : e[c]);
    }
    o << "\n";
  }
  return (bool)o;
}

bool writeRigJson(const std::string &path, const RigSkeleton &skeleton, const std::vector<RigPose> &poses, float fps)
{
  std::ofstream o(path.c_str());
  if (!o)
    return false;
  char b[64];
  struct F
  {
    static const char *num(char *b, float v)
    {
      snprintf(b, 64, "%.5g", std::fabs(v) < 1e-7f ? 0.0f : v);
      return b;
    }
  };
  o << "{\n  \"format\": \"libfreenect2 rig 1\",\n  \"fps\": " << F::num(b, fps)
    << ",\n  \"space\": \"right-handed, metres, +Y up, floor y = 0, the person faces +Z in the rest pose, "
       "their left +X\",\n  \"rotations\": \"local quaternions [x, y, z, w] relative to the parent; identity = T-pose\",\n"
    << "  \"bones\": [";
  for (int i = 0; i < RIG_BONE_COUNT; ++i)
    o << (i ? ", " : "") << '"' << NAMES[i] << '"';
  o << "],\n  \"parents\": [";
  for (int i = 0; i < RIG_BONE_COUNT; ++i)
    o << (i ? ", " : "") << PARENT[i];
  o << "],\n  \"rest\": {\"offsets\": [";
  for (int i = 0; i < RIG_BONE_COUNT; ++i)
  {
    o << (i ? ", " : "") << '[' << F::num(b, skeleton.offset[i].x);
    o << ", " << F::num(b, skeleton.offset[i].y);
    o << ", " << F::num(b, skeleton.offset[i].z) << ']';
  }
  o << "],\n    \"tails\": [";
  for (int i = 0; i < RIG_BONE_COUNT; ++i)
  {
    o << (i ? ", " : "") << '[' << F::num(b, skeleton.tail[i].x);
    o << ", " << F::num(b, skeleton.tail[i].y);
    o << ", " << F::num(b, skeleton.tail[i].z) << ']';
  }
  o << "]},\n";
  size_t first = 0;
  while (first + 1 < poses.size() && !poses[first].valid)
    ++first;
  if (!poses.empty())
  {
    const RigPose &p = poses[first];
    o << "  \"sensor\": {\"position\": [" << F::num(b, p.sensor.x);
    o << ", " << F::num(b, p.sensor.y);
    o << ", " << F::num(b, p.sensor.z) << "], \"rotation\": [" << F::num(b, p.sensorRotation.x);
    o << ", " << F::num(b, p.sensorRotation.y);
    o << ", " << F::num(b, p.sensorRotation.z);
    o << ", " << F::num(b, p.sensorRotation.w) << "]},\n";
  }
  o << "  \"frames\": [\n";
  for (size_t i = 0; i < poses.size(); ++i)
  {
    const RigPose &p = poses[i];
    o << "    {\"valid\": " << (p.valid ? "true" : "false") << ", \"hips\": [" << F::num(b, p.hips.x);
    o << ", " << F::num(b, p.hips.y);
    o << ", " << F::num(b, p.hips.z) << "], \"contact\": [" << (p.footContact[0] ? 1 : 0) << ", "
      << (p.footContact[1] ? 1 : 0) << "], \"rot\": [";
    for (int k = 0; k < RIG_BONE_COUNT; ++k)
    {
      const Vector4 &q = p.rotation[k];
      o << (k ? ", " : "") << '[' << F::num(b, q.x);
      o << ", " << F::num(b, q.y);
      o << ", " << F::num(b, q.z);
      o << ", " << F::num(b, q.w) << ']';
    }
    o << "], \"conf\": [";
    for (int k = 0; k < RIG_BONE_COUNT; ++k)
    {
      snprintf(b, sizeof b, "%.2f", p.confidence[k]);
      o << (k ? ", " : "") << b;
    }
    o << "]}" << (i + 1 < poses.size() ? "," : "") << "\n";
  }
  o << "  ]\n}\n";
  return (bool)o;
}

} /* namespace libfreenect2 */
