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

#include "pose_skeleton.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace libfreenect2
{
namespace pose
{

namespace
{

const float PI = 3.14159265f;
const float TRACKED_CONF = 0.5f;  // network confidence for Tracked
const float INFERRED_CONF = 0.2f; // ... for Inferred; below that NotTracked
const size_t MAX_SAMPLES = 120;   // bone length measurements kept per bone (4 s)
const float SPINE_MID = 0.38f;     // SpineMid between SpineBase (0) and SpineShoulder (1)
const float NECK = 0.23f;         // Neck between SpineShoulder (0) and Head (1)

// Bone lengths of a 1.75 m adult in metres (shoulder->elbow, ...), the prior until a person's own are measured.
const float DEFAULT_LENGTH[Skeleton::BONE_COUNT] = {0.29f, 0.25f, 0.07f, 0.42f, 0.41f, 0.13f, 0.18f, 0.09f, 0.50f, 0.30f};

// Distance from the body surface to the joint centre along the view ray, per COCO keypoint (metres).
float surfaceToCentre(int k)
{
  switch (k)
  {
  case KP_LSHOULDER: case KP_RSHOULDER: return 0.045f;
  case KP_LELBOW: case KP_RELBOW: return 0.035f;
  case KP_LWRIST: case KP_RWRIST: return 0.025f;
  case KP_LHIP: case KP_RHIP: return 0.07f;
  case KP_LKNEE: case KP_RKNEE: return 0.045f;
  case KP_LANKLE: case KP_RANKLE: return 0.035f;
  default: return k >= KP_LHAND ? 0.01f : k >= KP_FACE ? 0.0f : 0.02f;
  }
}

struct V3
{
  float x, y, z;
};
V3 v3(float x, float y, float z) { V3 v = {x, y, z}; return v; }
V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
V3 operator*(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
float len(V3 a) { return std::sqrt(dot(a, a)); }
V3 lerp(V3 a, V3 b, float t) { return a + (b - a) * t; }

// A joint before filtering.
struct Est
{
  V3 ray;       // (rx, ry, 1)
  float zSurf;  // measured surface depth, 0 = none
  float zMeas;  // measured joint depth (surface + offset), 0 = none
  float conf;
  float u, v;
  V3 p;         // placed position
  int state;
  bool depthOk; // the measured depth was used
  bool offBody; // the measured depth is from outside this person's body index
};

// Limbs may take depth from outside their body index (zAny), trusted less.
Est fromKp(const Keypoint &k, int index, bool limb = false)
{
  Est e;
  e.ray = v3(k.rx, k.ry, 1);
  e.offBody = k.z <= 0 && limb && k.zAny > 0;
  e.zSurf = k.z > 0 || !limb ? k.z : k.zAny;
  e.zMeas = e.zSurf > 0 ? e.zSurf + surfaceToCentre(index) : 0;
  e.conf = k.conf;
  e.u = k.u;
  e.v = k.v;
  e.p = v3(0, 0, 0);
  e.state = TrackingState_NotTracked;
  e.depthOk = false;
  return e;
}

// Confidence-weighted mean of keypoints (ray and pixel), median measured depth, mean confidence.
Est combine(const Keypoint *kp, const int *idx, int n, float offset, bool limb = false)
{
  Est e = fromKp(kp[idx[0]], idx[0], limb);
  float w = 0, rx = 0, ry = 0, u = 0, v = 0, conf = 0;
  float zs[8];
  int nz = 0, off = 0;
  for (int i = 0; i < n; ++i)
  {
    const Keypoint &k = kp[idx[i]];
    float c = std::max(k.conf, 1e-3f);
    w += c, rx += c * k.rx, ry += c * k.ry, u += c * k.u, v += c * k.v, conf += k.conf;
    float z = k.z > 0 || !limb ? k.z : k.zAny;
    if (z > 0 && k.conf >= INFERRED_CONF && nz < 8)
      zs[nz++] = z, off += k.z <= 0;
  }
  e.offBody = off * 2 > nz;
  e.ray = v3(rx / w, ry / w, 1);
  e.u = u / w;
  e.v = v / w;
  e.conf = conf / n;
  for (int i = 1; i < nz; ++i) // insertion sort, a handful of values
    for (int k = i; k > 0 && zs[k] < zs[k - 1]; --k)
      std::swap(zs[k], zs[k - 1]);
  e.zSurf = nz ? zs[nz / 2] : 0;
  e.zMeas = nz ? e.zSurf + offset : 0;
  return e;
}

int stateFor(float conf)
{
  return conf >= TRACKED_CONF ? TrackingState_Tracked : conf >= INFERRED_CONF ? TrackingState_Inferred : TrackingState_NotTracked;
}

// Depths of a limb chain (e.g. elbow, wrist, hand) along their pixel rays, from the placed root (shoulder), as a
// small least-squares problem: each joint near its measured depth (weighted by confidence, less off the body), never
// in front of the surface seen at its pixel, each bone near its length, and each joint near last frame's depth. Soft terms instead of hard rules: no flipping between the two depths a bone allows.
void fitChain(const Est &root, Est **chain, const float *L, const float *prevZ, int n)
{
  float z[3], zp[3];
  for (int i = 0; i < n; ++i)
  {
    const Est &e = *chain[i];
    z[i] = prevZ[i] > 0 ? prevZ[i] : e.zMeas > 0 ? e.zMeas : (i ? z[i - 1] : root.p.z);
  }
  // residuals: per joint measurement, surface bound, temporal; per bone length -> at most 4 * 3
  struct R
  {
    static int eval(const Est &root, Est **chain, const float *L, const float *prevZ, int n, const float *z, float *r)
    {
      int m = 0;
      V3 parent = root.p;
      for (int i = 0; i < n; ++i)
      {
        const Est &e = *chain[i];
        float c = std::max(e.conf, 0.05f);
        if (e.zMeas > 0)
        {
          // A sure joint sits at its measured depth. An unsure one is most likely hidden: what is seen at its pixel
          // is then in front of it, so that depth only bounds it from the front.
          r[m++] = e.conf >= TRACKED_CONF ? (z[i] - e.zMeas) / ((e.offBody ? 0.05f : 0.02f) / (c * c)) : 0;
          r[m++] = z[i] < e.zSurf ? (e.zSurf - z[i]) / 0.01f : 0;
        }
        r[m++] = prevZ[i] > 0 ? (z[i] - prevZ[i]) / 0.15f : 0;
        V3 p = e.ray * z[i];
        r[m++] = (len(p - parent) - L[i]) / (0.08f * L[i]);
        parent = p;
      }
      return m;
    }
  };
  float r[12], rp[12], jac[12][3];
  for (int it = 0; it < 8; ++it)
  {
    int m = R::eval(root, chain, L, prevZ, n, z, r);
    for (int k = 0; k < n; ++k)
    {
      for (int i = 0; i < n; ++i)
        zp[i] = z[i];
      zp[k] += 1e-3f;
      R::eval(root, chain, L, prevZ, n, zp, rp);
      for (int q = 0; q < m; ++q)
        jac[q][k] = (rp[q] - r[q]) / 1e-3f;
    }
    // Damped Gauss-Newton: (J'J + lambda I) dz = -J'r, solved by Gaussian elimination.
    double A[3][4];
    for (int i = 0; i < n; ++i)
    {
      for (int k = 0; k < n; ++k)
      {
        double sum = i == k ? 1e-3 : 0;
        for (int q = 0; q < m; ++q)
          sum += (double)jac[q][i] * jac[q][k];
        A[i][k] = sum;
      }
      double g = 0;
      for (int q = 0; q < m; ++q)
        g += (double)jac[q][i] * r[q];
      A[i][n] = -g;
    }
    for (int i = 0; i < n; ++i)
      for (int k = i + 1; k < n; ++k)
      {
        double f = A[k][i] / A[i][i];
        for (int c = i; c <= n; ++c)
          A[k][c] -= f * A[i][c];
      }
    float step = 0;
    for (int i = n - 1; i >= 0; --i)
    {
      double v = A[i][n];
      for (int k = i + 1; k < n; ++k)
        v -= A[i][k] * zp[k];
      zp[i] = (float)(v / A[i][i]);
    }
    for (int i = 0; i < n; ++i)
    {
      float d = std::max(-0.2f, std::min(0.2f, zp[i]));
      z[i] = std::max(0.3f, z[i] + d);
      step = std::max(step, std::fabs(d));
    }
    if (step < 1e-4f)
      break;
  }
  for (int i = 0; i < n; ++i)
  {
    Est &e = *chain[i];
    e.p = e.ray * z[i];
    e.depthOk = e.zMeas > 0 && !e.offBody && std::fabs(z[i] - e.zMeas) < 0.05f;
  }
}

// A short bone (finger tip, thumb): its measured depth if it is within reach of the parent, else the parent's depth.
void placeShort(Est &e, const Est &parent, float L)
{
  e.depthOk = e.zMeas > 0 && !e.offBody && len(e.ray * e.zMeas - parent.p) < 1.5f * L;
  e.p = e.ray * (e.zMeas > 0 && len(e.ray * e.zMeas - parent.p) < 1.5f * L ? e.zMeas : parent.p.z);
}

// Root joint (shoulder, hip, head): its own depth, else the given fallback depth.
void placeRoot(Est &e, float fallbackZ)
{
  e.depthOk = e.zMeas > 0;
  e.p = e.ray * (e.zMeas > 0 ? e.zMeas : fallbackZ);
}

void finishState(Est &e)
{
  e.state = stateFor(e.conf);
  if (!e.depthOk && e.state == TrackingState_Tracked)
    e.state = TrackingState_Inferred;
  if ((e.u < 0 || e.u > 511 || e.v < 0 || e.v > 423) && e.state == TrackingState_Tracked)
    e.state = TrackingState_Inferred;
}

Est derived(const Est &a, const Est &b, float t)
{
  Est e = a;
  e.p = lerp(a.p, b.p, t);
  e.conf = std::min(a.conf, b.conf);
  e.state = std::min(a.state, b.state);
  e.u = a.u + (b.u - a.u) * t;
  e.v = a.v + (b.v - a.v) * t;
  e.depthOk = a.depthOk && b.depthOk;
  return e;
}

Vector4 quatFromAxes(V3 x, V3 y, V3 z)
{
  // Columns x, y, z form the rotation matrix.
  float m00 = x.x, m01 = y.x, m02 = z.x, m10 = x.y, m11 = y.y, m12 = z.y, m20 = x.z, m21 = y.z, m22 = z.z;
  Vector4 q;
  float tr = m00 + m11 + m22;
  if (tr > 0)
  {
    float s = std::sqrt(tr + 1) * 2;
    q.w = 0.25f * s, q.x = (m21 - m12) / s, q.y = (m02 - m20) / s, q.z = (m10 - m01) / s;
  }
  else if (m00 > m11 && m00 > m22)
  {
    float s = std::sqrt(1 + m00 - m11 - m22) * 2;
    q.w = (m21 - m12) / s, q.x = 0.25f * s, q.y = (m01 + m10) / s, q.z = (m02 + m20) / s;
  }
  else if (m11 > m22)
  {
    float s = std::sqrt(1 + m11 - m00 - m22) * 2;
    q.w = (m02 - m20) / s, q.x = (m01 + m10) / s, q.y = 0.25f * s, q.z = (m12 + m21) / s;
  }
  else
  {
    float s = std::sqrt(1 + m22 - m00 - m11) * 2;
    q.w = (m10 - m01) / s, q.x = (m02 + m20) / s, q.y = (m12 + m21) / s, q.z = 0.25f * s;
  }
  return q;
}

V3 pos(const Body &b, int j) { return v3(b.joints[j].position.x, b.joints[j].position.y, b.joints[j].position.z); }

// x orthogonalised against unit y; fallback when x is (nearly) parallel to y.
V3 orthoX(V3 x, V3 y, V3 fallback)
{
  V3 o = x - y * dot(x, y);
  float l = len(o);
  if (l < 1e-4f)
  {
    o = fallback - y * dot(fallback, y);
    l = len(o);
    if (l < 1e-4f)
    {
      o = cross(y, v3(0, 0, 1));
      l = len(o);
    }
  }
  return o * (1 / l);
}

// Joint orientations as in the SDK: the joint's frame has Y along the bone to its child, absolute (camera space),
// leaf joints (Head, HandTip, Thumb, Foot) are zero. X is the person's left-to-right direction for the spine and is
// carried down each limb with minimal twist; the wrist and hand take their X from the thumb when it is seen. A person
// standing upright and facing the sensor has identity quaternions along the spine.
void orientations(Body &b)
{
  static const int child[JointType_Count] = {
    JointType_SpineMid, JointType_SpineShoulder, JointType_Head, -1,
    JointType_ElbowLeft, JointType_WristLeft, JointType_HandLeft, JointType_HandTipLeft,
    JointType_ElbowRight, JointType_WristRight, JointType_HandRight, JointType_HandTipRight,
    JointType_KneeLeft, JointType_AnkleLeft, JointType_FootLeft, -1,
    JointType_KneeRight, JointType_AnkleRight, JointType_FootRight, -1,
    JointType_Neck, -1, -1, -1, -1};
  // The joint whose X axis a joint inherits (processed before it in this order).
  static const int order[] = {
    JointType_SpineBase, JointType_SpineMid, JointType_SpineShoulder, JointType_Neck,
    JointType_ShoulderLeft, JointType_ElbowLeft, JointType_WristLeft, JointType_HandLeft,
    JointType_ShoulderRight, JointType_ElbowRight, JointType_WristRight, JointType_HandRight,
    JointType_HipLeft, JointType_KneeLeft, JointType_AnkleLeft, JointType_HipRight, JointType_KneeRight, JointType_AnkleRight};
  static const int inherit[JointType_Count] = {
    -1, JointType_SpineBase, -1, JointType_SpineShoulder,
    JointType_SpineShoulder, JointType_ShoulderLeft, JointType_ElbowLeft, JointType_WristLeft,
    JointType_SpineShoulder, JointType_ShoulderRight, JointType_ElbowRight, JointType_WristRight,
    JointType_SpineBase, JointType_HipLeft, JointType_KneeLeft, -1,
    JointType_SpineBase, JointType_HipRight, JointType_KneeRight, -1,
    JointType_SpineMid, -1, -1, -1, -1};
  V3 xs[JointType_Count];
  for (int j = 0; j < JointType_Count; ++j)
  {
    Vector4 zero = {0, 0, 0, 0};
    b.jointOrientations[j].orientation = zero;
    xs[j] = v3(1, 0, 0);
  }
  V3 hipX = pos(b, JointType_HipRight) - pos(b, JointType_HipLeft);
  V3 shoulderX = pos(b, JointType_ShoulderRight) - pos(b, JointType_ShoulderLeft);
  for (size_t i = 0; i < sizeof(order) / sizeof(order[0]); ++i)
  {
    int j = order[i];
    V3 y = pos(b, child[j]) - pos(b, j);
    float l = len(y);
    if (l < 1e-4f)
      continue;
    y = y * (1 / l);
    V3 want = inherit[j] >= 0 ? xs[inherit[j]] : v3(1, 0, 0);
    if (j == JointType_SpineBase)
      want = hipX;
    else if (j == JointType_SpineShoulder || j == JointType_SpineMid)
      want = shoulderX;
    else if (j == JointType_WristLeft || j == JointType_HandLeft || j == JointType_WristRight || j == JointType_HandRight)
    {
      bool left = j == JointType_WristLeft || j == JointType_HandLeft;
      const Joint &thumb = b.joints[left ? JointType_ThumbLeft : JointType_ThumbRight];
      // The thumb is on the inner side; for the left hand that is towards the person's right (+X when facing).
      if (thumb.state == TrackingState_Tracked)
      {
        V3 t = pos(b, left ? JointType_ThumbLeft : JointType_ThumbRight) - pos(b, left ? JointType_HandLeft : JointType_HandRight);
        want = left ? t : t * -1;
      }
    }
    V3 x = orthoX(want, y, xs[inherit[j] >= 0 ? inherit[j] : j]);
    xs[j] = x;
    b.jointOrientations[j].orientation = quatFromAxes(x, y, cross(x, y));
  }
}

const float BONE_DEFAULT_SCALE_MIN = 0.6f, BONE_DEFAULT_SCALE_MAX = 1.3f;

} // namespace

void OneEuro::apply(float p[3], float dt, float mincutoff, float beta, float dcutoff)
{
  if (!init)
  {
    for (int i = 0; i < 3; ++i)
      x[i] = p[i], dx[i] = 0;
    init = true;
    return;
  }
  float ad = 1 / (1 + 1 / (2 * PI * dcutoff * dt));
  float speed = 0;
  for (int i = 0; i < 3; ++i)
  {
    float d = (p[i] - x[i]) / dt;
    dx[i] += ad * (d - dx[i]);
    speed += dx[i] * dx[i];
  }
  float cutoff = mincutoff + beta * std::sqrt(speed);
  float a = 1 / (1 + 1 / (2 * PI * cutoff * dt));
  for (int i = 0; i < 3; ++i)
  {
    x[i] += a * (p[i] - x[i]);
    p[i] = x[i];
  }
}

Skeleton::Skeleton(): scale_(1), extra_(KP_COUNT)
{
  for (int b = 0; b < BONE_COUNT; ++b)
  {
    next_[b] = 0;
    length_[b] = DEFAULT_LENGTH[b];
  }
  for (int j = 0; j < JointType_Count; ++j)
    lastZ_[j] = 0;
  up_[0] = up_[1] = up_[2] = 0;
}

float Skeleton::boneLength(int bone) const { return length_[bone]; }

void Skeleton::addSample(int bone, float l)
{
  float expect = DEFAULT_LENGTH[bone] * scale_;
  if (!(l > 0.5f * expect && l < 1.6f * expect))
    return;
  std::vector<float> &s = samples_[bone];
  if (s.size() < MAX_SAMPLES)
    s.push_back(l);
  else
    s[next_[bone]++ % MAX_SAMPLES] = l;
}

void Skeleton::updateLengths()
{
  // The torso sets the scale of the prior; each bone switches to its own median once it has enough measurements.
  std::vector<float> t = samples_[Torso];
  if (t.size() >= 8)
  {
    std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
    scale_ = std::min(std::max(t[t.size() / 2] / DEFAULT_LENGTH[Torso], BONE_DEFAULT_SCALE_MIN), BONE_DEFAULT_SCALE_MAX);
  }
  for (int b = 0; b < BONE_COUNT; ++b)
  {
    std::vector<float> s = samples_[b];
    if (s.size() < 8)
    {
      length_[b] = DEFAULT_LENGTH[b] * scale_;
      continue;
    }
    std::nth_element(s.begin(), s.begin() + s.size() / 2, s.end());
    length_[b] = s[s.size() / 2];
  }
}

void Skeleton::update(const Keypoint *kp, float fallbackZ, float dt, bool filter, bool face, Body &body)
{
  updateLengths();

  // Torso roots: shoulders and hips with their own depth, else the other side's, else the body's.
  Est sh[2] = {fromKp(kp[KP_LSHOULDER], KP_LSHOULDER), fromKp(kp[KP_RSHOULDER], KP_RSHOULDER)};
  Est hip[2] = {fromKp(kp[KP_LHIP], KP_LHIP), fromKp(kp[KP_RHIP], KP_RHIP)};
  for (int s = 0; s < 2; ++s)
  {
    placeRoot(sh[s], sh[1 - s].zMeas > 0 ? sh[1 - s].zMeas : fallbackZ);
    placeRoot(hip[s], hip[1 - s].zMeas > 0 ? hip[1 - s].zMeas : sh[s].p.z);
  }
  static const int headIdx[] = {KP_NOSE, KP_LEYE, KP_REYE, KP_LEAR, KP_REAR};
  Est head = combine(kp, headIdx, 5, 0.08f);
  placeRoot(head, sh[0].p.z * 0.5f + sh[1].p.z * 0.5f);

  // The network finds surface landmarks as people annotate them (COCO); the SDK's joints are joint centres. These
  // offsets, in the person's own frame, are the mean differences measured on the synthetic ground truth (body/synth).
  V3 right = sh[1].p - sh[0].p, up = (sh[0].p + sh[1].p) * 0.5f - (hip[0].p + hip[1].p) * 0.5f;
  if (len(right) < 0.05f)
    right = v3(1, 0, 0);
  right = right * (1 / len(right));
  // Hidden hips (sitting at a desk) give no spine direction: blend towards the camera's up by their confidence, and
  // smooth over time, so the offsets below do not shake the torso.
  float w = std::min(1.0f, std::max(0.0f, (std::min(hip[0].conf, hip[1].conf) - 0.1f) / 0.3f));
  up = (len(up) > 0.1f ? up * (w / len(up)) : v3(0, 0, 0)) + v3(0, 1, 0) * (1 - w);
  if (up_[1] != 0)
    up = v3(up_[0], up_[1], up_[2]) * 0.8f + up * (0.2f / len(up));
  up = orthoX(up, right, v3(0, 1, 0));
  up_[0] = up.x, up_[1] = up.y, up_[2] = up.z;
  V3 back = cross(right, up);
  sh[0].p = sh[0].p - right * 0.02f;
  sh[1].p = sh[1].p + right * 0.02f;
  hip[0].p = hip[0].p + up * -0.06f + back * 0.045f + right * 0.015f;
  hip[1].p = hip[1].p + up * -0.06f + back * 0.045f - right * 0.015f;
  head.p = head.p + up * 0.045f;

  // Limbs, outward from the torso.
  Est elbow[2], wrist[2], hand[2], tip[2], thumb[2], knee[2], ankle[2], foot[2];
  for (int s = 0; s < 2; ++s)
  {
    int hb = s ? KP_RHAND : KP_LHAND;
    elbow[s] = fromKp(kp[KP_LELBOW + s], KP_LELBOW + s, true);
    // The body's wrist and the hand's wrist are the same point seen by two heads of the network.
    int wi[] = {KP_LWRIST + s, hb};
    wrist[s] = combine(kp, wi, 2, surfaceToCentre(KP_LWRIST), true);
    int palm[] = {hb, hb + 5, hb + 9, hb + 17};
    hand[s] = combine(kp, palm, 4, 0.02f, true);
    Est *arm[] = {&elbow[s], &wrist[s], &hand[s]};
    float armL[] = {length_[UpperArm], length_[Forearm], length_[Hand]};
    int o = s ? 4 : 0;
    float armZ[] = {lastZ_[JointType_ElbowLeft + o], lastZ_[JointType_WristLeft + o], lastZ_[JointType_HandLeft + o]};
    fitChain(sh[s], arm, armL, armZ, 3);
    int ti[] = {hb + 12, hb + 8};
    tip[s] = combine(kp, ti, 2, 0.01f, true);
    placeShort(tip[s], hand[s], 0.09f * scale_);
    int th[] = {hb + 4};
    thumb[s] = combine(kp, th, 1, 0.01f, true);
    placeShort(thumb[s], wrist[s], 0.08f * scale_);
    knee[s] = fromKp(kp[KP_LKNEE + s], KP_LKNEE + s, true);
    ankle[s] = fromKp(kp[KP_LANKLE + s], KP_LANKLE + s, true);
    int toes[] = {s ? KP_RBIGTOE : KP_LBIGTOE, s ? KP_RSMALLTOE : KP_LSMALLTOE};
    foot[s] = combine(kp, toes, 2, 0.02f, true);
    Est *leg[] = {&knee[s], &ankle[s], &foot[s]};
    float legL[] = {length_[Thigh], length_[Shin], length_[Foot]};
    float legZ[] = {lastZ_[JointType_KneeLeft + o], lastZ_[JointType_AnkleLeft + o], lastZ_[JointType_FootLeft + o]};
    fitChain(hip[s], leg, legL, legZ, 3);
  }
  Est *all[] = {&sh[0], &sh[1], &hip[0], &hip[1], &head, &elbow[0], &elbow[1], &wrist[0], &wrist[1], &hand[0], &hand[1],
                &tip[0], &tip[1], &thumb[0], &thumb[1], &knee[0], &knee[1], &ankle[0], &ankle[1], &foot[0], &foot[1]};
  for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i)
    finishState(*all[i]);

  // Learn bone lengths from joints that are seen well and have their own depth.
  struct Pair { const Est *a, *b; int bone; };
  Pair pairs[] = {{&sh[0], &elbow[0], UpperArm}, {&sh[1], &elbow[1], UpperArm}, {&elbow[0], &wrist[0], Forearm},
                  {&elbow[1], &wrist[1], Forearm}, {&wrist[0], &hand[0], Hand}, {&wrist[1], &hand[1], Hand},
                  {&hip[0], &knee[0], Thigh}, {&hip[1], &knee[1], Thigh}, {&knee[0], &ankle[0], Shin},
                  {&knee[1], &ankle[1], Shin}, {&ankle[0], &foot[0], Foot}, {&ankle[1], &foot[1], Foot}};
  for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i)
    if (pairs[i].a->zMeas > 0 && pairs[i].b->zMeas > 0 && pairs[i].a->conf >= 0.6f && pairs[i].b->conf >= 0.6f)
      addSample(pairs[i].bone, len(pairs[i].a->ray * pairs[i].a->zMeas - pairs[i].b->ray * pairs[i].b->zMeas));
  if (sh[0].depthOk && sh[1].depthOk && hip[0].depthOk && hip[1].depthOk &&
      std::min(std::min(sh[0].conf, sh[1].conf), std::min(hip[0].conf, hip[1].conf)) >= 0.6f)
    addSample(Torso, len((sh[0].p + sh[1].p) * 0.5f - (hip[0].p + hip[1].p) * 0.5f));

  // The 25 SDK joints. The spine is interpolated between the shoulder and hip centres.
  // The spine: SpineShoulder at the base of the neck, above and behind the shoulder centre; SpineMid and Neck on the
  // lines between, where the synthetic ground truth puts them.
  Est spineShoulder = derived(sh[0], sh[1], 0.5f);
  spineShoulder.p = spineShoulder.p + up * 0.055f + back * 0.02f;
  Est spineBase = derived(hip[0], hip[1], 0.5f);
  Est out[JointType_Count];
  out[JointType_SpineBase] = spineBase;
  out[JointType_SpineMid] = derived(spineBase, spineShoulder, SPINE_MID);
  out[JointType_SpineShoulder] = spineShoulder;
  out[JointType_Head] = head;
  out[JointType_Neck] = derived(spineShoulder, head, NECK);
  for (int s = 0; s < 2; ++s)
  {
    int o = s ? 4 : 0, legs = s ? 4 : 0;
    out[JointType_ShoulderLeft + o] = sh[s];
    out[JointType_ElbowLeft + o] = elbow[s];
    out[JointType_WristLeft + o] = wrist[s];
    out[JointType_HandLeft + o] = hand[s];
    out[JointType_HipLeft + legs] = hip[s];
    out[JointType_KneeLeft + legs] = knee[s];
    out[JointType_AnkleLeft + legs] = ankle[s];
    out[JointType_FootLeft + legs] = foot[s];
    out[s ? JointType_HandTipRight : JointType_HandTipLeft] = tip[s];
    out[s ? JointType_ThumbRight : JointType_ThumbLeft] = thumb[s];
  }

  for (int j = 0; j < JointType_Count; ++j)
  {
    Est &e = out[j];
    lastZ_[j] = e.p.z;
    float p[3] = {e.p.x, e.p.y, e.p.z};
    if (filter)
    {
      // Less confident joints are smoothed more.
      bool sure = e.state == TrackingState_Tracked;
      joints_[j].apply(p, dt, sure ? 1.5f : 0.7f, sure ? 2.0f : 1.0f);
    }
    else
      joints_[j].reset();
    Joint &jt = body.joints[j];
    jt.type = j;
    jt.position.x = p[0], jt.position.y = p[1], jt.position.z = p[2];
    jt.depthPosition.x = e.u, jt.depthPosition.y = e.v;
    jt.confidence = e.conf;
    jt.state = (TrackingState)e.state;
  }
  orientations(body);

  // Extended keypoints: hands always, face on request. Depth from their own pixel, else from the hand / head.
  for (int s = 0; s < 2; ++s)
  {
    (s ? body.handRightKeypoints : body.handLeftKeypoints).resize(HAND_KEYPOINT_COUNT);
    int hb = s ? KP_RHAND : KP_LHAND;
    TrackingConfidence conf;
    HandState st = classifyHand(kp + hb, 0.3f, conf);
    const Joint &hj = body.joints[s ? JointType_HandRight : JointType_HandLeft];
    if (hj.state == TrackingState_NotTracked)
      st = HandState_NotTracked, conf = TrackingConfidence_Low;
    // Majority of the last five frames, so a single odd frame does not flip the state.
    std::deque<int> &h = handHistory_[s];
    h.push_back(st);
    if (h.size() > 5)
      h.pop_front();
    int best = st, bestCount = 0;
    for (size_t i = 0; i < h.size(); ++i)
    {
      int c = (int)std::count(h.begin(), h.end(), h[i]);
      if (c > bestCount)
        best = h[i], bestCount = c;
    }
    (s ? body.handRightState : body.handLeftState) = (HandState)best;
    (s ? body.handRightConfidence : body.handLeftConfidence) = best == st ? conf : TrackingConfidence_Low;
  }
  // Body and foot keypoints (eyes, ears, heels, toes...) are kept as well, with the depth of the joint they belong to
  // as the fallback.
  const Est *bodyRef[BODY_KEYPOINT_COUNT] = {&head, &head, &head, &head, &head, &sh[0], &sh[1], &elbow[0], &elbow[1],
                                             &wrist[0], &wrist[1], &hip[0], &hip[1], &knee[0], &knee[1], &ankle[0],
                                             &ankle[1], &foot[0], &foot[0], &foot[0], &foot[1], &foot[1], &foot[1]};
  body.bodyKeypoints.resize(BODY_KEYPOINT_COUNT);
  body.faceKeypoints.resize(face ? KP_LHAND - KP_FACE : 0);
  for (int k = 0; k < KP_COUNT; ++k)
  {
    if (k == BODY_KEYPOINT_COUNT && !face)
      k = KP_LHAND;
    bool isFace = k >= KP_FACE && k < KP_LHAND, isBody = k < BODY_KEYPOINT_COUNT;
    const Keypoint &q = kp[k];
    float ref = isBody ? bodyRef[k]->p.z - (k < KP_LSHOULDER ? 0.08f : 0.0f)
              : isFace ? head.p.z - 0.08f : (k < KP_RHAND ? hand[0] : hand[1]).p.z;
    float zq = q.z > 0 ? q.z : std::fabs(q.zAny - ref) < 0.15f ? q.zAny : 0;
    float z = zq > 0 ? zq + surfaceToCentre(k) : ref;
    float p[3] = {q.rx * z, q.ry * z, z};
    OneEuro &f = extra_[k];
    if (filter)
      f.apply(p, dt, 2.0f, 3.0f);
    else
      f.reset();
    Joint &jt = isBody ? body.bodyKeypoints[k] : isFace ? body.faceKeypoints[k - KP_FACE]
              : k < KP_RHAND ? body.handLeftKeypoints[k - KP_LHAND] : body.handRightKeypoints[k - KP_RHAND];
    jt.type = isBody ? k : isFace ? k - KP_FACE : k < KP_RHAND ? k - KP_LHAND : k - KP_RHAND;
    jt.position.x = p[0], jt.position.y = p[1], jt.position.z = p[2];
    jt.depthPosition.x = q.u, jt.depthPosition.y = q.v;
    jt.colorPosition.x = jt.colorPosition.y = -1;
    jt.confidence = q.conf;
    jt.state = (TrackingState)stateFor(q.conf);
  }
}

HandState classifyHand(const Keypoint *h, float minConf, TrackingConfidence &confidence)
{
  confidence = TrackingConfidence_Low;
  float mean = 0;
  for (int i = 0; i < HAND_KEYPOINT_COUNT; ++i)
    mean += h[i].conf;
  mean /= HAND_KEYPOINT_COUNT;
  if (mean < minConf)
    return HandState_Unknown;
  // A finger is extended when its tip is clearly farther from the wrist than its middle joint (PIP); in a fist the
  // tip folds back towards the palm. Both distances shrink together when the hand turns away, so the ratio holds.
  bool ext[4];
  float margin = 1e9f;
  for (int f = 0; f < 4; ++f)
  {
    const Keypoint &w = h[0], &pip = h[6 + 4 * f], &tip = h[8 + 4 * f];
    float dp = std::hypot(pip.u - w.u, pip.v - w.v), dt = std::hypot(tip.u - w.u, tip.v - w.v);
    float q = dp > 1e-3f ? dt / dp : 1;
    ext[f] = q > 1.15f;
    margin = std::min(margin, std::fabs(q - 1.15f));
  }
  int n = ext[0] + ext[1] + ext[2] + ext[3];
  if (mean >= 0.5f && margin > 0.08f)
    confidence = TrackingConfidence_High;
  if (n >= 3)
    return HandState_Open;
  if (ext[0] && !ext[2] && !ext[3])
    return HandState_Lasso;
  if (n == 0 || (n == 1 && !ext[0]))
    return HandState_Closed;
  confidence = TrackingConfidence_Low;
  return HandState_Unknown;
}

} /* namespace pose */
} /* namespace libfreenect2 */
