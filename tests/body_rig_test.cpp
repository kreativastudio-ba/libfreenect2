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

/** @file body_rig_test.cpp RigSolver (body_rig.h) without a Kinect: random poses within the joint limits -> forward
 * kinematics -> synthetic Body (joints, hand and body keypoints, in camera space under a tilted sensor) -> solve ->
 * compare (rotations, joint positions); joint limits; live solver = whole-take solver; foot locking; BVH parse-back.
 *
 *     body_rig_test                     the checks (ctest)
 *     body_rig_test synth <file>        accuracy on the synthetic ground truth (tools/mocap/synth_to_txt.py)
 */

#include <libfreenect2/body_rig.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

using namespace libfreenect2;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); ++failures; } } while (0)

namespace
{

const float PI = 3.14159265f, DEG = PI / 180;

struct V { float x, y, z; };
V v3(float x, float y, float z) { V v = {x, y, z}; return v; }
V operator+(V a, V b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
V operator-(V a, V b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
V operator*(V a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V cross(V a, V b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
float len(V a) { return std::sqrt(dot(a, a)); }
V norm(V a) { return a * (1 / len(a)); }
V fromRV(const RigVector &r) { return v3(r.x, r.y, r.z); }

struct Q { float x, y, z, w; };
Q q4(float x, float y, float z, float w) { Q q = {x, y, z, w}; return q; }
const Q QI = {0, 0, 0, 1};
Q operator*(Q a, Q b)
{
  return q4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}
Q axisAngle(V a, float t) { a = norm(a); float s = std::sin(t / 2); return q4(a.x * s, a.y * s, a.z * s, std::cos(t / 2)); }
V rot(Q q, V v)
{
  V u = v3(q.x, q.y, q.z), t = cross(u, v) * 2;
  return v + t * q.w + cross(u, t);
}
Q slerpI(Q q, float t) // slerp(identity, q, t)
{
  if (q.w < 0) q = q4(-q.x, -q.y, -q.z, -q.w);
  float a = std::acos(std::min(1.0f, q.w)), s = std::sin(a);
  if (s < 1e-6f) return QI;
  float k = std::sin(t * a) / s;
  return q4(q.x * k, q.y * k, q.z * k, std::cos(t * a));
}
// Angle between two rotations in degrees, precise near 0 (the vector part of conj(a) * b).
float qangle(Q a, Q b)
{
  double w = (double)a.w * b.w + (double)a.x * b.x + (double)a.y * b.y + (double)a.z * b.z;
  double x = (double)a.w * b.x - (double)a.x * b.w - (double)a.y * b.z + (double)a.z * b.y;
  double y = (double)a.w * b.y + (double)a.x * b.z - (double)a.y * b.w - (double)a.z * b.x;
  double z = (double)a.w * b.z - (double)a.x * b.y + (double)a.y * b.x - (double)a.z * b.w;
  return (float)(2 * std::atan2(std::sqrt(x * x + y * y + z * z), std::fabs(w)) * 180 / 3.14159265358979);
}
Q fromV4(const Vector4 &v) { return q4(v.x, v.y, v.z, v.w); }
Vector4 toV4(Q q) { Vector4 v = {q.x, q.y, q.z, q.w}; return v; }

unsigned rngState = 12345;
float rnd(float lo, float hi)
{
  rngState = rngState * 1664525u + 1013904223u;
  return lo + (hi - lo) * ((rngState >> 8) & 0xffff) / 65535.0f;
}
V rndDir() { V v; do v = v3(rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)); while (len(v) > 1 || len(v) < 0.1f); return norm(v); }
// A swing (no twist about a) of at most maxAngle.
Q rndSwing(V a, float maxAngle)
{
  V axis = norm(cross(a, rndDir()));
  return axisAngle(axis, rnd(0, maxAngle));
}

// The sensor: 1.1 m high, tilted down 12 degrees, rolled 3.
Vector4 testFloor()
{
  float p = -12 * DEG, r = 3 * DEG;
  // Up in camera space for a camera pitched down by p: (0, cos p, -sin p) (+ roll).
  V n = norm(v3(std::sin(r), std::cos(p) * std::cos(r), std::sin(-p) * std::cos(r)));
  Vector4 f = {n.x, n.y, n.z, 1.1f};
  return f;
}

// Rig space -> camera space for testFloor() (inverse of rigFromCamera, found numerically from its axes).
struct Inv
{
  V o, ex, ey, ez; // rig images of the camera origin and axes
  V apply(V r) const
  {
    // r = M c + o: solve with the transposed rotation (rows ex, ey, ez are M's columns).
    V d = r - o;
    return v3(d.x * ex.x + d.y * ex.y + d.z * ex.z, d.x * ey.x + d.y * ey.y + d.z * ey.z, d.x * ez.x + d.y * ez.y + d.z * ez.z);
  }
};
Inv inverse(const Vector4 &floor)
{
  CameraSpacePoint z = {0, 0, 0}, x = {1, 0, 0}, y = {0, 1, 0}, w = {0, 0, 1};
  Inv inv;
  inv.o = fromRV(rigFromCamera(floor, z));
  inv.ex = fromRV(rigFromCamera(floor, x)) - inv.o;
  inv.ey = fromRV(rigFromCamera(floor, y)) - inv.o;
  inv.ez = fromRV(rigFromCamera(floor, w)) - inv.o;
  return inv;
}

RigVector rv(V v) { RigVector r = {v.x, v.y, v.z}; return r; }

// Random pose the solver can represent exactly: the chest only twists against the hips (the spine shares one up
// direction) and the spine bones take a third each, neck and head half the head's turn each, clavicles swing,
// elbows and knees are hinges bent enough to show their plane, the forearm has the twist and the wrist none.
RigPose randomPose(float hipY, bool bent = true)
{
  RigPose p;
  memset(&p, 0, sizeof(p));
  for (int b = 0; b < RIG_BONE_COUNT; ++b)
    p.rotation[b] = toV4(QI);
  p.valid = true;
  p.hips = rv(v3(rnd(-0.8f, 0.8f), hipY + rnd(-0.1f, 0.05f), rnd(-3.5f, -1.5f)));
  V X = v3(1, 0, 0), Y = v3(0, 1, 0), Z = v3(0, 0, 1);
  p.rotation[RigBone_Hips] = toV4(axisAngle(Y, rnd(-PI, PI)) * rndSwing(Y, 15 * DEG));
  Q third = axisAngle(Y, rnd(-30, 30) * DEG / 3);
  p.rotation[RigBone_Spine] = p.rotation[RigBone_Chest] = p.rotation[RigBone_UpperChest] = toV4(third);
  Q head = axisAngle(Y, rnd(-60, 60) * DEG) * rndSwing(Y, 35 * DEG);
  // Shrugs: both clavicles mirrored (one side alone would tilt the shoulder line, which the chest follows).
  if (rnd(0, 1) < 0.4f)
  {
    Q c = rndSwing(X, 15 * DEG);
    p.rotation[RigBone_LeftShoulder] = toV4(c);
    p.rotation[RigBone_RightShoulder] = toV4(q4(c.x, -c.y, -c.z, c.w));
  }
  p.rotation[RigBone_Neck] = p.rotation[RigBone_Head] = toV4(slerpI(head, 0.5f));
  for (int s = 0; s < 2; ++s)
  {
    float sx = s ? -1.0f : 1.0f;
    V ax = v3(sx, 0, 0);
    int o = 4 * s;
    p.rotation[RigBone_LeftUpperArm + o] = toV4(axisAngle(rndDir(), rnd(0, PI)));
    float elbow = bent ? rnd(45, 140) * DEG : rnd(0, 10) * DEG;
    p.rotation[RigBone_LeftLowerArm + o] = toV4(axisAngle(cross(ax, Z), elbow) * axisAngle(ax, rnd(-150, 50) * DEG));
    p.rotation[RigBone_LeftHand + o] = toV4(rndSwing(ax, 50 * DEG));
    for (int f = 0; f < 5; ++f)
    {
      V a = f ? ax : norm(v3(sx, 0, 1));
      int b = RigBone_LeftThumbProximal + 15 * s + 3 * f;
      p.rotation[b] = toV4(rndSwing(a, 40 * DEG));
      for (int g = 1; g < 3; ++g)
        p.rotation[b + g] = toV4(axisAngle(cross(a, v3(0, -1, 0)), rnd(0, 80) * DEG));
    }
    p.rotation[RigBone_LeftUpperLeg + o] = toV4(rndSwing(v3(0, -1, 0), 70 * DEG) * axisAngle(v3(0, -1, 0), rnd(-30, 30) * DEG));
    p.rotation[RigBone_LeftLowerLeg + o] = toV4(axisAngle(X, (bent ? rnd(45, 130) : rnd(0, 10)) * DEG));
    p.rotation[RigBone_LeftFoot + o] = toV4(rndSwing(Z, 30 * DEG) * axisAngle(Z, rnd(-20, 20) * DEG));
  }
  return p;
}

// What the tracker would report for a pose: the 25 joints, the body keypoints (face markers on the head, heel and
// toes on the foot) and the hand keypoints, in camera space, all Tracked.
Body bodyOf(const RigSkeleton &sk, const RigPose &p, const Inv &inv)
{
  RigVector heads[RIG_BONE_COUNT], joints[JointType_Count];
  Vector4 g4[RIG_BONE_COUNT];
  rigForwardKinematics(sk, p, heads, g4);
  rigJointPositions(sk, p, joints);
  Body b;
  b.isTracked = true;
  b.trackingId = 7;
  CameraSpacePoint c;
  Joint jt;
  memset(&jt, 0, sizeof(jt));
  jt.state = TrackingState_Tracked;
  jt.confidence = 0.9f;
  struct Put
  {
    static Joint at(Joint j, const Inv &inv, V r)
    {
      V q = inv.apply(r);
      j.position.x = q.x, j.position.y = q.y, j.position.z = q.z;
      return j;
    }
  };
  for (int j = 0; j < JointType_Count; ++j)
  {
    b.joints[j] = Put::at(jt, inv, fromRV(joints[j]));
    b.joints[j].type = j;
  }
  (void)c;
  // Face keypoints on the head (the solver's face model, around the Head joint).
  Q gh = fromV4(g4[RigBone_Head]);
  V hj = fromRV(joints[JointType_Head]);
  const float face[5][3] = {{0, -0.086f, 0.108f}, {0.0285f, -0.045f, 0.087f}, {-0.0285f, -0.045f, 0.087f},
                            {0.092f, -0.036f, -0.018f}, {-0.092f, -0.036f, -0.018f}};
  V kp[BODY_KEYPOINT_COUNT];
  for (int k = 0; k < 5; ++k)
    kp[k] = hj + rot(gh, v3(face[k][0], face[k][1], face[k][2]));
  const int fromJoint[12] = {JointType_ShoulderLeft, JointType_ShoulderRight, JointType_ElbowLeft, JointType_ElbowRight,
                             JointType_WristLeft, JointType_WristRight, JointType_HipLeft, JointType_HipRight,
                             JointType_KneeLeft, JointType_KneeRight, JointType_AnkleLeft, JointType_AnkleRight};
  for (int k = 0; k < 12; ++k)
    kp[5 + k] = fromRV(joints[fromJoint[k]]);
  for (int s = 0; s < 2; ++s)
  {
    int foot = RigBone_LeftFoot + 4 * s;
    Q gf = fromV4(g4[foot]);
    V a = fromRV(heads[foot]);
    V toe = fromRV(sk.tail[foot]) + fromRV(sk.tail[RigBone_LeftToes + 4 * s]);
    float sx = s ? -1.0f : 1.0f;
    kp[17 + 3 * s] = a + rot(gf, toe + v3(-sx * 0.025f, 0, 0));      // big toe (towards the middle)
    kp[18 + 3 * s] = a + rot(gf, toe + v3(sx * 0.025f, 0, 0));       // small toe
    kp[19 + 3 * s] = a + rot(gf, v3(0, toe.y, -0.35f * toe.z));      // heel
  }
  b.bodyKeypoints.resize(BODY_KEYPOINT_COUNT);
  for (int k = 0; k < BODY_KEYPOINT_COUNT; ++k)
    b.bodyKeypoints[k] = Put::at(jt, inv, kp[k]), b.bodyKeypoints[k].type = k;
  for (int s = 0; s < 2; ++s)
  {
    std::vector<Joint> &h = s ? b.handRightKeypoints : b.handLeftKeypoints;
    h.resize(HAND_KEYPOINT_COUNT);
    h[0] = Put::at(jt, inv, fromRV(heads[RigBone_LeftHand + 4 * s]));
    for (int f = 0; f < 5; ++f)
    {
      int bone = RigBone_LeftThumbProximal + 15 * s + 3 * f;
      for (int g = 0; g < 3; ++g)
        h[1 + 4 * f + g] = Put::at(jt, inv, fromRV(heads[bone + g]));
      h[4 + 4 * f] = Put::at(jt, inv, fromRV(heads[bone + 2]) + rot(fromV4(g4[bone + 2]), fromRV(sk.tail[bone + 2])));
    }
  }
  return b;
}

// Round trip: random poses -> bodies -> whole-take solve; rotations and joint positions must come back.
void roundTrip()
{
  RigSolver::Config cfg;
  cfg.smooth = false;
  cfg.footLock = false;
  RigSkeleton gt = RigSolver(cfg).skeleton();
  Vector4 floor = testFloor();
  Inv inv = inverse(floor);
  std::vector<RigPose> truth;
  std::vector<Body> bodies;
  std::vector<Vector4> floors;
  for (int i = 0; i < 300; ++i)
  {
    truth.push_back(randomPose(gt.offset[RigBone_Hips].y));
    bodies.push_back(bodyOf(gt, truth.back(), inv));
    floors.push_back(floor);
  }
  RigSkeleton sk;
  std::vector<RigPose> poses;
  RigSolver::solveTake(bodies, floors, 30, cfg, sk, poses);
  CHECK(poses.size() == truth.size(), "pose count");
  float maxLen = 0;
  for (int b = 1; b < RIG_BONE_COUNT; ++b)
    maxLen = std::max(maxLen, len(fromRV(sk.offset[b]) - fromRV(gt.offset[b])));
  CHECK(maxLen < 1e-3f, "bone offsets measured off by %.4f m", maxLen);
  float worstPos = 0, worstRot[RIG_BONE_COUNT] = {0};
  double sumPos = 0;
  int nPos = 0;
  for (size_t i = 0; i < poses.size(); ++i)
  {
    RigVector a[JointType_Count], b[JointType_Count];
    rigJointPositions(gt, truth[i], a);
    rigJointPositions(sk, poses[i], b);
    for (int j = 0; j < JointType_Count; ++j)
    {
      float e = len(fromRV(a[j]) - fromRV(b[j]));
      worstPos = std::max(worstPos, e), sumPos += e, ++nPos;
    }
    Vector4 ga[RIG_BONE_COUNT], gb[RIG_BONE_COUNT];
    rigForwardKinematics(gt, truth[i], 0, ga);
    rigForwardKinematics(sk, poses[i], 0, gb);
    for (int k = 0; k < RIG_BONE_COUNT; ++k)
      worstRot[k] = std::max(worstRot[k], qangle(fromV4(ga[k]), fromV4(gb[k])));
  }
  printf("round trip: joints mean %.2f mm, worst %.2f mm\n", sumPos / nPos * 1000, worstPos * 1000);
  CHECK(worstPos < 0.005f, "joint position error %.1f mm", worstPos * 1000);
  for (int k = 0; k < RIG_BONE_COUNT; ++k)
    if (k != RigBone_LeftToes && k != RigBone_RightToes)
      CHECK(worstRot[k] < 2.0f, "%s: global rotation error %.2f deg", rigBoneName(k), worstRot[k]);

  // The live solver gives the same poses once calibrated (no filter, no foot lock).
  RigSolver::Config live = cfg;
  live.filter = false;
  live.calibrationFrames = 100;
  RigSolver solver(live);
  float worstLive = 0;
  for (size_t i = 0; i < bodies.size(); ++i)
  {
    RigPose p;
    CHECK(solver.solve(bodies[i], floor, 1.0f / 30, p), "live solve");
    if (i < 100)
      continue;
    for (int k = 0; k < RIG_BONE_COUNT; ++k)
      worstLive = std::max(worstLive, qangle(fromV4(p.rotation[k]), fromV4(poses[i].rotation[k])));
  }
  CHECK(solver.skeleton().calibrated, "live solver not calibrated");
  CHECK(worstLive < 0.5f, "live and whole-take solves differ by %.2f deg", worstLive);
}

// Joint limits: an elbow or knee bent the wrong way comes back straight; never hyperextended.
void limits()
{
  RigSolver::Config cfg;
  cfg.filter = false;
  cfg.footLock = false;
  RigSolver solver(cfg);
  RigSkeleton gt = solver.skeleton();
  Vector4 floor = testFloor();
  Inv inv = inverse(floor);
  RigPose p = randomPose(gt.offset[RigBone_Hips].y);
  // Nearly straight limbs bent the wrong way (noise, 12 degrees) come back straight: the left elbow backwards, the
  // right knee forwards. The right elbow bent 170 degrees is held at 150.
  // (Untwisted upper limbs: a nearly straight limb's plane comes from its parent.)
  p.rotation[RigBone_LeftUpperArm] = p.rotation[RigBone_RightUpperLeg] = p.rotation[RigBone_RightFoot] = toV4(QI);
  p.rotation[RigBone_LeftLowerArm] = toV4(axisAngle(v3(0, 1, 0), 12 * DEG));
  p.rotation[RigBone_RightLowerLeg] = toV4(axisAngle(v3(1, 0, 0), -12 * DEG));
  p.rotation[RigBone_RightLowerArm] = toV4(axisAngle(v3(0, 1, 0), 170 * DEG));
  p.rotation[RigBone_RightHand] = toV4(QI);
  Body b = bodyOf(gt, p, inv);
  RigPose out;
  solver.solve(b, floor, 1.0f / 30, out);
  V fa = rot(fromV4(out.rotation[RigBone_LeftLowerArm]), v3(1, 0, 0));
  V sh = rot(fromV4(out.rotation[RigBone_RightLowerLeg]), v3(0, -1, 0));
  V fr = rot(fromV4(out.rotation[RigBone_RightLowerArm]), v3(-1, 0, 0));
  CHECK(fa.x > 0.999f, "elbow hyperextended: forearm direction %.3f %.3f %.3f", fa.x, fa.y, fa.z);
  CHECK(sh.y < -0.999f, "knee hyperextended: shin direction %.3f %.3f %.3f", sh.x, sh.y, sh.z);
  CHECK(std::fabs(std::acos(-fr.x) / DEG - 150) < 1, "elbow not held at 150 degrees: %.1f", std::acos(-fr.x) / DEG);
  // Every elbow / knee of random poses bends only one way, at most 15 / 10 degrees out of its plane.
  for (int i = 0; i < 200; ++i)
  {
    RigPose q = randomPose(gt.offset[RigBone_Hips].y);
    Body bb = bodyOf(gt, q, inv);
    for (int k = 0; k < JointType_Count; ++k)
    {
      // Noise up to 3 cm, so the limits have work to do.
      bb.joints[k].position.x += rnd(-0.03f, 0.03f), bb.joints[k].position.y += rnd(-0.03f, 0.03f);
      bb.joints[k].position.z += rnd(-0.03f, 0.03f);
    }
    solver.solve(bb, floor, 1.0f / 30, out);
    for (int s = 0; s < 2; ++s)
    {
      float sx = s ? -1.0f : 1.0f;
      V f = rot(fromV4(out.rotation[RigBone_LeftLowerArm + 4 * s]), v3(sx, 0, 0));
      V l = rot(fromV4(out.rotation[RigBone_LeftLowerLeg + 4 * s]), v3(0, -1, 0));
      CHECK(f.z > -1e-3f && std::fabs(f.y) < std::sin(15 * DEG) + 1e-3f, "elbow outside its hinge: %.3f %.3f %.3f", f.x, f.y, f.z);
      CHECK(l.z < 1e-3f && std::fabs(l.x) < std::sin(10 * DEG) + 1e-3f, "knee outside its hinge: %.3f %.3f %.3f", l.x, l.y, l.z);
    }
  }
}

// A person standing still with noisy feet: the feet are planted, locked and on the floor; the live filter calms
// the noise.
void standing()
{
  RigSolver::Config cfg;
  RigSkeleton gt = RigSolver(cfg).skeleton();
  Vector4 floor = testFloor();
  Inv inv = inverse(floor);
  RigPose p;
  memset(&p, 0, sizeof(p));
  for (int b = 0; b < RIG_BONE_COUNT; ++b)
    p.rotation[b] = toV4(QI);
  p.hips = rv(v3(0.2f, gt.offset[RigBone_Hips].y, -2.5f));
  p.rotation[RigBone_LeftUpperArm] = toV4(axisAngle(v3(0, 0, 1), -70 * DEG));
  p.rotation[RigBone_RightUpperArm] = toV4(axisAngle(v3(0, 0, 1), 70 * DEG));
  std::vector<Body> bodies;
  std::vector<Vector4> floors;
  for (int i = 0; i < 120; ++i)
  {
    Body b = bodyOf(gt, p, inv);
    for (int k = 0; k < JointType_Count; ++k)
    {
      b.joints[k].position.x += rnd(-0.015f, 0.015f), b.joints[k].position.y += rnd(-0.015f, 0.015f);
      b.joints[k].position.z += rnd(-0.015f, 0.015f);
    }
    bodies.push_back(b);
    floors.push_back(floor);
  }
  RigSkeleton sk;
  std::vector<RigPose> poses;
  RigSolver::solveTake(bodies, floors, 30, cfg, sk, poses);
  int planted = 0;
  float drift = 0, sole = 0;
  RigVector first[RIG_BONE_COUNT];
  rigForwardKinematics(sk, poses[10], first, 0);
  for (size_t i = 10; i + 10 < poses.size(); ++i)
  {
    RigVector h[RIG_BONE_COUNT];
    rigForwardKinematics(sk, poses[i], h, 0);
    planted += poses[i].footContact[0] && poses[i].footContact[1];
    for (int s = 0; s < 2; ++s)
    {
      int f = RigBone_LeftFoot + 4 * s;
      drift = std::max(drift, std::hypot(h[f].x - first[f].x, h[f].z - first[f].z));
      sole = std::max(sole, std::fabs(h[f].y - (gt.offset[RigBone_Hips].y - std::fabs(gt.offset[RigBone_LeftLowerLeg].y) -
                                                std::fabs(gt.offset[RigBone_LeftFoot].y))));
    }
  }
  printf("standing: both feet planted %d / %zu frames, foot drift %.1f mm, ankle height error %.1f mm\n", planted,
         poses.size() - 20, drift * 1000, sole * 1000);
  CHECK(planted == (int)poses.size() - 20, "feet not planted in %d frames", (int)poses.size() - 20 - planted);
  CHECK(drift < 0.002f, "planted feet slide %.1f mm", drift * 1000);
  CHECK(sole < 0.02f, "feet %.1f mm off the floor", sole * 1000);

  // Live: the One-Euro filter cuts the frame-to-frame jitter of the noisy upper arms.
  float jit[2] = {0, 0};
  for (int f = 0; f < 2; ++f)
  {
    RigSolver::Config c = cfg;
    c.filter = f == 1;
    RigSolver solver(c);
    RigPose prev, cur;
    memset(&prev, 0, sizeof(prev));
    for (size_t i = 0; i < bodies.size(); ++i)
    {
      solver.solve(bodies[i], floor, 1.0f / 30, cur);
      if (i > 30)
        jit[f] += qangle(fromV4(cur.rotation[RigBone_LeftUpperArm]), fromV4(prev.rotation[RigBone_LeftUpperArm]));
      prev = cur;
    }
  }
  printf("live filter: upper arm jitter %.2f -> %.2f deg/frame\n", jit[0] / 89, jit[1] / 89);
  CHECK(jit[1] < 0.5f * jit[0], "filter does not reduce jitter (%.2f vs %.2f)", jit[1], jit[0]);
}

// BVH: write, parse back, compare hierarchy, offsets and every channel.
struct BvhJoint
{
  std::string name;
  int parent;
  V offset;
  int channels;
};

bool parseBvh(const std::string &path, std::vector<BvhJoint> &joints, std::vector<std::vector<float> > &frames, float &frameTime)
{
  std::ifstream f(path.c_str());
  std::string tok;
  std::vector<int> stack;
  int pending = -1;
  bool endSite = false;
  while (f >> tok)
  {
    if (tok == "ROOT" || tok == "JOINT")
    {
      BvhJoint j;
      f >> j.name;
      j.parent = stack.empty() ? -1 : stack.back();
      j.channels = 0;
      joints.push_back(j);
      pending = (int)joints.size() - 1;
    }
    else if (tok == "End")
    {
      f >> tok;
      endSite = true;
    }
    else if (tok == "{")
    {
      stack.push_back(endSite ? -2 : pending);
      endSite = false;
    }
    else if (tok == "}")
      stack.pop_back();
    else if (tok == "OFFSET")
    {
      V o;
      f >> o.x >> o.y >> o.z;
      if (stack.back() >= 0)
        joints[stack.back()].offset = o;
    }
    else if (tok == "CHANNELS")
    {
      f >> joints[stack.back()].channels;
      for (int c = 0; c < joints[stack.back()].channels; ++c)
        f >> tok;
    }
    else if (tok == "MOTION")
      break;
  }
  int n = 0;
  f >> tok >> n >> tok >> tok >> frameTime;
  int ch = 0;
  for (size_t j = 0; j < joints.size(); ++j)
    ch += joints[j].channels;
  frames.assign(n, std::vector<float>(ch));
  for (int i = 0; i < n; ++i)
    for (int c = 0; c < ch; ++c)
      if (!(f >> frames[i][c]))
        return false;
  return (bool)f || f.eof();
}

void bvh()
{
  RigSolver::Config cfg;
  RigSkeleton sk = RigSolver(cfg).skeleton();
  std::vector<RigPose> poses;
  for (int i = 0; i < 50; ++i)
    poses.push_back(randomPose(sk.offset[RigBone_Hips].y, i % 2 == 0));
  for (int fingers = 0; fingers < 2; ++fingers)
  {
    RigBvhOptions o;
    o.fingers = fingers == 1;
    o.mixamoNames = fingers == 1;
    std::string path = "body_rig_test.bvh";
    CHECK(writeBvh(path, sk, poses, 30, o), "writeBvh");
    std::vector<BvhJoint> joints;
    std::vector<std::vector<float> > frames;
    float ft = 0;
    CHECK(parseBvh(path, joints, frames, ft), "BVH parse");
    CHECK((int)joints.size() == (fingers ? RIG_BONE_COUNT : RIG_BODY_BONE_COUNT), "BVH joints %zu", joints.size());
    CHECK(frames.size() == poses.size() && std::fabs(ft - 1.0f / 30) < 1e-5f, "BVH frames %zu, time %f", frames.size(), ft);
    if (joints.size() < 2 || frames.size() != poses.size())
      continue;
    CHECK(joints[0].name == (fingers ? "mixamorig:Hips" : "Hips"), "root name %s", joints[0].name.c_str());
    // Map BVH joints to bones by name.
    std::map<std::string, int> byName;
    for (int b = 0; b < RIG_BONE_COUNT; ++b)
      byName[rigBoneName(b)] = b;
    const char *mix[][2] = {{"Spine1", "Chest"}, {"Spine2", "UpperChest"}, {"LeftArm", "LeftUpperArm"},
                            {"LeftForeArm", "LeftLowerArm"}, {"LeftUpLeg", "LeftUpperLeg"}, {"LeftLeg", "LeftLowerLeg"},
                            {"LeftToeBase", "LeftToes"}, {"LeftHandThumb1", "LeftThumbProximal"},
                            {"LeftHandPinky3", "LeftLittleDistal"}, {"RightHandIndex2", "RightIndexIntermediate"}};
    int bad = 0;
    std::vector<int> bone(joints.size(), -1);
    for (size_t j = 0; j < joints.size(); ++j)
    {
      std::string n = joints[j].name;
      if (fingers)
      {
        CHECK(n.compare(0, 10, "mixamorig:") == 0, "mixamo name %s", n.c_str());
        n = n.substr(10);
        for (size_t m = 0; m < sizeof(mix) / sizeof(mix[0]); ++m)
          if (n == mix[m][0])
            n = mix[m][1];
      }
      if (byName.count(n))
        bone[j] = byName[n];
    }
    for (size_t j = 0; j < joints.size(); ++j)
    {
      int b = bone[j];
      if (b < 0)
        continue; // mixamo names not in the small table: only the parent check below
      if (len(joints[j].offset * 0.01f - fromRV(sk.offset[b])) > 1e-4f)
        ++bad;
      if (joints[j].parent >= 0 && bone[joints[j].parent] >= 0 && bone[joints[j].parent] != rigBoneParent(b))
        ++bad;
    }
    CHECK(bad == 0, "BVH hierarchy / offsets: %d mismatches", bad);
    // Channels: ZXY Euler in degrees -> quaternions equal to the poses'; root position in cm.
    float worst = 0, worstPos = 0;
    for (size_t i = 0; i < frames.size(); ++i)
    {
      const std::vector<float> &fr = frames[i];
      worstPos = std::max(worstPos, len(v3(fr[0], fr[1], fr[2]) * 0.01f - fromRV(poses[i].hips)));
      size_t c = 3;
      for (size_t j = 0; j < joints.size(); ++j)
      {
        Q q = axisAngle(v3(0, 0, 1), fr[c] * DEG) * axisAngle(v3(1, 0, 0), fr[c + 1] * DEG) *
              axisAngle(v3(0, 1, 0), fr[c + 2] * DEG);
        c += 3;
        if (bone[j] >= 0)
          worst = std::max(worst, qangle(q, fromV4(poses[i].rotation[bone[j]])));
      }
    }
    CHECK(worst < 0.01f, "BVH rotations differ by %.4f deg", worst);
    CHECK(worstPos < 1e-4f, "BVH root position off by %.5f m", worstPos);
    remove(path.c_str());
  }
}


// --- Accuracy on the synthetic ground truth (body/synth): each person's 25 joints, 23 body keypoints and 42 hand
// keypoints (exact, all used) -> solve -> forward kinematics -> errors. Text from tools/mocap/synth_to_txt.py: one
// person per line, "floor a b c w", then 90 points "x y z" (25 joints, 23 body keypoints, 21 + 21 hand keypoints).

struct Stat
{
  std::vector<float> v;
  void add(float x) { v.push_back(x); }
  void print(const char *name, const char *unit, float scale)
  {
    if (v.empty())
      return;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (size_t i = 0; i < v.size(); ++i)
      sum += v[i];
    printf("  %-34s mean %6.1f %s, median %6.1f, p95 %6.1f  (n=%zu)\n", name, sum / v.size() * scale, unit,
           v[v.size() / 2] * scale, v[v.size() * 95 / 100] * scale, v.size());
  }
};

float angleDeg(V a, V b) { return std::atan2(len(cross(a, b)), dot(a, b)) / DEG; }

int synthAccuracy(const char *path)
{
  std::ifstream f(path);
  std::string line;
  Stat all, limbs, torso, hands, bone[4], twist, head, foot, perJoint[JointType_Count];
  const char *boneNames[4] = {"upper arms", "forearms", "thighs", "shins"};
  const int bonePairs[4][2] = {{JointType_ShoulderLeft, JointType_ElbowLeft}, {JointType_ElbowLeft, JointType_WristLeft},
                               {JointType_HipLeft, JointType_KneeLeft}, {JointType_KneeLeft, JointType_AnkleLeft}};
  int people = 0;
  RigSolver::Config cfg;
  cfg.smooth = false;
  cfg.footLock = false;
  while (std::getline(f, line))
  {
    std::istringstream in(line);
    Vector4 floor;
    std::string tag;
    in >> tag >> floor.x >> floor.y >> floor.z >> floor.w;
    V pt[90];
    for (int i = 0; i < 90; ++i)
      in >> pt[i].x >> pt[i].y >> pt[i].z;
    if (!in)
      continue;
    Body b;
    b.isTracked = true;
    b.trackingId = 1;
    Joint jt;
    memset(&jt, 0, sizeof(jt));
    jt.state = TrackingState_Tracked;
    jt.confidence = 0.9f;
    for (int i = 0; i < 90; ++i)
    {
      Joint j = jt;
      j.position.x = pt[i].x, j.position.y = pt[i].y, j.position.z = pt[i].z;
      if (i < 25)
        b.joints[i] = j, b.joints[i].type = i;
      else if (i < 48)
        b.bodyKeypoints.push_back(j);
      else
        (i < 69 ? b.handLeftKeypoints : b.handRightKeypoints).push_back(j);
    }
    // One frame per person: five copies, so the medians are this person's measurements.
    std::vector<Body> frames(5, b);
    std::vector<Vector4> floors(5, floor);
    RigSkeleton sk;
    std::vector<RigPose> poses;
    RigSolver::solveTake(frames, floors, 30, cfg, sk, poses);
    ++people;
    // Ground truth in rig space; positions compared with the hips (SpineBase) on top of each other.
    V gt[90];
    for (int i = 0; i < 90; ++i)
    {
      CameraSpacePoint c = {pt[i].x, pt[i].y, pt[i].z};
      gt[i] = fromRV(rigFromCamera(floor, c));
    }
    RigVector j[JointType_Count], heads[RIG_BONE_COUNT];
    Vector4 g[RIG_BONE_COUNT];
    rigJointPositions(sk, poses[0], j);
    rigForwardKinematics(sk, poses[0], heads, g);
    V shift = gt[JointType_SpineBase] - fromRV(j[JointType_SpineBase]);
    // The tracker's Foot is between the toe keypoints (the synthetic set's is the ball of the foot).
    gt[JointType_FootLeft] = (gt[25 + 17] + gt[25 + 18]) * 0.5f;
    gt[JointType_FootRight] = (gt[25 + 20] + gt[25 + 21]) * 0.5f;
    for (int k = 0; k < JointType_Count; ++k)
    {
      float e = len(fromRV(j[k]) + shift - gt[k]);
      all.add(e);
      perJoint[k].add(e);
      bool t = k == JointType_SpineBase || k == JointType_SpineMid || k == JointType_SpineShoulder || k == JointType_Neck ||
               k == JointType_Head;
      (t ? torso : limbs).add(e);
    }
    for (int s = 0; s < 2; ++s)
    {
      int o = 4 * s;
      for (int k = 0; k < 4; ++k)
      {
        int a = bonePairs[k][0] + o, c = bonePairs[k][1] + o;
        bone[k].add(angleDeg(gt[c] - gt[a], fromRV(j[c]) - fromRV(j[a])));
      }
      // Hand keypoints relative to the wrist.
      const V *h = gt + 48 + 21 * s;
      Q gh = fromV4(g[RigBone_LeftHand + o]);
      for (int fi = 0; fi < 5; ++fi)
      {
        int bb = RigBone_LeftThumbProximal + 15 * s + 3 * fi;
        for (int k = 0; k < 4; ++k)
        {
          V p = k < 3 ? fromRV(heads[bb + k]) : fromRV(heads[bb + 2]) + rot(fromV4(g[bb + 2]), fromRV(sk.tail[bb + 2]));
          hands.add(len((p - fromRV(heads[RigBone_LeftHand + o])) - (h[1 + 4 * fi + k] - h[0])));
        }
      }
      // Forearm / hand twist: the solved hand's across axis against index knuckle - little knuckle.
      V dir = norm(h[9] - h[0]);
      V across = h[5] - h[17], solved = rot(gh, v3(0, 0, 1));
      twist.add(angleDeg(across - dir * dot(across, dir), solved - dir * dot(solved, dir)));
      // Feet: the solved foot's forward against heel -> toes.
      const V *k = gt + 25;
      V sole = (k[17 + 3 * s] + k[18 + 3 * s]) * 0.5f - k[19 + 3 * s];
      foot.add(angleDeg(sole, rot(fromV4(g[RigBone_LeftFoot + o]), v3(0, 0, 1))));
    }
    // Head: the ground truth's head frame (y along Neck -> Head, x towards the left ear) against the solved head's.
    const V *k = gt + 25;
    V y = norm(gt[JointType_Head] - gt[JointType_Neck]);
    V x = norm((k[3] - k[4]) - y * dot(k[3] - k[4], y));
    Q gq = fromV4(g[RigBone_Head]);
    head.add(std::max(angleDeg(rot(gq, v3(0, 1, 0)), y), angleDeg(rot(gq, v3(1, 0, 0)), x)));
  }
  printf("synthetic ground truth: %d people; solved rig (forward kinematics) vs ground truth, hips aligned\n", people);
  all.print("25 joints", "mm", 1000);
  torso.print("spine, neck, head joints", "mm", 1000);
  limbs.print("limb joints", "mm", 1000);
  hands.print("hand keypoints (from the wrist)", "mm", 1000);
  const char *names[JointType_Count] = {"SpineBase", "SpineMid", "Neck", "Head", "ShoulderLeft", "ElbowLeft", "WristLeft",
    "HandLeft", "ShoulderRight", "ElbowRight", "WristRight", "HandRight", "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight", "SpineShoulder", "HandTipLeft", "ThumbLeft", "HandTipRight",
    "ThumbRight"};
  if (getenv("PER_JOINT"))
    for (int k = 0; k < JointType_Count; ++k)
      perJoint[k].print(names[k], "mm", 1000);
  for (int k = 0; k < 4; ++k)
    bone[k].print((std::string(boneNames[k]) + " direction").c_str(), "deg", 1);
  twist.print("hand across axis (forearm twist)", "deg", 1);
  foot.print("foot direction (heel -> toes)", "deg", 1);
  head.print("head orientation (worst axis)", "deg", 1);
  return people ? 0 : 1;
}

} // namespace

int main(int argc, char **argv)
{
  if (argc == 3 && std::string(argv[1]) == "synth")
    return synthAccuracy(argv[2]);
  roundTrip();
  limits();
  standing();
  bvh();
  if (failures)
    printf("%d failures\n", failures);
  else
    printf("all rig checks passed\n");
  return failures ? 1 : 0;
}
