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

/** @file body_tracker.cpp Body index (person segmentation), floor plane, body slots. See doc/body_tracking.md.
 *
 * Per frame: point cloud -> floor plane (RANSAC, then refined every frame) -> foreground (not floor, not the learned
 * static background, within range) -> segments (connected components without depth jumps, small pieces merged into
 * their neighbour) -> association with the tracks of the previous frame by pixel overlap (a segment covering two
 * tracks is split between them) -> person-like test for new segments (metric size, upright, not flat, standing on the
 * floor or cut off by an occluder; wide ones are split between head peaks) -> tracks, slots and IDs -> body index
 * with a short hold against dropouts.
 */

#include <libfreenect2/body.h>
#include <libfreenect2/registration.h>

#include <algorithm>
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
  bodyKeypoints.clear();
}

BodyJointEstimator::~BodyJointEstimator() {}

BodyTracker::Config::Config(): minDepth(0.5f), maxDepth(4.5f), backgroundModel(true) {}

namespace
{

// Tunables, metres and frames (30 Hz).
const float FLOOR_TOL = 0.03f;          // RANSAC inlier distance
const int FLOOR_RANSAC_EVERY = 30;      // look again for a lower floor (3x as often while there is none)
const int FLOOR_KEEP = 90;              // keep a floor that is not seen (covered by people) this long
const int BG_STABLE = 90;               // a pixel joins the background after this long outside reported bodies
const int BG_UNCOVERED = 2;             // ... or this long if a body was there, nearer
const int BG_NEARER = 300;              // ... or this long if it is nearer than the background (an object was put down)
const float SMALL_SEGMENT = 0.06f;      // m^2; merged into a neighbouring segment across a depth jump < MERGE_JUMP
const float MERGE_JUMP = 0.3f;
const float MIN_SEGMENT = 0.01f;        // m^2; smaller segments are noise
const int CONFIRM_HITS = 3;             // a track is reported after this many frames ...
const int CONFIRM_MOTION = 2;           // ... with motion in at least this many (drops furniture)
const int MOTION_PIXELS = 20;           // moving interior pixels for a frame with motion (a still chair: under 10)
const int TENTATIVE_MISSES = 3;
const int CONFIRMED_MISSES = 45;        // slot and ID kept this long for re-acquisition
const int HOLD = 2;                     // frames a body pixel survives a dropout

inline float jumpTol(float z) { return 0.02f + 0.03f * z; }     // neighbours on one surface
inline float noiseTol(float z) { return 0.015f + 0.01f * z; }   // same depth over time
inline float bgTol(float z) { return 0.04f + 0.01f * z; }       // still the background

inline float dot3(const float *a, const float *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// Eigen decomposition of a symmetric 3x3 matrix (xx xy xz yy yz zz) by Jacobi rotations; eigenvectors in columns.
void eigenSym3(const double m[6], double val[3], double vec[3][3])
{
  double a[3][3] = {{m[0], m[1], m[2]}, {m[1], m[3], m[4]}, {m[2], m[4], m[5]}};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      vec[i][j] = i == j;
  for (int sweep = 0; sweep < 20; ++sweep)
  {
    double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    if (off < 1e-20)
      break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q)
      {
        if (std::fabs(a[p][q]) < 1e-30)
          continue;
        double theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        double t = (theta >= 0 ? 1 : -1) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
        double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < 3; ++k)
        {
          double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k)
        {
          double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; ++k)
        {
          double vkp = vec[k][p], vkq = vec[k][q];
          vec[k][p] = c * vkp - s * vkq;
          vec[k][q] = s * vkp + c * vkq;
        }
      }
  }
  for (int i = 0; i < 3; ++i)
    val[i] = a[i][i];
}

// Sums for a least-squares plane or a principal component analysis.
struct Moments
{
  double n, s[3], ss[6];
  Moments(): n(0)
  {
    for (int k = 0; k < 6; ++k)
      ss[k] = k < 3 ? (s[k] = 0) : 0;
  }
  void add(const float *p)
  {
    n += 1;
    for (int k = 0; k < 3; ++k)
      s[k] += p[k];
    ss[0] += p[0] * p[0]; ss[1] += p[0] * p[1]; ss[2] += p[0] * p[2];
    ss[3] += p[1] * p[1]; ss[4] += p[1] * p[2]; ss[5] += p[2] * p[2];
  }
  // Eigen decomposition of the covariance; returns false if empty.
  bool eigen(double val[3], double vec[3][3], double mean[3]) const
  {
    if (n < 3)
      return false;
    for (int k = 0; k < 3; ++k)
      mean[k] = s[k] / n;
    double c[6] = {ss[0] / n - mean[0] * mean[0], ss[1] / n - mean[0] * mean[1], ss[2] / n - mean[0] * mean[2],
                   ss[3] / n - mean[1] * mean[1], ss[4] / n - mean[1] * mean[2], ss[5] / n - mean[2] * mean[2]};
    eigenSym3(c, val, vec);
    return true;
  }
};

struct Plane
{
  float n[3], d; // n.p + d = 0, n the unit normal towards the camera, d the camera's distance
};

struct Blob
{
  int count;
  double area;
  Moments m;
  float minUp, maxUp, minS, maxS; // height (along up) and horizontal position (along side)
  int x0, y0, x1, y1;
  int bottomEdge, bottomOccluded;
  int interior, moving;
  int track;                      // index into tracks, -1 = none
};

struct Track
{
  uint16_t key;      // value in the previous frame's track map
  uint64_t id;       // 0 until confirmed
  int slot;          // -1 until confirmed
  int hits, misses, motionFrames;
  float gx, gy, vx, vy; // ground position of the centroid and its velocity per frame
  int pixels;        // pixels in the previous frame
  bool matched;
};

} // namespace

class BodyTrackerImpl
{
public:
  Freenect2Device::IrCameraParams ir;
  BodyTracker::Config config;
  Registration registration;
  BodyJointEstimator *estimator;
  const BodyTracker *owner;

  std::vector<float> rays;   // per depth pixel: undistorted x/z, y/z (camera space, y up)
  std::vector<float> points; // per depth pixel: x, y, z; NaN = invalid
  std::vector<unsigned char> valid, cand, motion, index, prevIndex, hold;
  std::vector<int> parent, label, blobOf;
  std::vector<float> rootArea;
  std::vector<float> ref, bg, prevZ, bodyZ; // running depth, background, last frame, last depth inside a body
  std::vector<uint16_t> still, outside, trackMap, prevTrackMap; // frames unchanged / outside bodies
  std::vector<int> samples;
  Frame undistorted;

  bool hasFloor;
  Plane floor;
  int floorUnseen, frameCount;
  uint32_t rng;
  float up[3], side[3], fwd[3], upOffset; // ground frame: height = up.p + upOffset, ground position (side.p, fwd.p)

  std::vector<Blob> blobs;
  std::vector<Track> tracks;
  uint64_t nextId;
  uint16_t nextKey;

  BodyTrackerImpl(const Freenect2Device::IrCameraParams &ir, const Freenect2Device::ColorCameraParams &color,
                  const BodyTracker::Config &config):
    ir(ir), config(config), registration(ir, color), estimator(0), owner(0), rays(N * 2), points(N * 3),
    valid(N), cand(N), motion(N), index(N), prevIndex(N), hold(N), parent(N), label(N), blobOf(N), rootArea(N), ref(N), bg(N), prevZ(N), bodyZ(N),
    still(N), outside(N), trackMap(N), prevTrackMap(N), undistorted(W, H, 4)
  {
    for (int v = 0; v < H; ++v)
      for (int u = 0; u < W; ++u)
      {
        float x, y;
        undistort((float)u, (float)v, x, y);
        rays[(v * W + u) * 2] = x;
        rays[(v * W + u) * 2 + 1] = -y;
      }
    reset();
  }

  void reset()
  {
    std::fill(index.begin(), index.end(), BODY_INDEX_NONE);
    std::fill(prevIndex.begin(), prevIndex.end(), BODY_INDEX_NONE);
    std::fill(hold.begin(), hold.end(), 0);
    std::fill(ref.begin(), ref.end(), 0.f);
    std::fill(bg.begin(), bg.end(), 0.f);
    std::fill(prevZ.begin(), prevZ.end(), 0.f);
    std::fill(bodyZ.begin(), bodyZ.end(), 0.f);
    std::fill(still.begin(), still.end(), 0);
    std::fill(outside.begin(), outside.end(), 0);
    std::fill(trackMap.begin(), trackMap.end(), 0);
    std::fill(prevTrackMap.begin(), prevTrackMap.end(), 0);
    hasFloor = false;
    floorUnseen = 0;
    frameCount = 0;
    rng = 12345;
    tracks.clear();
    nextId = 1;
    nextKey = 1;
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

  const float *pt(int i) const { return &points[i * 3]; }
  float height(const float *p) const { return dot3(up, p) + upOffset; }
  float pixelArea(float z) const { return z * z / (ir.fx * ir.fy); }

  uint32_t random() { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

  int find(int i)
  {
    while (parent[i] != i)
      i = parent[i] = parent[parent[i]];
    return i;
  }
  void unite(int a, int b)
  {
    a = find(a);
    b = find(b);
    if (a != b)
      parent[std::max(a, b)] = std::min(a, b); // deterministic roots
  }

  bool fitPlane(const Moments &m, Plane &p) const;
  bool ransacFloor(Plane &best);
  void updateFloor();
  void segment();
  void computeStats();
  bool personLike(const Blob &b, bool strict) const;
  bool splitByHeads(int b);
  void splitBetweenTracks(int b, const std::vector<int> &owners);
  void associate();
  void output(BodyFrame &frame);
  void placeholderJoints(BodyFrame &frame);
  void learnBackground();
  bool process(const Frame *depth, BodyFrame &frame, Frame *bodyIndex, const Frame *irFrame, const Frame *color);
};

bool BodyTrackerImpl::fitPlane(const Moments &m, Plane &p) const
{
  double val[3], vec[3][3], mean[3];
  if (!m.eigen(val, vec, mean))
    return false;
  int k = val[0] < val[1] ? (val[0] < val[2] ? 0 : 2) : (val[1] < val[2] ? 1 : 2);
  double d = -(vec[0][k] * mean[0] + vec[1][k] * mean[1] + vec[2][k] * mean[2]);
  double sign = d < 0 ? -1 : 1;
  for (int c = 0; c < 3; ++c)
    p.n[c] = (float)(sign * vec[c][k]);
  p.d = (float)(sign * d);
  return true;
}

// Floor candidates: planes facing the camera from below (tilt up to 40 degrees, camera 0.2-3 m above). The lowest
// plane with enough support wins, so a table top or a bed does not beat the floor beside it.
bool BodyTrackerImpl::ransacFloor(Plane &best)
{
  samples.clear();
  for (int v = 0; v < H; v += 4)
    for (int u = 0; u < W; u += 4)
      if (valid[v * W + u])
        samples.push_back(v * W + u);
  const int ns = (int)samples.size();
  const int minInliers = std::max(150, ns / 30);
  if (ns < minInliers)
    return false;
  int bestCount = 0;
  for (int it = 0; it < 200; ++it)
  {
    const float *a = pt(samples[random() % ns]), *b = pt(samples[random() % ns]), *c = pt(samples[random() % ns]);
    float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    float len = std::sqrt(dot3(n, n));
    if (len < 1e-6f)
      continue;
    Plane p;
    for (int k = 0; k < 3; ++k)
      p.n[k] = n[k] / len;
    p.d = -dot3(p.n, a);
    if (p.d < 0)
      for (int k = 0; k < 3; ++k)
        p.n[k] = -p.n[k];
    p.d = std::fabs(p.d);
    if (p.n[1] < 0.77f || p.d < 0.2f || p.d > 3.0f)
      continue;
    if (bestCount && p.d < best.d - 0.3f)
      continue; // only a lower level (floor below a table top) or a better fit of the same one can win
    // A floor has (almost) nothing below it, and most points near it lie on it. A plane that slices through a
    // chest, a wall or a corner has points below, or many more near it than on it.
    int count = 0, below = 0, near = 0;
    for (int s = 0; s < ns; ++s)
    {
      float h = dot3(p.n, pt(samples[s])) + p.d;
      count += std::fabs(h) < FLOOR_TOL;
      near += std::fabs(h) < 0.15f;
      below += h < -0.1f;
    }
    if (count < minInliers || below > ns / 50 || count < near / 2)
      continue;
    if (!bestCount || p.d > best.d + 0.3f || count > bestCount)
    {
      best = p;
      bestCount = count;
    }
  }
  if (!bestCount)
    return false;
  for (int it = 0; it < 3; ++it) // least-squares refinement
  {
    Moments m;
    for (int s = 0; s < ns; ++s)
      if (std::fabs(dot3(best.n, pt(samples[s])) + best.d) < FLOOR_TOL)
        m.add(pt(samples[s]));
    if (!fitPlane(m, best) || best.n[1] < 0.7f)
      return false;
  }
  // A floor is wide; a desk edge is not.
  float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f};
  float ax0[3] = {1, 0, 0}, ax1[3] = {0, 0, 1};
  for (int s = 0; s < ns; ++s)
  {
    const float *p = pt(samples[s]);
    if (std::fabs(dot3(best.n, p) + best.d) < FLOOR_TOL)
    {
      float c[2] = {dot3(ax0, p), dot3(ax1, p)};
      for (int k = 0; k < 2; ++k)
        lo[k] = std::min(lo[k], c[k]), hi[k] = std::max(hi[k], c[k]);
    }
  }
  return std::max(hi[0] - lo[0], hi[1] - lo[1]) > 1.0f;
}

void BodyTrackerImpl::updateFloor()
{
  bool look = frameCount % (hasFloor ? FLOOR_RANSAC_EVERY : FLOOR_RANSAC_EVERY / 3) == 0;
  Plane p;
  if (look && ransacFloor(p) && (!hasFloor || p.d > floor.d + 0.1f))
  {
    floor = p;
    hasFloor = true;
    floorUnseen = 0;
  }
  else if (hasFloor)
  {
    // Refine on this frame's floor pixels, smoothed over time.
    Moments m;
    for (int v = 0; v < H; v += 2)
      for (int u = 0; u < W; u += 2)
      {
        int i = v * W + u;
        if (valid[i] && std::fabs(dot3(floor.n, pt(i)) + floor.d) < FLOOR_TOL + 0.01f * points[i * 3 + 2])
          m.add(pt(i));
      }
    if (m.n > 600 && fitPlane(m, p) && p.n[1] > 0.7f && std::fabs(p.d - floor.d) < 0.1f)
    {
      float n[3], len = 0;
      for (int k = 0; k < 3; ++k)
      {
        n[k] = 0.9f * floor.n[k] + 0.1f * p.n[k];
        len += n[k] * n[k];
      }
      len = std::sqrt(len);
      for (int k = 0; k < 3; ++k)
        floor.n[k] = n[k] / len;
      floor.d = 0.9f * floor.d + 0.1f * p.d;
      floorUnseen = 0;
    }
    else if (++floorUnseen > FLOOR_KEEP)
      hasFloor = false;
  }

  // Ground frame: up, a horizontal axis along the image rows, and forward.
  float u0[3] = {0, 1, 0};
  memcpy(up, hasFloor ? floor.n : u0, sizeof(up));
  upOffset = hasFloor ? floor.d : 0;
  float x[3] = {1, 0, 0};
  float k = dot3(x, up), len = 0;
  for (int c = 0; c < 3; ++c)
  {
    side[c] = x[c] - k * up[c];
    len += side[c] * side[c];
  }
  len = std::sqrt(len);
  for (int c = 0; c < 3; ++c)
    side[c] /= len;
  fwd[0] = side[1] * up[2] - side[2] * up[1];
  fwd[1] = side[2] * up[0] - side[0] * up[2];
  fwd[2] = side[0] * up[1] - side[1] * up[0];
}

// Foreground segments: connected components of foreground pixels without depth jumps between neighbours.
void BodyTrackerImpl::segment()
{
  for (int i = 0; i < N; ++i)
  {
    float z = points[i * 3 + 2];
    bool c = valid[i];
    if (c && hasFloor)
      c = height(pt(i)) > FLOOR_TOL + 0.01f * z;
    if (c && config.backgroundModel && bg[i] > 0)
      c = z < bg[i] - bgTol(z);
    cand[i] = c;
    parent[i] = i;
  }
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
    {
      int i = y * W + x;
      if (!cand[i])
        continue;
      float z = points[i * 3 + 2];
      if (x + 1 < W && cand[i + 1] && std::fabs(points[(i + 1) * 3 + 2] - z) < jumpTol(z))
        unite(i, i + 1);
      if (y + 1 < H && cand[i + W] && std::fabs(points[(i + W) * 3 + 2] - z) < jumpTol(z))
        unite(i, i + W);
    }

  // Small segments (a hand, a strand of hair cut off by a depth jump) join a neighbour across a moderate jump.
  std::fill(rootArea.begin(), rootArea.end(), 0.f);
  for (int i = 0; i < N; ++i)
    if (cand[i])
      rootArea[find(i)] += pixelArea(points[i * 3 + 2]);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
    {
      int i = y * W + x;
      if (!cand[i])
        continue;
      int nb[2] = {x + 1 < W ? i + 1 : -1, y + 1 < H ? i + W : -1};
      for (int k = 0; k < 2; ++k)
      {
        int j = nb[k];
        if (j < 0 || !cand[j] || std::fabs(points[j * 3 + 2] - points[i * 3 + 2]) > MERGE_JUMP)
          continue;
        int a = find(i), b = find(j);
        if (a == b || (rootArea[a] > SMALL_SEGMENT && rootArea[b] > SMALL_SEGMENT))
          continue;
        float sum = rootArea[a] + rootArea[b];
        unite(a, b);
        rootArea[find(a)] = sum;
      }
    }

  // Label the segments that are not noise.
  blobs.clear();
  std::fill(blobOf.begin(), blobOf.end(), -1);
  for (int i = 0; i < N; ++i)
  {
    label[i] = -1;
    if (!cand[i])
      continue;
    int r = find(i);
    if (rootArea[r] < MIN_SEGMENT)
      continue;
    if (blobOf[r] < 0)
    {
      blobOf[r] = (int)blobs.size();
      blobs.push_back(Blob());
    }
    label[i] = blobOf[r];
  }
}

void BodyTrackerImpl::computeStats()
{
  for (size_t b = 0; b < blobs.size(); ++b)
  {
    Blob &s = blobs[b];
    int track = s.track;
    s = Blob();
    s.track = track;
    s.minUp = s.minS = std::numeric_limits<float>::max();
    s.maxUp = s.maxS = -std::numeric_limits<float>::max();
    s.x0 = W;
    s.y0 = H;
    s.x1 = s.y1 = -1;
  }
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
    {
      int i = y * W + x, l = label[i];
      if (l < 0)
        continue;
      Blob &s = blobs[l];
      const float *p = pt(i);
      s.count++;
      s.area += pixelArea(p[2]);
      s.m.add(p);
      float hh = height(p), sd = dot3(side, p);
      s.minUp = std::min(s.minUp, hh);
      s.maxUp = std::max(s.maxUp, hh);
      s.minS = std::min(s.minS, sd);
      s.maxS = std::max(s.maxS, sd);
      s.x0 = std::min(s.x0, x);
      s.x1 = std::max(s.x1, x);
      s.y0 = std::min(s.y0, y);
      s.y1 = std::max(s.y1, y);
      if (y + 1 == H)
        s.bottomEdge++, s.bottomOccluded++;
      else if (label[i + W] != l)
      {
        // Below the segment is nearer (an occluder) or nothing: the body may continue behind it.
        s.bottomEdge++;
        s.bottomOccluded += !valid[i + W] || points[(i + W) * 3 + 2] < p[2] - 0.1f;
      }
      if (x > 0 && x + 1 < W && y > 0 && label[i - 1] == l && label[i + 1] == l && label[i - W] == l && label[i + W] == l)
      {
        s.interior++;
        s.moving += motion[i];
      }
    }
}

// Metric shape test. strict: for new segments; relaxed: to keep a tracked body that is partly hidden.
bool BodyTrackerImpl::personLike(const Blob &b, bool strict) const
{
  if (b.count == 0)
    return false;
  float vertical = b.maxUp - b.minUp, width = b.maxS - b.minS;
  if (!strict)
    return b.area > 0.02 && b.area < 3.0 && vertical < 2.6f && width < 2.6f;
  if (b.interior < 0.6 * b.count)
    return false; // ragged: flying pixels, noise, the fringe of a surface
  if (b.area < 0.05 || b.area > 2.5 || vertical < 0.35f || vertical > 2.4f || width < 0.12f || width > 2.4f ||
      vertical < 0.35f * width)
    return false;
  double val[3], vec[3][3], mean[3];
  if (!b.m.eigen(val, vec, mean) || std::sqrt(std::max(0.0, std::min(val[0], std::min(val[1], val[2])))) < 0.012)
    return false; // flat: a door, a screen, a cupboard front
  bool occluded = b.bottomEdge > 0 && b.bottomOccluded >= 0.3 * b.bottomEdge;
  if (hasFloor)
    return b.maxUp > 0.6f && b.maxUp < 2.5f && (b.minUp < 0.5f || occluded);
  return occluded || vertical > 1.0f;
}

// A wide segment with two head-like height peaks far enough apart is split at the lowest point between them.
bool BodyTrackerImpl::splitByHeads(int b)
{
  const Blob &s = blobs[b];
  const float BIN = 0.04f;
  if (s.maxS - s.minS < 0.55f) // two people side by side are at least this wide
    return false;
  int nb = (int)((s.maxS - s.minS) / BIN) + 1;
  std::vector<float> top(nb, -1e9f);
  for (int i = 0; i < N; ++i)
    if (label[i] == b)
    {
      int k = (int)((dot3(side, pt(i)) - s.minS) / BIN);
      top[k] = std::max(top[k], height(pt(i)));
    }
  std::vector<int> peaks;
  for (int k = 0; k < nb; ++k)
  {
    if (top[k] < s.minUp + 0.3f)
      continue;
    bool isMax = true;
    int wide = 0;
    for (int j = std::max(0, k - 4); j <= std::min(nb - 1, k + 4); ++j)
    {
      isMax = isMax && (top[j] < top[k] || (top[j] == top[k] && j >= k));
      wide += top[j] > top[k] - 0.15f;
    }
    // A head is wide (a raised hand is narrower) and has shoulders on both sides (a chair's corner or a raised
    // arm has nothing beside it on the outside).
    bool shoulder[2] = {false, false};
    for (int j = std::max(0, k - 8); j <= std::min(nb - 1, k + 8); ++j)
      if (top[j] > -1e8f && top[j] < top[k] - 0.12f)
        shoulder[j > k] = true;
    if (isMax && wide >= 4 && shoulder[0] && shoulder[1])
      peaks.push_back(k);
  }
  int p1 = -1, p2 = -1;
  for (size_t i = 0; i < peaks.size(); ++i)
    if (p1 < 0 || top[peaks[i]] > top[p1])
      p1 = peaks[i];
  for (size_t i = 0; i < peaks.size(); ++i)
    if (std::abs(peaks[i] - p1) * BIN >= 0.22f && (p2 < 0 || top[peaks[i]] > top[p2]))
      p2 = peaks[i];
  if (p2 < 0)
    return false;
  int lo = std::min(p1, p2), hi = std::max(p1, p2), valley = lo;
  for (int k = lo; k <= hi; ++k)
    if (top[k] < top[valley])
      valley = k;
  if (top[valley] > std::min(top[p1], top[p2]) - 0.15f) // shoulders well below both heads
    return false;
  float cut = s.minS + (valley + 0.5f) * BIN;

  // Both halves must be body-sized.
  float area[2] = {0, 0}, mn[2] = {1e9f, 1e9f}, mx[2] = {-1e9f, -1e9f};
  for (int i = 0; i < N; ++i)
    if (label[i] == b)
    {
      int h = dot3(side, pt(i)) > cut;
      float hh = height(pt(i));
      area[h] += pixelArea(points[i * 3 + 2]);
      mn[h] = std::min(mn[h], hh);
      mx[h] = std::max(mx[h], hh);
    }
  for (int h = 0; h < 2; ++h)
    if (area[h] < 0.08f || mx[h] - mn[h] < 0.4f)
      return false;
  int nbIndex = (int)blobs.size();
  blobs.push_back(Blob());
  blobs.back().track = -1;
  for (int i = 0; i < N; ++i)
    if (label[i] == b && dot3(side, pt(i)) > cut)
      label[i] = nbIndex;
  return true;
}

// A segment that covers two or more tracks (people who touch) is split between them by nearest ground position.
void BodyTrackerImpl::splitBetweenTracks(int b, const std::vector<int> &owners)
{
  std::vector<int> target(owners.size());
  target[0] = b;
  blobs[b].track = owners[0];
  for (size_t k = 1; k < owners.size(); ++k)
  {
    target[k] = (int)blobs.size();
    blobs.push_back(Blob());
    blobs.back().track = owners[k];
  }
  for (int i = 0; i < N; ++i)
    if (label[i] == b)
    {
      float gx = dot3(side, pt(i)), gy = dot3(fwd, pt(i));
      size_t best = 0;
      float bestD = 1e30f;
      for (size_t k = 0; k < owners.size(); ++k)
      {
        const Track &t = tracks[owners[k]];
        float dx = gx - (t.gx + t.vx), dy = gy - (t.gy + t.vy), d = dx * dx + dy * dy;
        if (d < bestD)
          bestD = d, best = k;
      }
      label[i] = target[best];
    }
}

void BodyTrackerImpl::associate()
{
  for (size_t b = 0; b < blobs.size(); ++b)
    blobs[b].track = -1;
  computeStats();

  // Overlap of each segment with each track's pixels in the previous frame, where the depth did not jump (the wall
  // a body uncovers is not part of it).
  const int nb = (int)blobs.size(), nt = (int)tracks.size();
  std::vector<int> keyTrack(65536, -1);
  for (int t = 0; t < nt; ++t)
  {
    keyTrack[tracks[t].key] = t;
    tracks[t].matched = false;
  }
  std::vector<int> overlap(nb * nt + 1, 0);
  for (int i = 0; i < N; ++i)
    if (label[i] >= 0 && prevTrackMap[i] && keyTrack[prevTrackMap[i]] >= 0 && std::fabs(points[i * 3 + 2] - prevZ[i]) < 0.2f)
      overlap[label[i] * nt + keyTrack[prevTrackMap[i]]]++;

  // Each track takes the segment it overlaps most; a segment taken by several tracks is split between them.
  std::vector<std::vector<int> > owners(nb);
  for (int t = 0; t < nt; ++t)
  {
    int best = -1;
    for (int b = 0; b < nb; ++b)
      if (best < 0 || overlap[b * nt + t] > overlap[best * nt + t])
        best = b;
    if (best >= 0 && overlap[best * nt + t] >= std::max(20, tracks[t].pixels / 5))
    {
      owners[best].push_back(t);
      tracks[t].matched = true;
    }
  }
  // Further segments mostly covered by a single track (a body cut in two by an occluder) belong to it too.
  for (int b = 0; b < nb; ++b)
    if (owners[b].empty())
      for (int t = 0; t < nt; ++t)
        if (tracks[t].matched && overlap[b * nt + t] * 2 > blobs[b].count)
          owners[b].push_back(t);
  bool split = false;
  for (int b = 0; b < nb; ++b)
  {
    if (owners[b].size() == 1)
      blobs[b].track = owners[b][0];
    else if (owners[b].size() > 1)
    {
      splitBetweenTracks(b, owners[b]);
      split = true;
    }
  }

  // Tracks without overlap (fast motion, re-acquisition after an occlusion): nearest new person-like segment.
  for (int t = 0; t < nt; ++t)
  {
    Track &tr = tracks[t];
    if (tr.matched)
      continue;
    float gate = std::min(1.0f, 0.5f + 0.05f * tr.misses), bestD = gate;
    int best = -1;
    for (int b = 0; b < nb; ++b)
    {
      const Blob &s = blobs[b];
      if (s.track >= 0 || !owners[b].empty() || !personLike(s, true))
        continue;
      double mean[3] = {s.m.s[0] / s.m.n, s.m.s[1] / s.m.n, s.m.s[2] / s.m.n};
      float p[3] = {(float)mean[0], (float)mean[1], (float)mean[2]};
      float dx = dot3(side, p) - (tr.gx + tr.vx), dy = dot3(fwd, p) - (tr.gy + tr.vy), d = std::sqrt(dx * dx + dy * dy);
      if (d < bestD)
        bestD = d, best = b;
    }
    if (best >= 0)
    {
      blobs[best].track = t;
      tr.matched = true;
    }
  }

  // New wide segments: split between head peaks.
  for (size_t b = 0; b < blobs.size() && blobs.size() < 64; ++b)
    if (blobs[b].track < 0 && blobs[b].count && personLike(blobs[b], true) && splitByHeads((int)b))
    {
      split = true;
      computeStats();
      --b; // the first half may split again
    }
  if (split)
    computeStats();
}

void BodyTrackerImpl::learnBackground()
{
  for (int i = 0; i < N; ++i)
  {
    if (index[i] != BODY_INDEX_NONE)
    {
      outside[i] = 0; // reported bodies never become background
      bodyZ[i] = points[i * 3 + 2];
      continue;
    }
    if (outside[i] < 65535)
      outside[i]++;
    if (!valid[i])
      continue;
    // The background is the farthest surface seen (people only ever occlude it), which also absorbs the flying
    // pixels between a body and the wall. What a body uncovers by moving away is learned at once.
    float z = points[i * 3 + 2], tol = bgTol(z);
    bool uncovered = bodyZ[i] > 0 && z > bodyZ[i] + 0.3f;
    if (outside[i] < (uncovered ? BG_UNCOVERED : BG_STABLE))
      continue;
    if (bg[i] == 0 || z > bg[i] + tol)
      bg[i] = z;
    else if (z > bg[i] - tol)
      bg[i] += 0.02f * (z - bg[i]);
    else if (still[i] >= BG_NEARER)
      bg[i] = ref[i]; // an object was put down
  }
}

void BodyTrackerImpl::output(BodyFrame &frame)
{
  // Tracks: update the matched ones from their segments, create tracks for new person-like segments.
  std::vector<double> sum(tracks.size() * 4, 0.0);
  for (size_t b = 0; b < blobs.size(); ++b)
  {
    Blob &s = blobs[b];
    if (s.count == 0)
      continue;
    if (s.track >= 0 && !personLike(s, false))
      s.track = -1; // the track misses if none of its segments stays
    if (s.track < 0 && personLike(s, true) && tracks.size() < 32)
    {
      Track t;
      memset(&t, 0, sizeof(t));
      t.slot = -1;
      do
        t.key = nextKey++;
      while (t.key == 0);
      t.matched = true;
      double mean[3] = {s.m.s[0] / s.m.n, s.m.s[1] / s.m.n, s.m.s[2] / s.m.n};
      float p[3] = {(float)mean[0], (float)mean[1], (float)mean[2]};
      t.gx = dot3(side, p);
      t.gy = dot3(fwd, p);
      t.hits = 0;
      s.track = (int)tracks.size();
      tracks.push_back(t);
      sum.resize(tracks.size() * 4, 0.0);
    }
  }
  for (size_t t = 0; t < tracks.size(); ++t)
    tracks[t].pixels = 0;
  std::vector<int> moving(tracks.size(), 0), interior(tracks.size(), 0);
  for (size_t b = 0; b < blobs.size(); ++b)
  {
    const Blob &s = blobs[b];
    if (s.track < 0 || !s.count)
      continue;
    Track &t = tracks[s.track];
    t.pixels += s.count;
    moving[s.track] += s.moving;
    interior[s.track] += s.interior;
    for (int k = 0; k < 3; ++k)
      sum[s.track * 4 + k] += s.m.s[k];
    sum[s.track * 4 + 3] += s.m.n;
  }

  bool used[BODY_COUNT] = {false, false, false, false, false, false};
  for (size_t t = 0; t < tracks.size(); ++t)
    if (tracks[t].slot >= 0)
      used[tracks[t].slot] = true;
  for (size_t ti = 0; ti < tracks.size(); ++ti)
  {
    Track &t = tracks[ti];
    if (!t.matched || !t.pixels)
    {
      t.matched = false;
      t.misses++;
      t.gx += t.vx;
      t.gy += t.vy;
      t.vx *= 0.8f;
      t.vy *= 0.8f;
      continue;
    }
    float p[3] = {(float)(sum[ti * 4] / sum[ti * 4 + 3]), (float)(sum[ti * 4 + 1] / sum[ti * 4 + 3]),
                  (float)(sum[ti * 4 + 2] / sum[ti * 4 + 3])};
    float gx = dot3(side, p), gy = dot3(fwd, p);
    if (t.hits > 0)
    {
      t.vx = 0.5f * t.vx + 0.5f * (gx - t.gx);
      t.vy = 0.5f * t.vy + 0.5f * (gy - t.gy);
    }
    t.gx = gx;
    t.gy = gy;
    t.hits++;
    t.misses = 0;
    if (moving[ti] >= std::max(MOTION_PIXELS, interior[ti] / 1000))
      t.motionFrames++;
    if (t.slot < 0 && t.hits >= CONFIRM_HITS && t.motionFrames >= CONFIRM_MOTION)
      for (int k = 0; k < BODY_COUNT; ++k)
        if (!used[k])
        {
          used[k] = true;
          t.slot = k;
          t.id = nextId++;
          break;
        }
  }
  // Drop lost tracks; confirmed ones keep slot and ID for a while to be re-acquired.
  std::vector<int> remap(tracks.size(), -1);
  size_t kept = 0;
  for (size_t t = 0; t < tracks.size(); ++t)
    if (tracks[t].misses <= (tracks[t].slot >= 0 ? CONFIRMED_MISSES : TENTATIVE_MISSES))
    {
      remap[t] = (int)kept;
      tracks[kept++] = tracks[t];
    }
  tracks.resize(kept);
  for (size_t b = 0; b < blobs.size(); ++b)
    if (blobs[b].track >= 0)
      blobs[b].track = remap[blobs[b].track];

  // Body index and track map.
  prevIndex.swap(index);
  for (int i = 0; i < N; ++i)
  {
    int t = label[i] >= 0 ? blobs[label[i]].track : -1;
    trackMap[i] = t >= 0 ? tracks[t].key : 0;
    index[i] = t >= 0 && tracks[t].slot >= 0 && tracks[t].misses == 0 ? (unsigned char)tracks[t].slot : BODY_INDEX_NONE;
  }
  prevTrackMap.swap(trackMap);
  bool visible[BODY_COUNT] = {false, false, false, false, false, false};
  for (size_t t = 0; t < tracks.size(); ++t)
    if (tracks[t].slot >= 0 && tracks[t].misses == 0)
      visible[tracks[t].slot] = true;
  // Hold a body pixel through short dropouts (same depth, still foreground), then drop isolated pixels.
  for (int i = 0; i < N; ++i)
  {
    unsigned char p = prevIndex[i];
    if (index[i] != BODY_INDEX_NONE)
      hold[i] = 0;
    else if (p != BODY_INDEX_NONE && visible[p] && cand[i] && hold[i] < HOLD &&
             std::fabs(points[i * 3 + 2] - prevZ[i]) < 0.05f)
    {
      index[i] = p;
      hold[i]++;
    }
  }
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
    {
      int i = y * W + x;
      unsigned char p = index[i];
      if (p == BODY_INDEX_NONE)
        continue;
      int same = (x > 0 && index[i - 1] == p) + (x + 1 < W && index[i + 1] == p) + (y > 0 && index[i - W] == p) +
                 (y + 1 < H && index[i + W] == p);
      if (same < 2)
        cand[i] = 2; // removed below, after the whole image is tested
    }
  for (int i = 0; i < N; ++i)
    if (cand[i] == 2)
    {
      index[i] = BODY_INDEX_NONE;
      cand[i] = 1;
    }
  // Fill pinholes: a foreground pixel mostly surrounded by one body (noise cut it off as a tiny segment).
  for (int y = 1; y < H - 1; ++y)
    for (int x = 1; x < W - 1; ++x)
    {
      int i = y * W + x;
      unsigned char p = index[i - 1];
      if (index[i] == BODY_INDEX_NONE && cand[i] && p != BODY_INDEX_NONE &&
          (index[i + 1] == p) + (index[i - W] == p) + (index[i + W] == p) >= 2)
        index[i] = p;
    }

  // Bodies from the final body index.
  for (int b = 0; b < BODY_COUNT; ++b)
    frame.bodies[b].clear();
  double acc[BODY_COUNT][4] = {{0}};
  float maxUp[BODY_COUNT], minUp[BODY_COUNT];
  for (int b = 0; b < BODY_COUNT; ++b)
  {
    maxUp[b] = -1e9f;
    minUp[b] = 1e9f;
    Body &body = frame.bodies[b];
    body.boxLeft = W;
    body.boxTop = H;
    body.boxRight = body.boxBottom = -1;
  }
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
    {
      int i = y * W + x;
      unsigned char s = index[i];
      if (s == BODY_INDEX_NONE)
        continue;
      Body &body = frame.bodies[s];
      const float *p = pt(i);
      body.pixelCount++;
      for (int k = 0; k < 3; ++k)
        acc[s][k] += p[k];
      float hh = height(p);
      maxUp[s] = std::max(maxUp[s], hh);
      minUp[s] = std::min(minUp[s], hh);
      body.boxLeft = std::min(body.boxLeft, x);
      body.boxRight = std::max(body.boxRight, x);
      body.boxTop = std::min(body.boxTop, y);
      body.boxBottom = std::max(body.boxBottom, y);
    }
  for (size_t t = 0; t < tracks.size(); ++t)
  {
    const Track &tr = tracks[t];
    if (tr.slot < 0 || tr.misses || !frame.bodies[tr.slot].pixelCount)
      continue;
    Body &body = frame.bodies[tr.slot];
    body.isTracked = true;
    body.trackingId = tr.id;
    body.centroid.x = (float)(acc[tr.slot][0] / body.pixelCount);
    body.centroid.y = (float)(acc[tr.slot][1] / body.pixelCount);
    body.centroid.z = (float)(acc[tr.slot][2] / body.pixelCount);
    body.height = hasFloor ? maxUp[tr.slot] : maxUp[tr.slot] - minUp[tr.slot];
    body.clippedEdges = (body.boxLeft == 0 ? FrameEdge_Left : 0) | (body.boxRight == W - 1 ? FrameEdge_Right : 0) |
                        (body.boxTop == 0 ? FrameEdge_Top : 0) | (body.boxBottom == H - 1 ? FrameEdge_Bottom : 0);
  }
  for (int b = 0; b < BODY_COUNT; ++b)
    if (!frame.bodies[b].isTracked)
      frame.bodies[b].clear();
  if (hasFloor)
  {
    Vector4 f = {floor.n[0], floor.n[1], floor.n[2], floor.d};
    frame.floorClipPlane = f;
  }
  else
    memset(&frame.floorClipPlane, 0, sizeof(frame.floorClipPlane));
}

// shortcut: placeholder until a real joint estimator is plugged in: Head = top of the body, SpineBase = centroid,
// both Inferred; every other joint NotTracked.
void BodyTrackerImpl::placeholderJoints(BodyFrame &frame)
{
  float top[BODY_COUNT];
  for (int b = 0; b < BODY_COUNT; ++b)
    top[b] = -1e9f;
  for (int i = 0; i < N; ++i)
    if (index[i] != BODY_INDEX_NONE)
      top[index[i]] = std::max(top[index[i]], height(pt(i)));
  double head[BODY_COUNT][4] = {{0}};
  for (int i = 0; i < N; ++i)
    if (index[i] != BODY_INDEX_NONE && height(pt(i)) > top[index[i]] - 0.1f)
    {
      for (int k = 0; k < 3; ++k)
        head[index[i]][k] += pt(i)[k];
      head[index[i]][3] += 1;
    }
  for (int b = 0; b < BODY_COUNT; ++b)
  {
    Body &body = frame.bodies[b];
    if (!body.isTracked || !head[b][3])
      continue;
    Joint &h = body.joints[JointType_Head], &s = body.joints[JointType_SpineBase];
    h.position.x = (float)(head[b][0] / head[b][3]);
    h.position.y = (float)(head[b][1] / head[b][3]);
    h.position.z = (float)(head[b][2] / head[b][3]);
    s.position = body.centroid;
    h.state = s.state = TrackingState_Inferred;
    h.confidence = s.confidence = 0.1f;
  }
}

bool BodyTrackerImpl::process(const Frame *depth, BodyFrame &frame, Frame *bodyIndex, const Frame *irFrame, const Frame *color)
{
  if (!depth || depth->width != (size_t)W || depth->height != (size_t)H || depth->bytes_per_pixel != 4 ||
      (bodyIndex && (bodyIndex->width != (size_t)W || bodyIndex->height != (size_t)H || bodyIndex->bytes_per_pixel != 1)))
    return false;

  // Point cloud, and per-pixel motion against a slow running average of the depth.
  const float *d = (const float *)depth->data;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (int i = 0; i < N; ++i)
  {
    float z = d[i] * 0.001f;
    bool ok = z >= config.minDepth && z <= config.maxDepth; // false for NaN too
    valid[i] = ok;
    points[i * 3] = ok ? rays[i * 2] * z : nan;
    points[i * 3 + 1] = ok ? rays[i * 2 + 1] * z : nan;
    points[i * 3 + 2] = ok ? z : nan;
    motion[i] = 0;
    if (!ok)
      continue;
    if (ref[i] > 0 && std::fabs(z - ref[i]) < 0.3f)
    {
      motion[i] = std::fabs(z - ref[i]) > noiseTol(z);
      ref[i] += 0.05f * (z - ref[i]);
    }
    else
      ref[i] = z;
    if (std::fabs(z - ref[i]) > noiseTol(z))
      still[i] = 0;
    else if (still[i] < 65535)
      still[i]++;
  }

  updateFloor();
  segment();
  associate();
  output(frame);
  if (config.backgroundModel)
    learnBackground();
  for (int i = 0; i < N; ++i)
    prevZ[i] = valid[i] ? points[i * 3 + 2] : 0;
  frameCount++;
  frame.timestamp = depth->timestamp;
  frame.sequence = depth->sequence;

  if (estimator)
  {
    registration.undistortDepth(depth, &undistorted);
    BodyEstimatorInput in = {depth, irFrame, color, &undistorted, &registration, &points[0], &index[0], owner};
    estimator->estimate(in, frame);
  }
  else
    placeholderJoints(frame);

  // Depth and colour positions of everything the estimator placed.
  for (int b = 0; b < BODY_COUNT; ++b)
  {
    Body &body = frame.bodies[b];
    if (!body.isTracked)
      continue;
    std::vector<Joint> *lists[4] = {&body.handLeftKeypoints, &body.handRightKeypoints, &body.faceKeypoints,
                                    &body.bodyKeypoints};
    for (int l = -1; l < 4; ++l)
    {
      Joint *j = l < 0 ? body.joints : (lists[l]->empty() ? 0 : &(*lists[l])[0]);
      size_t n = l < 0 ? (size_t)JointType_Count : lists[l]->size();
      for (size_t k = 0; k < n; ++k)
        if (j[k].state != TrackingState_NotTracked)
        {
          j[k].depthPosition = owner->cameraToDepth(j[k].position);
          j[k].colorPosition = owner->cameraToColor(j[k].position);
        }
    }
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
  int x = (int)std::floor(p.x / p.z * ir.fx + ir.cx + 0.5f), y = (int)std::floor(-p.y / p.z * ir.fy + ir.cy + 0.5f);
  if (x >= 0 && x < W && y >= 0 && y < H)
    impl_->registration.apply(x, y, p.z * 1000, c.x, c.y);
  return c;
}

} /* namespace libfreenect2 */
