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

/** @file body_test.cpp Tests of the body tracker (freenect2_body).
 *
 *     body_test synthetic          Ray-cast scene: floor, wall, a chair, two people who walk together, touch,
 *                                  part, and one who disappears briefly. Checks floor, body count, IDs, slots.
 *     body_test replay <file>      Runs the tracker twice over a recording; the results must be identical.
 */

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/body.h>
#include <libfreenect2/logger.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace libfreenect2;

static int failures = 0;
#define CHECK(cond, what) do { if (!(cond)) { std::cerr << "FAIL frame " << frame << ": " << what << std::endl; ++failures; } } while (0)

static uint64_t hashIndex(const Frame &index, uint64_t h)
{
  for (size_t i = 0; i < 512 * 424; ++i)
    h = (h ^ index.data[i]) * 1099511628211ull;
  return h;
}

// ---- Synthetic scene ----

struct Person { float x, z; bool present; };

static const float CAM_H = 1.2f, TILT = 10 * 3.14159265f / 180; // camera height and downward tilt

// Distance along the ray d (camera z = 1) to the nearest surface, 0 = none.
static float castRay(const float dc[3], const Person *people, int np)
{
  // Camera to world: pitch down by TILT, camera at (0, CAM_H, 0); world y up, z away from the camera.
  float c = std::cos(TILT), s = std::sin(TILT);
  float d[3] = {dc[0], c * dc[1] - s * dc[2], s * dc[1] + c * dc[2]};
  float o[3] = {0, CAM_H, 0};
  float best = 1e9f;
  if (d[1] < 0) best = std::min(best, -o[1] / d[1]);          // floor y = 0
  if (d[2] > 0) best = std::min(best, (4.2f - o[2]) / d[2]);  // wall z = 4.2
  // Chair-like box: x [-1.9, -1.4], y [0, 1.0], z [2.8, 3.3].
  float lo[3] = {-1.9f, 0, 2.8f}, hi[3] = {-1.4f, 1.0f, 3.3f}, t0 = 0, t1 = 1e9f;
  for (int k = 0; k < 3 && t0 <= t1; ++k)
  {
    float a = (lo[k] - o[k]) / d[k], b = (hi[k] - o[k]) / d[k];
    t0 = std::max(t0, std::min(a, b));
    t1 = std::min(t1, std::max(a, b));
  }
  if (t0 <= t1) best = std::min(best, t0);
  for (int p = 0; p < np; ++p)
  {
    if (!people[p].present)
      continue;
    // Body: vertical cylinder r 0.17, y [0, 1.45]; head: sphere r 0.12 at y 1.55.
    float ox = o[0] - people[p].x, oz = o[2] - people[p].z;
    float A = d[0] * d[0] + d[2] * d[2], B = 2 * (ox * d[0] + oz * d[2]), C = ox * ox + oz * oz - 0.17f * 0.17f;
    float disc = B * B - 4 * A * C;
    if (disc > 0)
    {
      float t = (-B - std::sqrt(disc)) / (2 * A), y = o[1] + t * d[1];
      if (t > 0 && y >= 0 && y <= 1.45f) best = std::min(best, t);
    }
    float oc[3] = {o[0] - people[p].x, o[1] - 1.55f, o[2] - people[p].z};
    float b2 = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2], dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    float c2 = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - 0.12f * 0.12f, q = b2 * b2 - dd * c2;
    if (q > 0)
    {
      float t = (-b2 - std::sqrt(q)) / dd;
      if (t > 0) best = std::min(best, t);
    }
  }
  return best < 1e8f ? best : 0;
}

static void render(const BodyTracker &tracker, const Person *people, int np, Frame &depth)
{
  static std::vector<CameraSpacePoint> rays;
  if (rays.empty())
    for (int v = 0; v < 424; ++v)
      for (int u = 0; u < 512; ++u)
        rays.push_back(tracker.depthToCamera((float)u, (float)v, 1000)); // the ray with z = 1
  float *out = (float *)depth.data;
  for (int i = 0; i < 512 * 424; ++i)
  {
    float d[3] = {rays[i].x, rays[i].y, rays[i].z};
    out[i] = castRay(d, people, np) * 1000;
  }
}

static Freenect2Device::IrCameraParams irParams()
{
  Freenect2Device::IrCameraParams ir;
  memset(&ir, 0, sizeof(ir));
  ir.fx = ir.fy = 365.f;
  ir.cx = 256.f;
  ir.cy = 212.f;
  return ir;
}

static Freenect2Device::ColorCameraParams colorParams()
{
  Freenect2Device::ColorCameraParams c;
  memset(&c, 0, sizeof(c));
  c.fx = c.fy = 1081.37f;
  c.cx = 959.5f;
  c.cy = 539.5f;
  c.shift_d = 863;
  c.shift_m = 52;
  c.mx_x1y0 = c.my_x0y1 = 0.6f;
  return c;
}

// together: the two stand touching from the start (split by head peaks, no track history to go by).
static uint64_t runSynthetic(bool check, bool together)
{
  BodyTracker tracker(irParams(), colorParams());
  Frame depth(512, 424, 4), index(512, 424, 1);
  depth.format = Frame::Float;
  BodyFrame bodies;
  Person people[2];
  std::map<int, uint64_t> idOfPerson;  // person -> tracking id once seen
  std::map<uint64_t, int> slotOfId;
  uint64_t h = 1469598103934665603ull;
  const int FRAMES = 220;
  for (int frame = 0; frame < FRAMES; ++frame)
  {
    // 0-59 walk together, 60-89 stand touching, 90-149 walk apart, 160-179 person 0 gone.
    float sep = together ? 0.17f : frame < 60 ? 1.2f - frame * (1.2f - 0.17f) / 60 : frame < 90 ? 0.17f : std::min(1.2f, 0.17f + (frame - 90) * 0.017f);
    float sway = 0.01f * std::sin(frame * 0.7f); // people are never perfectly still
    people[0].x = -sep + sway; people[0].z = 2.5f; people[0].present = together || frame < 160 || frame >= 180;
    people[1].x = sep - sway;  people[1].z = 2.6f; people[1].present = true;
    render(tracker, people, 2, depth);
    depth.timestamp = frame * 266;
    depth.sequence = frame;
    if (!tracker.process(&depth, bodies, &index))
    {
      std::cerr << "process failed" << std::endl;
      ++failures;
      return 0;
    }
    h = hashIndex(index, h);
    if (getenv("BODY_TEST_DUMP") && frame % 20 == 0) // grey depth, bodies in colour
    {
      char name[1024];
      snprintf(name, sizeof(name), "%s%03d.ppm", getenv("BODY_TEST_DUMP"), frame);
      FILE *f = fopen(name, "wb");
      if (!f)
        continue;
      fprintf(f, "P6\n512 424\n255\n");
      for (int i = 0; i < 512 * 424; ++i)
      {
        float z = ((float *)depth.data)[i];
        unsigned char g = (unsigned char)(z > 0 ? 255 - std::min(255.f, z / 20) : 0), b = index.data[i];
        unsigned char rgb[3] = {g, g, g};
        if (b < BODY_COUNT)
          rgb[0] = (unsigned char)(b * 60 + 100), rgb[1] = (unsigned char)(255 - b * 80), rgb[2] = 60;
        fwrite(rgb, 1, 3, f);
      }
      fclose(f);
    }
    if (!check)
      continue;

    for (size_t i = 0; i < 512 * 424; ++i)
      if (index.data[i] != BODY_INDEX_NONE && index.data[i] >= BODY_COUNT) { CHECK(false, "bad body index value"); break; }
    const Vector4 &f = bodies.floorClipPlane;
    CHECK(std::fabs(f.w - CAM_H) < 0.03f && std::fabs(f.y - std::cos(TILT)) < 0.01f && std::fabs(f.z + std::sin(TILT)) < 0.01f,
          "floor " << f.x << " " << f.y << " " << f.z << " " << f.w);

    int tracked = 0;
    for (int b = 0; b < BODY_COUNT; ++b)
    {
      const Body &body = bodies.bodies[b];
      if (!body.isTracked)
        continue;
      ++tracked;
      CHECK(body.centroid.x > -1.2f || body.centroid.z < 2.7f, "the chair is tracked");
      // Which person: nearest in x (camera x and world x agree; the camera only pitches).
      int p = std::fabs(body.centroid.x - people[0].x) < std::fabs(body.centroid.x - people[1].x) ? 0 : 1;
      CHECK(std::fabs(body.centroid.x - people[p].x) < 0.15f, "body " << b << " is not on a person: x " << body.centroid.x);
      CHECK(body.height > 1.55f && body.height < 1.75f, "body height " << body.height);
      CHECK(body.joints[JointType_Head].state != TrackingState_NotTracked &&
            std::fabs(body.joints[JointType_Head].position.y - body.centroid.y) > 0.4f, "no head above the centroid");
      if (!idOfPerson.count(p))
        idOfPerson[p] = body.trackingId;
      CHECK(idOfPerson[p] == body.trackingId, "person " << p << " changed id " << idOfPerson[p] << " -> " << body.trackingId);
      if (!slotOfId.count(body.trackingId))
        slotOfId[body.trackingId] = b;
      CHECK(slotOfId[body.trackingId] == b, "id " << body.trackingId << " changed slot");
    }
    bool gone = !together && frame >= 160 && frame < 180;
    int expected = gone ? 1 : 2;
    if (frame >= 10 && !(gone || (!together && frame >= 180 && frame < 183))) // allow a few frames to confirm and to re-acquire
      CHECK(tracked == expected, tracked << " bodies, expected " << expected);
  }
  if (check)
  {
    int frame = FRAMES;
    CHECK(idOfPerson.size() == 2 && idOfPerson[0] != idOfPerson[1], "two distinct ids");
  }
  return h;
}

// ---- Replay ----

struct DepthCollector: FrameListener
{
  std::mutex m;
  std::vector<Frame *> frames;
  virtual bool onNewFrame(Frame::Type type, Frame *f)
  {
    if (type != Frame::Depth)
      return false;
    Frame *copy = new Frame(f->width, f->height, f->bytes_per_pixel);
    memcpy(copy->data, f->data, f->width * f->height * f->bytes_per_pixel);
    copy->format = f->format;
    copy->timestamp = f->timestamp;
    copy->sequence = f->sequence;
    std::lock_guard<std::mutex> l(m);
    frames.push_back(copy);
    return false;
  }
  ~DepthCollector() { for (size_t i = 0; i < frames.size(); ++i) delete frames[i]; }
};

static int runReplay(const char *path)
{
  Freenect2Replay replay;
  Freenect2Device *dev = replay.openRecording(path, new CpuPacketPipeline(), false);
  if (!dev)
  {
    std::cerr << "cannot open " << path << std::endl;
    return 1;
  }
  DepthCollector c;
  dev->setIrAndDepthFrameListener(&c);
  if (!dev->startStreams(false, true))
    return 1;
  for (int i = 0; i < 600; ++i) // the replay ends by itself; wait until no new frames come
  {
    size_t n;
    { std::lock_guard<std::mutex> l(c.m); n = c.frames.size(); }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::lock_guard<std::mutex> l(c.m);
    if (n && n == c.frames.size())
      break;
  }
  dev->stop();
  dev->close();
  Freenect2Device::IrCameraParams ir = dev->getIrCameraParams();
  Freenect2Device::ColorCameraParams color = dev->getColorCameraParams();
  delete dev;
  if (c.frames.empty())
  {
    std::cerr << "no depth frames" << std::endl;
    return 1;
  }
  uint64_t hashes[2];
  for (int run = 0; run < 2; ++run)
  {
    BodyTracker tracker(ir, color);
    Frame index(512, 424, 1);
    BodyFrame bodies;
    uint64_t h = 1469598103934665603ull;
    for (int rep = 0; rep < 3; ++rep) // the recording is short; go through it a few times
      for (size_t i = 0; i < c.frames.size(); ++i)
      {
        int frame = (int)i;
        CHECK(tracker.process(c.frames[i], bodies, &index), "process failed");
        h = hashIndex(index, h);
        for (int b = 0; b < BODY_COUNT; ++b)
          h = (h ^ bodies.bodies[b].trackingId) * 1099511628211ull;
      }
    hashes[run] = h;
  }
  int frame = 0;
  CHECK(hashes[0] == hashes[1], "two runs differ");
  std::cout << c.frames.size() << " depth frames, hash " << std::hex << hashes[0] << std::endl;
  return failures ? 1 : 0;
}

int main(int argc, char **argv)
{
  setGlobalLogger(createConsoleLogger(Logger::Warning));
  std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "synthetic")
  {
    uint64_t a = runSynthetic(true, false), b = runSynthetic(false, false);
    int frame = 0;
    CHECK(a == b, "two runs differ");
    std::cerr << "together from the start:" << std::endl;
    runSynthetic(true, true);
    std::cout << (failures ? "FAILED" : "ok") << std::endl;
    return failures ? 1 : 0;
  }
  if (mode == "replay" && argc > 2)
    return runReplay(argv[2]);
  std::cerr << "Usage: " << argv[0] << " synthetic | replay <recording>" << std::endl;
  return 2;
}
