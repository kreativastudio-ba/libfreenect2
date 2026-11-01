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

/** @file body_viewer.cpp Show the body index, coloured per body slot over the depth image, live or from a recording.
 *
 *     body_viewer [-replay <file>] [-frames <n>] [-noviewer] [-dump <prefix>] [-every <n>] [-nobackground]
 *
 * -dump writes every n-th overlay as <prefix>NNNNN.ppm; -noviewer runs without a window. A recording replays every
 * frame in order (not at the recorded pace). Prints the bodies and the time per frame.
 */

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/frame_listener.hpp>
#include <libfreenect2/packet_pipeline.h>
#include <libfreenect2/logger.h>
#include <libfreenect2/body.h>
#ifdef EXAMPLES_WITH_BODY_POSE
#include <libfreenect2/body_pose.h>
#endif

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

#ifdef EXAMPLES_WITH_OPENGL_SUPPORT
#include "viewer.h"
#endif

using namespace libfreenect2;

static volatile sig_atomic_t stop_requested = 0;
static void onSignal(int) { stop_requested = 1; }

/** Hands each depth frame (with the IR frame before it) to the main thread, blocking the pipeline until it is taken,
 * so a non-realtime replay delivers every frame. */
struct Handoff: FrameListener
{
  std::mutex m;
  std::condition_variable cv;
  Frame depth, ir;
  bool full;

  Handoff(): depth(512, 424, 4), ir(512, 424, 4), full(false) {}

  virtual bool onNewFrame(Frame::Type type, Frame *f)
  {
    if (type != Frame::Depth && type != Frame::Ir)
      return false;
    std::unique_lock<std::mutex> l(m);
    while (full && !stop_requested)
      cv.wait_for(l, std::chrono::milliseconds(100));
    Frame &dst = type == Frame::Depth ? depth : ir;
    memcpy(dst.data, f->data, 512 * 424 * 4);
    dst.timestamp = f->timestamp;
    dst.sequence = f->sequence;
    if (type == Frame::Depth)
    {
      full = true;
      cv.notify_all();
    }
    return false;
  }

  // Waits for the next depth frame; call done() after using it.
  bool wait(int ms)
  {
    std::unique_lock<std::mutex> l(m);
    return cv.wait_for(l, std::chrono::milliseconds(ms), [this] { return full || stop_requested; }) && full;
  }

  void done()
  {
    std::lock_guard<std::mutex> l(m);
    full = false;
    cv.notify_all();
  }
};

static const unsigned char SLOT_BGR[BODY_COUNT][3] = {
  {60, 60, 255}, {60, 220, 60}, {255, 120, 40}, {40, 220, 255}, {230, 60, 230}, {255, 230, 60}};

static void dot(Frame &out, float x, float y, int r, unsigned char v)
{
  for (int dy = -r; dy <= r; ++dy)
    for (int dx = -r; dx <= r; ++dx)
    {
      int px = (int)std::floor(x + 0.5f) + dx, py = (int)std::floor(y + 0.5f) + dy;
      if (px >= 0 && px < 512 && py >= 0 && py < 424)
        memset(out.data + (py * 512 + px) * 4, v, 3);
    }
}

/** Depth as grey (near = bright), floor tinted blue, body pixels tinted with the slot colour, joints as white crosses,
 * bones white (tracked) or grey (inferred), hand keypoints as dots. */
static void overlay(const Frame &depth, const Frame &index, const BodyFrame &bodies, const BodyTracker &tracker, Frame &out)
{
  static std::vector<CameraSpacePoint> rays; // camera-space point at 1 m depth per pixel
  if (rays.empty())
    for (int y = 0; y < 424; ++y)
      for (int x = 0; x < 512; ++x)
        rays.push_back(tracker.depthToCamera((float)x, (float)y, 1000));
  const float *d = (const float *)depth.data;
  const Vector4 &fl = bodies.floorClipPlane;
  bool floor = fl.x || fl.y || fl.z;
  for (int y = 0; y < 424; ++y)
    for (int x = 0; x < 512; ++x)
    {
      int i = y * 512 + x;
      unsigned char *o = out.data + i * 4;
      float z = d[i];
      int g = z > 0 ? (int)(255 - (z - 500) * 200 / 4000) : 0;
      g = g < 0 ? 0 : g > 255 ? 255 : g;
      o[0] = o[1] = o[2] = (unsigned char)g;
      o[3] = 255;
      if (floor && z > 0)
      {
        const CameraSpacePoint &r = rays[i];
        float zm = z * 0.001f;
        if (std::fabs((fl.x * r.x + fl.y * r.y + fl.z * r.z) * zm + fl.w) < 0.03f)
          o[0] = (unsigned char)(g / 2 + 120), o[1] = o[2] = (unsigned char)(g / 2);
      }
      unsigned char b = index.data[i];
      if (b < BODY_COUNT)
        for (int c = 0; c < 3; ++c)
          o[c] = (unsigned char)((o[c] * 2 + SLOT_BGR[b][c] * 3) / 5);
    }
  static const int bones[][2] = {{3, 2}, {2, 20}, {20, 1}, {1, 0}, {20, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 21}, {6, 22},
    {20, 8}, {8, 9}, {9, 10}, {10, 11}, {11, 23}, {10, 24}, {0, 12}, {12, 13}, {13, 14}, {14, 15}, {0, 16}, {16, 17},
    {17, 18}, {18, 19}};
  for (int b = 0; b < BODY_COUNT; ++b)
  {
    const Body &body = bodies.bodies[b];
    if (!body.isTracked)
      continue;
    for (size_t k = 0; k < sizeof(bones) / sizeof(bones[0]); ++k)
    {
      const Joint &p = body.joints[bones[k][0]], &q = body.joints[bones[k][1]];
      if (p.state == TrackingState_NotTracked || q.state == TrackingState_NotTracked)
        continue;
      float dx = q.depthPosition.x - p.depthPosition.x, dy = q.depthPosition.y - p.depthPosition.y;
      int n = (int)std::max(std::fabs(dx), std::fabs(dy)) + 1;
      bool sure = p.state == TrackingState_Tracked && q.state == TrackingState_Tracked;
      for (int i = 0; i <= n && n < 1000; ++i)
        dot(out, p.depthPosition.x + dx * i / n, p.depthPosition.y + dy * i / n, 0, sure ? 255 : 140);
    }
    const std::vector<Joint> *hands[2] = {&body.handLeftKeypoints, &body.handRightKeypoints};
    for (int h = 0; h < 2; ++h)
      for (size_t k = 0; k < hands[h]->size(); ++k)
        if ((*hands[h])[k].state != TrackingState_NotTracked)
          dot(out, (*hands[h])[k].depthPosition.x, (*hands[h])[k].depthPosition.y, 0, 255);
    for (int j = 0; j < JointType_Count; ++j)
    {
      const Joint &jt = body.joints[j];
      if (jt.state == TrackingState_NotTracked)
        continue;
      int cx = (int)(jt.depthPosition.x + 0.5f), cy = (int)(jt.depthPosition.y + 0.5f);
      for (int k = -4; k <= 4; ++k)
      {
        int px[2] = {cx + k, cx}, py[2] = {cy, cy + k};
        for (int n = 0; n < 2; ++n)
          if (px[n] >= 0 && px[n] < 512 && py[n] >= 0 && py[n] < 424)
            memset(out.data + (py[n] * 512 + px[n]) * 4, jt.state == TrackingState_Tracked ? 255 : 160, 3);
      }
    }
  }
}

static bool writePPM(const std::string &path, const Frame &bgrx)
{
  FILE *f = fopen(path.c_str(), "wb");
  if (!f)
    return false;
  fprintf(f, "P6\n%d %d\n255\n", (int)bgrx.width, (int)bgrx.height);
  for (size_t i = 0; i < bgrx.width * bgrx.height; ++i)
  {
    const unsigned char *p = bgrx.data + i * 4;
    unsigned char rgb[3] = {p[2], p[1], p[0]};
    fwrite(rgb, 1, 3, f);
  }
  return fclose(f) == 0;
}

int main(int argc, char **argv)
{
  std::string replay_path, dump_prefix;
  size_t framemax = (size_t)-1, every = 1;
  bool viewer_enabled = true, pose = false;
  BodyTracker::Config config;
  for (int i = 1; i < argc; ++i)
  {
    std::string arg = argv[i];
    if (arg == "-replay" && i + 1 < argc) replay_path = argv[++i];
    else if (arg == "-frames" && i + 1 < argc) framemax = strtoul(argv[++i], NULL, 0);
    else if (arg == "-dump" && i + 1 < argc) dump_prefix = argv[++i];
    else if (arg == "-every" && i + 1 < argc) every = strtoul(argv[++i], NULL, 0);
    else if (arg == "-noviewer") viewer_enabled = false;
    else if (arg == "-nobackground") config.backgroundModel = false;
    else if (arg == "-pose") pose = true;
    else
    {
      std::cerr << "Usage: " << argv[0] << " [-replay <file>] [-frames <n>] [-noviewer] [-dump <prefix>] [-every <n>] [-nobackground] [-pose]" << std::endl;
      return 1;
    }
  }
  if (every == 0)
    every = 1;
  setGlobalLogger(createConsoleLogger(Logger::Warning));

  Freenect2 freenect2;
  Freenect2Replay replay;
  Freenect2Device *dev = 0;
  PacketPipeline *pipeline = new CpuPacketPipeline();
  if (!replay_path.empty())
    dev = replay.openRecording(replay_path, pipeline, false);
  else if (freenect2.enumerateDevices() > 0)
    dev = freenect2.openDefaultDevice(pipeline);
  else
    delete pipeline;
  if (!dev)
  {
    std::cerr << "no device or recording" << std::endl;
    return 1;
  }

  Handoff handoff;
  dev->setIrAndDepthFrameListener(&handoff);
  if (!dev->startStreams(false, true))
    return 1;
  signal(SIGINT, onSignal);
  signal(SIGTERM, onSignal);

  BodyTracker tracker(dev->getIrCameraParams(), dev->getColorCameraParams(), config);
#ifdef EXAMPLES_WITH_BODY_POSE
  // Joints from the whole-body pose network on the IR image (body_pose.h); without -pose, the placeholder joints.
  PoseJointEstimator *estimator = pose ? new PoseJointEstimator() : 0;
  if (estimator)
  {
    std::cerr << "pose network: " << estimator->status() << std::endl;
    tracker.setJointEstimator(estimator);
  }
#else
  if (pose)
    std::cerr << "built without the pose joint estimator" << std::endl;
#endif
  Frame index(512, 424, 1), out(512, 424, 4);
  out.format = Frame::BGRX;
  BodyFrame bodies;

#ifdef EXAMPLES_WITH_OPENGL_SUPPORT
  Viewer viewer;
  if (viewer_enabled)
  {
    viewer.initialize();
    viewer.addFrame("registered", &out); // drawn as BGRX
  }
#else
  viewer_enabled = false;
#endif

  double total_ms = 0;
  size_t count = 0;
  while (!stop_requested && count < framemax)
  {
    if (!handoff.wait(replay_path.empty() ? 10000 : 3000))
      break; // end of the recording or no frames
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    bool ok = tracker.process(&handoff.depth, bodies, &index, &handoff.ir);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ok)
      break;
    total_ms += ms;
    std::cout << "frame " << count << " " << ms << " ms";
    for (int b = 0; b < BODY_COUNT; ++b)
      if (bodies.bodies[b].isTracked)
        std::cout << "  [slot " << b << " id " << bodies.bodies[b].trackingId << " px " << bodies.bodies[b].pixelCount
                  << " h " << bodies.bodies[b].height << " z " << bodies.bodies[b].centroid.z << "]";
    std::cout << "  floor " << bodies.floorClipPlane.x << " " << bodies.floorClipPlane.y << " " << bodies.floorClipPlane.z
              << " " << bodies.floorClipPlane.w << std::endl;
    if (viewer_enabled || (!dump_prefix.empty() && count % every == 0))
      overlay(handoff.depth, index, bodies, tracker, out);
    if (!dump_prefix.empty() && count % every == 0)
    {
      char name[32];
      snprintf(name, sizeof(name), "%05u.ppm", (unsigned)count);
      writePPM(dump_prefix + name, out);
    }
    handoff.done();
    ++count;
#ifdef EXAMPLES_WITH_OPENGL_SUPPORT
    if (viewer_enabled && viewer.render())
      break;
#endif
  }
  stop_requested = 1; // releases a pipeline thread waiting in the listener
  handoff.done();
  if (count)
    std::cout << count << " frames, " << total_ms / count << " ms per frame" << std::endl;
  dev->stop();
  dev->close();
  delete dev;
#ifdef EXAMPLES_WITH_BODY_POSE
  delete estimator;
#endif
  return count ? 0 : 1;
}
