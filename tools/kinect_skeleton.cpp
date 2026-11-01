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

/** @file kinect_skeleton.cpp Track the bodies in a recording and write skeleton.json.
 *
 *     kinect_skeleton <recording.lf2r> <skeleton.json> [options]
 *       -source ir|color|fused|auto   network input (default ir)
 *       -unmirror                     true view like a normal camera (x and px flipped), as the Windows recorder's option
 *       -hands                        also write the 21 keypoints of each hand ("handLeft21", "handRight21")
 *       -face                         also write the 68 face keypoints ("face68")
 *       -nofilter                     no temporal filtering
 *       -overlay <dir> [every=10]     write <dir>/NNNNN.ppm: the IR image (true view) with the skeletons
 *
 * The JSON is the format of the Windows recorder (kinect-resolve KinectRecorder WriteSkeleton): per frame a list of
 * bodies {"id", "leftHand", "rightHand", "j": 25 x [x, y, z (metres, camera space), px, py (colour pixel, -1 =
 * off-screen), tracking (0 none, 1 inferred, 2 tracked)]}. One frame per depth frame. Timings go to stderr.
 */

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/body.h>
#include <libfreenect2/body_pose.h>
#include <libfreenect2/logger.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace libfreenect2;

namespace
{

const char *JOINT_NAMES[JointType_Count] = {
  "SpineBase", "SpineMid", "Neck", "Head", "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
  "ShoulderRight", "ElbowRight", "WristRight", "HandRight", "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
  "HipRight", "KneeRight", "AnkleRight", "FootRight", "SpineShoulder", "HandTipLeft", "ThumbLeft", "HandTipRight", "ThumbRight"};
const char *HAND_STATES[] = {"Unknown", "NotTracked", "Open", "Closed", "Lasso"};
const int BONES[][2] = {{3, 2}, {2, 20}, {20, 1}, {1, 0}, {20, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 21}, {6, 22}, {20, 8}, {8, 9},
                        {9, 10}, {10, 11}, {11, 23}, {10, 24}, {0, 12}, {12, 13}, {13, 14}, {14, 15}, {0, 16}, {16, 17},
                        {17, 18}, {18, 19}};

std::string num(float v)
{
  char b[32];
  snprintf(b, sizeof b, "%.4f", v);
  std::string s = b;
  while (s.size() > 1 && s[s.size() - 1] == '0')
    s.erase(s.size() - 1);
  if (s[s.size() - 1] == '.')
    s.erase(s.size() - 1);
  return s == "-0" ? "0" : s;
}

void writeJoint(std::ostream &o, const Joint &j, bool unmirror)
{
  float x = j.position.x, px = j.colorPosition.x, py = j.colorPosition.y;
  bool on = j.state != TrackingState_NotTracked && px >= 0 && px < 1920 && py >= 0 && py < 1080;
  if (unmirror)
  {
    x = -x;
    px = 1919 - px;
  }
  if (!on)
    px = py = -1;
  o << '[' << num(x) << ", " << num(j.position.y) << ", " << num(j.position.z) << ", " << num(px) << ", " << num(py) << ", "
    << (int)j.state << ']';
}

void writeList(std::ostream &o, const char *name, const std::vector<Joint> &v, bool unmirror)
{
  o << ", \"" << name << "\": [";
  for (size_t k = 0; k < v.size(); ++k)
  {
    o << (k ? ", " : "");
    writeJoint(o, v[k], unmirror);
  }
  o << ']';
}

struct Image
{
  std::vector<unsigned char> rgb;
  void dot(float x, float y, int r, const unsigned char *c)
  {
    for (int dy = -r; dy <= r; ++dy)
      for (int dx = -r; dx <= r; ++dx)
      {
        int px = (int)std::floor(x + 0.5f) + dx, py = (int)std::floor(y + 0.5f) + dy;
        if (px >= 0 && py >= 0 && px < 512 && py < 424 && dx * dx + dy * dy <= r * r)
          memcpy(&rgb[3 * (py * 512 + px)], c, 3);
      }
  }
  void line(float x0, float y0, float x1, float y1, const unsigned char *c)
  {
    int n = (int)std::max(std::fabs(x1 - x0), std::fabs(y1 - y0)) + 1;
    for (int i = 0; i <= n; ++i)
      dot(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, 1, c);
  }
};

// IR (true view), body index tinted, bones and joints: green tracked, yellow inferred; hand keypoints in cyan.
void overlay(const std::string &path, const Frame *ir, const unsigned char *index, const BodyFrame &bf)
{
  Image im;
  im.rgb.resize(512 * 424 * 3);
  const float *p = (const float *)ir->data;
  for (int y = 0; y < 424; ++y)
    for (int x = 0; x < 512; ++x)
    {
      int i = y * 512 + (511 - x);
      float g = std::min(255.0f, std::max(0.0f, (std::log1p(std::max(p[i], 0.0f)) - 5.0f) * 255 / 5.5f));
      unsigned char *o = &im.rgb[3 * (y * 512 + x)];
      o[0] = o[1] = o[2] = (unsigned char)g;
      if (index[i] != BODY_INDEX_NONE)
        o[0] = (unsigned char)std::min(255.0f, g * 0.7f + 80), o[2] = (unsigned char)(g * 0.7f);
    }
  const unsigned char green[3] = {40, 255, 40}, yellow[3] = {255, 220, 0}, cyan[3] = {0, 200, 255}, red[3] = {255, 40, 40};
  for (int b = 0; b < BODY_COUNT; ++b)
  {
    const Body &body = bf.bodies[b];
    if (!body.isTracked)
      continue;
    const Joint *j = body.joints;
    for (size_t k = 0; k < sizeof(BONES) / sizeof(BONES[0]); ++k)
    {
      const Joint &a = j[BONES[k][0]], &c = j[BONES[k][1]];
      if (a.state == TrackingState_NotTracked || c.state == TrackingState_NotTracked)
        continue;
      bool sure = a.state == TrackingState_Tracked && c.state == TrackingState_Tracked;
      im.line(511 - a.depthPosition.x, a.depthPosition.y, 511 - c.depthPosition.x, c.depthPosition.y, sure ? green : yellow);
    }
    const std::vector<Joint> *hands[2] = {&body.handLeftKeypoints, &body.handRightKeypoints};
    for (int h = 0; h < 2; ++h)
      for (size_t k = 0; k < hands[h]->size(); ++k)
        if ((*hands[h])[k].state != TrackingState_NotTracked)
          im.dot(511 - (*hands[h])[k].depthPosition.x, (*hands[h])[k].depthPosition.y, 1, cyan);
    for (int k = 0; k < JointType_Count; ++k)
      if (j[k].state != TrackingState_NotTracked)
        im.dot(511 - j[k].depthPosition.x, j[k].depthPosition.y, 2, j[k].state == TrackingState_Tracked ? green : yellow);
    // Closed hands red, open green, lasso cyan.
    for (int h = 0; h < 2; ++h)
    {
      HandState s = h ? body.handRightState : body.handLeftState;
      const Joint &hj = j[h ? JointType_HandRight : JointType_HandLeft];
      if (s == HandState_Open || s == HandState_Closed || s == HandState_Lasso)
        im.dot(511 - hj.depthPosition.x, hj.depthPosition.y - 12, 4, s == HandState_Open ? green : s == HandState_Closed ? red : cyan);
    }
  }
  std::ofstream f(path.c_str(), std::ios::binary);
  f << "P6\n512 424\n255\n";
  f.write((const char *)&im.rgb[0], im.rgb.size());
}

struct Tracker: FrameListener
{
  BodyTracker *tracker;
  PoseJointEstimator *estimator;
  Frame *color, *ir;
  Frame bodyIndex;
  std::ostringstream frames;
  size_t count;
  bool unmirror, hands, face, wantColor;
  std::string overlayDir;
  int overlayEvery;
  std::vector<double> total, network, prepare, skeleton;
  std::vector<int> crops;

  Tracker(): tracker(0), estimator(0), color(0), ir(0), bodyIndex(512, 424, 1), count(0), unmirror(false), hands(false),
             face(false), wantColor(false), overlayEvery(10) {}

  virtual bool onNewFrame(Frame::Type type, Frame *f)
  {
    if (type == Frame::Color)
    {
      delete color;
      color = f;
      return true;
    }
    if (type == Frame::Ir)
    {
      delete ir;
      ir = f;
      return true;
    }
    if (!tracker || !ir || (wantColor && !color))
      return false;
    BodyFrame bf;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    tracker->process(f, bf, &bodyIndex, ir, wantColor ? color : 0);
    total.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    PoseJointEstimator::Timing t = estimator->lastTiming();
    if (t.crops)
    {
      network.push_back(t.network), prepare.push_back(t.prepare), skeleton.push_back(t.skeleton);
      crops.push_back(t.crops);
    }

    frames << (count ? ",\n" : "") << "    [";
    int written = 0;
    for (int b = 0; b < BODY_COUNT; ++b)
    {
      const Body &body = bf.bodies[b];
      if (!body.isTracked)
        continue;
      frames << (written++ ? ", " : "") << "{\"id\": " << body.trackingId << ", \"leftHand\": \""
             << HAND_STATES[body.handLeftState] << "\", \"rightHand\": \""
             << HAND_STATES[body.handRightState] << "\", \"j\": [";
      for (int j = 0; j < JointType_Count; ++j)
      {
        frames << (j ? ", " : "");
        writeJoint(frames, body.joints[j], unmirror);
      }
      frames << ']';
      if (hands)
      {
        writeList(frames, "handLeft21", body.handLeftKeypoints, unmirror);
        writeList(frames, "handRight21", body.handRightKeypoints, unmirror);
      }
      if (face)
        writeList(frames, "face68", body.faceKeypoints, unmirror);
      frames << '}';
    }
    frames << ']';
    if (!overlayDir.empty() && count % overlayEvery == 0)
    {
      char name[32];
      snprintf(name, sizeof name, "/%05zu.ppm", count);
      overlay(overlayDir + name, ir, bodyIndex.data, bf);
    }
    ++count;
    return false;
  }
};

void stats(const char *name, std::vector<double> v)
{
  if (v.empty())
    return;
  std::sort(v.begin(), v.end());
  double sum = 0;
  for (size_t i = 0; i < v.size(); ++i)
    sum += v[i];
  fprintf(stderr, "  %-9s mean %6.2f ms, median %6.2f, p95 %6.2f, max %6.2f\n", name, sum / v.size(), v[v.size() / 2],
          v[v.size() * 95 / 100], v.back());
}

} // namespace

int main(int argc, char **argv)
{
  if (argc < 3)
  {
    std::cerr << "Usage: " << argv[0] << " <recording.lf2r> <skeleton.json> [-source ir|color|fused|auto] [-unmirror] [-hands] "
              << "[-face] [-nofilter] [-overlay <dir> [every]]" << std::endl;
    return 1;
  }
  PoseJointEstimator::Config pc;
  Tracker t;
  for (int i = 3; i < argc; ++i)
  {
    std::string a = argv[i];
    if (a == "-source" && i + 1 < argc)
    {
      std::string s = argv[++i];
      pc.source = s == "color" ? PoseJointEstimator::Source_Color : s == "fused" ? PoseJointEstimator::Source_Fused
                : s == "auto" ? PoseJointEstimator::Source_Auto : PoseJointEstimator::Source_Ir;
    }
    else if (a == "-unmirror") t.unmirror = true;
    else if (a == "-hands") t.hands = true;
    else if (a == "-face") t.face = pc.face = true;
    else if (a == "-nofilter") pc.filter = false;
    else if (a == "-overlay" && i + 1 < argc)
    {
      t.overlayDir = argv[++i];
      if (i + 1 < argc && argv[i + 1][0] != '-')
        t.overlayEvery = std::max(1, atoi(argv[++i]));
    }
    else
    {
      std::cerr << "unknown option " << a << std::endl;
      return 1;
    }
  }
  t.wantColor = pc.source != PoseJointEstimator::Source_Ir;

  setGlobalLogger(createConsoleLogger(Logger::Warning));
  PoseJointEstimator estimator(pc);
  std::cerr << "pose network: " << estimator.status() << std::endl;
  if (!estimator.ready())
    return 1;

  Freenect2Replay replay;
  // Not real time: every frame is decoded and tracked, however long it takes.
  Freenect2Device *dev = replay.openRecording(argv[1], 0, false);
  if (!dev)
    return 1;
  dev->setIrAndDepthFrameListener(&t);
  if (t.wantColor)
    dev->setColorFrameListener(&t);
  if (!(t.wantColor ? dev->start() : dev->startStreams(false, true)))
    return 1;
  BodyTracker tracker(dev->getIrCameraParams(), dev->getColorCameraParams());
  tracker.setJointEstimator(&estimator);
  t.estimator = &estimator;
  t.tracker = &tracker;
  // The replay runs on its own thread and ends by itself; wait until no more frames come.
  size_t last = (size_t)-1;
  while (t.count != last || t.count == 0)
  {
    last = t.count;
    for (int i = 0; i < 30 && t.count == last; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  dev->stop();
  dev->close();
  delete dev;

  std::ofstream o(argv[2]);
  o << "{\n  \"fps\": 30, \"width\": 1920, \"height\": 1080,\n"
    << "  \"source\": \"libfreenect2 BodyTracker + RTMW whole-body pose (" << estimator.status() << ")\",\n"
    << "  \"note\": \"j = [x, y, z (meters, camera space), px, py (pixels in color image, -1 = off-screen), tracking (0 none, 1 inferred, 2 tracked)]\",\n"
    << "  \"joints\": [";
  for (int j = 0; j < JointType_Count; ++j)
    o << (j ? ", " : "") << '"' << JOINT_NAMES[j] << '"';
  o << "],\n  \"frames\": [\n" << t.frames.str() << "\n  ]\n}\n";
  if (!o)
  {
    std::cerr << "cannot write " << argv[2] << std::endl;
    return 1;
  }
  fprintf(stderr, "%zu frames\n", t.count);
  stats("tracker", t.total);
  stats("prepare", t.prepare);
  stats("network", t.network);
  stats("skeleton", t.skeleton);
  if (!t.crops.empty())
    fprintf(stderr, "  crops per frame: max %d\n", *std::max_element(t.crops.begin(), t.crops.end()));
  delete t.color;
  delete t.ir;
  return 0;
}
