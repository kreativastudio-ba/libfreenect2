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

/** @file kinect_mocap.cpp Motion capture: a recording (or the live Kinect) -> BVH and/or rig JSON.
 *
 *     kinect_mocap <session.lf2r | -live | frames/> <out.bvh | out.json> [options]
 *       --names generic|mixamo   BVH bone names (default generic: Hips, LeftUpperArm, ...)
 *       --fingers                write the finger bones to the BVH
 *       --from N --to M          depth frames N..M of the recording (0-based, M inclusive)
 *       --person auto|ID         the person: auto = the one tracked longest (followed across a lost track), or a
 *                                tracking ID
 *       --no-smooth              no smoothing of joints and rotations
 *       --causal                 solve frame by frame with the live (low-latency) filter instead of the whole take
 *       --json <file>            also write the rig JSON
 *       --seconds S              -live: stop after S seconds (else Ctrl-C)
 *       --ir <dir> [every=30]    write <dir>/NNNNN.pgm: the IR image (true view) of every n-th output frame
 *
 * frames/ is a folder of raw frames instead of a recording (synthetic data, other sources): params.txt with
 * "fx fy cx cy" of an undistorted 512x424 depth camera, and NNNNNNN_depth.f32 (millimetres) + NNNNNNN_ir.f32,
 * 512x424 float32 each in the raw (mirrored) orientation, one pair per frame at 30 fps.
 *
 * Output frames are on a 30 fps grid by the device's depth timestamps: frames the recording dropped are interpolated.
 * See doc/mocap.md.
 */

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/body.h>
#include <libfreenect2/body_pose.h>
#include <libfreenect2/body_rig.h>
#include <libfreenect2/config.h>
#include <libfreenect2/frame_listener.hpp>
#include <libfreenect2/logger.h>
#include <libfreenect2/packet_pipeline.h>
#include <libfreenect2/recording.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <dirent.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace libfreenect2;

namespace
{

const double TICKS_PER_FRAME = 8000.0 / 30; // device clock: 0.125 ms per tick

volatile std::sig_atomic_t stopLive = 0;
void onSignal(int) { stopLive = 1; }

// One depth frame's bodies.
struct Tracked
{
  uint32_t timestamp;
  Vector4 floor;
  std::vector<Body> bodies;
};

struct Collector: FrameListener
{
  BodyTracker *tracker;
  Frame *ir;
  Frame bodyIndex;
  std::vector<Tracked> frames;
  bool keep;          // store this frame (false during pre-roll)
  size_t got;         // depth frames seen
  std::string irDir;  // IR dumps
  std::vector<std::pair<uint32_t, std::vector<unsigned char> > > irImages;
  int irEvery;

  Collector(): tracker(0), ir(0), bodyIndex(512, 424, 1), keep(true), got(0), irEvery(30) {}
  ~Collector() { releaseIr(); }
  void releaseIr()
  {
    delete ir;
    ir = 0;
  }

  virtual bool onNewFrame(Frame::Type type, Frame *f)
  {
    if (type == Frame::Ir)
    {
      delete ir;
      ir = f;
      return true;
    }
    if (type != Frame::Depth || !ir || !tracker)
      return false;
    ++got;
    BodyFrame bf;
    tracker->process(f, bf, &bodyIndex, ir);
    if (!keep)
      return false;
    Tracked t;
    t.timestamp = f->timestamp;
    t.floor = bf.floorClipPlane;
    for (int b = 0; b < BODY_COUNT; ++b)
      if (bf.bodies[b].isTracked)
        t.bodies.push_back(bf.bodies[b]);
    frames.push_back(t);
    if (!irDir.empty())
    {
      // Keep a tone-mapped true-view IR image; which ones are written is decided on the output grid.
      std::vector<unsigned char> g(512 * 424);
      const float *p = (const float *)ir->data;
      for (int y = 0; y < 424; ++y)
        for (int x = 0; x < 512; ++x)
          g[y * 512 + x] = (unsigned char)std::min(255.0f, std::max(0.0f, (std::log1p(std::max(p[y * 512 + 511 - x], 0.0f)) - 5.0f) * 255 / 5.5f));
      irImages.push_back(std::make_pair(f->timestamp, g));
    }
    return false;
  }
};

PacketPipeline *gpuPipeline()
{
#ifdef LIBFREENECT2_WITH_CUDA_RTC_SUPPORT
  return new CudaRtcPacketPipeline();
#else
  return new CpuPacketPipeline();
#endif
}

void usage(const char *argv0)
{
  std::cerr << "Usage: " << argv0 << " <session.lf2r | -live | frames/> <out.bvh | out.json> [--names generic|mixamo] [--fingers]\n"
            << "       [--from N] [--to M] [--person auto|ID] [--no-smooth] [--causal] [--json file] [--seconds S]\n"
            << "       [--ir dir [every]]" << std::endl;
}

bool endsWith(const std::string &s, const char *e)
{
  size_t n = strlen(e);
  return s.size() >= n && s.compare(s.size() - n, n, e) == 0;
}

bool isDir(const std::string &p)
{
  struct stat st;
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

float dist(const Body &a, const Body &b)
{
  const CameraSpacePoint &p = a.joints[JointType_SpineBase].position, &q = b.joints[JointType_SpineBase].position;
  return std::sqrt((p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y) + (p.z - q.z) * (p.z - q.z));
}

} // namespace

int main(int argc, char **argv)
{
  if (argc < 3)
  {
    usage(argv[0]);
    return 1;
  }
  std::string input = argv[1], output = argv[2], jsonOut, names = "generic", person = "auto", irDir;
  bool fingers = false, smooth = true, causal = false;
  long from = 0, to = -1;
  double seconds = 0;
  int irEvery = 30;
  for (int i = 3; i < argc; ++i)
  {
    std::string a = argv[i];
    bool more = i + 1 < argc;
    if (a == "--names" && more) names = argv[++i];
    else if (a == "--fingers") fingers = true;
    else if (a == "--from" && more) from = atol(argv[++i]);
    else if (a == "--to" && more) to = atol(argv[++i]);
    else if (a == "--person" && more) person = argv[++i];
    else if (a == "--no-smooth") smooth = false;
    else if (a == "--causal") causal = true;
    else if (a == "--json" && more) jsonOut = argv[++i];
    else if (a == "--seconds" && more) seconds = atof(argv[++i]);
    else if (a == "--ir" && more)
    {
      irDir = argv[++i];
      if (i + 1 < argc && argv[i + 1][0] != '-')
        irEvery = std::max(1, atoi(argv[++i]));
    }
    else
    {
      std::cerr << "unknown option " << a << std::endl;
      usage(argv[0]);
      return 1;
    }
  }
  if (names != "generic" && names != "mixamo")
  {
    std::cerr << "--names: generic or mixamo" << std::endl;
    return 1;
  }
  if (!endsWith(output, ".bvh") && !endsWith(output, ".json"))
  {
    std::cerr << "output must end in .bvh or .json" << std::endl;
    return 1;
  }

  setGlobalLogger(createConsoleLogger(Logger::Warning));
  PoseJointEstimator::Config pc;
  pc.filter = false; // the whole take is smoothed with past and future frames, --causal by the rig's live filter
  PoseJointEstimator estimator(pc);
  std::cerr << "pose network: " << estimator.status() << std::endl;
  if (!estimator.ready())
    return 1;

  Collector col;
  col.irDir = irDir;
  col.irEvery = irEvery;
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  if (input == "-live")
  {
    Freenect2 fn;
    Freenect2Device *dev = fn.openDefaultDevice(gpuPipeline());
    if (!dev)
    {
      std::cerr << "no Kinect" << std::endl;
      return 1;
    }
    dev->setIrAndDepthFrameListener(&col);
    if (!dev->startStreams(false, true))
      return 1;
    BodyTracker tracker(dev->getIrCameraParams(), dev->getColorCameraParams());
    tracker.setJointEstimator(&estimator);
    col.tracker = &tracker;
    std::signal(SIGINT, onSignal);
    std::cerr << "recording, Ctrl-C to stop" << std::endl;
    while (!stopLive && (seconds <= 0 || std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds))
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    dev->stop();
    dev->close();
    col.releaseIr(); // the pipeline's frame memory goes with the device
    delete dev;
    col.tracker = 0;
  }
  else if (isDir(input))
  {
    std::ifstream pf((input + "/params.txt").c_str());
    Freenect2Device::IrCameraParams ip;
    Freenect2Device::ColorCameraParams cp;
    memset(&ip, 0, sizeof(ip));
    memset(&cp, 0, sizeof(cp));
    if (!(pf >> ip.fx >> ip.fy >> ip.cx >> ip.cy))
    {
      std::cerr << input << "/params.txt: expected fx fy cx cy" << std::endl;
      return 1;
    }
    cp.fx = cp.fy = 1081.37f, cp.cx = 959.5f, cp.cy = 539.5f;
    std::vector<std::string> names;
    if (DIR *d = opendir(input.c_str()))
    {
      while (dirent *e = readdir(d))
        if (endsWith(e->d_name, "_depth.f32"))
          names.push_back(std::string(e->d_name, strlen(e->d_name) - 10));
      closedir(d);
    }
    std::sort(names.begin(), names.end());
    if (to < 0 || to >= (long)names.size())
      to = (long)names.size() - 1;
    BodyTracker tracker(ip, cp);
    tracker.setJointEstimator(&estimator);
    col.tracker = &tracker;
    for (long i = std::max(0L, from - 90); i <= to; ++i)
    {
      col.keep = i >= from;
      Frame *ir = new Frame(512, 424, 4), depth(512, 424, 4);
      std::ifstream fd((input + "/" + names[i] + "_depth.f32").c_str(), std::ios::binary);
      std::ifstream fi((input + "/" + names[i] + "_ir.f32").c_str(), std::ios::binary);
      fd.read((char *)depth.data, 512 * 424 * 4);
      fi.read((char *)ir->data, 512 * 424 * 4);
      if (!fd || !fi)
      {
        std::cerr << names[i] << ": cannot read" << std::endl;
        delete ir;
        return 1;
      }
      depth.format = ir->format = Frame::Float;
      depth.timestamp = ir->timestamp = (uint32_t)std::floor(i * TICKS_PER_FRAME + 0.5);
      depth.sequence = ir->sequence = (uint32_t)i;
      col.onNewFrame(Frame::Ir, ir);
      col.onNewFrame(Frame::Depth, &depth);
    }
  }
  else
  {
    RecordingReader reader(gpuPipeline());
    if (!reader.open(input))
    {
      std::cerr << "cannot read " << input << std::endl;
      return 1;
    }
    std::vector<size_t> depth;
    for (size_t i = 0; i < reader.size(); ++i)
      if (reader.packet(i).type == RecordingReader::Depth)
        depth.push_back(i);
    if (to < 0 || to >= (long)depth.size())
      to = (long)depth.size() - 1;
    if (from < 0 || from > to)
    {
      std::cerr << "--from/--to outside the recording's " << depth.size() << " depth frames" << std::endl;
      return 1;
    }
    BodyTracker tracker(reader.getIrCameraParams(), reader.getColorCameraParams());
    tracker.setJointEstimator(&estimator);
    col.tracker = &tracker;
    reader.setIrAndDepthFrameListener(&col);
    // For syncing with audio recorded alongside (Stipple's audio.wav): output frame 0 is this depth packet.
    fprintf(stderr, "frame 0 of the output = depth frame %ld, %.3f s after the recording started\n", from,
            reader.packet(depth[from]).time / 1e6);
    // The tracker learns the background and confirms people over the first frames: start 3 s early.
    long start = std::max(0L, from - 90);
    for (long i = start; i <= to; ++i)
    {
      col.keep = i >= from;
      size_t before = col.got;
      if (!reader.decode(depth[i]) || col.got == before)
        std::cerr << "frame " << i << ": not decoded" << std::endl;
      if ((i - start) % 300 == 0)
        std::cerr << "frame " << i << " / " << to << "\r" << std::flush;
    }
    col.releaseIr(); // the pipeline's frame memory goes with the reader
    std::cerr << std::endl;
  }
  double trackSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (col.frames.empty())
  {
    std::cerr << "no frames" << std::endl;
    return 1;
  }

  for (size_t i = 0; i < col.irImages.size(); ++i)
  {
    size_t k = (size_t)std::floor((col.irImages[i].first - col.frames[0].timestamp) / TICKS_PER_FRAME + 0.5);
    if (k % irEvery)
      continue;
    char name[32];
    snprintf(name, sizeof name, "/%05zu.pgm", k);
    std::ofstream f((irDir + name).c_str(), std::ios::binary);
    f << "P5\n512 424\n255\n";
    f.write((const char *)&col.irImages[i].second[0], 512 * 424);
  }

  // The person: a tracking ID, or the one tracked longest, followed to the nearest body when their track is lost.
  std::map<uint64_t, int> count;
  for (size_t i = 0; i < col.frames.size(); ++i)
    for (size_t b = 0; b < col.frames[i].bodies.size(); ++b)
      ++count[col.frames[i].bodies[b].trackingId];
  uint64_t id = 0;
  if (person == "auto")
  {
    int best = 0;
    for (std::map<uint64_t, int>::const_iterator it = count.begin(); it != count.end(); ++it)
      if (it->second > best)
        best = it->second, id = it->first;
  }
  else
    id = strtoull(person.c_str(), 0, 10);
  if (!count.count(id))
  {
    std::cerr << "nobody tracked in " << col.frames.size() << " frames" << (person == "auto" ? "" : " with that ID") << "; IDs:";
    for (std::map<uint64_t, int>::const_iterator it = count.begin(); it != count.end(); ++it)
      std::cerr << " " << it->first << " (" << it->second << " frames)";
    std::cerr << std::endl;
    return 1;
  }

  // 30 fps grid from the device timestamps.
  uint32_t ts0 = col.frames[0].timestamp;
  size_t n = (size_t)std::floor((col.frames.back().timestamp - ts0) / TICKS_PER_FRAME + 0.5) + 1;
  std::vector<Body> bodies(n);
  std::vector<Vector4> floors(n);
  Vector4 zero = {0, 0, 0, 0};
  std::fill(floors.begin(), floors.end(), zero);
  Body last;
  bool haveLast = false;
  size_t used = 0;
  for (size_t i = 0; i < col.frames.size(); ++i)
  {
    const Tracked &t = col.frames[i];
    size_t k = (size_t)std::floor((t.timestamp - ts0) / TICKS_PER_FRAME + 0.5);
    if (k >= n)
      continue;
    floors[k] = t.floor;
    const Body *pick = 0;
    for (size_t b = 0; b < t.bodies.size(); ++b)
      if (t.bodies[b].trackingId == id)
        pick = &t.bodies[b];
    if (!pick && person == "auto" && haveLast)
    {
      float best = 0.5f;
      for (size_t b = 0; b < t.bodies.size(); ++b)
        if (dist(t.bodies[b], last) < best)
          best = dist(t.bodies[b], last), pick = &t.bodies[b];
      if (pick)
        id = pick->trackingId;
    }
    if (pick)
    {
      bodies[k] = *pick;
      last = *pick;
      haveLast = true;
      ++used;
    }
  }

  RigSolver::Config rc;
  rc.fingers = true;
  rc.smooth = smooth;
  rc.filter = smooth;
  RigSkeleton skeleton;
  std::vector<RigPose> poses;
  if (causal)
  {
    RigSolver solver(rc);
    poses.resize(n);
    Vector4 floor = zero;
    for (size_t i = 0; i < n; ++i)
    {
      if (std::fabs(floors[i].y) > 0.5f)
        floor = floors[i];
      if (!solver.solve(bodies[i], floor, 1.0f / 30, poses[i]) && i > 0)
        poses[i] = poses[i - 1], poses[i].valid = false;
    }
    skeleton = solver.skeleton();
  }
  else
    RigSolver::solveTake(bodies, floors, 30, rc, skeleton, poses);

  RigBvhOptions bo;
  bo.mixamoNames = names == "mixamo";
  bo.fingers = fingers;
  bool ok = endsWith(output, ".bvh") ? writeBvh(output, skeleton, poses, 30, bo) : writeRigJson(output, skeleton, poses, 30);
  if (ok && !jsonOut.empty())
    ok = writeRigJson(jsonOut, skeleton, poses, 30);
  if (!ok)
  {
    std::cerr << "cannot write the output" << std::endl;
    return 1;
  }
  int contacts[2] = {0, 0};
  for (size_t i = 0; i < n; ++i)
    contacts[0] += poses[i].footContact[0], contacts[1] += poses[i].footContact[1];
  fprintf(stderr, "%zu output frames (%zu depth frames, person in %zu), %.1f s tracking; feet planted %d / %d frames; "
          "torso %.3f m, upper arm %.3f m, thigh %.3f m\n", n, col.frames.size(), used, trackSeconds, contacts[0],
          contacts[1], skeleton.offset[RigBone_Neck].y + skeleton.offset[RigBone_UpperChest].y +
          skeleton.offset[RigBone_Chest].y + skeleton.offset[RigBone_Spine].y,
          std::fabs(skeleton.offset[RigBone_LeftLowerArm].x), -skeleton.offset[RigBone_LeftLowerLeg].y);
  return 0;
}
