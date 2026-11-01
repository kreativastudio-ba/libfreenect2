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

/** @file replay_test.cpp Hardware-free tests on a recorded Kinect session.
 *
 *     replay_test check <recording> <reference> [pipeline=cpu] [tolerance=0.01]
 *         Replays through the pipeline, runs registration, and compares statistics of every image with the reference.
 *     replay_test update <recording> <reference> [pipeline=cpu]
 *         Writes the reference.
 *     replay_test roundtrip <recording> <scratch file> [ondemand]
 *         Records the replay with RecordPacketPipeline and checks the copy has the same packets. ondemand: through a
 *         pipeline made without a file, with startRecording(device, path) and stopRecording().
 *     replay_test seek <recording> [pipeline=cpu]
 *         Decodes every packet with RecordingReader in file order, then backwards, and checks each frame is identical.
 *
 * Exit code 77 (skipped) when the pipeline is not built or cannot run here.
 */

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/recording.h>
#include <libfreenect2/registration.h>
#include <libfreenect2/logger.h>
#include <libfreenect2/depth_packet_processor.h> // internal, for good()

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace libfreenect2;

static const int SKIP = 77;

struct Chunk
{
  std::string type;
  std::vector<unsigned char> payload;
};

// Reads the chunks of a recording as documented in recording.h, independently of the library.
static bool readChunks(const char *path, std::vector<Chunk> &chunks)
{
  std::ifstream f(path, std::ios::binary);
  char magic[12];
  if (!f.read(magic, 12) || memcmp(magic, "LF2R\r\n\x1a\n\x01\0\0\0", 12) != 0)
    return false;
  char type[4];
  uint32_t size;
  while (f.read(type, 4) && f.read((char *)&size, 4))
  {
    chunks.push_back(Chunk());
    chunks.back().type.assign(type, 4);
    chunks.back().payload.resize(size);
    if (size && !f.read((char *)&chunks.back().payload[0], size))
      return false;
  }
  return f.eof() && !chunks.empty() && chunks[0].type == "INFO";
}

static size_t count(const std::vector<Chunk> &chunks, const char *type)
{
  size_t n = 0;
  for (size_t i = 0; i < chunks.size(); ++i)
    n += chunks[i].type == type;
  return n;
}

// Copies every frame it gets.
struct Collector: FrameListener
{
  std::mutex m;
  std::map<Frame::Type, std::vector<Frame *> > frames;

  virtual bool onNewFrame(Frame::Type type, Frame *f)
  {
    size_t n = f->format == Frame::Raw ? f->bytes_per_pixel : f->width * f->height * f->bytes_per_pixel;
    Frame *copy = new Frame(f->width, f->height, f->bytes_per_pixel);
    memcpy(copy->data, f->data, n);
    copy->format = f->format;
    copy->timestamp = f->timestamp;
    std::lock_guard<std::mutex> l(m);
    frames[type].push_back(copy);
    return false;
  }

  size_t size(Frame::Type type)
  {
    std::lock_guard<std::mutex> l(m);
    return frames[type].size();
  }

  // Waits until the replay delivered all packets of the recording.
  bool wait(size_t depth, size_t color)
  {
    for (int i = 0; i < 1200; ++i)
    {
      if (size(Frame::Depth) >= depth && size(Frame::Ir) >= depth && size(Frame::Color) >= color)
        return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::cerr << "timeout: got " << size(Frame::Depth) << " depth, " << size(Frame::Color) << " color frames" << std::endl;
    return false;
  }

  ~Collector()
  {
    for (std::map<Frame::Type, std::vector<Frame *> >::iterator it = frames.begin(); it != frames.end(); ++it)
      for (size_t i = 0; i < it->second.size(); ++i)
        delete it->second[i];
  }
};

static PacketPipeline *createPipeline(const std::string &name)
{
  if (name == "cpu") return new CpuPacketPipeline();
#ifdef LIBFREENECT2_WITH_OPENGL_SUPPORT
  // The GL pipeline exits the process when it cannot open a window.
  if (name == "gl" && (getenv("DISPLAY") || getenv("WAYLAND_DISPLAY"))) return new OpenGLPacketPipeline();
#endif
#ifdef LIBFREENECT2_WITH_OPENCL_SUPPORT
  if (name == "cl") return new OpenCLPacketPipeline();
#endif
#ifdef LIBFREENECT2_WITH_CUDA_SUPPORT
  if (name == "cuda") return new CudaPacketPipeline();
#endif
#ifdef LIBFREENECT2_WITH_CUDA_RTC_SUPPORT
  if (name == "cudartc") return new CudaRtcPacketPipeline();
#endif
  return 0;
}

/** Statistics of one image: valid pixel count, mean, and the means of an 8x8 grid of blocks.
 * Valid pixels are finite and positive; colour pixels are the mean of B, G and R.
 */
static std::vector<double> stats(const Frame *f)
{
  const int G = 8;
  std::vector<double> sum(G * G), n(G * G);
  double total = 0, valid = 0;
  for (size_t y = 0; y < f->height; ++y)
    for (size_t x = 0; x < f->width; ++x)
    {
      const unsigned char *p = f->data + (y * f->width + x) * f->bytes_per_pixel;
      float v;
      if (f->bytes_per_pixel == 4 && f->format == Frame::Float)
        memcpy(&v, p, 4);
      else
        v = (p[0] + p[1] + p[2]) / 3.0f;
      if (!(v > 0) || std::isinf(v))
        continue;
      size_t cell = (y * G / f->height) * G + x * G / f->width;
      sum[cell] += v;
      n[cell] += 1;
      total += v;
      valid += 1;
    }
  std::vector<double> s;
  s.push_back(valid);
  s.push_back(valid ? total / valid : 0);
  for (int i = 0; i < G * G; ++i)
    s.push_back(n[i] ? sum[i] / n[i] : 0);
  return s;
}

typedef std::map<std::string, std::vector<double> > Results;

static void add(Results &r, const std::string &name, size_t i, const Frame *f)
{
  std::ostringstream key;
  key << name << i;
  r[key.str()] = stats(f);
}

// Replays the recording through the pipeline and computes statistics of every frame and of registration.
static int run(const char *path, const std::string &pipeline_name, Results &results, std::string &info)
{
  std::vector<Chunk> chunks;
  if (!readChunks(path, chunks))
  {
    std::cerr << "cannot read " << path << std::endl;
    return 1;
  }
  size_t depth_packets = count(chunks, "DPTH"), color_packets = count(chunks, "JPEG");

  PacketPipeline *pipeline = createPipeline(pipeline_name);
  if (!pipeline || !pipeline->getDepthPacketProcessor()->good())
  {
    std::cerr << pipeline_name << " pipeline is not available, skipping" << std::endl;
    delete pipeline;
    return SKIP;
  }
  Freenect2Replay replay;
  Freenect2Device *dev = replay.openRecording(path, pipeline, false);
  if (!dev)
    return 1;
  Collector c;
  dev->setColorFrameListener(&c);
  dev->setIrAndDepthFrameListener(&c);
  if (!dev->start() || !c.wait(depth_packets, color_packets))
    return 1;
  dev->stop();

  std::ostringstream s;
  Freenect2Device::IrCameraParams ir = dev->getIrCameraParams();
  Freenect2Device::ColorCameraParams color = dev->getColorCameraParams();
  s.precision(9);
  s << "info " << dev->getSerialNumber() << " " << dev->getFirmwareVersion() << " " << ir.fx << " " << ir.cx << " " << ir.k1
    << " " << color.fx << " " << color.cx << " " << color.shift_m << " " << depth_packets << " " << color_packets;
  info = s.str();

  std::vector<Frame *> &depth = c.frames[Frame::Depth], &irs = c.frames[Frame::Ir], &rgb = c.frames[Frame::Color];
  if (depth.size() != depth_packets || irs.size() != depth_packets || rgb.size() != color_packets)
  {
    std::cerr << "frame count differs from the packet count" << std::endl;
    return 1;
  }
  for (size_t i = 0; i < depth.size(); ++i)
  {
    add(results, "depth", i, depth[i]);
    add(results, "ir", i, irs[i]);
  }
  for (size_t i = 0; i < rgb.size(); ++i)
    add(results, "color", i, rgb[i]);

  if (!rgb.empty() && !depth.empty())
  {
    Registration reg(ir, color);
    Frame undistorted(512, 424, 4), registered(512, 424, 4), bigdepth(1920, 1082, 4), colordepth(1920, 1080, 4);
    undistorted.format = bigdepth.format = colordepth.format = Frame::Float;
    reg.apply(rgb[0], depth[0], &undistorted, &registered, true, &bigdepth);
    reg.colorDepth(depth[0], &colordepth);
    add(results, "undistorted", 0, &undistorted);
    add(results, "registered", 0, &registered);
    add(results, "bigdepth", 0, &bigdepth);
    add(results, "colordepth", 0, &colordepth);
  }
  dev->close();
  delete dev;
  return 0;
}

static bool within(double a, double b, double rel, double abs)
{
  return std::fabs(a - b) <= rel * std::max(std::fabs(a), std::fabs(b)) + abs;
}

static int check(const char *path, const char *ref_path, const std::string &pipeline, double tolerance)
{
  Results results;
  std::string info;
  int r = run(path, pipeline, results, info);
  if (r != 0)
    return r;

  std::ifstream ref(ref_path);
  std::string line, name;
  if (!std::getline(ref, line) || line != info)
  {
    std::cerr << "device info differs:\n  expected " << line << "\n  got      " << info << std::endl;
    return 1;
  }
  int failures = 0;
  size_t checked = 0;
  while (ref >> name)
  {
    std::vector<double> expected(66);
    for (size_t i = 0; i < expected.size(); ++i)
      ref >> expected[i];
    const std::vector<double> &got = results[name];
    ++checked;
    // Valid pixel count within 0.5%, means within the tolerance (relative) plus one unit (mm or intensity).
    bool ok = got.size() == expected.size() && within(got[0], expected[0], 0.005, 10);
    for (size_t i = 1; ok && i < got.size(); ++i)
      ok = within(got[i], expected[i], tolerance, 1);
    if (!ok)
    {
      ++failures;
      std::cerr << name << " differs: valid " << (got.empty() ? 0 : got[0]) << " vs " << expected[0]
                << ", mean " << (got.empty() ? 0 : got[1]) << " vs " << expected[1] << std::endl;
      for (size_t i = 2; i < got.size(); ++i)
        if (!within(got[i], expected[i], tolerance, 1))
          std::cerr << "  block " << i - 2 << ": " << got[i] << " vs " << expected[i] << std::endl;
    }
  }
  if (checked != results.size())
  {
    std::cerr << "reference has " << checked << " images, replay produced " << results.size() << std::endl;
    return 1;
  }
  std::cout << pipeline << ": " << checked - failures << "/" << checked << " images match the reference" << std::endl;
  return failures ? 1 : 0;
}

static int update(const char *path, const char *ref_path, const std::string &pipeline)
{
  Results results;
  std::string info;
  int r = run(path, pipeline, results, info);
  if (r != 0)
    return r;
  std::ofstream ref(ref_path);
  ref.precision(8);
  ref << info << "\n";
  for (Results::iterator it = results.begin(); it != results.end(); ++it)
  {
    ref << it->first;
    for (size_t i = 0; i < it->second.size(); ++i)
      ref << " " << it->second[i];
    ref << "\n";
  }
  std::cout << "wrote " << results.size() << " images to " << ref_path << std::endl;
  return ref.good() ? 0 : 1;
}

static int roundtrip(const char *path, const char *copy_path, bool on_demand)
{
  std::vector<Chunk> original, copy;
  if (!readChunks(path, original))
    return 1;
  RecordPacketPipeline *recorder = new RecordPacketPipeline(on_demand ? "" : copy_path, new DumpPacketPipeline());
  Freenect2Replay replay;
  Freenect2Device *dev = replay.openRecording(path, recorder, false);
  Collector c;
  if (!dev)
    return 1;
  dev->setColorFrameListener(&c);
  dev->setIrAndDepthFrameListener(&c);
  if (on_demand)
  {
    // the replay device has its parameters before start(); a live one needs start() first
    if (recorder->isRecording() || !recorder->startRecording(dev, copy_path) || !recorder->isRecording())
      return 1;
  }
  else if (!recorder->startRecording(dev))
    return 1;
  if (!dev->start() || !c.wait(count(original, "DPTH"), count(original, "JPEG")))
    return 1;
  if (on_demand)
  {
    recorder->stopRecording(); // closes the copy
    if (recorder->isRecording())
      return 1;
  }
  dev->close();
  delete dev; // closes the copy

  if (!readChunks(copy_path, copy) || copy.size() != original.size())
  {
    std::cerr << "the copy has " << copy.size() << " chunks, the original " << original.size() << std::endl;
    return 1;
  }
  for (size_t i = 0; i < copy.size(); ++i)
  {
    // The first 8 bytes of a packet are the recording time, which differs.
    size_t skip = original[i].type == "INFO" ? 0 : 8;
    if (copy[i].type != original[i].type || copy[i].payload.size() != original[i].payload.size() ||
        memcmp(&copy[i].payload[skip], &original[i].payload[skip], copy[i].payload.size() - skip) != 0)
    {
      std::cerr << "chunk " << i << " (" << original[i].type << ") differs" << std::endl;
      return 1;
    }
  }
  std::cout << "roundtrip: " << copy.size() << " chunks identical" << std::endl;
  return 0;
}

// FNV-1a of a frame's pixels.
static uint64_t hash(const Frame *f)
{
  size_t n = f->format == Frame::Raw ? f->bytes_per_pixel : f->width * f->height * f->bytes_per_pixel;
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i)
    h = (h ^ f->data[i]) * 1099511628211ull;
  return h;
}

// Hashes of the frames of the packet being decoded.
struct Hasher: FrameListener
{
  std::map<Frame::Type, uint64_t> got;
  std::map<Frame::Type, uint32_t> timestamp;
  virtual bool onNewFrame(Frame::Type type, Frame *f)
  {
    got[type] = hash(f);
    timestamp[type] = f->timestamp;
    return false;
  }
};

static int seek(const char *path, const std::string &pipeline_name)
{
  std::vector<Chunk> chunks;
  if (!readChunks(path, chunks))
    return 1;
  PacketPipeline *pipeline = createPipeline(pipeline_name);
  if (!pipeline || !pipeline->getDepthPacketProcessor()->good())
  {
    std::cerr << pipeline_name << " pipeline is not available, skipping" << std::endl;
    delete pipeline;
    return SKIP;
  }
  RecordingReader reader(pipeline);
  Hasher h;
  reader.setColorFrameListener(&h);
  reader.setIrAndDepthFrameListener(&h);
  size_t n = count(chunks, "DPTH") + count(chunks, "JPEG");
  if (!reader.open(path) || reader.size() != n || reader.getSerialNumber().empty())
  {
    std::cerr << "index has " << reader.size() << " packets, the file " << n << std::endl;
    return 1;
  }
  // the index matches the chunks, packet headers included
  for (size_t i = 0, k = 1; i < n; ++i, ++k)
  {
    while (chunks[k].type != "DPTH" && chunks[k].type != "JPEG")
      ++k;
    const RecordingReader::Packet &p = reader.packet(i);
    uint64_t time;
    uint32_t timestamp;
    memcpy(&time, &chunks[k].payload[0], 8);
    memcpy(&timestamp, &chunks[k].payload[12], 4);
    if ((p.type == RecordingReader::Depth) != (chunks[k].type == "DPTH") || p.time != time || p.timestamp != timestamp)
    {
      std::cerr << "packet " << i << " differs from chunk " << k << std::endl;
      return 1;
    }
  }
  std::vector<std::map<Frame::Type, uint64_t> > first(n);
  for (size_t i = 0; i < n; ++i)
  {
    h.got.clear();
    Frame::Type type = reader.packet(i).type == RecordingReader::Depth ? Frame::Depth : Frame::Color;
    if (!reader.decode(i) || !h.got.count(type) || h.timestamp[type] != reader.packet(i).timestamp)
    {
      std::cerr << "packet " << i << " did not decode" << std::endl;
      return 1;
    }
    first[i] = h.got;
  }
  for (size_t i = n; i-- > 0;)
  {
    h.got.clear();
    if (!reader.decode(i) || h.got != first[i])
    {
      std::cerr << "packet " << i << " decodes differently after a seek" << std::endl;
      return 1;
    }
  }
  if (reader.decode(n))
    return 1;
  std::cout << pipeline_name << ": " << n << " packets decode the same in any order" << std::endl;
  return 0;
}

int main(int argc, char **argv)
{
  setGlobalLogger(createConsoleLogger(Logger::Warning));
  std::string mode = argc > 3 ? argv[1] : "";
  if (mode == "check")
    return check(argv[2], argv[3], argc > 4 ? argv[4] : "cpu", argc > 5 ? atof(argv[5]) : 0.01);
  if (mode == "update")
    return update(argv[2], argv[3], argc > 4 ? argv[4] : "cpu");
  if (mode == "roundtrip")
    return roundtrip(argv[2], argv[3], argc > 4 && std::string(argv[4]) == "ondemand");
  if (argc > 2 && std::string(argv[1]) == "seek")
    return seek(argv[2], argc > 3 ? argv[3] : "cpu");
  std::cerr << "Usage: " << argv[0] << " check <recording> <reference> [pipeline=cpu] [tolerance=0.01]\n"
            << "       " << argv[0] << " update <recording> <reference> [pipeline=cpu]\n"
            << "       " << argv[0] << " roundtrip <recording> <scratch file> [ondemand]\n"
            << "       " << argv[0] << " seek <recording> [pipeline=cpu]" << std::endl;
  return 2;
}
