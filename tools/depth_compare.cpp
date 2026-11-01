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

/** @file depth_compare.cpp Capture raw depth packets once, then replay them through a depth pipeline and compare with the CPU one.
 * Usage: depth_compare capture <file> [packets] | depth_compare compare <file> <pipeline> [reference=cpu]
 * with pipelines named as in Protonect (gl, cl, clkde, cuda, cudakde, cudartc, cudartckde, cpu).
 */

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/packet_pipeline.h>
#include <libfreenect2/frame_listener.hpp>
#include <libfreenect2/depth_packet_processor.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace libfreenect2;

typedef std::vector<unsigned char> Bytes;
static const size_t PIXELS = 512 * 424;

struct Capture
{
  Bytes p0;
  std::vector<float> x, z;
  std::vector<short> lut;
  std::vector<Bytes> packets;
};

// Keeps the payload of every frame of one type; returns false so the processor reuses its frame.
struct Collector: FrameListener
{
  Frame::Type type;
  std::mutex m;
  std::vector<Bytes> frames;
  Collector(Frame::Type type): type(type) {}
  virtual bool onNewFrame(Frame::Type t, Frame *f)
  {
    if (t != type)
      return false;
    size_t n = f->format == Frame::Raw ? f->bytes_per_pixel : f->width * f->height * f->bytes_per_pixel;
    std::lock_guard<std::mutex> l(m);
    frames.push_back(Bytes(f->data, f->data + n));
    return false;
  }
};

template <class T> static void put(std::ofstream &o, const T *p, size_t n) { o.write((const char *)p, n * sizeof(T)); }
template <class T> static void get(std::ifstream &i, T *p, size_t n) { i.read((char *)p, n * sizeof(T)); }

static int capture(const char *path, size_t count)
{
  Freenect2 freenect2;
  DumpPacketPipeline *pipeline = new DumpPacketPipeline();
  Freenect2Device *dev = freenect2.openDefaultDevice(pipeline);
  if (!dev)
    return 1;
  Collector raw(Frame::Depth);
  dev->setIrAndDepthFrameListener(&raw);
  if (!dev->startStreams(false, true))
    return 1;
  for (int i = 0; i < 100; ++i)
  {
    {
      std::lock_guard<std::mutex> l(raw.m);
      if (raw.frames.size() >= count)
        break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  dev->stop();

  size_t p0_len, x_len, z_len, lut_len;
  const unsigned char *p0 = pipeline->getDepthP0Tables(&p0_len);
  const float *x = pipeline->getDepthXTable(&x_len);
  const float *z = pipeline->getDepthZTable(&z_len);
  const short *lut = pipeline->getDepthLookupTable(&lut_len);

  std::lock_guard<std::mutex> l(raw.m);
  std::ofstream o(path, std::ios::binary);
  uint64_t n = p0_len;
  put(o, &n, 1); put(o, p0, p0_len); put(o, x, x_len); put(o, z, z_len); put(o, lut, lut_len);
  for (size_t i = 0; i < raw.frames.size() && i < count; ++i)
  {
    n = raw.frames[i].size();
    put(o, &n, 1); put(o, &raw.frames[i][0], n);
  }
  std::cout << "captured " << (raw.frames.size() < count ? raw.frames.size() : count) << " packets to " << path << std::endl;
  dev->close();
  delete dev;
  return 0;
}

static bool load(const char *path, Capture &c)
{
  std::ifstream i(path, std::ios::binary);
  uint64_t n = 0;
  get(i, &n, 1);
  c.p0.resize(n); c.x.resize(PIXELS); c.z.resize(PIXELS); c.lut.resize(DepthPacketProcessor::LUT_SIZE);
  get(i, &c.p0[0], n); get(i, &c.x[0], PIXELS); get(i, &c.z[0], PIXELS); get(i, &c.lut[0], c.lut.size());
  while (get(i, &n, 1), i && n > 0)
  {
    c.packets.push_back(Bytes(n));
    get(i, &c.packets.back()[0], n);
  }
  return i.eof() && !c.packets.empty();
}

static PacketPipeline *createPipeline(const std::string &name)
{
  if (name == "cpu") return new CpuPacketPipeline();
#ifdef LIBFREENECT2_WITH_OPENGL_SUPPORT
  if (name == "gl") return new OpenGLPacketPipeline();
#endif
#ifdef LIBFREENECT2_WITH_OPENCL_SUPPORT
  if (name == "cl") return new OpenCLPacketPipeline();
  if (name == "clkde") return new OpenCLKdePacketPipeline();
#endif
#ifdef LIBFREENECT2_WITH_CUDA_SUPPORT
  if (name == "cuda") return new CudaPacketPipeline();
  if (name == "cudakde") return new CudaKdePacketPipeline();
#endif
#ifdef LIBFREENECT2_WITH_CUDA_RTC_SUPPORT
  if (name == "cudartc") return new CudaRtcPacketPipeline();
  if (name == "cudartckde") return new CudaRtcKdePacketPipeline();
#endif
  return NULL;
}

struct Output { std::vector<Bytes> depth, ir; double ms; };

// Runs every packet through the pipeline's depth processor, as the device would.
static bool replay(const std::string &name, Capture &c, Output &out)
{
  PacketPipeline *pipeline = createPipeline(name);
  DepthPacketProcessor *p = pipeline ? pipeline->getDepthPacketProcessor() : NULL;
  if (!p || !p->good())
  {
    std::cerr << name << ": pipeline unavailable" << std::endl;
    delete pipeline;
    return false;
  }
  struct Both: FrameListener
  {
    Collector depth, ir;
    Both(): depth(Frame::Depth), ir(Frame::Ir) {}
    virtual bool onNewFrame(Frame::Type t, Frame *f) { return t == Frame::Depth ? depth.onNewFrame(t, f) : ir.onNewFrame(t, f); }
  } both;
  p->setFrameListener(&both);
  p->setConfiguration(Freenect2Device::Config());
  p->loadP0TablesFromCommandResponse(&c.p0[0], c.p0.size());
  p->loadXZTables(&c.x[0], &c.z[0]);
  p->loadLookupTable(&c.lut[0]);

  double total = 0;
  for (size_t i = 0; i < c.packets.size(); ++i)
  {
    DepthPacket packet = DepthPacket();
    p->allocateBuffer(packet, c.packets[i].size());
    if (!packet.memory || !packet.memory->data)
      return false;
    memcpy(packet.memory->data, &c.packets[i][0], c.packets[i].size());
    packet.buffer = packet.memory->data;
    packet.buffer_length = c.packets[i].size();
    packet.sequence = (uint32_t)i;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    p->process(packet);
    if (i > 0) // the first frame includes one-time setup
      total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    p->releaseBuffer(packet);
  }
  out.depth = both.depth.frames;
  out.ir = both.ir.frames;
  out.ms = c.packets.size() > 1 ? total / (c.packets.size() - 1) : 0;
  delete pipeline;
  return out.depth.size() == c.packets.size() && out.ir.size() == c.packets.size();
}

static void report(const char *what, const std::vector<Bytes> &ref, const std::vector<Bytes> &test)
{
  double max_diff = 0, sum = 0;
  size_t over = 0, n = 0;
  for (size_t f = 0; f < ref.size(); ++f)
  {
    const float *a = (const float *)&ref[f][0], *b = (const float *)&test[f][0];
    for (size_t i = 0; i < PIXELS; ++i, ++n)
    {
      double d = std::fabs((double)a[i] - b[i]);
      if (!(d == d)) // NaN on one side only counts as a large difference
        d = (a[i] == a[i]) != (b[i] == b[i]) ? 1e9 : 0;
      max_diff = d > max_diff ? d : max_diff;
      sum += d < 1e9 ? d : 0;
      over += d > 1.0;
    }
  }
  printf("%-5s max abs diff %10.3f  mean abs diff %8.4f  pixels > 1: %.4f%%\n", what, max_diff, sum / n, 100.0 * over / n);
}

int main(int argc, char **argv)
{
  std::string mode = argc > 2 ? argv[1] : "";
  if (mode == "capture")
    return capture(argv[2], argc > 3 ? strtoul(argv[3], NULL, 0) : 60);
  if (mode != "compare" || argc < 4)
  {
    std::cerr << "Usage: " << argv[0] << " capture <file> [packets] | compare <file> <pipeline> [reference=cpu]" << std::endl;
    return 1;
  }

  Capture c;
  if (!load(argv[2], c))
  {
    std::cerr << "cannot read " << argv[2] << std::endl;
    return 1;
  }
  Output ref, test;
  const char *ref_name = argc > 4 ? argv[4] : "cpu";
  if (!replay(ref_name, c, ref) || !replay(argv[3], c, test))
    return 1;
  printf("%zu packets, %s vs %s (depth in mm, IR in raw units)\n", c.packets.size(), argv[3], ref_name);
  report("depth", ref.depth, test.depth);
  report("ir", ref.ir, test.ir);
  printf("avg time per frame: %s %.2f ms, %s %.2f ms\n", ref_name, ref.ms, argv[3], test.ms);
  return 0;
}
