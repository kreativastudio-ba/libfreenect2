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

/** @file recording.cpp RecordPacketPipeline and the device that replays its files. The format is in recording.h. */

#include <libfreenect2/recording.h>
#include <libfreenect2/async_packet_processor.h>
#include <libfreenect2/depth_packet_processor.h>
#include <libfreenect2/rgb_packet_processor.h>
#include <libfreenect2/depth_packet_stream_parser.h>
#include <libfreenect2/rgb_packet_stream_parser.h>
#include <libfreenect2/protocol/response.h>
#include <libfreenect2/threading.h>
#include <libfreenect2/logging.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace libfreenect2
{

// Defined in libfreenect2.cpp.
PacketPipeline *createDefaultPacketPipeline();
void loadIrCameraTables(DepthPacketProcessor *proc, const Freenect2Device::IrCameraParams &params);

static const char MAGIC[8] = {'L', 'F', '2', 'R', '\r', '\n', '\x1a', '\n'};
static const uint32_t VERSION = 1;
static const size_t DEPTH_HEADER = 16, JPEG_HEADER = 28;
static const size_t DEPTH_PACKET_SIZE = 10 * 512 * 424 * 11 / 8; // as DepthPacketStreamParser
static const size_t RGB_BUFFER_SIZE = 2 * 1024 * 1024;           // as RgbPacketStreamParser

// The INFO chunk stores the parameter structs as they are in memory.
static_assert(sizeof(Freenect2Device::IrCameraParams) == 9 * 4 && sizeof(Freenect2Device::ColorCameraParams) == 26 * 4, "format v1 layout");

static bool littleEndian()
{
  const uint16_t one = 1;
  return *reinterpret_cast<const unsigned char *>(&one) == 1;
}

static uint64_t microseconds()
{
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class T> static void put(std::vector<unsigned char> &v, const T &x)
{
  const unsigned char *p = reinterpret_cast<const unsigned char *>(&x);
  v.insert(v.end(), p, p + sizeof(T));
}

static void putBytes(std::vector<unsigned char> &v, const void *p, size_t n)
{
  put(v, (uint32_t)n);
  v.insert(v.end(), (const unsigned char *)p, (const unsigned char *)p + n);
}

/** Bounds-checked reads from a chunk payload. */
struct PayloadReader
{
  const unsigned char *p, *end;
  bool ok;
  PayloadReader(const std::vector<unsigned char> &v): p(v.empty() ? 0 : &v[0]), end(p + v.size()), ok(true) {}

  template <class T> void get(T &x)
  {
    ok = ok && (size_t)(end - p) >= sizeof(T);
    if (ok) { memcpy(&x, p, sizeof(T)); p += sizeof(T); }
  }
  void getBytes(std::string &s)
  {
    uint32_t n = 0;
    get(n);
    ok = ok && (size_t)(end - p) >= n;
    if (ok) { s.assign((const char *)p, n); p += n; }
  }
};

/** The file of a RecordPacketPipeline, written from the colour and depth processing threads. */
class RecordingWriter
{
public:
  FILE *file;
  mutex lock;
  bool recording;
  uint64_t start_us;
  size_t depth_left, color_left;
  std::vector<unsigned char> p0;

  RecordingWriter(const std::string &path): file(fopen(path.c_str(), "wb")), recording(false), start_us(0), depth_left(0), color_left(0)
  {
    if (file && (!littleEndian() || fwrite(MAGIC, sizeof(MAGIC), 1, file) != 1 || fwrite(&VERSION, 4, 1, file) != 1))
    {
      fclose(file);
      file = 0;
    }
    if (!file)
      LOG_ERROR << "cannot write recording " << path;
  }

  ~RecordingWriter()
  {
    if (file)
      fclose(file);
  }

  // Called with the lock held. Flushed per chunk so the file is complete even if the app never frees the pipeline.
  bool writeChunk(const char *type, const std::vector<unsigned char> &head, const unsigned char *data, size_t length)
  {
    uint32_t size = head.size() + length;
    bool ok = fwrite(type, 4, 1, file) == 1 && fwrite(&size, 4, 1, file) == 1 &&
      fwrite(&head[0], head.size(), 1, file) == 1 && (length == 0 || fwrite(data, length, 1, file) == 1) && fflush(file) == 0;
    if (!ok)
    {
      LOG_ERROR << "recording: write failed, recording stopped";
      recording = false;
    }
    return ok;
  }

  std::vector<unsigned char> packetHead(uint32_t sequence, uint32_t timestamp)
  {
    std::vector<unsigned char> head;
    put(head, microseconds() - start_us);
    put(head, sequence);
    put(head, timestamp);
    return head;
  }

  void write(const DepthPacket &packet)
  {
    lock_guard l(lock);
    if (!recording || depth_left == 0 || packet.buffer_length < DEPTH_PACKET_SIZE)
      return;
    if (writeChunk("DPTH", packetHead(packet.sequence, packet.timestamp), packet.buffer, DEPTH_PACKET_SIZE))
      depth_left--;
  }

  void write(const RgbPacket &packet)
  {
    lock_guard l(lock);
    if (!recording || color_left == 0)
      return;
    std::vector<unsigned char> head = packetHead(packet.sequence, packet.timestamp);
    put(head, packet.exposure);
    put(head, packet.gain);
    put(head, packet.gamma);
    if (writeChunk("JPEG", head, packet.jpeg_buffer, packet.jpeg_buffer_length))
      color_left--;
  }
};

/** Records each depth packet, then hands it to the decoding pipeline's processor. */
class RecordDepthPacketProcessor : public DepthPacketProcessor
{
public:
  RecordingWriter &writer;
  DepthPacketProcessor *next;
  RecordDepthPacketProcessor(RecordingWriter &writer, DepthPacketProcessor *next): writer(writer), next(next) {}

  virtual void setFrameListener(FrameListener *listener) { next->setFrameListener(listener); }
  virtual void setConfiguration(const Config &config) { next->setConfiguration(config); }
  virtual void loadP0TablesFromCommandResponse(unsigned char *buffer, size_t length)
  {
    {
      lock_guard l(writer.lock);
      writer.p0.assign(buffer, buffer + length);
    }
    next->loadP0TablesFromCommandResponse(buffer, length);
  }
  virtual void loadXZTables(const float *xtable, const float *ztable) { next->loadXZTables(xtable, ztable); }
  virtual void loadLookupTable(const short *lut) { next->loadLookupTable(lut); }
  virtual bool ready() { return next->ready(); }
  virtual bool good() { return next->good(); }
  virtual const char *name() { return next->name(); }
  virtual void allocateBuffer(DepthPacket &p, size_t size) { next->allocateBuffer(p, size); }
  virtual void releaseBuffer(DepthPacket &p) { next->releaseBuffer(p); }
  virtual void process(const DepthPacket &packet)
  {
    writer.write(packet);
    next->process(packet);
  }
};

/** Records each colour packet, then hands it to the decoding pipeline's processor. */
class RecordRgbPacketProcessor : public RgbPacketProcessor
{
public:
  RecordingWriter &writer;
  RgbPacketProcessor *next;
  RecordRgbPacketProcessor(RecordingWriter &writer, RgbPacketProcessor *next): writer(writer), next(next) {}

  virtual void setFrameListener(FrameListener *listener) { next->setFrameListener(listener); }
  virtual bool ready() { return next->ready(); }
  virtual bool good() { return next->good(); }
  virtual const char *name() { return next->name(); }
  virtual void allocateBuffer(RgbPacket &p, size_t size) { next->allocateBuffer(p, size); }
  virtual void releaseBuffer(RgbPacket &p) { next->releaseBuffer(p); }
  virtual void process(const RgbPacket &packet)
  {
    writer.write(packet);
    next->process(packet);
  }
};

class RecordPacketPipelineImpl
{
public:
  const PacketPipeline *next;
  RecordingWriter writer;
  RecordRgbPacketProcessor rgb;
  RecordDepthPacketProcessor depth;
  AsyncPacketProcessor<RgbPacket> async_rgb;
  AsyncPacketProcessor<DepthPacket> async_depth;
  RgbPacketStreamParser rgb_parser;
  DepthPacketStreamParser depth_parser;

  RecordPacketPipelineImpl(const std::string &path, const PacketPipeline *next):
    next(next), writer(path),
    rgb(writer, next->getRgbPacketProcessor()), depth(writer, next->getDepthPacketProcessor()),
    async_rgb(&rgb), async_depth(&depth)
  {
    // The decoding pipeline's own parsers stay unused; return the packet buffers they hold to the processors' pools.
    static_cast<RgbPacketStreamParser *>(next->getRgbPacketParser())->setPacketProcessor(0);
    static_cast<DepthPacketStreamParser *>(next->getIrPacketParser())->setPacketProcessor(0);
    rgb_parser.setPacketProcessor(&async_rgb);
    depth_parser.setPacketProcessor(&async_depth);
  }
};

RecordPacketPipeline::RecordPacketPipeline(const std::string &path, const PacketPipeline *pipeline):
  impl_(new RecordPacketPipelineImpl(path, pipeline ? pipeline : createDefaultPacketPipeline()))
{
}

RecordPacketPipeline::~RecordPacketPipeline()
{
  const PacketPipeline *next = impl_->next;
  delete impl_;
  delete next;
}

bool RecordPacketPipeline::startRecording(Freenect2Device *device, size_t max_depth_packets, size_t max_color_packets)
{
  RecordingWriter &w = impl_->writer;
  lock_guard l(w.lock);
  if (!w.file || w.recording)
    return false;
  if (w.p0.size() < sizeof(protocol::P0TablesResponse))
  {
    LOG_ERROR << "startRecording() must be called after the device has started";
    return false;
  }

  std::string serial = device->getSerialNumber(), firmware = device->getFirmwareVersion();
  Freenect2Device::IrCameraParams ir = device->getIrCameraParams();
  Freenect2Device::ColorCameraParams color = device->getColorCameraParams();
  std::vector<unsigned char> info;
  putBytes(info, serial.data(), serial.size());
  putBytes(info, firmware.data(), firmware.size());
  put(info, ir);
  put(info, color);
  putBytes(info, &w.p0[0], w.p0.size());
  if (!w.writeChunk("INFO", info, 0, 0))
    return false;

  w.start_us = microseconds();
  w.depth_left = max_depth_packets ? max_depth_packets : (size_t)-1;
  w.color_left = max_color_packets ? max_color_packets : (size_t)-1;
  w.recording = true;
  LOG_INFO << "recording started";
  return true;
}

PacketPipeline::PacketParser *RecordPacketPipeline::getRgbPacketParser() const { return &impl_->rgb_parser; }
PacketPipeline::PacketParser *RecordPacketPipeline::getIrPacketParser() const { return &impl_->depth_parser; }
RgbPacketProcessor *RecordPacketPipeline::getRgbPacketProcessor() const { return &impl_->rgb; }
DepthPacketProcessor *RecordPacketPipeline::getDepthPacketProcessor() const { return &impl_->depth; }

/** Plays a recording through a pipeline on its own thread. */
class RecordingReplayDevice : public Freenect2Device
{
public:
  RecordingReplayDevice(const PacketPipeline *pipeline, bool realtime):
    pipeline_(pipeline), realtime_(realtime), file_(0), data_start_(0), rgb_(false), depth_(false), running_(false), thread_(0),
    async_rgb_(0), async_depth_(0)
  {
    // In real time colour and depth are decoded in parallel, and packets that come while busy are dropped, as live.
    if (realtime && pipeline->getRgbPacketProcessor() && pipeline->getDepthPacketProcessor())
    {
      async_rgb_ = new AsyncPacketProcessor<RgbPacket>(pipeline->getRgbPacketProcessor());
      async_depth_ = new AsyncPacketProcessor<DepthPacket>(pipeline->getDepthPacketProcessor());
    }
  }

  virtual ~RecordingReplayDevice()
  {
    close();
    if (file_)
      fclose(file_);
    delete async_rgb_;
    delete async_depth_;
    delete pipeline_;
  }

  bool open(const std::string &path)
  {
    file_ = fopen(path.c_str(), "rb");
    char magic[sizeof(MAGIC)], type[4];
    uint32_t version = 0, size = 0;
    if (!file_ || fread(magic, sizeof(magic), 1, file_) != 1 || memcmp(magic, MAGIC, sizeof(MAGIC)) != 0 || !littleEndian())
    {
      LOG_ERROR << path << " is not a libfreenect2 recording";
      return false;
    }
    if (fread(&version, 4, 1, file_) != 1 || version != VERSION)
    {
      LOG_ERROR << path << ": unsupported recording version " << version;
      return false;
    }

    std::vector<unsigned char> info;
    if (fread(type, 4, 1, file_) == 1 && memcmp(type, "INFO", 4) == 0 && fread(&size, 4, 1, file_) == 1 && size < (1u << 24))
    {
      info.resize(size);
      if (size == 0 || fread(&info[0], size, 1, file_) != 1)
        info.clear();
    }
    PayloadReader r(info);
    std::string p0;
    r.getBytes(serial_);
    r.getBytes(firmware_);
    r.get(ir_params_);
    r.get(color_params_);
    r.getBytes(p0);
    if (info.empty() || !r.ok || p0.size() < sizeof(protocol::P0TablesResponse))
    {
      LOG_ERROR << path << ": missing or bad INFO chunk";
      return false;
    }
    data_start_ = ftell(file_);

    setIrCameraParams(ir_params_);
    if (pipeline_->getDepthPacketProcessor())
      pipeline_->getDepthPacketProcessor()->loadP0TablesFromCommandResponse((unsigned char *)&p0[0], p0.size());
    LOG_INFO << "replaying " << path << " (serial " << serial_ << ", firmware " << firmware_ << ")";
    return true;
  }

  virtual std::string getSerialNumber() { return serial_; }
  virtual std::string getFirmwareVersion() { return firmware_; }
  virtual ColorCameraParams getColorCameraParams() { return color_params_; }
  virtual IrCameraParams getIrCameraParams() { return ir_params_; }
  virtual void setColorCameraParams(const ColorCameraParams &params) { color_params_ = params; }
  virtual void setIrCameraParams(const IrCameraParams &params)
  {
    ir_params_ = params;
    if (pipeline_->getDepthPacketProcessor())
      loadIrCameraTables(pipeline_->getDepthPacketProcessor(), params);
  }
  virtual void setConfiguration(const Config &config)
  {
    if (pipeline_->getDepthPacketProcessor())
      pipeline_->getDepthPacketProcessor()->setConfiguration(config);
  }
  virtual void setColorFrameListener(FrameListener *listener)
  {
    if (pipeline_->getRgbPacketProcessor())
      pipeline_->getRgbPacketProcessor()->setFrameListener(listener);
  }
  virtual void setIrAndDepthFrameListener(FrameListener *listener)
  {
    if (pipeline_->getDepthPacketProcessor())
      pipeline_->getDepthPacketProcessor()->setFrameListener(listener);
  }

  // The camera settings and LED are not recorded; they are accepted and ignored.
  virtual void setColorAutoExposure(float) {}
  virtual void setColorSemiAutoExposure(float) {}
  virtual void setColorManualExposure(float, float) {}
  virtual void setColorSetting(ColorSettingCommandType, uint32_t) {}
  virtual void setColorSetting(ColorSettingCommandType, float) {}
  virtual uint32_t getColorSetting(ColorSettingCommandType) { return 0; }
  virtual float getColorSettingFloat(ColorSettingCommandType) { return 0; }
  virtual void setLedStatus(LedSettings) {}

  virtual bool start() { return startStreams(true, true); }

  // Each start plays the recording from the beginning.
  virtual bool startStreams(bool rgb, bool depth)
  {
    if (thread_ || fseek(file_, data_start_, SEEK_SET) != 0)
      return false;
    rgb_ = rgb;
    depth_ = depth;
    running_ = true;
    thread_ = new thread(&RecordingReplayDevice::run, this);
    return true;
  }

  virtual bool stop()
  {
    if (!thread_)
      return false;
    running_ = false;
    thread_->join();
    delete thread_;
    thread_ = 0;
    return true;
  }

  virtual bool close()
  {
    stop();
    setColorFrameListener(0);
    setIrAndDepthFrameListener(0);
    return true;
  }

private:
  const PacketPipeline *pipeline_;
  const bool realtime_;
  FILE *file_;
  long data_start_;
  bool rgb_, depth_;
  std::atomic<bool> running_;
  thread *thread_;
  AsyncPacketProcessor<RgbPacket> *async_rgb_;
  AsyncPacketProcessor<DepthPacket> *async_depth_;
  std::string serial_, firmware_;
  IrCameraParams ir_params_;
  ColorCameraParams color_params_;

  static void run(void *self) { static_cast<RecordingReplayDevice *>(self)->play(); }

  // Waits until a packet recorded at time_us is due, in short steps so stop() stays quick.
  void pace(uint64_t time_us, uint64_t &first_us, uint64_t &start_us)
  {
    if (first_us == (uint64_t)-1)
    {
      first_us = time_us;
      start_us = microseconds();
    }
    uint64_t due = start_us + (time_us - first_us);
    for (uint64_t now = microseconds(); running_ && now < due; now = microseconds())
      std::this_thread::sleep_for(std::chrono::microseconds(due - now < 10000 ? due - now : 10000));
  }

  static void setData(DepthPacket &p, unsigned char *data, size_t n) { p.buffer = data; p.buffer_length = n; }
  static void setData(RgbPacket &p, unsigned char *data, size_t n) { p.jpeg_buffer = data; p.jpeg_buffer_length = n; }

  // Reads the packet data at the file position into a buffer of the processor and processes it. False on a read error.
  template <class Packet> bool feed(PacketProcessor<Packet> *proc, Packet &packet, size_t buffer_size, size_t length)
  {
    if (async_depth_ && !proc->ready())
      return fseek(file_, length, SEEK_CUR) == 0; // busy: dropped, as the stream parsers do
    proc->allocateBuffer(packet, buffer_size);
    if (!packet.memory || !packet.memory->data || packet.memory->capacity < length || fread(packet.memory->data, length, 1, file_) != 1)
    {
      if (packet.memory)
        proc->releaseBuffer(packet);
      return false;
    }
    setData(packet, packet.memory->data, length);
    proc->process(packet);
    if (!async_depth_)
      proc->releaseBuffer(packet); // the asynchronous processors release the buffer after processing
    return true;
  }

  void play()
  {
    this_thread::set_name("replay");
    PacketProcessor<DepthPacket> *depth_proc = !depth_ ? 0 : async_depth_ ? (PacketProcessor<DepthPacket> *)async_depth_ : pipeline_->getDepthPacketProcessor();
    PacketProcessor<RgbPacket> *rgb_proc = !rgb_ ? 0 : async_rgb_ ? (PacketProcessor<RgbPacket> *)async_rgb_ : pipeline_->getRgbPacketProcessor();
    uint64_t first_us = (uint64_t)-1, start_us = 0;
    char type[4];
    uint32_t size;
    bool ok = true;

    while (running_ && fread(type, 4, 1, file_) == 1 && fread(&size, 4, 1, file_) == 1)
    {
      unsigned char head[JPEG_HEADER];
      uint64_t time_us;
      bool is_depth = depth_proc && memcmp(type, "DPTH", 4) == 0 && size == DEPTH_HEADER + DEPTH_PACKET_SIZE;
      bool is_rgb = rgb_proc && memcmp(type, "JPEG", 4) == 0 && size > JPEG_HEADER && size - JPEG_HEADER <= RGB_BUFFER_SIZE;
      if (!is_depth && !is_rgb)
      {
        // Other streams, unknown chunk types, and packets of a wrong size are skipped.
        if (!(ok = fseek(file_, size, SEEK_CUR) == 0))
          break;
        continue;
      }
      if (!(ok = fread(head, is_depth ? DEPTH_HEADER : JPEG_HEADER, 1, file_) == 1))
        break;
      memcpy(&time_us, head, 8);
      if (realtime_)
        pace(time_us, first_us, start_us);

      if (is_depth)
      {
        DepthPacket packet = DepthPacket();
        memcpy(&packet.sequence, head + 8, 4);
        memcpy(&packet.timestamp, head + 12, 4);
        ok = feed(depth_proc, packet, DEPTH_PACKET_SIZE, DEPTH_PACKET_SIZE);
      }
      else
      {
        RgbPacket packet = RgbPacket();
        memcpy(&packet.sequence, head + 8, 4);
        memcpy(&packet.timestamp, head + 12, 4);
        memcpy(&packet.exposure, head + 16, 4);
        memcpy(&packet.gain, head + 20, 4);
        memcpy(&packet.gamma, head + 24, 4);
        ok = feed(rgb_proc, packet, RGB_BUFFER_SIZE, size - JPEG_HEADER);
      }
      if (!ok)
        break;
    }
    if (!ok)
      LOG_WARNING << "recording is truncated";
    LOG_INFO << (running_ ? "replay finished" : "replay stopped");
  }
};

Freenect2Device *Freenect2Replay::openRecording(const std::string &path, const PacketPipeline *pipeline, bool realtime)
{
  RecordingReplayDevice *device = new RecordingReplayDevice(pipeline ? pipeline : createDefaultPacketPipeline(), realtime);
  if (!device->open(path))
  {
    delete device;
    return 0;
  }
  return device;
}

} /* namespace libfreenect2 */
