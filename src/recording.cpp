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
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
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
static const size_t MAX_QUEUED = 256 * 1024 * 1024;             // packets waiting for the disk, ~3 s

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

/** The file of a RecordPacketPipeline. The colour and depth processing threads queue their packets; a thread of
 * its own writes them, so a disk that stalls for a moment (writeback, a journal commit) does not hold up decoding,
 * which would drop packets from the stream and the recording. Beyond MAX_QUEUED bytes, write() waits for the disk.
 */
class RecordingWriter
{
public:
  FILE *file;
  mutex lock;
  bool recording;
  uint64_t start_us;
  size_t depth_left, color_left;
  std::vector<unsigned char> p0;

  std::mutex qlock; // the queue; taken after lock, never before
  std::condition_variable queued_cv, space_cv;
  std::deque<std::vector<unsigned char> > queue;
  std::vector<std::vector<unsigned char> > spare;
  size_t queued;
  bool quit;
  std::atomic<bool> failed;
  std::thread *disk;

  RecordingWriter(const std::string &path): file(0), recording(false), start_us(0), depth_left(0), color_left(0),
    queued(0), quit(false), failed(false), disk(0)
  {
    if (!path.empty())
      open(path);
  }

  ~RecordingWriter()
  {
    close();
  }

  // Creates the file and writes the file header. Called with the lock held (or from the constructor).
  bool open(const std::string &path)
  {
    file = fopen(path.c_str(), "wb");
    if (file && (!littleEndian() || fwrite(MAGIC, sizeof(MAGIC), 1, file) != 1 || fwrite(&VERSION, 4, 1, file) != 1))
    {
      fclose(file);
      file = 0;
    }
    if (!file)
      LOG_ERROR << "cannot write recording " << path;
    return file != 0;
  }

  // Called with the lock held. Writes what is queued first.
  void close()
  {
    if (disk)
    {
      {
        std::lock_guard<std::mutex> q(qlock);
        quit = true;
      }
      queued_cv.notify_all();
      disk->join();
      delete disk;
      disk = 0;
    }
    if (file)
      fclose(file);
    file = 0;
    recording = false;
  }

  // Writes the INFO chunk and starts recording packets. Called with the lock held.
  bool start(Freenect2Device *device, size_t max_depth_packets, size_t max_color_packets)
  {
    if (!file || recording)
      return false;
    if (p0.size() < sizeof(protocol::P0TablesResponse))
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
    putBytes(info, &p0[0], p0.size());
    uint32_t size = info.size();
    if (fwrite("INFO", 4, 1, file) != 1 || fwrite(&size, 4, 1, file) != 1 || fwrite(&info[0], size, 1, file) != 1 || fflush(file) != 0)
    {
      LOG_ERROR << "recording: cannot write the file";
      return false;
    }
    quit = false;
    failed = false;
    disk = new std::thread(&RecordingWriter::writeQueue, this);

    start_us = microseconds();
    depth_left = max_depth_packets ? max_depth_packets : (size_t)-1;
    color_left = max_color_packets ? max_color_packets : (size_t)-1;
    recording = true;
    LOG_INFO << "recording started";
    return true;
  }

  // Called with the lock held: queues the chunk for writeQueue(). False once a write has failed.
  bool writeChunk(const char *type, const std::vector<unsigned char> &head, const unsigned char *data, size_t length)
  {
    if (failed)
    {
      LOG_ERROR << "recording: write failed, recording stopped";
      recording = false;
      return false;
    }
    uint32_t size = head.size() + length;
    std::unique_lock<std::mutex> q(qlock);
    space_cv.wait(q, [this] { return queued < MAX_QUEUED || failed; });
    std::vector<unsigned char> chunk;
    if (!spare.empty())
    {
      chunk.swap(spare.back());
      spare.pop_back();
    }
    q.unlock(); // copy outside the queue lock
    chunk.resize(8 + size);
    memcpy(&chunk[0], type, 4);
    memcpy(&chunk[4], &size, 4);
    memcpy(&chunk[8], &head[0], head.size());
    if (length)
      memcpy(&chunk[8 + head.size()], data, length);
    q.lock();
    queued += chunk.size();
    queue.push_back(std::vector<unsigned char>());
    queue.back().swap(chunk);
    q.unlock();
    queued_cv.notify_one();
    return true;
  }

  // The disk thread. Flushed per chunk so the file is complete even if the app never frees the pipeline.
  void writeQueue()
  {
    this_thread::set_name("recording");
    std::unique_lock<std::mutex> q(qlock);
    for (;;)
    {
      queued_cv.wait(q, [this] { return !queue.empty() || quit; });
      if (queue.empty())
        break;
      std::vector<unsigned char> chunk;
      chunk.swap(queue.front());
      queue.pop_front();
      q.unlock();
      bool ok = !failed && fwrite(&chunk[0], chunk.size(), 1, file) == 1 && fflush(file) == 0;
      q.lock();
      if (!ok)
        failed = true;
      queued -= chunk.size();
      if (spare.size() < 4)
        spare.push_back(std::vector<unsigned char>()), spare.back().swap(chunk);
      space_cv.notify_all();
    }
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
  return w.start(device, max_depth_packets, max_color_packets);
}

bool RecordPacketPipeline::startRecording(Freenect2Device *device, const std::string &path)
{
  RecordingWriter &w = impl_->writer;
  lock_guard l(w.lock);
  w.close();
  return w.open(path) && w.start(device, 0, 0);
}

void RecordPacketPipeline::stopRecording()
{
  RecordingWriter &w = impl_->writer;
  lock_guard l(w.lock);
  if (w.recording)
    LOG_INFO << "recording stopped";
  w.close();
}

bool RecordPacketPipeline::isRecording() const
{
  RecordingWriter &w = impl_->writer;
  lock_guard l(w.lock);
  return w.recording && !w.failed;
}

PacketPipeline::PacketParser *RecordPacketPipeline::getRgbPacketParser() const { return &impl_->rgb_parser; }
PacketPipeline::PacketParser *RecordPacketPipeline::getIrPacketParser() const { return &impl_->depth_parser; }
RgbPacketProcessor *RecordPacketPipeline::getRgbPacketProcessor() const { return &impl_->rgb; }
DepthPacketProcessor *RecordPacketPipeline::getDepthPacketProcessor() const { return &impl_->depth; }

/** What the file header and the INFO chunk say. */
struct RecordingInfo
{
  std::string serial, firmware, p0;
  Freenect2Device::IrCameraParams ir;
  Freenect2Device::ColorCameraParams color;

  // Reads the file header and the INFO chunk, leaving the file at the first packet.
  bool read(FILE *file, const std::string &path)
  {
    char magic[sizeof(MAGIC)], type[4];
    uint32_t version = 0, size = 0;
    if (!file || fread(magic, sizeof(magic), 1, file) != 1 || memcmp(magic, MAGIC, sizeof(MAGIC)) != 0 || !littleEndian())
    {
      LOG_ERROR << path << " is not a libfreenect2 recording";
      return false;
    }
    if (fread(&version, 4, 1, file) != 1 || version != VERSION)
    {
      LOG_ERROR << path << ": unsupported recording version " << version;
      return false;
    }

    std::vector<unsigned char> info;
    if (fread(type, 4, 1, file) == 1 && memcmp(type, "INFO", 4) == 0 && fread(&size, 4, 1, file) == 1 && size < (1u << 24))
    {
      info.resize(size);
      if (size == 0 || fread(&info[0], size, 1, file) != 1)
        info.clear();
    }
    PayloadReader r(info);
    r.getBytes(serial);
    r.getBytes(firmware);
    r.get(ir);
    r.get(color);
    r.getBytes(p0);
    if (info.empty() || !r.ok || p0.size() < sizeof(protocol::P0TablesResponse))
    {
      LOG_ERROR << path << ": missing or bad INFO chunk";
      return false;
    }
    return true;
  }

  // Loads what the depth decoder needs from the device into the pipeline.
  void setup(const PacketPipeline *pipeline) const
  {
    DepthPacketProcessor *depth = pipeline->getDepthPacketProcessor();
    if (!depth)
      return;
    loadIrCameraTables(depth, ir);
    depth->loadP0TablesFromCommandResponse((unsigned char *)&p0[0], p0.size());
  }
};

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
    RecordingInfo info;
    if (!info.read(file_, path))
      return false;
    data_start_ = ftell(file_);
    serial_ = info.serial;
    firmware_ = info.firmware;
    ir_params_ = info.ir;
    color_params_ = info.color;
    info.setup(pipeline_);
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

class RecordingReaderImpl
{
public:
  struct Entry
  {
    RecordingReader::Packet packet;
    long offset; // of the packet data in the file (long is 64-bit on Linux and macOS)
    size_t length;
  };

  const PacketPipeline *pipeline;
  FILE *file;
  RecordingInfo info;
  std::vector<Entry> index;

  RecordingReaderImpl(const PacketPipeline *pipeline): pipeline(pipeline), file(0) {}
  ~RecordingReaderImpl()
  {
    if (file)
      fclose(file);
    delete pipeline;
  }

  // Reads the chunk headers and the packet headers; skips the data.
  bool open(const std::string &path)
  {
    if (file)
      fclose(file);
    file = fopen(path.c_str(), "rb");
    index.clear();
    if (!info.read(file, path))
      return false;
    info.setup(pipeline);
    char type[4];
    uint32_t size;
    while (fread(type, 4, 1, file) == 1 && fread(&size, 4, 1, file) == 1)
    {
      bool depth = memcmp(type, "DPTH", 4) == 0 && size == DEPTH_HEADER + DEPTH_PACKET_SIZE;
      bool color = memcmp(type, "JPEG", 4) == 0 && size > JPEG_HEADER && size - JPEG_HEADER <= RGB_BUFFER_SIZE;
      size_t head_size = depth ? DEPTH_HEADER : color ? JPEG_HEADER : 0;
      unsigned char head[JPEG_HEADER];
      if (head_size && fread(head, head_size, 1, file) != 1)
        break;
      Entry e = Entry();
      e.offset = ftell(file);
      e.length = size - head_size;
      if (fseek(file, e.length, SEEK_CUR) != 0)
        break;
      if (!depth && !color)
        continue; // unknown chunk types and packets of a wrong size, as in a replay
      RecordingReader::Packet &p = e.packet;
      p.type = depth ? RecordingReader::Depth : RecordingReader::Color;
      memcpy(&p.time, head, 8);
      memcpy(&p.sequence, head + 8, 4);
      memcpy(&p.timestamp, head + 12, 4);
      if (color)
      {
        memcpy(&p.exposure, head + 16, 4);
        memcpy(&p.gain, head + 20, 4);
        memcpy(&p.gamma, head + 24, 4);
      }
      index.push_back(e);
    }
    // fseek() past the end succeeds: drop a last packet that the file does not hold completely.
    fseek(file, 0, SEEK_END);
    long end = ftell(file);
    while (!index.empty() && index.back().offset + (long)index.back().length > end)
      index.pop_back();
    LOG_INFO << path << ": " << index.size() << " packets";
    return true;
  }

  static void setData(DepthPacket &p, unsigned char *data, size_t n) { p.buffer = data; p.buffer_length = n; }
  static void setData(RgbPacket &p, unsigned char *data, size_t n) { p.jpeg_buffer = data; p.jpeg_buffer_length = n; }

  template <class Packet> bool decode(PacketProcessor<Packet> *proc, Packet &packet, size_t buffer_size, const Entry &e)
  {
    if (!proc)
      return false;
    proc->allocateBuffer(packet, buffer_size);
    bool ok = packet.memory && packet.memory->data && packet.memory->capacity >= e.length &&
      fseek(file, e.offset, SEEK_SET) == 0 && fread(packet.memory->data, e.length, 1, file) == 1;
    if (ok)
    {
      setData(packet, packet.memory->data, e.length);
      proc->process(packet);
    }
    if (packet.memory)
      proc->releaseBuffer(packet);
    return ok;
  }
};

RecordingReader::RecordingReader(const PacketPipeline *pipeline):
  impl_(new RecordingReaderImpl(pipeline ? pipeline : createDefaultPacketPipeline()))
{
}

RecordingReader::~RecordingReader()
{
  delete impl_;
}

bool RecordingReader::open(const std::string &path) { return impl_->open(path); }
size_t RecordingReader::size() const { return impl_->index.size(); }
const RecordingReader::Packet &RecordingReader::packet(size_t i) const { return impl_->index[i].packet; }
std::string RecordingReader::getSerialNumber() const { return impl_->info.serial; }
std::string RecordingReader::getFirmwareVersion() const { return impl_->info.firmware; }
Freenect2Device::IrCameraParams RecordingReader::getIrCameraParams() const { return impl_->info.ir; }
Freenect2Device::ColorCameraParams RecordingReader::getColorCameraParams() const { return impl_->info.color; }

void RecordingReader::setColorFrameListener(FrameListener *listener)
{
  if (impl_->pipeline->getRgbPacketProcessor())
    impl_->pipeline->getRgbPacketProcessor()->setFrameListener(listener);
}

void RecordingReader::setIrAndDepthFrameListener(FrameListener *listener)
{
  if (impl_->pipeline->getDepthPacketProcessor())
    impl_->pipeline->getDepthPacketProcessor()->setFrameListener(listener);
}

bool RecordingReader::decode(size_t i)
{
  if (i >= impl_->index.size())
    return false;
  const RecordingReaderImpl::Entry &e = impl_->index[i];
  if (e.packet.type == Depth)
  {
    DepthPacket packet = DepthPacket();
    packet.sequence = e.packet.sequence;
    packet.timestamp = e.packet.timestamp;
    return impl_->decode(impl_->pipeline->getDepthPacketProcessor(), packet, DEPTH_PACKET_SIZE, e);
  }
  RgbPacket packet = RgbPacket();
  packet.sequence = e.packet.sequence;
  packet.timestamp = e.packet.timestamp;
  packet.exposure = e.packet.exposure;
  packet.gain = e.packet.gain;
  packet.gamma = e.packet.gamma;
  return impl_->decode(impl_->pipeline->getRgbPacketProcessor(), packet, RGB_BUFFER_SIZE, e);
}

} /* namespace libfreenect2 */
