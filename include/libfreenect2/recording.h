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

/** @file recording.h Record a device session to a file; replay it with Freenect2Replay::openRecording().
 *
 * A recording keeps the packets exactly as they come from the device (colour JPEGs, raw depth packets)
 * plus everything needed to decode them, so a replay goes through any pipeline like a live device.
 *
 * File format, version 1. All numbers are little-endian, floats are IEEE 754 binary32.
 *
 *     header:  char magic[8] = "LF2R\r\n\x1a\n";  uint32 version = 1
 *     chunks:  char type[4];  uint32 size;  uint8 payload[size]   (repeated to the end of the file)
 *
 * Chunk types (readers skip unknown types):
 * - `INFO`, always the first chunk:
 *   uint32 n, char serial[n];  uint32 n, char firmware[n];
 *   float ir[9] (Freenect2Device::IrCameraParams in declaration order: fx fy cx cy k1 k2 k3 p1 p2);
 *   float color[26] (Freenect2Device::ColorCameraParams in declaration order: fx fy cx cy shift_d shift_m mx_* my_*);
 *   uint32 n, uint8 p0[n] (the device's P0 tables command response).
 * - `DPTH`, a depth packet: uint64 time (microseconds since recording started); uint32 sequence; uint32 timestamp;
 *   uint8 data[size - 16] (10 sub-images of 512x424 11-bit values, as assembled by the depth stream parser).
 * - `JPEG`, a colour packet: uint64 time; uint32 sequence; uint32 timestamp; float exposure, gain, gamma;
 *   uint8 jpeg[size - 28].
 */

#ifndef LIBFREENECT2_RECORDING_H_
#define LIBFREENECT2_RECORDING_H_

#include <libfreenect2/libfreenect2.hpp>
#include <string>

namespace libfreenect2
{

class RecordPacketPipelineImpl;

/** Pipeline that records the packets it receives to a file and passes them on to another pipeline.
 * @ingroup pipeline
 *
 *     RecordPacketPipeline *rec = new RecordPacketPipeline("session.lf2r", new CpuPacketPipeline());
 *     Freenect2Device *dev = freenect2.openDefaultDevice(rec);
 *     dev->start();
 *     rec->startRecording(dev);  // packets are written from here on
 *     ...
 *     dev->stop(); dev->close(); delete dev;  // closes the file
 */
class LIBFREENECT2_API RecordPacketPipeline : public PacketPipeline
{
public:
  /** @param path File to create.
   * @param pipeline Pipeline that decodes the packets for the frame listeners; it is freed with this one.
   * 0 means the default pipeline. Pass a DumpPacketPipeline to record without decoding.
   */
  RecordPacketPipeline(const std::string &path, const PacketPipeline *pipeline = 0);
  virtual ~RecordPacketPipeline();

  /** Writes the device's serial, firmware, camera parameters and P0 tables, then every following packet.
   * Call once, after device->start() (the device reads its parameters there).
   * @param max_depth_packets Stop recording depth after this many packets, 0 = no limit.
   * @param max_color_packets Stop recording colour after this many packets, 0 = no limit.
   * @return false if the file cannot be written or recording already started.
   */
  bool startRecording(Freenect2Device *device, size_t max_depth_packets = 0, size_t max_color_packets = 0);

  virtual PacketParser *getRgbPacketParser() const;
  virtual PacketParser *getIrPacketParser() const;
  virtual RgbPacketProcessor *getRgbPacketProcessor() const;
  virtual DepthPacketProcessor *getDepthPacketProcessor() const;

private:
  RecordPacketPipelineImpl *impl_;

  RecordPacketPipeline(const RecordPacketPipeline&);
  RecordPacketPipeline& operator=(const RecordPacketPipeline&);
};

} /* namespace libfreenect2 */
#endif /* LIBFREENECT2_RECORDING_H_ */
