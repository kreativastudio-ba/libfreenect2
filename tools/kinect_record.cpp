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

/** @file kinect_record.cpp Record a Kinect session to a file, to replay with Freenect2Replay::openRecording() or Protonect -replay.
 * Usage: kinect_record <file> [seconds=10] [depth packets=0] [color packets=0]   (0 = no limit)
 * Packets are stored as they come from the device, nothing is decoded.
 */

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/recording.h>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <thread>

using namespace libfreenect2;

static volatile sig_atomic_t stop_requested = 0;
static void onSignal(int) { stop_requested = 1; }

// DumpPacketPipeline hands the undecoded packets to a listener; nothing is needed from them.
struct Ignore: FrameListener
{
  virtual bool onNewFrame(Frame::Type, Frame *) { return false; }
};

int main(int argc, char **argv)
{
  if (argc < 2)
  {
    std::cerr << "Usage: " << argv[0] << " <file> [seconds=10] [depth packets=0] [color packets=0]   (0 = no limit)" << std::endl;
    return 1;
  }
  double seconds = argc > 2 ? atof(argv[2]) : 10;
  size_t max_depth = argc > 3 ? strtoul(argv[3], NULL, 0) : 0, max_color = argc > 4 ? strtoul(argv[4], NULL, 0) : 0;

  Freenect2 freenect2;
  if (freenect2.enumerateDevices() == 0)
  {
    std::cerr << "no device connected" << std::endl;
    return 1;
  }
  RecordPacketPipeline *recorder = new RecordPacketPipeline(argv[1], new DumpPacketPipeline());
  Freenect2Device *dev = freenect2.openDefaultDevice(recorder);
  if (!dev)
    return 1;
  Ignore ignore;
  dev->setColorFrameListener(&ignore);
  dev->setIrAndDepthFrameListener(&ignore);
  if (!dev->start())
    return 1;
  signal(SIGINT, onSignal);
  signal(SIGTERM, onSignal);

  std::this_thread::sleep_for(std::chrono::seconds(1)); // let the colour camera's auto exposure settle
  bool ok = recorder->startRecording(dev, max_depth, max_color);
  std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now() + std::chrono::milliseconds((long)(seconds * 1000));
  while (ok && !stop_requested && std::chrono::steady_clock::now() < end)
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

  dev->stop();
  dev->close();
  delete dev; // closes the file
  if (ok)
    std::cout << "recorded " << argv[1] << std::endl;
  return ok ? 0 : 1;
}
