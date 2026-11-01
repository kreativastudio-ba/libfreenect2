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
 *      accompanying it with the APACHE20 and GPL2 files, or
 *   2) Delete the Apache 2.0 clause and accompany it with the GPL2 file, or
 *   3) Delete the GPL v2 clause and accompany it with the APACHE20 file
 * In all cases you must keep the copyright notice intact and include a copy
 * of the CONTRIB file.
 *
 * Binary distributions must follow the binary distribution requirements of
 * either License.
 */

/** @file kinect_webcam.cpp Feeds a Kinect v2 stream into a v4l2loopback device, so it can be used as a webcam. */

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/frame_listener_impl.h>

#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <signal.h>

#include <cerrno>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static volatile sig_atomic_t shutdown_requested = 0;

static void request_shutdown(int)
{
  shutdown_requested = 1;
}

static unsigned char clamp8(int v)
{
  return v < 0 ? 0 : (v > 255 ? 255 : v);
}

/**
 * Convert 4-byte-per-pixel RGB (BGRX or RGBX) to YUYV 4:2:2, BT.601 limited range.
 * @param r, b Byte offsets of red and blue inside a pixel.
 * @param flip Flip horizontally.
 */
static void rgb4_to_yuyv(const unsigned char *src, int width, int height, int r, int b, bool flip, unsigned char *dst)
{
  for (int y = 0; y < height; ++y)
  {
    const unsigned char *row = src + (size_t)y * width * 4;
    for (int x = 0; x < width; x += 2, dst += 4)
    {
      const unsigned char *p0 = row + 4 * (flip ? width - 1 - x : x);
      const unsigned char *p1 = row + 4 * (flip ? width - 2 - x : x + 1);
      int r0 = p0[r], g0 = p0[1], b0 = p0[b];
      int r1 = p1[r], g1 = p1[1], b1 = p1[b];
      int ra = (r0 + r1 + 1) / 2, ga = (g0 + g1 + 1) / 2, ba = (b0 + b1 + 1) / 2;
      dst[0] = clamp8(((66 * r0 + 129 * g0 + 25 * b0 + 128) >> 8) + 16);
      dst[1] = clamp8(((-38 * ra - 74 * ga + 112 * ba + 128) >> 8) + 128);
      dst[2] = clamp8(((66 * r1 + 129 * g1 + 25 * b1 + 128) >> 8) + 16);
      dst[3] = clamp8(((112 * ra - 94 * ga - 18 * ba + 128) >> 8) + 128);
    }
  }
}

/** Convert a float frame (depth in mm or IR) to gray YUYV, scaled like Protonect's viewer (0..4500 -> black..white). */
static void float_to_yuyv(const float *src, int width, int height, bool flip, unsigned char *dst)
{
  for (int y = 0; y < height; ++y)
  {
    const float *row = src + (size_t)y * width;
    for (int x = 0; x < width; ++x, dst += 2)
    {
      float v = row[flip ? width - 1 - x : x] / 4500.0f;
      v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
      dst[0] = (unsigned char)(16 + v * 219.0f + 0.5f);
      dst[1] = 128;
    }
  }
}

/** Open @p path as a v4l2loopback output and set it to YUYV @p width x @p height. Returns the fd or -1. */
static int open_loopback(const std::string &path, int width, int height)
{
  int fd = open(path.c_str(), O_RDWR);
  if (fd < 0)
  {
    std::cerr << "Cannot open " << path << ": " << strerror(errno) << std::endl
              << "Load v4l2loopback first, see examples/kinect_webcam/README.md." << std::endl;
    return -1;
  }

  v4l2_capability cap;
  memset(&cap, 0, sizeof(cap));
  if (ioctl(fd, VIDIOC_QUERYCAP, &cap) < 0)
  {
    std::cerr << path << " is not a V4L2 device." << std::endl;
    close(fd);
    return -1;
  }
  unsigned caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
  if (!(caps & V4L2_CAP_VIDEO_OUTPUT) || !(caps & V4L2_CAP_READWRITE))
  {
    std::cerr << path << " (" << cap.card << ", driver " << cap.driver << ") is not a v4l2loopback output device." << std::endl
              << "Pick the v4l2loopback device. With exclusive_caps=1 it is only an output while no other program writes to it." << std::endl;
    close(fd);
    return -1;
  }

  v4l2_format fmt;
  memset(&fmt, 0, sizeof(fmt));
  fmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
  fmt.fmt.pix.width = width;
  fmt.fmt.pix.height = height;
  fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
  fmt.fmt.pix.field = V4L2_FIELD_NONE;
  fmt.fmt.pix.bytesperline = width * 2;
  fmt.fmt.pix.sizeimage = width * height * 2;
  fmt.fmt.pix.colorspace = V4L2_COLORSPACE_SMPTE170M;
  if (ioctl(fd, VIDIOC_S_FMT, &fmt) < 0 || (int)fmt.fmt.pix.width != width || (int)fmt.fmt.pix.height != height
      || fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV)
  {
    std::cerr << path << " does not accept YUYV " << width << "x" << height
              << " (is another program using it, or was it loaded with a smaller max_width/max_height?)" << std::endl;
    close(fd);
    return -1;
  }

  // Advertise the Kinect's 30 fps to readers; not fatal if the driver ignores it.
  v4l2_streamparm parm;
  memset(&parm, 0, sizeof(parm));
  parm.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
  parm.parm.output.timeperframe.numerator = 1;
  parm.parm.output.timeperframe.denominator = 30;
  ioctl(fd, VIDIOC_S_PARM, &parm);

  return fd;
}

static void usage(const char *prog)
{
  std::cerr << "Usage: " << prog << " [-device <path>] [-stream color|depth|ir] [-mirror]" << std::endl
            << "  -device  v4l2loopback device to write to (default /dev/video10)" << std::endl
            << "  -stream  color: 1920x1080; depth, ir: 512x424 grayscale (default color)" << std::endl
            << "  -mirror  flip the image horizontally, like a mirror" << std::endl;
}

int main(int argc, char *argv[])
{
  std::string device = "/dev/video10";
  std::string stream = "color";
  bool mirror = false;

  for (int i = 1; i < argc; ++i)
  {
    const std::string arg(argv[i]);
    if (arg == "-device" && i + 1 < argc)
      device = argv[++i];
    else if (arg == "-stream" && i + 1 < argc)
      stream = argv[++i];
    else if (arg == "-mirror")
      mirror = true;
    else
    {
      usage(argv[0]);
      return arg == "-h" || arg == "-help" || arg == "--help" ? 0 : 1;
    }
  }

  libfreenect2::Frame::Type type;
  if (stream == "color")
    type = libfreenect2::Frame::Color;
  else if (stream == "depth")
    type = libfreenect2::Frame::Depth;
  else if (stream == "ir")
    type = libfreenect2::Frame::Ir;
  else
  {
    usage(argv[0]);
    return 1;
  }
  const bool color = type == libfreenect2::Frame::Color;
  const int width = color ? 1920 : 512, height = color ? 1080 : 424;
  // The Kinect delivers mirrored images; a webcam's output should not be.
  const bool flip = !mirror;

  // Check the output first, so a bad device path fails without touching the Kinect.
  int fd = open_loopback(device, width, height);
  if (fd < 0)
    return 1;

  libfreenect2::Freenect2 freenect2;
  libfreenect2::Freenect2Device *dev = freenect2.enumerateDevices() > 0 ? freenect2.openDefaultDevice() : 0;
  if (!dev)
  {
    std::cerr << "No Kinect v2 found or it could not be opened." << std::endl;
    close(fd);
    return 1;
  }

  libfreenect2::SyncMultiFrameListener listener(type);
  dev->setColorFrameListener(&listener);
  dev->setIrAndDepthFrameListener(&listener);

  signal(SIGINT, request_shutdown);
  signal(SIGTERM, request_shutdown);

  int ret = 1;
  if (dev->startStreams(color, !color))
  {
    std::cout << "Streaming " << stream << " " << width << "x" << height << " YUYV to " << device << ", Ctrl+C to stop." << std::endl;
    std::vector<unsigned char> yuyv((size_t)width * height * 2);
    libfreenect2::FrameMap frames;
    ret = 0;
    while (!shutdown_requested)
    {
      if (!listener.waitForNewFrame(frames, 10 * 1000))
      {
        std::cerr << "Timed out waiting for a frame." << std::endl;
        ret = 1;
        break;
      }
      const libfreenect2::Frame *f = frames[type];
      if (color)
      {
        bool bgr = f->format == libfreenect2::Frame::BGRX;
        rgb4_to_yuyv(f->data, width, height, bgr ? 2 : 0, bgr ? 0 : 2, flip, &yuyv[0]);
      }
      else
        float_to_yuyv(reinterpret_cast<const float *>(f->data), width, height, flip, &yuyv[0]);
      listener.release(frames);

      if (write(fd, &yuyv[0], yuyv.size()) != (ssize_t)yuyv.size() && !shutdown_requested)
      {
        std::cerr << "Writing to " << device << " failed: " << strerror(errno) << std::endl;
        ret = 1;
        break;
      }
    }
    dev->stop();
  }
  dev->close();
  close(fd);
  return ret;
}
