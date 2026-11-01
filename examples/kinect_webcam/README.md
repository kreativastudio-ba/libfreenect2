# kinect_webcam

Turns the Kinect v2 into a regular Linux webcam. `kinect_webcam` writes one Kinect stream into a
[v4l2loopback](https://github.com/v4l2loopback/v4l2loopback) device as YUYV 4:2:2. Browsers, OBS,
Zoom, ffmpeg and any other V4L2 app can then open that device like a normal camera.

| `-stream` | size      | content                                      |
|-----------|-----------|----------------------------------------------|
| `color`   | 1920x1080 | the colour camera (default)                  |
| `depth`   | 512x424   | grayscale depth, black = 0 mm, white = 4.5 m |
| `ir`      | 512x424   | grayscale infrared                           |

The Kinect delivers mirrored images. `kinect_webcam` flips them so the output looks like a normal
webcam (text reads correctly). Pass `-mirror` to keep the mirror view.

## Build

On Linux it is built by default with the rest of libfreenect2 (`-DBUILD_KINECT_WEBCAM=OFF` turns it
off) and ends up as `bin/kinect_webcam` in the build directory. It only needs the kernel's V4L2
headers, no extra libraries.

## Use

1. Make sure the v4l2loopback module is available (`modinfo v4l2loopback`; some kernels, e.g.
   Nobara's, ship it). Otherwise install it: Debian/Ubuntu and Arch `v4l2loopback-dkms`, Fedora
   `akmod-v4l2loopback` from RPM Fusion. Then create the device:

       sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Kinect v2" exclusive_caps=1

   This creates `/dev/video10`. `exclusive_caps=1` is needed for Chrome/Chromium and WebRTC apps to
   list it as a camera.

2. Start streaming (Ctrl+C to stop):

       ./bin/kinect_webcam                       # colour to /dev/video10
       ./bin/kinect_webcam -stream depth         # depth instead
       ./bin/kinect_webcam -device /dev/video11  # another loopback device

3. Check it: `ffplay /dev/video10`, or pick "Kinect v2" as the camera in OBS (Video Capture
   Device (V4L2)) or in the browser.

`kinect_webcam` refuses to run if the device does not exist or is not a v4l2loopback output. With
`exclusive_caps=1` the device stops being an output while another program is writing to it, so
only one `kinect_webcam` can feed a device at a time. To feed several streams at once, create more
devices (`devices=2 video_nr=10,11`).

To remove the device again: `sudo modprobe -r v4l2loopback`.
