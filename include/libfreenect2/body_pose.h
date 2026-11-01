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

/** @file body_pose.h Joint estimator for BodyTracker: a whole-body pose network on the IR (and/or colour) image.
 *
 * PoseJointEstimator runs RTMW (MMPose, Apache-2.0; 133 COCO-WholeBody keypoints: body, feet, face, hands) on one
 * crop per segmented body, batched, lifts the keypoints to 3D with the depth of that body's pixels and turns them
 * into the 25 SDK joints: bone lengths learned per person, kinematic fitting, tracking states, One-Euro filtering,
 * joint orientations and hand states (Open / Closed / Lasso from the finger keypoints). It also fills
 * Body::handLeftKeypoints / handRightKeypoints (21 each) and, if enabled, Body::faceKeypoints (68).
 *
 * The IR image is the default input: the Kinect lights it itself, so it works in the dark, it comes with every depth
 * frame, and every keypoint has the exact depth of its pixel. Colour (mapped into the crop through Registration)
 * can be used instead or fused per keypoint by confidence.
 *
 * ONNX Runtime is not linked: it is loaded with dlopen() when the estimator is created, so libfreenect2 and
 * freenect2_body keep no dependency on it. Paths (the first one set wins):
 * - ONNX Runtime: $LIBFREENECT2_ONNXRUNTIME, Config::onnxruntime, the library CMake downloaded or was given.
 * - Model: $LIBFREENECT2_POSE_MODEL, Config::model, the model CMake downloaded. A file next to it with `-fp16`
 *   before `.onnx` (made at build time if Python has `onnx` and `onnxconverter_common`) is preferred on the GPU.
 * - CUDA libraries (cudart 12, cuBLAS 12, cuDNN 9) are preloaded from $LIBFREENECT2_CUDA_LIBS or Config::cudaLibs
 *   (folders separated by ':'; default /opt/resolve/libs when it exists); otherwise the normal library search path
 *   is used. See doc/body_tracking.md for a setup without DaVinci Resolve.
 * The CUDA execution provider is tried first, then the CPU ($LIBFREENECT2_POSE_EP=cpu forces the CPU).
 */

#ifndef LIBFREENECT2_BODY_POSE_H_
#define LIBFREENECT2_BODY_POSE_H_

#include <libfreenect2/body.h>
#include <string>

namespace libfreenect2
{

class PoseJointEstimatorImpl;

/** Keypoints of the extended layout, COCO-WholeBody order. Body::faceKeypoints uses FACE_KEYPOINT_COUNT of them. */
static const int FACE_KEYPOINT_COUNT = 68;

/** Whole-body pose network joint estimator. @ingroup body */
class LIBFREENECT2_BODY_EXPORT PoseJointEstimator : public BodyJointEstimator
{
public:
  enum Source
  {
    Source_Ir = 0,    ///< IR only (default): works in darkness, same sensor as depth.
    Source_Color = 1, ///< Colour only (needs the colour frame in BodyTracker::process()).
    Source_Fused = 2, ///< Both, merged per keypoint by confidence (twice the network work).
    Source_Auto = 3   ///< Fused while the colour image is bright enough, IR otherwise.
  };

  struct Config
  {
    std::string model;       ///< ONNX model path; empty = default (see the file comment).
    std::string onnxruntime; ///< libonnxruntime.so path; empty = default.
    std::string cudaLibs;    ///< Folder(s, ':'-separated) with libcudart.so.12, libcublas(Lt).so.12, libcudnn.so.9.
    bool cuda;               ///< Try the CUDA execution provider. Default true.
    Source source;           ///< Default Source_Ir.
    bool face;               ///< Fill Body::faceKeypoints. Default false.
    bool filter;             ///< Temporal filtering (One-Euro). Default true.

    Config();
  };

  /** Time spent in the last estimate(), milliseconds. */
  struct Timing
  {
    float prepare;   ///< Tone mapping and crops.
    float network;   ///< ONNX Runtime run (all crops in one batch).
    float skeleton;  ///< Decoding, 3D, fitting, filtering, hand states.
    int crops;       ///< Crops in the batch.
  };

  /** Loads ONNX Runtime and the model. Check ready() / status(); a failed estimator reports no joints. */
  explicit PoseJointEstimator(const Config &config = Config());
  virtual ~PoseJointEstimator();

  bool ready() const;
  /** "CUDA", "CPU (...why not CUDA...)", or the error that keeps it from running. */
  const std::string &status() const;
  Timing lastTiming() const;

  virtual void estimate(const BodyEstimatorInput &input, BodyFrame &frame);

private:
  PoseJointEstimatorImpl *impl_;

  PoseJointEstimator(const PoseJointEstimator &);
  PoseJointEstimator &operator=(const PoseJointEstimator &);
};

} /* namespace libfreenect2 */
#endif /* LIBFREENECT2_BODY_POSE_H_ */
