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

/** @file pose_estimator.cpp PoseJointEstimator: crops, ONNX Runtime (dlopen'ed), keypoint decoding and 3D lifting.
 * The skeleton logic is in pose_skeleton.cpp. */

#include <libfreenect2/body_pose.h>
#include <libfreenect2/registration.h>

#include "pose_skeleton.h"
#include "onnxruntime_c_api.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>

namespace libfreenect2
{

using namespace pose;

namespace
{

const int W = 512, H = 424;
// ImageNet normalisation of the MMPose models, RGB.
const float MEAN[3] = {123.675f, 116.28f, 103.53f};
const float STDDEV[3] = {58.395f, 57.12f, 57.375f};

std::string firstExisting(const std::string &candidates)
{
  size_t start = 0;
  while (start <= candidates.size())
  {
    size_t end = candidates.find('|', start);
    std::string p = candidates.substr(start, end == std::string::npos ? std::string::npos : end - start);
    if (!p.empty() && access(p.c_str(), R_OK) == 0)
      return p;
    if (end == std::string::npos)
      break;
    start = end + 1;
  }
  return std::string();
}

std::string pick(const char *env, const std::string &config, const char *defaults)
{
  const char *e = std::getenv(env);
  if (e && *e)
    return e;
  if (!config.empty())
    return config;
  return firstExisting(defaults);
}

double msSince(std::chrono::steady_clock::time_point t0)
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

/** ONNX Runtime through its C API, loaded at runtime. Inputs [N,3,H,W] float, outputs simcc_x/simcc_y.
 * On the GPU there is one session per batch size (1, 2, 4, 6, 12) and batches are padded up to the next one: the CUDA
 * provider plans its convolutions again whenever the input shape changes, which costs half a second, so each session
 * must only ever see one shape. */
class Network
{
public:
  const OrtApi *api;
  OrtEnv *env;
  std::vector<OrtSession *> sessions;
  std::vector<int> batches; // batch size of each session; 0 = any (CPU)
  OrtMemoryInfo *mem;
  int inW, inH; // network input size
  std::string status;

  Network(): api(0), env(0), mem(0), inW(0), inH(0) {}

  ~Network()
  {
    // The library itself stays loaded: unloading ONNX Runtime with CUDA state alive is not safe.
    if (!api)
      return;
    for (size_t i = 0; i < sessions.size(); ++i)
      api->ReleaseSession(sessions[i]);
    if (mem) api->ReleaseMemoryInfo(mem);
    if (env) api->ReleaseEnv(env);
  }

  void check(OrtStatus *s)
  {
    if (!s)
      return;
    std::string m = api->GetErrorMessage(s);
    api->ReleaseStatus(s);
    throw std::runtime_error(m);
  }

  OrtSession *makeSession(const std::string &model, bool cuda)
  {
    OrtSessionOptions *opt = 0;
    check(api->CreateSessionOptions(&opt));
    struct Free { const OrtApi *a; OrtSessionOptions *o; ~Free() { a->ReleaseSessionOptions(o); } } freeOpt = {api, opt};
    // On the GPU the CPU threads only feed it; on the CPU use half the cores. No spinning either way.
    unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    check(api->SetIntraOpNumThreads(opt, cuda ? 1 : (int)std::min(8u, std::max(1u, cores / 2))));
    check(api->SetInterOpNumThreads(opt, 1));
    check(api->AddSessionConfigEntry(opt, "session.intra_op.allow_spinning", "0"));
    check(api->SetSessionGraphOptimizationLevel(opt, ORT_ENABLE_ALL));
    if (cuda)
    {
      OrtCUDAProviderOptionsV2 *c = 0;
      check(api->CreateCUDAProviderOptions(&c));
      // NHWC convolutions with TF32/FP16 tensor cores: about twice as fast as the defaults on an RTX 3060. cuDNN's
      // heuristic chooses algorithms (exhaustive search gains nothing here and makes the first frame slow).
      const char *k[] = {"device_id", "cudnn_conv_algo_search", "use_tf32", "prefer_nhwc", "arena_extend_strategy", "gpu_mem_limit"};
      const char *v[] = {"0", "HEURISTIC", "1", "1", "kSameAsRequested", "2147483648"};
      OrtStatus *s = api->UpdateCUDAProviderOptions(c, k, v, 6);
      if (!s)
        s = api->SessionOptionsAppendExecutionProvider_CUDA_V2(opt, c);
      api->ReleaseCUDAProviderOptions(c);
      check(s);
    }
    OrtSession *out = 0;
    check(api->CreateSession(env, model.c_str(), opt, &out));
    return out;
  }

  /** Batch size actually run for n crops; the input must have room for that many (padding is zeroed). */
  int padded(int n) const
  {
    for (size_t i = 0; i < batches.size(); ++i)
      if (batches[i] == 0 || batches[i] >= n)
        return batches[i] ? batches[i] : n;
    return n;
  }

  void run(float *input, int n, std::vector<float> &sx, std::vector<float> &sy, int &kx, int &ky)
  {
    size_t s = 0;
    while (s + 1 < sessions.size() && batches[s] && batches[s] < n)
      ++s;
    OrtSession *session = sessions[s];
    int b = padded(n);
    std::fill(input + (size_t)n * 3 * inH * inW, input + (size_t)b * 3 * inH * inW, 0.0f);
    n = b;
    int64_t shape[] = {n, 3, inH, inW};
    OrtValue *in = 0;
    check(api->CreateTensorWithDataAsOrtValue(mem, (void *)input, sizeof(float) * n * 3 * inH * inW, shape, 4,
                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in));
    const char *inName[] = {"input"};
    const char *outName[] = {"simcc_x", "simcc_y"};
    OrtValue *out[2] = {0, 0};
    OrtStatus *st = api->Run(session, 0, inName, &in, 1, outName, 2, out);
    api->ReleaseValue(in);
    check(st);
    for (int i = 0; i < 2 && !st; ++i)
    {
      OrtTensorTypeAndShapeInfo *info = 0;
      st = api->GetTensorTypeAndShape(out[i], &info);
      int64_t dims[3] = {0, 0, 0};
      if (!st) st = api->GetDimensions(info, dims, 3);
      if (info) api->ReleaseTensorTypeAndShapeInfo(info);
      float *p = 0;
      if (!st) st = api->GetTensorMutableData(out[i], (void **)&p);
      if (!st)
      {
        (i ? ky : kx) = (int)dims[2];
        (i ? sy : sx).assign(p, p + dims[0] * dims[1] * dims[2]);
        if (dims[1] != KP_COUNT)
          st = api->CreateStatus(ORT_FAIL, "the model does not have 133 keypoints");
      }
    }
    api->ReleaseValue(out[0]);
    api->ReleaseValue(out[1]);
    check(st);
  }

  void load(const PoseJointEstimator::Config &config, int maxCrops)
  {
    std::string ort = pick("LIBFREENECT2_ONNXRUNTIME", config.onnxruntime, BODY_POSE_DEFAULT_ORT);
    std::string model = pick("LIBFREENECT2_POSE_MODEL", config.model, BODY_POSE_DEFAULT_MODEL);
    std::string cudaLibs = pick("LIBFREENECT2_CUDA_LIBS", config.cudaLibs, "/opt/resolve/libs");
    if (ort.empty())
      throw std::runtime_error("ONNX Runtime not found (set LIBFREENECT2_ONNXRUNTIME to libonnxruntime.so)");
    if (model.empty())
      throw std::runtime_error("pose model not found (set LIBFREENECT2_POSE_MODEL)");
    const char *ep = std::getenv("LIBFREENECT2_POSE_EP");
    bool cuda = config.cuda && !(ep && std::string(ep) == "cpu");
    // The CUDA provider needs cudart, cuBLAS and cuDNN. Loaded here by absolute path, they satisfy the provider's
    // dependencies by soname without LD_LIBRARY_PATH (cuDNN finds its sub-libraries next to itself).
    // cudaLibs may list several folders separated by ':' (pip's nvidia-* packages have one each).
    if (cuda && !cudaLibs.empty())
    {
      const char *libs[] = {"libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"};
      for (int i = 0; i < 4; ++i)
        for (size_t start = 0; start <= cudaLibs.size();)
        {
          size_t end = std::min(cudaLibs.find(':', start), cudaLibs.size());
          if (dlopen((cudaLibs.substr(start, end - start) + "/" + libs[i]).c_str(), RTLD_NOW | RTLD_GLOBAL))
            break;
          start = end + 1;
        }
    }
    void *lib = dlopen(ort.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib)
      throw std::runtime_error(std::string("cannot load ONNX Runtime: ") + dlerror());
    typedef const OrtApiBase *(*GetApiBase)();
    GetApiBase base = (GetApiBase)dlsym(lib, "OrtGetApiBase");
    if (!base || !base() || !(api = base()->GetApi(ORT_API_VERSION)))
      throw std::runtime_error("ONNX Runtime too old: need API version " + std::to_string(ORT_API_VERSION));
    check(api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "freenect2_body", &env));
    check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem));
    std::string why = "disabled";
    if (cuda)
    {
      // The half-precision model (made at build time) is twice as fast on tensor cores.
      std::string fp16 = model;
      size_t dot = fp16.rfind(".onnx");
      if (dot != std::string::npos)
        fp16.insert(dot, "-fp16");
      try
      {
        const int sizes[] = {1, 2, 4, 6, 12};
        for (int i = 0; i < 5 && (i == 0 || sizes[i - 1] < maxCrops); ++i)
        {
          sessions.push_back(makeSession(access(fp16.c_str(), R_OK) == 0 ? fp16 : model, true));
          batches.push_back(sizes[i]);
        }
        readInputSize();
        // A first run plans each session's convolutions, and only a run shows that CUDA really works (cuDNN is
        // loaded then).
        std::vector<float> zero((size_t)3 * inW * inH * batches.back(), 0), sx, sy;
        int kx, ky;
        for (size_t i = 0; i < batches.size(); ++i)
          run(&zero[0], batches[i], sx, sy, kx, ky);
        status = std::string("CUDA") + (access(fp16.c_str(), R_OK) == 0 ? " FP16" : "");
        return;
      }
      catch (const std::exception &e)
      {
        for (size_t i = 0; i < sessions.size(); ++i)
          api->ReleaseSession(sessions[i]);
        sessions.clear(), batches.clear();
        why = e.what();
      }
    }
    sessions.push_back(makeSession(model, false));
    batches.push_back(0);
    readInputSize();
    status = "CPU (CUDA: " + why + ")";
  }

  void readInputSize()
  {
    OrtTypeInfo *ti = 0;
    check(api->SessionGetInputTypeInfo(sessions[0], 0, &ti));
    const OrtTensorTypeAndShapeInfo *info = 0;
    int64_t dims[4] = {0, 0, 0, 0};
    size_t n = 0;
    OrtStatus *s = api->CastTypeInfoToTensorInfo(ti, &info);
    if (!s) s = api->GetDimensionsCount(info, &n);
    if (!s && n == 4) s = api->GetDimensions(info, dims, 4);
    api->ReleaseTypeInfo(ti);
    check(s);
    if (n != 4 || dims[1] != 3 || dims[2] < 32 || dims[3] < 32)
      throw std::runtime_error("unexpected model input (want N x 3 x H x W)");
    inH = (int)dims[2];
    inW = (int)dims[3];
  }
};

// Crop geometry: network pixel (i, j) samples the true (un-mirrored) view at (ox + (i + 0.5) s - 0.5, oy + ...).
// Models trained on photos need the true view so that left and right are anatomically right.
struct Crop
{
  int slot;
  bool color;
  float ox, oy, s;
  float a[6]; // colour crops: depth pixel (raw, mirrored) -> colour pixel, affine
  float lo, hi; // IR tone mapping, log domain
};

void cropFromBox(Crop &c, float x0, float y0, float x1, float y1, int inW, int inH)
{
  // As MMPose: 1.25 times the box, widened or heightened to the network's aspect ratio.
  float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f, w = (x1 - x0 + 1) * 1.25f, h = (y1 - y0 + 1) * 1.25f;
  if (w * inH > h * inW)
    h = w * inH / inW;
  else
    w = h * inW / inH;
  c.s = w / inW;
  c.ox = cx - w * 0.5f;
  c.oy = cy - h * 0.5f;
}

// SimCC decoding: the best bin with a parabola through its neighbours; confidence = the smaller of the two peaks.
float peak(const float *v, int n, float &val)
{
  int best = (int)(std::max_element(v, v + n) - v);
  val = v[best];
  float off = 0;
  if (best > 0 && best < n - 1)
  {
    float l = v[best - 1], r = v[best + 1], d = l - 2 * v[best] + r;
    if (d < 0)
      off = std::max(-0.5f, std::min(0.5f, 0.5f * (l - r) / d));
  }
  return best + off;
}

} // namespace

class PoseJointEstimatorImpl
{
public:
  PoseJointEstimator::Config config;
  Network net;
  bool ready;
  PoseJointEstimator::Timing timing;
  std::map<uint64_t, Skeleton> people;
  std::map<uint64_t, std::vector<float> > lastBox; // previous keypoint extent per person, raw depth pixels
  uint32_t lastTimestamp;
  std::vector<float> input, sx, sy, logLut;
  std::vector<Crop> crops;

  PoseJointEstimatorImpl(const PoseJointEstimator::Config &c): config(c), ready(false), lastTimestamp(0), logLut(65537)
  {
    for (size_t i = 0; i < logLut.size(); ++i)
      logLut[i] = std::log1p((float)i);
    memset(&timing, 0, sizeof(timing));
    try
    {
      net.load(c, c.source == PoseJointEstimator::Source_Ir || c.source == PoseJointEstimator::Source_Color ? BODY_COUNT : 2 * BODY_COUNT);
      ready = true;
    }
    catch (const std::exception &e)
    {
      net.status = e.what();
    }
  }

  float logOf(float v) const { return logLut[(int)std::min(std::max(v, 0.0f), 65536.0f)]; } // IR is 0..65535
  void prepareIr(Crop &c, float *dst, const float *ir, const unsigned char *index, const Body &b) const;
  bool prepareColor(Crop &c, float *dst, const BodyEstimatorInput &in, const Body &b) const;
  void decode(const Crop &c, int n, int kx, int ky, Keypoint *kp);
  void refineColor(const Crop &c, const BodyEstimatorInput &in, Keypoint *kp);
  void lift(const BodyEstimatorInput &in, int slot, Keypoint *kp);
  void estimate(const BodyEstimatorInput &in, BodyFrame &frame);
};

void PoseJointEstimatorImpl::prepareIr(Crop &c, float *dst, const float *ir, const unsigned char *index, const Body &b) const
{
  // Tone mapping: log amplitude, stretched between robust percentiles of this person's pixels, so near and far people
  // (IR falls off with distance squared) both look like an evenly lit grayscale photo.
  std::vector<float> v;
  v.reserve(8192);
  int step = (b.boxRight - b.boxLeft + 1) * (b.boxBottom - b.boxTop + 1) > 40000 ? 3 : 2;
  for (int y = b.boxTop; y <= b.boxBottom; y += step)
    for (int x = b.boxLeft; x <= b.boxRight; x += step)
      if (index[y * W + x] == c.slot)
        v.push_back(logOf(ir[y * W + x]));
  if (v.size() < 16)
    c.lo = 0, c.hi = std::log1p(65535.0f);
  else
  {
    std::nth_element(v.begin(), v.begin() + v.size() / 100, v.end());
    c.lo = v[v.size() / 100];
    std::nth_element(v.begin() + v.size() / 100, v.begin() + v.size() * 995 / 1000, v.end());
    c.hi = std::max(v[v.size() * 995 / 1000], c.lo + 0.5f);
  }
  int plane = net.inW * net.inH;
  float scale = 255 / (c.hi - c.lo);
  std::vector<float> row(net.inW); // one row of grey values
  for (int j = 0; j < net.inH; ++j)
  {
    float y = c.oy + (j + 0.5f) * c.s - 0.5f;
    bool rowIn = y >= 0 && y <= H - 1;
    int y0 = rowIn ? std::min((int)y, H - 2) : 0;
    float ty = y - y0;
    const float *r0 = ir + y0 * W, *r1 = r0 + W;
    for (int i = 0; i < net.inW; ++i)
    {
      float x = W - 1 - (c.ox + (i + 0.5f) * c.s - 0.5f), g = 0;
      if (rowIn && x >= 0 && x <= W - 1)
      {
        int x0 = std::min((int)x, W - 2);
        float tx = x - x0;
        float a = r0[x0] + (r0[x0 + 1] - r0[x0]) * tx, b2 = r1[x0] + (r1[x0 + 1] - r1[x0]) * tx;
        g = std::min(255.0f, std::max(0.0f, (logOf(a + (b2 - a) * ty) - c.lo) * scale));
      }
      row[i] = g;
    }
    for (int ch = 0; ch < 3; ++ch)
    {
      float *o = dst + ch * plane + j * net.inW, m = MEAN[ch], k = 1 / STDDEV[ch];
      for (int i = 0; i < net.inW; ++i)
        o[i] = (row[i] - m) * k;
    }
  }
}

// Colour pixel of a depth pixel of the point cloud.
static bool colorOf(const BodyEstimatorInput &in, int x, int y, float &cx, float &cy)
{
  const float *p = in.points + 3 * (y * W + x);
  if (!(p[2] > 0))
    return false;
  CameraSpacePoint q = {p[0], p[1], p[2]};
  ColorSpacePoint c = in.tracker->cameraToColor(q);
  cx = c.x, cy = c.y;
  return c.x >= 0;
}

bool PoseJointEstimatorImpl::prepareColor(Crop &c, float *dst, const BodyEstimatorInput &in, const Body &b) const
{
  // Fit depth pixel -> colour pixel for this person (an affine map is exact for a plane; people are close to one).
  double ata[3][3] = {{0}}, atx[3] = {0}, aty[3] = {0};
  int n = 0;
  double lum = 0;
  const unsigned char *rgb = in.color->data;
  int step = std::max(1, (int)std::sqrt((double)(b.boxRight - b.boxLeft + 1) * (b.boxBottom - b.boxTop + 1) / 400.0));
  for (int y = b.boxTop; y <= b.boxBottom; y += step)
    for (int x = b.boxLeft; x <= b.boxRight; x += step)
    {
      if (in.bodyIndex[y * W + x] != c.slot)
        continue;
      float cx, cy;
      if (!colorOf(in, x, y, cx, cy) || cx < 0 || cy < 0 || cx > 1919 || cy > 1079)
        continue;
      double r[3] = {(double)x, (double)y, 1};
      for (int i = 0; i < 3; ++i)
      {
        for (int k = 0; k < 3; ++k)
          ata[i][k] += r[i] * r[k];
        atx[i] += r[i] * cx;
        aty[i] += r[i] * cy;
      }
      const unsigned char *px = rgb + 4 * ((int)cy * 1920 + (int)cx);
      lum += 0.114 * px[0] + 0.587 * px[1] + 0.299 * px[2];
      ++n;
    }
  if (n < 20)
    return false;
  // Solve the 3x3 normal equations (Cramer).
  double det = ata[0][0] * (ata[1][1] * ata[2][2] - ata[1][2] * ata[2][1]) - ata[0][1] * (ata[1][0] * ata[2][2] - ata[1][2] * ata[2][0]) +
               ata[0][2] * (ata[1][0] * ata[2][1] - ata[1][1] * ata[2][0]);
  if (std::fabs(det) < 1e-9)
    return false;
  for (int o = 0; o < 2; ++o)
  {
    const double *bv = o ? aty : atx;
    for (int col = 0; col < 3; ++col)
    {
      double m[3][3];
      for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
          m[i][k] = k == col ? bv[i] : ata[i][k];
      double d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                 m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
      c.a[o * 3 + col] = (float)(d / det);
    }
  }
  c.lo = (float)(lum / n); // mean brightness, for Source_Auto
  int plane = net.inW * net.inH;
  for (int j = 0; j < net.inH; ++j)
  {
    float y = c.oy + (j + 0.5f) * c.s - 0.5f;
    for (int i = 0; i < net.inW; ++i)
    {
      float x = W - 1 - (c.ox + (i + 0.5f) * c.s - 0.5f);
      float cx = c.a[0] * x + c.a[1] * y + c.a[2], cy = c.a[3] * x + c.a[4] * y + c.a[5];
      float v[3] = {0, 0, 0};
      if (cx >= 0 && cy >= 0 && cx < 1919 && cy < 1079)
      {
        int x0 = (int)cx, y0 = (int)cy;
        float tx = cx - x0, ty = cy - y0;
        const unsigned char *p = rgb + 4 * (y0 * 1920 + x0);
        for (int ch = 0; ch < 3; ++ch) // BGRX -> RGB
        {
          int b = 2 - ch;
          v[ch] = (p[b] * (1 - tx) + p[4 + b] * tx) * (1 - ty) + (p[4 * 1920 + b] * (1 - tx) + p[4 * 1920 + 4 + b] * tx) * ty;
        }
      }
      for (int ch = 0; ch < 3; ++ch)
        dst[ch * plane + j * net.inW + i] = (v[ch] - MEAN[ch]) / STDDEV[ch];
    }
  }
  return true;
}

void PoseJointEstimatorImpl::decode(const Crop &c, int n, int kx, int ky, Keypoint *kp)
{
  const float *px = &sx[(size_t)n * KP_COUNT * kx], *py = &sy[(size_t)n * KP_COUNT * ky];
  float rx = (float)kx / net.inW, ry = (float)ky / net.inH; // SimCC bins per input pixel (2)
  for (int k = 0; k < KP_COUNT; ++k)
  {
    float vx, vy;
    float i = peak(px + k * kx, kx, vx) / rx, j = peak(py + k * ky, ky, vy) / ry;
    kp[k].u = W - 1 - (c.ox + (i + 0.5f) * c.s - 0.5f);
    kp[k].v = c.oy + (j + 0.5f) * c.s - 0.5f;
    kp[k].conf = std::max(0.0f, std::min(1.0f, std::min(vx, vy)));
    kp[k].z = kp[k].zAny = 0;
  }
}

void PoseJointEstimatorImpl::refineColor(const Crop &c, const BodyEstimatorInput &in, Keypoint *kp)
{
  // The affine map is exact only at the person's mean plane; a hand reaching forward is off by parallax. For each
  // keypoint, look for the nearby depth pixel whose colour pixel is the one the network saw.
  float det = c.a[0] * c.a[4] - c.a[1] * c.a[3];
  if (std::fabs(det) < 1e-6f)
    return;
  for (int k = 0; k < KP_COUNT; ++k)
  {
    float tx = c.a[0] * kp[k].u + c.a[1] * kp[k].v + c.a[2], ty = c.a[3] * kp[k].u + c.a[4] * kp[k].v + c.a[5];
    int u0 = (int)std::floor(kp[k].u + 0.5f), v0 = (int)std::floor(kp[k].v + 0.5f);
    float best = 1e9f, bu = 0, bv = 0, bcx = 0, bcy = 0;
    for (int y = std::max(0, v0 - 6); y <= std::min(H - 1, v0 + 6); ++y)
      for (int x = std::max(0, u0 - 6); x <= std::min(W - 1, u0 + 6); ++x)
      {
        if (in.bodyIndex[y * W + x] != c.slot)
          continue;
        float cx, cy;
        if (!colorOf(in, x, y, cx, cy))
          continue;
        float d = (cx - tx) * (cx - tx) + (cy - ty) * (cy - ty);
        if (d < best)
          best = d, bu = (float)x, bv = (float)y, bcx = cx, bcy = cy;
      }
    if (best > 16 * 16)
      continue;
    // Sub-pixel: undo the remaining colour offset with the local (affine) scale.
    float ex = tx - bcx, ey = ty - bcy;
    kp[k].u = bu + (c.a[4] * ex - c.a[1] * ey) / det;
    kp[k].v = bv + (-c.a[3] * ex + c.a[0] * ey) / det;
  }
}

void PoseJointEstimatorImpl::lift(const BodyEstimatorInput &in, int slot, Keypoint *kp)
{
  for (int k = 0; k < KP_COUNT; ++k)
  {
    Keypoint &q = kp[k];
    CameraSpacePoint r = in.tracker->depthToCamera(q.u, q.v, 1000);
    q.rx = r.x, q.ry = r.y;
    // Median depth of this person's pixels around the keypoint: fingers get a small window, the rest a wider one.
    int rad = k >= KP_LHAND ? 1 : k >= KP_FACE ? 1 : 3;
    int u0 = (int)std::floor(q.u + 0.5f), v0 = (int)std::floor(q.v + 0.5f);
    float zs[49], za[49];
    int n = 0, na = 0;
    for (int y = v0 - rad; y <= v0 + rad; ++y)
      for (int x = u0 - rad; x <= u0 + rad; ++x)
      {
        if (x < 0 || y < 0 || x >= W || y >= H)
          continue;
        float z = in.points[3 * (y * W + x) + 2];
        if (!(z > 0))
          continue;
        za[na++] = z;
        if (in.bodyIndex[y * W + x] == slot)
          zs[n++] = z;
      }
    int need = (2 * rad + 1) * (2 * rad + 1) / 3;
    q.z = q.zAny = 0;
    // Mostly off the body: occluded by something else, outside the silhouette, or a part the segmentation missed.
    if (n >= need)
    {
      std::nth_element(zs, zs + n / 2, zs + n);
      q.z = zs[n / 2];
    }
    else if (na >= need)
    {
      std::nth_element(za, za + na / 2, za + na);
      q.zAny = za[na / 2];
    }
  }
}

void PoseJointEstimatorImpl::estimate(const BodyEstimatorInput &in, BodyFrame &frame)
{
  if (!ready || !in.points || !in.bodyIndex || !in.tracker)
    return;
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  int source = config.source;
  bool haveColor = in.color && in.registration && in.color->width == 1920 && in.color->height == 1080;
  bool haveIr = in.ir && in.ir->width == (size_t)W && in.ir->height == (size_t)H;
  bool useIr = haveIr && source != PoseJointEstimator::Source_Color;
  bool useColor = haveColor && source != PoseJointEstimator::Source_Ir;
  if (!useIr && !useColor)
    useColor = haveColor, useIr = haveIr && !haveColor;
  if (!useIr && !useColor)
    return;

  crops.clear();
  size_t per = (size_t)3 * net.inW * net.inH;
  input.resize(per * net.padded(BODY_COUNT * 2));
  for (int b = 0; b < BODY_COUNT; ++b)
  {
    const Body &body = frame.bodies[b];
    if (!body.isTracked || body.pixelCount == 0)
      continue;
    // The segmented box, grown to last frame's keypoints (an arm the segmentation missed).
    float x0 = (float)body.boxLeft, y0 = (float)body.boxTop, x1 = (float)body.boxRight, y1 = (float)body.boxBottom;
    std::map<uint64_t, std::vector<float> >::const_iterator lb = lastBox.find(body.trackingId);
    if (lb != lastBox.end())
    {
      x0 = std::min(x0, lb->second[0]), y0 = std::min(y0, lb->second[1]);
      x1 = std::max(x1, lb->second[2]), y1 = std::max(y1, lb->second[3]);
    }
    Crop c;
    c.slot = b;
    // Crop geometry in the true (mirrored back) view.
    cropFromBox(c, W - 1 - x1, y0, W - 1 - x0, y1, net.inW, net.inH);
    c.color = false;
    if (useIr)
      crops.push_back(c);
    c.color = true;
    if (useColor)
      crops.push_back(c);
  }
  // Crops are prepared in parallel, each into its slice of the batch; colour crops that fail (no depth to map with,
  // or too dark for Source_Auto) are dropped afterwards.
  std::vector<char> ok(crops.size(), 1);
  std::vector<std::thread> workers;
  for (size_t i = 0; i < crops.size(); ++i)
  {
    struct Task
    {
      const PoseJointEstimatorImpl *self;
      Crop *c;
      float *dst;
      const BodyEstimatorInput *in;
      const Body *body;
      char *ok;
      bool autoSource;
      void operator()() const
      {
        if (!c->color)
          self->prepareIr(*c, dst, (const float *)in->ir->data, in->bodyIndex, *body);
        else
          *ok = self->prepareColor(*c, dst, *in, *body) && !(autoSource && c->lo < 40);
      }
    } task = {this, &crops[i], &input[i * per], &in, &frame.bodies[crops[i].slot], &ok[i],
              source == PoseJointEstimator::Source_Auto};
    if (i + 1 < crops.size())
      workers.push_back(std::thread(task));
    else
      task();
  }
  for (size_t i = 0; i < workers.size(); ++i)
    workers[i].join();
  size_t n = 0;
  for (size_t i = 0; i < crops.size(); ++i)
    if (ok[i])
    {
      if (n != i)
      {
        crops[n] = crops[i];
        std::copy(input.begin() + i * per, input.begin() + (i + 1) * per, input.begin() + n * per);
      }
      ++n;
    }
  crops.resize(n);
  timing.prepare = (float)msSince(t0);
  timing.crops = (int)crops.size();
  timing.network = timing.skeleton = 0;
  if (crops.empty())
    return;

  std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
  int kx = 0, ky = 0;
  try
  {
    net.run(&input[0], (int)crops.size(), sx, sy, kx, ky);
  }
  catch (const std::exception &e)
  {
    net.status = std::string("inference failed: ") + e.what();
    return;
  }
  timing.network = (float)msSince(t1);

  std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
  float dt = 1 / 30.0f;
  if (lastTimestamp && frame.timestamp > lastTimestamp && frame.timestamp - lastTimestamp < 8000)
    dt = (frame.timestamp - lastTimestamp) * 0.000125f;
  lastTimestamp = frame.timestamp;

  std::map<uint64_t, Skeleton> alive;
  std::map<uint64_t, std::vector<float> > boxes;
  for (size_t i = 0; i < crops.size(); ++i)
  {
    // Crops of one person are adjacent (IR first, then colour).
    int slot = crops[i].slot;
    bool pair = i + 1 < crops.size() && crops[i + 1].slot == slot;
    Keypoint kp[KP_COUNT], kc[KP_COUNT];
    decode(crops[i], (int)i, kx, ky, kp);
    if (crops[i].color)
      refineColor(crops[i], in, kp);
    if (pair)
    {
      // Fusion: where the two views agree the positions are averaged by confidence, otherwise the surer one wins.
      decode(crops[i + 1], (int)i + 1, kx, ky, kc);
      refineColor(crops[i + 1], in, kc);
      float tol = 0.05f * crops[i].s * net.inH;
      for (int k = 0; k < KP_COUNT; ++k)
      {
        float d = std::hypot(kp[k].u - kc[k].u, kp[k].v - kc[k].v);
        if (d < tol)
        {
          float w = kp[k].conf + kc[k].conf + 1e-6f, a = kp[k].conf / w;
          kp[k].u = kp[k].u * a + kc[k].u * (1 - a);
          kp[k].v = kp[k].v * a + kc[k].v * (1 - a);
          kp[k].conf = std::max(kp[k].conf, kc[k].conf);
        }
        else if (kc[k].conf > kp[k].conf)
          kp[k] = kc[k];
      }
      ++i;
    }
    lift(in, slot, kp);
    Body &body = frame.bodies[slot];
    Skeleton &sk = alive[body.trackingId];
    std::map<uint64_t, Skeleton>::iterator old = people.find(body.trackingId);
    if (old != people.end())
      std::swap(sk, old->second);
    sk.update(kp, body.centroid.z > 0 ? body.centroid.z : 2.0f, dt, config.filter, config.face, body);

    // Pixel positions from the final 3D positions; colour through the registration.
    std::vector<float> box(4);
    box[0] = box[1] = 1e9f, box[2] = box[3] = -1e9f;
    for (int k = 0; k < KP_COUNT; ++k)
      if (kp[k].conf >= 0.3f && k < KP_FACE)
      {
        box[0] = std::min(box[0], kp[k].u), box[1] = std::min(box[1], kp[k].v);
        box[2] = std::max(box[2], kp[k].u), box[3] = std::max(box[3], kp[k].v);
      }
    if (box[0] <= box[2])
    {
      box[0] = std::max(0.0f, box[0] - 8), box[1] = std::max(0.0f, box[1] - 8);
      box[2] = std::min(W - 1.0f, box[2] + 8), box[3] = std::min(H - 1.0f, box[3] + 8);
      boxes[body.trackingId] = box;
    }
  }
  people.swap(alive);
  lastBox.swap(boxes);
  timing.skeleton = (float)msSince(t2);
}

PoseJointEstimator::Config::Config(): cuda(true), source(Source_Ir), face(false), filter(true) {}

PoseJointEstimator::PoseJointEstimator(const Config &config): impl_(new PoseJointEstimatorImpl(config)) {}

PoseJointEstimator::~PoseJointEstimator() { delete impl_; }

bool PoseJointEstimator::ready() const { return impl_->ready; }

const std::string &PoseJointEstimator::status() const { return impl_->net.status; }

PoseJointEstimator::Timing PoseJointEstimator::lastTiming() const { return impl_->timing; }

void PoseJointEstimator::estimate(const BodyEstimatorInput &input, BodyFrame &frame) { impl_->estimate(input, frame); }

} /* namespace libfreenect2 */
