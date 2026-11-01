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

/** @file cuda_rtc_depth_packet_processor.cpp CUDA depth processing without the CUDA toolkit.
 *
 * The device code of cuda_depth_packet_processor.cu / cuda_kde_depth_packet_processor.cu is
 * embedded as a resource, compiled at runtime with NVRTC and run through the CUDA driver API.
 * Both libraries are loaded with dlopen, so nothing CUDA is needed at build time.
 */

#include <libfreenect2/depth_packet_processor.h>
#include <libfreenect2/resource.h>
#include <libfreenect2/protocol/response.h>
#include <libfreenect2/logging.h>

#include <dlfcn.h>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <string>
#include <vector>

namespace libfreenect2
{

namespace
{

// The few driver API / NVRTC types used here, with the ABI of cuda.h and nvrtc.h.
typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef unsigned long long CUdeviceptr;
typedef void *nvrtcProgram;
const CUresult CUDA_ERROR_NOT_FOUND = 500;
const unsigned CU_MEMHOSTALLOC_PORTABLE = 1, CU_MEMHOSTALLOC_WRITECOMBINED = 4;

struct CudaRtcApi
{
  CUresult (*cuInit)(unsigned);
  CUresult (*cuDeviceGetCount)(int *);
  CUresult (*cuDeviceGet)(CUdevice *, int);
  CUresult (*cuDeviceGetName)(char *, int, CUdevice);
  CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
  CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
  CUresult (*cuCtxSetCurrent)(CUcontext);
  CUresult (*cuModuleLoadData)(CUmodule *, const void *);
  CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
  CUresult (*cuModuleGetGlobal)(CUdeviceptr *, size_t *, CUmodule, const char *);
  CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **);
  CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
  CUresult (*cuMemFree)(CUdeviceptr);
  CUresult (*cuMemHostAlloc)(void **, size_t, unsigned);
  CUresult (*cuMemFreeHost)(void *);
  CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
  CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
  CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
  CUresult (*cuStreamSynchronize)(CUstream);
  CUresult (*cuGetErrorString)(CUresult, const char **);

  int (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int, const char * const *, const char * const *);
  int (*nvrtcCompileProgram)(nvrtcProgram, int, const char * const *);
  int (*nvrtcGetPTXSize)(nvrtcProgram, size_t *);
  int (*nvrtcGetPTX)(nvrtcProgram, char *);
  int (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
  int (*nvrtcGetProgramLog)(nvrtcProgram, char *);
  int (*nvrtcDestroyProgram)(nvrtcProgram *);
  const char *(*nvrtcGetErrorString)(int);

  std::string error; // empty when everything loaded
};

template <class F>
bool sym(void *lib, const char *name, F &f, std::string &error)
{
  f = reinterpret_cast<F>(dlsym(lib, name));
  if (!f)
    error = std::string("missing symbol ") + name;
  return f != NULL;
}

void *openNvrtc()
{
  // A path (env or Resolve's copy): NVRTC finds its builtins by soname, so preload them from the same folder.
  std::vector<std::string> paths;
  const char *env = getenv("LIBFREENECT2_NVRTC");
  if (env && *env)
    paths.push_back(env);
  paths.push_back("libnvrtc.so");
  paths.push_back("libnvrtc.so.13");
  paths.push_back("libnvrtc.so.12");
  paths.push_back("/opt/resolve/libs/libnvrtc.so.12");

  for (size_t i = 0; i < paths.size(); ++i)
  {
    size_t slash = paths[i].rfind('/');
    if (slash != std::string::npos)
      dlopen((paths[i].substr(0, slash + 1) + "libnvrtc-builtins.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
    void *lib = dlopen(paths[i].c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (lib)
    {
      LOG_INFO << "using NVRTC " << paths[i];
      return lib;
    }
  }
  return NULL;
}

CudaRtcApi loadApi()
{
  CudaRtcApi a = CudaRtcApi();
  std::string &e = a.error;

  void *cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!cu)
  {
    e = "NVIDIA driver library libcuda.so.1 not found";
    return a;
  }
  void *rtc = openNvrtc();
  if (!rtc)
  {
    e = "NVRTC not found (set LIBFREENECT2_NVRTC to the path of libnvrtc.so)";
    return a;
  }

  bool ok =
    sym(cu, "cuInit", a.cuInit, e) && sym(cu, "cuDeviceGetCount", a.cuDeviceGetCount, e) &&
    sym(cu, "cuDeviceGet", a.cuDeviceGet, e) && sym(cu, "cuDeviceGetName", a.cuDeviceGetName, e) &&
    sym(cu, "cuDeviceGetAttribute", a.cuDeviceGetAttribute, e) &&
    sym(cu, "cuDevicePrimaryCtxRetain", a.cuDevicePrimaryCtxRetain, e) && sym(cu, "cuCtxSetCurrent", a.cuCtxSetCurrent, e) &&
    sym(cu, "cuModuleLoadData", a.cuModuleLoadData, e) && sym(cu, "cuModuleGetFunction", a.cuModuleGetFunction, e) &&
    sym(cu, "cuModuleGetGlobal_v2", a.cuModuleGetGlobal, e) && sym(cu, "cuLaunchKernel", a.cuLaunchKernel, e) &&
    sym(cu, "cuMemAlloc_v2", a.cuMemAlloc, e) && sym(cu, "cuMemFree_v2", a.cuMemFree, e) &&
    sym(cu, "cuMemHostAlloc", a.cuMemHostAlloc, e) && sym(cu, "cuMemFreeHost", a.cuMemFreeHost, e) &&
    sym(cu, "cuMemcpyHtoD_v2", a.cuMemcpyHtoD, e) && sym(cu, "cuMemcpyHtoDAsync_v2", a.cuMemcpyHtoDAsync, e) &&
    sym(cu, "cuMemcpyDtoHAsync_v2", a.cuMemcpyDtoHAsync, e) && sym(cu, "cuStreamSynchronize", a.cuStreamSynchronize, e) &&
    sym(cu, "cuGetErrorString", a.cuGetErrorString, e) &&
    sym(rtc, "nvrtcCreateProgram", a.nvrtcCreateProgram, e) && sym(rtc, "nvrtcCompileProgram", a.nvrtcCompileProgram, e) &&
    sym(rtc, "nvrtcGetPTXSize", a.nvrtcGetPTXSize, e) && sym(rtc, "nvrtcGetPTX", a.nvrtcGetPTX, e) &&
    sym(rtc, "nvrtcGetProgramLogSize", a.nvrtcGetProgramLogSize, e) && sym(rtc, "nvrtcGetProgramLog", a.nvrtcGetProgramLog, e) &&
    sym(rtc, "nvrtcDestroyProgram", a.nvrtcDestroyProgram, e) && sym(rtc, "nvrtcGetErrorString", a.nvrtcGetErrorString, e);
  if (ok && a.cuInit(0) != 0)
    e = "cuInit failed (no usable NVIDIA GPU?)";
  return a;
}

// Loaded once per process; the libraries stay loaded.
const CudaRtcApi &api()
{
  static const CudaRtcApi a = loadApi();
  return a;
}

bool check(CUresult r, const char *what)
{
  if (r == 0)
    return true;
  const char *s = NULL;
  api().cuGetErrorString(r, &s);
  LOG_ERROR << what << ": " << (s ? s : "unknown CUDA error") << " (" << r << ")";
  return false;
}

#define CHECK_CU(expr) do { if (!check((expr), #expr)) return false; } while(0)

// What the .cu files get from the CUDA samples' helper_math.h, and the types nvcc gets from host headers.
const char *kHelperMath =
  "typedef unsigned int uint;\n"
  "typedef unsigned short ushort;\n"
  "inline __device__ float3 make_float3(float s) { return make_float3(s, s, s); }\n"
  "inline __device__ float3 make_float3(float4 v) { return make_float3(v.x, v.y, v.z); }\n"
  "inline __device__ float4 make_float4(float3 v) { return make_float4(v.x, v.y, v.z, 0.0f); }\n"
  "inline __device__ int3 make_int3(int s) { return make_int3(s, s, s); }\n"
  "inline __device__ float2 operator*(float2 a, float s) { return make_float2(a.x * s, a.y * s); }\n"
  "#define F3OP(op) \\\n"
  "  inline __device__ float3 operator op(float3 a, float3 b) { return make_float3(a.x op b.x, a.y op b.y, a.z op b.z); } \\\n"
  "  inline __device__ float3 operator op(float3 a, float s) { return make_float3(a.x op s, a.y op s, a.z op s); } \\\n"
  "  inline __device__ float3 operator op(float s, float3 b) { return make_float3(s op b.x, s op b.y, s op b.z); } \\\n"
  "  inline __device__ void operator op##=(float3 &a, float3 b) { a = a op b; }\n"
  "F3OP(+) F3OP(-) F3OP(*) F3OP(/)\n"
  "#undef F3OP\n"
  "inline __device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\n"
  "inline __device__ float clamp(float v, float lo, float hi) { return fmaxf(lo, fminf(v, hi)); }\n";

const char *kMathConstants =
  "#define CUDART_PI_F 3.141592654f\n"
  "#define CUDART_PI 3.1415926535897931\n";

void replaceAll(std::string &s, const std::string &from, const std::string &to)
{
  for (size_t pos = s.find(from); pos != std::string::npos; pos = s.find(from, pos + to.size()))
    s.replace(pos, from.size(), to);
}

// The device half of an embedded .cu file, with kernels and constants given C names for the driver API.
std::string deviceSource(const char *resource)
{
  const unsigned char *data = NULL;
  size_t length = 0;
  if (!loadResource(resource, &data, &length))
  {
    LOG_ERROR << "missing resource " << resource;
    return "";
  }
  std::string src(reinterpret_cast<const char *>(data), length);
  size_t host = src.find("#define CHECK_CUDA"); // the host code starts here
  if (host == std::string::npos)
  {
    LOG_ERROR << resource << ": host code marker not found";
    return "";
  }
  src.erase(host);
  replaceAll(src, "static __global__", "extern \"C\" __global__");
  replaceAll(src, "__constant__ static", "__constant__");
  return src;
}

class CudaRtcFrame: public Frame
{
public:
  CudaRtcFrame(Buffer *buffer):
    Frame(512, 424, 4, (unsigned char*)-1)
  {
    data = buffer->data;
    rawdata = reinterpret_cast<unsigned char *>(buffer);
  }

  virtual ~CudaRtcFrame()
  {
    Buffer *buffer = reinterpret_cast<Buffer*>(rawdata);
    buffer->allocator->free(buffer);
    rawdata = NULL;
  }
};

// Page-locked host memory, so packet uploads and frame downloads run at full speed.
class CudaRtcAllocator: public Allocator
{
  CUcontext ctx;
  unsigned flags;
public:
  CudaRtcAllocator(CUcontext ctx, bool input):
    ctx(ctx), flags(CU_MEMHOSTALLOC_PORTABLE | (input ? CU_MEMHOSTALLOC_WRITECOMBINED : 0)) {}

  virtual Buffer *allocate(size_t size)
  {
    Buffer *b = new Buffer();
    void *p = NULL;
    if (check(api().cuCtxSetCurrent(ctx), "cuCtxSetCurrent") && check(api().cuMemHostAlloc(&p, size, flags), "cuMemHostAlloc"))
    {
      b->data = static_cast<unsigned char *>(p);
      b->length = 0;
      b->capacity = size;
    }
    return b;
  }

  virtual void free(Buffer *b)
  {
    if (b == NULL)
      return;
    if (b->data && check(api().cuCtxSetCurrent(ctx), "cuCtxSetCurrent"))
      check(api().cuMemFreeHost(b->data), "cuMemFreeHost");
    delete b;
  }
};

} // namespace

class CudaRtcDepthPacketProcessorImpl: public WithPerfLogging
{
public:
  static const size_t IMAGE_SIZE = 512*424;
  static const unsigned BLOCK_SIZE = 128;

  const bool kde;
  CUcontext ctx;
  CUmodule module;
  CUfunction stage1, filter1, stage2, filter2, kde_stage2, kde_filter;

  CUdeviceptr d_lut, d_xtable, d_ztable, d_p0table, d_packet, d_gauss_kernel;
  CUdeviceptr d_a, d_b, d_n, d_ir, d_a_filtered, d_b_filtered, d_edge_test, d_depth, d_ir_sum, d_filtered;
  CUdeviceptr d_phase[3], d_conf[3], d_phase_conf_vec;
  std::vector<CUdeviceptr> allocations;
  size_t d_packet_size;

  DepthPacketProcessor::Config config;
  DepthPacketProcessor::Parameters params;

  Frame *ir_frame, *depth_frame;

  Allocator *input_allocator;
  Allocator *ir_allocator;
  Allocator *depth_allocator;

  bool good;

  CudaRtcDepthPacketProcessorImpl(const int deviceId, bool kde):
    kde(kde), ctx(NULL), module(NULL), d_packet_size(0),
    ir_frame(NULL), depth_frame(NULL),
    input_allocator(NULL), ir_allocator(NULL), depth_allocator(NULL)
  {
    good = initDevice(deviceId);
    if (!good)
      return;

    input_allocator = new PoolAllocator(new CudaRtcAllocator(ctx, true));
    ir_allocator = new PoolAllocator(new CudaRtcAllocator(ctx, false));
    depth_allocator = new PoolAllocator(new CudaRtcAllocator(ctx, false));

    newIrFrame();
    newDepthFrame();
  }

  ~CudaRtcDepthPacketProcessorImpl()
  {
    delete ir_frame;
    delete depth_frame;
    delete input_allocator;
    delete ir_allocator;
    delete depth_allocator;
    if (ctx && api().cuCtxSetCurrent(ctx) == 0)
      for (size_t i = 0; i < allocations.size(); ++i)
        api().cuMemFree(allocations[i]);
    // The primary context and module stay alive, like with the CUDA runtime: frames handed out may outlive us.
  }

  // Each call can come from a different thread (constructor, packet thread, user thread).
  bool makeCurrent()
  {
    CHECK_CU(api().cuCtxSetCurrent(ctx));
    return true;
  }

  bool initDevice(const int deviceId)
  {
    const CudaRtcApi &a = api();
    if (!a.error.empty())
    {
      LOG_ERROR << "CUDA RTC unavailable: " << a.error;
      return false;
    }

    int count = 0;
    CHECK_CU(a.cuDeviceGetCount(&count));
    int id = deviceId < 0 ? 0 : deviceId;
    if (id >= count)
    {
      LOG_ERROR << "No CUDA device " << id << " (" << count << " found)";
      return false;
    }
    CUdevice dev;
    char name[256] = {0};
    int major = 0, minor = 0;
    CHECK_CU(a.cuDeviceGet(&dev, id));
    CHECK_CU(a.cuDeviceGetName(name, sizeof(name) - 1, dev));
    CHECK_CU(a.cuDeviceGetAttribute(&major, 75, dev)); // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
    CHECK_CU(a.cuDeviceGetAttribute(&minor, 76, dev)); // ..._MINOR
    LOG_INFO << "device " << id << ": " << name << " (compute " << major << "." << minor << ")";

    CHECK_CU(a.cuDevicePrimaryCtxRetain(&ctx, dev));
    if (!makeCurrent() || !compile(major * 10 + minor))
      return false;

    return setParameters(params) && setConfiguration(config) && allocateDeviceMemory();
  }

  bool compile(int cc)
  {
    const CudaRtcApi &a = api();
    const char *file = kde ? "cuda_kde_depth_packet_processor.cu" : "cuda_depth_packet_processor.cu";
    std::string src = deviceSource(file);
    if (src.empty())
      return false;

    // The .cu includes, served from memory: helper_math.h and math_constants.h replaced, host headers empty.
    const char *headers[] = {kHelperMath, kMathConstants, "", "", ""};
    const char *names[] = {"helper_math.h", "math_constants.h", "libfreenect2/depth_packet_processor.h",
                           "libfreenect2/protocol/response.h", "libfreenect2/logging.h"};
    nvrtcProgram prog = NULL;
    int r = a.nvrtcCreateProgram(&prog, src.c_str(), file, 5, headers, names);
    if (r != 0)
    {
      LOG_ERROR << "nvrtcCreateProgram: " << a.nvrtcGetErrorString(r);
      return false;
    }
    // NVRTC 12.8 knows architectures up to compute_120; newer GPUs JIT the PTX of the newest it knows.
    std::string arch = "--gpu-architecture=compute_" + std::to_string(cc < 120 ? cc : 120);
    const char *opts[] = {arch.c_str(), "--use_fast_math"}; // as upstream's nvcc build
    r = a.nvrtcCompileProgram(prog, 2, opts);
    size_t n = 0;
    a.nvrtcGetProgramLogSize(prog, &n);
    std::string log(n, '\0');
    if (n > 1)
      a.nvrtcGetProgramLog(prog, &log[0]);
    if (r != 0)
    {
      LOG_ERROR << "compiling " << file << " failed: " << a.nvrtcGetErrorString(r) << "\n" << log;
      a.nvrtcDestroyProgram(&prog);
      return false;
    }
    a.nvrtcGetPTXSize(prog, &n);
    std::string ptx(n, '\0');
    a.nvrtcGetPTX(prog, &ptx[0]);
    a.nvrtcDestroyProgram(&prog);

    CHECK_CU(a.cuModuleLoadData(&module, ptx.c_str()));
    CHECK_CU(a.cuModuleGetFunction(&stage1, module, "processPixelStage1"));
    CHECK_CU(a.cuModuleGetFunction(&filter1, module, "filterPixelStage1"));
    if (!kde)
    {
      CHECK_CU(a.cuModuleGetFunction(&stage2, module, "processPixelStage2"));
      CHECK_CU(a.cuModuleGetFunction(&filter2, module, "filterPixelStage2"));
    }
    else if (params.num_hyps == 3)
    {
      CHECK_CU(a.cuModuleGetFunction(&kde_stage2, module, "processPixelStage2_phase3"));
      CHECK_CU(a.cuModuleGetFunction(&kde_filter, module, "filter_kde3"));
    }
    else
    {
      CHECK_CU(a.cuModuleGetFunction(&kde_stage2, module, "processPixelStage2_phase"));
      CHECK_CU(a.cuModuleGetFunction(&kde_filter, module, "filter_kde"));
    }
    return true;
  }

  bool setConstant(const char *name, const void *value, size_t size)
  {
    CUdeviceptr p = 0;
    size_t n = 0;
    CUresult r = api().cuModuleGetGlobal(&p, &n, module, name);
    if (r == CUDA_ERROR_NOT_FOUND)
      return true; // optimized out: no kernel reads it
    CHECK_CU(r);
    if (n != size)
    {
      LOG_ERROR << "constant " << name << " has size " << n << ", expected " << size;
      return false;
    }
    CHECK_CU(api().cuMemcpyHtoD(p, value, size));
    return true;
  }

  bool setParameters(const DepthPacketProcessor::Parameters &p)
  {
    struct { const char *name; float value; } f[] = {
      {"AB_MULTIPLIER", p.ab_multiplier},
      {"AB_MULTIPLIER_PER_FRQ0", p.ab_multiplier_per_frq[0]},
      {"AB_MULTIPLIER_PER_FRQ1", p.ab_multiplier_per_frq[1]},
      {"AB_MULTIPLIER_PER_FRQ2", p.ab_multiplier_per_frq[2]},
      {"AB_OUTPUT_MULTIPLIER", p.ab_output_multiplier},
      {"PHASE_IN_RAD0", p.phase_in_rad[0]},
      {"PHASE_IN_RAD1", p.phase_in_rad[1]},
      {"PHASE_IN_RAD2", p.phase_in_rad[2]},
      {"JOINT_BILATERAL_AB_THRESHOLD", p.joint_bilateral_ab_threshold},
      {"JOINT_BILATERAL_MAX_EDGE", p.joint_bilateral_max_edge},
      {"JOINT_BILATERAL_EXP", p.joint_bilateral_exp},
      {"JOINT_BILATERAL_THRESHOLD", (p.joint_bilateral_ab_threshold * p.joint_bilateral_ab_threshold) / (p.ab_multiplier * p.ab_multiplier)},
      {"GAUSSIAN_KERNEL_0", p.gaussian_kernel[0]},
      {"GAUSSIAN_KERNEL_1", p.gaussian_kernel[1]},
      {"GAUSSIAN_KERNEL_2", p.gaussian_kernel[2]},
      {"GAUSSIAN_KERNEL_3", p.gaussian_kernel[3]},
      {"GAUSSIAN_KERNEL_4", p.gaussian_kernel[4]},
      {"GAUSSIAN_KERNEL_5", p.gaussian_kernel[5]},
      {"GAUSSIAN_KERNEL_6", p.gaussian_kernel[6]},
      {"GAUSSIAN_KERNEL_7", p.gaussian_kernel[7]},
      {"GAUSSIAN_KERNEL_8", p.gaussian_kernel[8]},
      {"PHASE_OFFSET", p.phase_offset},
      {"UNAMBIGIOUS_DIST", p.unambigious_dist},
      {"INDIVIDUAL_AB_THRESHOLD", p.individual_ab_threshold},
      {"AB_THRESHOLD", p.ab_threshold},
      {"AB_CONFIDENCE_SLOPE", p.ab_confidence_slope},
      {"AB_CONFIDENCE_OFFSET", p.ab_confidence_offset},
      {"MIN_DEALIAS_CONFIDENCE", p.min_dealias_confidence},
      {"MAX_DEALIAS_CONFIDENCE", p.max_dealias_confidence},
      {"EDGE_AB_AVG_MIN_VALUE", p.edge_ab_avg_min_value},
      {"EDGE_AB_STD_DEV_THRESHOLD", p.edge_ab_std_dev_threshold},
      {"EDGE_CLOSE_DELTA_THRESHOLD", p.edge_close_delta_threshold},
      {"EDGE_FAR_DELTA_THRESHOLD", p.edge_far_delta_threshold},
      {"EDGE_MAX_DELTA_THRESHOLD", p.edge_max_delta_threshold},
      {"EDGE_AVG_DELTA_THRESHOLD", p.edge_avg_delta_threshold},
      {"MAX_EDGE_COUNT", p.max_edge_count},
      {"KDE_SIGMA_SQR", p.kde_sigma_sqr},
      {"UNWRAPPING_LIKELIHOOD_SCALE", p.unwrapping_likelihood_scale},
      {"PHASE_CONFIDENCE_SCALE", p.phase_confidence_scale},
      {"KDE_THRESHOLD", p.kde_threshold},
    };
    for (size_t i = 0; i < sizeof(f) / sizeof(f[0]); ++i)
      if (!setConstant(f[i].name, &f[i].value, sizeof(float)))
        return false;

    unsigned bfi_bitmask = 0x180, kde_neigborhood_size = (unsigned)p.kde_neigborhood_size;
    return setConstant("BFI_BITMASK", &bfi_bitmask, sizeof(unsigned)) &&
           setConstant("KDE_NEIGBORHOOD_SIZE", &kde_neigborhood_size, sizeof(unsigned));
  }

  bool setConfiguration(const DepthPacketProcessor::Config &cfg)
  {
    config = cfg;
    float min_depth = cfg.MinDepth * 1000.0f, max_depth = cfg.MaxDepth * 1000.0f;
    return makeCurrent() &&
           setConstant("MIN_DEPTH", &min_depth, sizeof(float)) &&
           setConstant("MAX_DEPTH", &max_depth, sizeof(float));
  }

  bool alloc(CUdeviceptr &p, size_t size)
  {
    CHECK_CU(api().cuMemAlloc(&p, size));
    allocations.push_back(p);
    return true;
  }

  bool allocateDeviceMemory()
  {
    const size_t f1 = IMAGE_SIZE * sizeof(float), f4 = IMAGE_SIZE * 4 * sizeof(float);
    d_packet_size = (IMAGE_SIZE * 11 / 8) * 10;

    bool ok = alloc(d_p0table, f4) && alloc(d_xtable, f1) && alloc(d_ztable, f1) &&
      alloc(d_lut, DepthPacketProcessor::LUT_SIZE * sizeof(short)) && alloc(d_packet, d_packet_size) &&
      alloc(d_a, f4) && alloc(d_b, f4) && alloc(d_n, f4) && alloc(d_ir, f1) &&
      alloc(d_a_filtered, f4) && alloc(d_b_filtered, f4) && alloc(d_edge_test, IMAGE_SIZE) && alloc(d_depth, f1);
    if (!ok)
      return false;
    if (!kde)
      return alloc(d_ir_sum, f1) && alloc(d_filtered, f1);

    // Spatial weights of the KDE filter.
    const int size = (int)params.kde_neigborhood_size;
    std::vector<float> gauss(2 * size + 1);
    float sigma = 0.5f * (float)size;
    for (int i = -size; i <= size; i++)
      gauss[i + size] = exp(-0.5f * i * i / (sigma * sigma));
    if (!alloc(d_gauss_kernel, gauss.size() * sizeof(float)))
      return false;
    CHECK_CU(api().cuMemcpyHtoD(d_gauss_kernel, &gauss[0], gauss.size() * sizeof(float)));

    if (params.num_hyps != 3)
      return alloc(d_phase_conf_vec, f4);
    for (int i = 0; i < 3; ++i)
      if (!alloc(d_phase[i], f1) || !alloc(d_conf[i], f1))
        return false;
    return true;
  }

  bool launch(CUfunction f, void **args)
  {
    CHECK_CU(api().cuLaunchKernel(f, IMAGE_SIZE / BLOCK_SIZE, 1, 1, BLOCK_SIZE, 1, 1, 0, NULL, args, NULL));
    return true;
  }

  bool run(const DepthPacket &packet)
  {
    const CudaRtcApi &a = api();
    if (!makeCurrent())
      return false;
    size_t length = packet.buffer_length < d_packet_size ? packet.buffer_length : d_packet_size;
    CHECK_CU(a.cuMemcpyHtoDAsync(d_packet, packet.buffer, length, NULL));

    void *stage1_args[] = {&d_lut, &d_ztable, &d_p0table, &d_packet, &d_a, &d_b, &d_n, &d_ir};
    if (!launch(stage1, stage1_args))
      return false;
    CHECK_CU(a.cuMemcpyDtoHAsync(ir_frame->data, d_ir, IMAGE_SIZE * sizeof(float), NULL));

    CUdeviceptr *in_a = &d_a, *in_b = &d_b;
    if (config.EnableBilateralFilter)
    {
      void *args[] = {&d_a, &d_b, &d_n, &d_a_filtered, &d_b_filtered, &d_edge_test};
      if (!launch(filter1, args))
        return false;
      in_a = &d_a_filtered;
      in_b = &d_b_filtered;
    }

    CUdeviceptr *out = &d_depth;
    if (!kde)
    {
      void *stage2_args[] = {in_a, in_b, &d_xtable, &d_ztable, &d_depth, &d_ir_sum};
      if (!launch(stage2, stage2_args))
        return false;
      if (config.EnableEdgeAwareFilter)
      {
        void *args[] = {&d_depth, &d_ir_sum, &d_edge_test, &d_filtered};
        if (!launch(filter2, args))
          return false;
        out = &d_filtered;
      }
    }
    else if (params.num_hyps == 3)
    {
      void *stage2_args[] = {in_a, in_b, &d_phase[0], &d_phase[1], &d_phase[2], &d_conf[0], &d_conf[1], &d_conf[2]};
      void *filter_args[] = {&d_phase[0], &d_phase[1], &d_phase[2], &d_conf[0], &d_conf[1], &d_conf[2],
                             &d_gauss_kernel, &d_xtable, &d_ztable, &d_depth};
      if (!launch(kde_stage2, stage2_args) || !launch(kde_filter, filter_args))
        return false;
    }
    else
    {
      void *stage2_args[] = {in_a, in_b, &d_phase_conf_vec};
      void *filter_args[] = {&d_phase_conf_vec, &d_gauss_kernel, &d_xtable, &d_ztable, &d_depth};
      if (!launch(kde_stage2, stage2_args) || !launch(kde_filter, filter_args))
        return false;
    }

    CHECK_CU(a.cuMemcpyDtoHAsync(depth_frame->data, *out, IMAGE_SIZE * sizeof(float), NULL));
    CHECK_CU(a.cuStreamSynchronize(NULL));
    return true;
  }

  void newIrFrame()
  {
    ir_frame = new CudaRtcFrame(ir_allocator->allocate(IMAGE_SIZE*sizeof(float)));
    ir_frame->format = Frame::Float;
  }

  void newDepthFrame()
  {
    depth_frame = new CudaRtcFrame(depth_allocator->allocate(IMAGE_SIZE*sizeof(float)));
    depth_frame->format = Frame::Float;
  }

  bool upload(CUdeviceptr dst, const void *src, size_t size)
  {
    if (!good || !makeCurrent())
      return false;
    CHECK_CU(api().cuMemcpyHtoD(dst, src, size));
    return true;
  }

  void loadP0Tables(const protocol::P0TablesResponse *p0table)
  {
    std::vector<float> table(IMAGE_SIZE * 4);
    for (size_t i = 0; i < IMAGE_SIZE; ++i)
    {
      table[i * 4 + 0] = -((float)p0table->p0table0[i]) * 0.000031 * M_PI;
      table[i * 4 + 1] = -((float)p0table->p0table1[i]) * 0.000031 * M_PI;
      table[i * 4 + 2] = -((float)p0table->p0table2[i]) * 0.000031 * M_PI;
      table[i * 4 + 3] = 0.0f;
    }
    upload(d_p0table, &table[0], table.size() * sizeof(float));
  }
};

CudaRtcDepthPacketProcessor::CudaRtcDepthPacketProcessor(const int deviceId, bool kde):
  impl_(new CudaRtcDepthPacketProcessorImpl(deviceId, kde))
{
}

CudaRtcDepthPacketProcessor::~CudaRtcDepthPacketProcessor()
{
  delete impl_;
}

void CudaRtcDepthPacketProcessor::setConfiguration(const DepthPacketProcessor::Config &config)
{
  DepthPacketProcessor::setConfiguration(config);

  if (impl_->good)
    impl_->good = impl_->setConfiguration(config);
}

void CudaRtcDepthPacketProcessor::loadP0TablesFromCommandResponse(unsigned char *buffer, size_t buffer_length)
{
  if (buffer_length < sizeof(protocol::P0TablesResponse))
  {
    LOG_ERROR << "P0Table response too short!";
    return;
  }
  impl_->loadP0Tables((protocol::P0TablesResponse *)buffer);
}

void CudaRtcDepthPacketProcessor::loadXZTables(const float *xtable, const float *ztable)
{
  // The kernels index rows top-down, the tables bottom-up, as the CPU and OpenGL processors read them.
  // (cuda_depth_packet_processor.cu's own host code uploads them unflipped and is off by 1-3 %.)
  std::vector<float> x(TABLE_SIZE), z(TABLE_SIZE);
  for (size_t r = 0; r < 424; ++r)
  {
    std::copy(xtable + (423 - r) * 512, xtable + (424 - r) * 512, &x[r * 512]);
    std::copy(ztable + (423 - r) * 512, ztable + (424 - r) * 512, &z[r * 512]);
  }
  impl_->upload(impl_->d_xtable, &x[0], TABLE_SIZE * sizeof(float));
  impl_->upload(impl_->d_ztable, &z[0], TABLE_SIZE * sizeof(float));
}

void CudaRtcDepthPacketProcessor::loadLookupTable(const short *lut)
{
  impl_->upload(impl_->d_lut, lut, LUT_SIZE * sizeof(short));
}

bool CudaRtcDepthPacketProcessor::good()
{
  return impl_->good;
}

const char *CudaRtcDepthPacketProcessor::name()
{
  return impl_->kde ? "CUDARtcKde" : "CUDARtc";
}

void CudaRtcDepthPacketProcessor::process(const DepthPacket &packet)
{
  if (listener_ == NULL)
    return;

  impl_->startTiming();

  impl_->ir_frame->timestamp = packet.timestamp;
  impl_->depth_frame->timestamp = packet.timestamp;
  impl_->ir_frame->sequence = packet.sequence;
  impl_->depth_frame->sequence = packet.sequence;

  impl_->good = impl_->run(packet);

  impl_->stopTiming(LOG_INFO);

  if (!impl_->good) {
    impl_->ir_frame->status = 1;
    impl_->depth_frame->status = 1;
  }

  if (listener_->onNewFrame(Frame::Ir, impl_->ir_frame))
    impl_->newIrFrame();
  if (listener_->onNewFrame(Frame::Depth, impl_->depth_frame))
    impl_->newDepthFrame();
}

Allocator *CudaRtcDepthPacketProcessor::getAllocator()
{
  return impl_->input_allocator;
}
} // namespace libfreenect2
