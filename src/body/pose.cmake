# PoseJointEstimator (body_pose.h): the RTMW whole-body pose network run with ONNX Runtime.
# Nothing here is linked: ONNX Runtime is dlopen'ed at runtime, so only its C API headers are needed to build (three
# files, MIT). The model (Apache-2.0) and, unless BODY_POSE_ORT is given, ONNX Runtime itself are downloaded and
# checked against SHA256; neither is committed.
OPTION(BODY_POSE_DOWNLOAD "Download the pose model and ONNX Runtime (else give BODY_POSE_ORT and set LIBFREENECT2_POSE_MODEL at runtime)" ON)
# m meets 10 ms for six people on an RTX 3060 (FP16); l is a little more accurate (synthetic test: 75 vs 78 mm mean
# error of visible joints) and takes about 13 ms for six.
SET(BODY_POSE_MODEL_SIZE "m" CACHE STRING "RTMW model: m (default, faster) or l (more accurate)")
SET(BODY_POSE_ORT "" CACHE FILEPATH "Existing libonnxruntime.so (1.20 or newer, CUDA 12 build for the GPU) instead of downloading one")
SET(BODY_POSE_PYTHON "" CACHE FILEPATH "Python with the onnx and onnxconverter_common modules, to make the FP16 model (default: python3 if it has them)")

SET(ORT_VER 1.31.1)
SET(TP ${PROJECT_BINARY_DIR}/third_party)
SET(ORT_INC ${TP}/onnxruntime-${ORT_VER}-include)
SET(ORT_RAW https://raw.githubusercontent.com/microsoft/onnxruntime/v${ORT_VER}/include/onnxruntime/core/session)
FOREACH(h onnxruntime_c_api.h:43d584f596ef66820421317df32a79a95fc1d39ee46cb3971a870c08d8ba4baa
          onnxruntime_error_code.h:5ce3b054e798eced8d14f5b86e98692fd33470463f96194ce0700a2d53dd8721
          onnxruntime_ep_c_api.h:b64036772115dbc6f06a900487ce22d34e862100db03e2ad62210758e27a19b2)
  STRING(REPLACE ":" ";" h ${h})
  LIST(GET h 0 name)
  LIST(GET h 1 sha)
  IF(NOT EXISTS ${ORT_INC}/${name})
    FILE(DOWNLOAD ${ORT_RAW}/${name} ${ORT_INC}/${name} EXPECTED_HASH SHA256=${sha} STATUS st)
    LIST(GET st 0 code)
    IF(NOT code EQUAL 0)
      FILE(REMOVE ${ORT_INC}/${name})
      MESSAGE(WARNING "body pose: cannot download the ONNX Runtime headers (${st}); PoseJointEstimator is not built")
      RETURN()
    ENDIF()
  ENDIF()
ENDFOREACH()

IF(NOT BODY_POSE_MODEL_SIZE STREQUAL "l")
  # RTMW-m 256x192 (distilled from RTMW-l), COCO-WholeBody AP 58.2.
  SET(MODEL_URL https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip)
  SET(MODEL_SHA256 a6d08a575c9d8b8da7ce6c13e1c7341047fca35594a6d35de04b739eba51139c)
ELSE()
  # RTMW-l 256x192 (distilled from RTMW-x), COCO-WholeBody AP 66.0.
  SET(MODEL_URL https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip)
  SET(MODEL_SHA256 1e3e77558dfc199129bfff1c583e51b4ee190914de6ae30688243c20163c148c)
ENDIF()
SET(MODEL_NAME rtmw-${BODY_POSE_MODEL_SIZE}-256x192.onnx)
SET(MODEL_DIR ${TP}/pose-model)
SET(MODEL_INSTALL_DIR share/libfreenect2/body)
SET(ORT_INSTALL_DIR lib/libfreenect2/onnxruntime)

IF(BODY_POSE_DOWNLOAD AND NOT EXISTS ${MODEL_DIR}/${MODEL_NAME})
  MESSAGE(STATUS "body pose: downloading ${MODEL_NAME}")
  FILE(DOWNLOAD ${MODEL_URL} ${TP}/pose-model.zip EXPECTED_HASH SHA256=${MODEL_SHA256} STATUS st)
  LIST(GET st 0 code)
  IF(NOT code EQUAL 0)
    MESSAGE(FATAL_ERROR "body pose: model download failed: ${st} (or configure with -DBODY_POSE_DOWNLOAD=OFF)")
  ENDIF()
  FILE(REMOVE_RECURSE ${TP}/pose-model-zip)
  FILE(ARCHIVE_EXTRACT INPUT ${TP}/pose-model.zip DESTINATION ${TP}/pose-model-zip PATTERNS end2end.onnx)
  FILE(MAKE_DIRECTORY ${MODEL_DIR})
  FILE(RENAME ${TP}/pose-model-zip/end2end.onnx ${MODEL_DIR}/${MODEL_NAME})
  FILE(REMOVE_RECURSE ${TP}/pose-model-zip ${TP}/pose-model.zip)
  FILE(DOWNLOAD https://www.apache.org/licenses/LICENSE-2.0.txt ${MODEL_DIR}/RTMW-LICENSE-Apache-2.0.txt
       EXPECTED_HASH SHA256=cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30)
ENDIF()

# FP16 copy of the model: twice as fast on tensor cores. Needs Python with onnx + onnxconverter_common.
STRING(REPLACE ".onnx" "-fp16.onnx" MODEL_FP16 ${MODEL_NAME})
IF(EXISTS ${MODEL_DIR}/${MODEL_NAME} AND NOT EXISTS ${MODEL_DIR}/${MODEL_FP16})
  SET(py ${BODY_POSE_PYTHON})
  IF(NOT py)
    FIND_PROGRAM(py python3)
  ENDIF()
  SET(rc 1)
  IF(py)
    EXECUTE_PROCESS(COMMAND ${py} ${MY_DIR}/tools/body_pose_fp16.py ${MODEL_DIR}/${MODEL_NAME} ${MODEL_DIR}/${MODEL_FP16}
                    RESULT_VARIABLE rc OUTPUT_QUIET ERROR_VARIABLE err)
  ENDIF()
  IF(NOT rc EQUAL 0)
    MESSAGE(STATUS "body pose: no FP16 model (pip install --user onnx onnxconverter-common, or set BODY_POSE_PYTHON); "
                   "the FP32 model runs about half as fast on the GPU")
  ENDIF()
ENDIF()

SET(ORT_LIB ${BODY_POSE_ORT})
IF(NOT ORT_LIB AND BODY_POSE_DOWNLOAD)
  # The same build as Bleed's Pose Rig: ONNX Runtime with the CUDA 12 execution provider (MIT).
  SET(ORT_DIR ${TP}/onnxruntime-linux-x64-gpu_cuda12-${ORT_VER})
  IF(NOT EXISTS ${ORT_DIR}/.ok)
    MESSAGE(STATUS "body pose: downloading ONNX Runtime ${ORT_VER} (CUDA 12 build, ~450 MB)")
    FILE(DOWNLOAD https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-gpu_cuda12-${ORT_VER}.tgz
         ${TP}/ort.tgz EXPECTED_HASH SHA256=57cd51f677eca19a269cdba31b0c16c15d73a8feea41f170aa8b750447ab1f70 STATUS st)
    LIST(GET st 0 code)
    IF(NOT code EQUAL 0)
      MESSAGE(FATAL_ERROR "body pose: ONNX Runtime download failed: ${st} (or give -DBODY_POSE_ORT=...)")
    ENDIF()
    FILE(ARCHIVE_EXTRACT INPUT ${TP}/ort.tgz DESTINATION ${TP}
         PATTERNS */lib/libonnxruntime.so.${ORT_VER} */lib/libonnxruntime_providers_shared.so
                  */lib/libonnxruntime_providers_cuda.so */LICENSE */ThirdPartyNotices.txt)
    FILE(REMOVE ${TP}/ort.tgz)
    # The CUDA provider lists libcurand.so.10 as needed but uses none of it, and Resolve's CUDA libraries (one source
    # of cuDNN/cuBLAS) have no cuRAND: drop the entry. Without patchelf the provider needs a full CUDA 12 install.
    FIND_PROGRAM(PATCHELF patchelf)
    IF(PATCHELF)
      EXECUTE_PROCESS(COMMAND ${PATCHELF} --remove-needed libcurand.so.10 ${ORT_DIR}/lib/libonnxruntime_providers_cuda.so)
    ENDIF()
    FILE(TOUCH ${ORT_DIR}/.ok)
  ENDIF()
  SET(ORT_LIB ${ORT_DIR}/lib/libonnxruntime.so.${ORT_VER})
  INSTALL(FILES ${ORT_LIB} ${ORT_DIR}/lib/libonnxruntime_providers_shared.so ${ORT_DIR}/lib/libonnxruntime_providers_cuda.so
          ${ORT_DIR}/LICENSE ${ORT_DIR}/ThirdPartyNotices.txt DESTINATION ${ORT_INSTALL_DIR})
  SET(ORT_DEFAULT "${CMAKE_INSTALL_PREFIX}/${ORT_INSTALL_DIR}/libonnxruntime.so.${ORT_VER}|${ORT_LIB}")
ELSE()
  SET(ORT_DEFAULT "${ORT_LIB}")
ENDIF()

FOREACH(f ${MODEL_NAME} ${MODEL_FP16} RTMW-LICENSE-Apache-2.0.txt)
  IF(EXISTS ${MODEL_DIR}/${f})
    INSTALL(FILES ${MODEL_DIR}/${f} DESTINATION ${MODEL_INSTALL_DIR})
  ENDIF()
ENDFOREACH()

TARGET_SOURCES(freenect2_body PRIVATE ${CMAKE_CURRENT_LIST_DIR}/pose_estimator.cpp ${CMAKE_CURRENT_LIST_DIR}/pose_skeleton.cpp)
TARGET_INCLUDE_DIRECTORIES(freenect2_body SYSTEM PRIVATE ${ORT_INC})
TARGET_LINK_LIBRARIES(freenect2_body ${CMAKE_DL_LIBS})
TARGET_COMPILE_DEFINITIONS(freenect2_body PRIVATE
  BODY_POSE_DEFAULT_MODEL="${CMAKE_INSTALL_PREFIX}/${MODEL_INSTALL_DIR}/${MODEL_NAME}|${MODEL_DIR}/${MODEL_NAME}"
  BODY_POSE_DEFAULT_ORT="${ORT_DEFAULT}")
SET(HAVE_BodyPose "yes (RTMW-${BODY_POSE_MODEL_SIZE})" PARENT_SCOPE)

# Headless: track a recording, write skeleton.json (the Windows recorder's format).
ADD_EXECUTABLE(kinect_skeleton ${MY_DIR}/tools/kinect_skeleton.cpp)
TARGET_LINK_LIBRARIES(kinect_skeleton freenect2_body freenect2)
INSTALL(TARGETS kinect_skeleton DESTINATION bin)

# Motion capture: track a recording (or the live device) and write a BVH / rig JSON (body_rig.h).
ADD_EXECUTABLE(kinect_mocap ${MY_DIR}/tools/kinect_mocap.cpp)
TARGET_LINK_LIBRARIES(kinect_mocap freenect2_body freenect2)
INSTALL(TARGETS kinect_mocap DESTINATION bin)
