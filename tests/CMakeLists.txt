# Hardware-free tests: replay a session recorded with a real Kinect (tests/data) and compare with reference statistics.
# Regenerate a reference after an intended change in the output:
#   bin/replay_test update tests/kinect.lf2r ../tests/data/kinect.ref cpu
#   bin/replay_test update tests/kinect.lf2r ../tests/data/kinect_gpu.ref cudartc   (or gl)

ADD_EXECUTABLE(replay_test replay_test.cpp)
TARGET_LINK_LIBRARIES(replay_test freenect2)

SET(RECORDING "${CMAKE_CURRENT_BINARY_DIR}/kinect.lf2r")
SET(REFERENCE "${CMAKE_CURRENT_SOURCE_DIR}/data/kinect.ref")
# The recording is checked in compressed.
EXECUTE_PROCESS(COMMAND ${CMAKE_COMMAND} -E tar xf "${CMAKE_CURRENT_SOURCE_DIR}/data/kinect.lf2r.tar.xz"
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

ADD_TEST(NAME replay_cpu COMMAND replay_test check ${RECORDING} ${REFERENCE} cpu)
ADD_TEST(NAME replay_roundtrip COMMAND replay_test roundtrip ${RECORDING} "${CMAKE_CURRENT_BINARY_DIR}/roundtrip.lf2r")
ADD_TEST(NAME replay_roundtrip_ondemand COMMAND replay_test roundtrip ${RECORDING} "${CMAKE_CURRENT_BINARY_DIR}/ondemand.lf2r" ondemand)
ADD_TEST(NAME replay_seek_cpu COMMAND replay_test seek ${RECORDING} cpu)
SET(TESTS replay_cpu replay_roundtrip replay_roundtrip_ondemand replay_seek_cpu)

# The GPU pipelines filter a little differently from the CPU one and share a reference; they skip where they cannot run.
SET(GPU_REFERENCE "${CMAKE_CURRENT_SOURCE_DIR}/data/kinect_gpu.ref")
IF(LIBFREENECT2_WITH_OPENGL_SUPPORT)
  ADD_TEST(NAME replay_gl COMMAND replay_test check ${RECORDING} ${GPU_REFERENCE} gl)
  ADD_TEST(NAME replay_seek_gl COMMAND replay_test seek ${RECORDING} gl)
  LIST(APPEND TESTS replay_gl replay_seek_gl)
ENDIF()
IF(LIBFREENECT2_WITH_CUDA_RTC_SUPPORT)
  ADD_TEST(NAME replay_cudartc COMMAND replay_test check ${RECORDING} ${GPU_REFERENCE} cudartc)
  ADD_TEST(NAME replay_seek_cudartc COMMAND replay_test seek ${RECORDING} cudartc)
  LIST(APPEND TESTS replay_cudartc replay_seek_cudartc)
ENDIF()
SET_TESTS_PROPERTIES(${TESTS} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

IF(TARGET Protonect)
  ADD_TEST(NAME protonect_replay COMMAND Protonect -replay ${RECORDING} cpu -noviewer -frames 1)
  SET_TESTS_PROPERTIES(protonect_replay PROPERTIES TIMEOUT 120)
ENDIF()

# Regression tests for fixes in internal code (no device, no recording). They compile the sources they test
# directly, since internal classes are not exported from the library.
SET(INTERNAL_INCLUDES ${MY_DIR}/include ${MY_DIR}/include/internal ${PROJECT_BINARY_DIR} ${MY_DIR}/src/tinythread)
# AsyncPacketProcessor used to lose a wake-up (no frames, stop() hangs) and could hang in its destructor.
ADD_EXECUTABLE(async_stress_test async_stress_test.cpp ${MY_DIR}/src/allocator.cpp ${LIBFREENECT2_THREADING_SOURCE})
TARGET_INCLUDE_DIRECTORIES(async_stress_test PRIVATE ${INTERNAL_INCLUDES})
TARGET_LINK_LIBRARIES(async_stress_test ${LIBFREENECT2_THREADING_LIBRARIES})
ADD_TEST(NAME async_no_lost_packets COMMAND async_stress_test parser 200000)
ADD_TEST(NAME async_shutdown COMMAND async_stress_test shutdown 20000)
# DepthPacketStreamParser wrote past its buffer for a subsequence number >= 10 (undefined shift from 32).
ADD_EXECUTABLE(depth_parser_test depth_parser_test.cpp ${MY_DIR}/src/depth_packet_stream_parser.cpp
  ${MY_DIR}/src/allocator.cpp ${MY_DIR}/src/logging.cpp ${LIBFREENECT2_THREADING_SOURCE})
TARGET_INCLUDE_DIRECTORIES(depth_parser_test PRIVATE ${INTERNAL_INCLUDES})
# logging.cpp times with glfwGetTime when OpenGL support is built
TARGET_LINK_LIBRARIES(depth_parser_test ${LIBFREENECT2_THREADING_LIBRARIES} ${GLFW3_LIBRARIES})
FOREACH(SUB 9 10 40 4294967295)
  ADD_TEST(NAME depth_parser_subsequence_${SUB} COMMAND depth_parser_test ${SUB})
ENDFOREACH()
SET_TESTS_PROPERTIES(async_no_lost_packets async_shutdown PROPERTIES TIMEOUT 120)
# Body tracking: a ray-cast synthetic scene with known answers, and a deterministic run over the recording.
IF(TARGET freenect2_body)
  ADD_EXECUTABLE(body_test body_test.cpp)
  TARGET_LINK_LIBRARIES(body_test freenect2_body)
  ADD_TEST(NAME body_synthetic COMMAND body_test synthetic)
  ADD_TEST(NAME body_replay COMMAND body_test replay ${RECORDING})
  SET_TESTS_PROPERTIES(body_synthetic body_replay PROPERTIES TIMEOUT 300)
ENDIF()

# The rig solver (body_rig.h): synthetic poses round trip, joint limits, BVH parse-back.
IF(TARGET freenect2_body)
  ADD_EXECUTABLE(body_rig_test body_rig_test.cpp)
  TARGET_LINK_LIBRARIES(body_rig_test freenect2_body)
  ADD_TEST(NAME body_rig COMMAND body_rig_test)
  SET_TESTS_PROPERTIES(body_rig PROPERTIES TIMEOUT 120)
ENDIF()

# The skeleton stage of the pose joint estimator (no network needed).
IF(TARGET freenect2_body AND HAVE_BodyPose)
  ADD_EXECUTABLE(body_pose_test body_pose_test.cpp ${MY_DIR}/src/body/pose_skeleton.cpp)
  TARGET_INCLUDE_DIRECTORIES(body_pose_test PRIVATE ${MY_DIR}/src/body)
  TARGET_LINK_LIBRARIES(body_pose_test freenect2_body)
  ADD_TEST(NAME body_pose_skeleton COMMAND body_pose_test)
ENDIF()

# The Blender add-on (blender/kinect_mocap, GPL-3.0-or-later): headless, in scratch Blender user directories.
# Skipped (77) when Blender is not installed; BLENDER=/path/to/blender picks one.
FIND_PROGRAM(PYTHON3_EXECUTABLE NAMES python3 python)
IF(PYTHON3_EXECUTABLE)
  ADD_TEST(NAME blender_kinect_mocap COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/blender_kinect_mocap.py
    --work ${CMAKE_CURRENT_BINARY_DIR}/blender_kinect_mocap)
  SET_TESTS_PROPERTIES(blender_kinect_mocap PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
ENDIF()
