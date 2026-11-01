CMAKE_MINIMUM_REQUIRED(VERSION 3.10)

PROJECT(kinect_webcam CXX)

# Builds in-tree from the top-level CMakeLists, or standalone against an installed libfreenect2.
IF(TARGET freenect2)
  SET(freenect2_LIBRARIES freenect2)
ELSE()
  FIND_PACKAGE(freenect2 REQUIRED)
  INCLUDE_DIRECTORIES(${freenect2_INCLUDE_DIR})
ENDIF()

ADD_EXECUTABLE(kinect_webcam kinect_webcam.cpp)
TARGET_LINK_LIBRARIES(kinect_webcam ${freenect2_LIBRARIES})
