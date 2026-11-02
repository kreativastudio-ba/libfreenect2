# freenect2_body: body tracking on the depth stream. Depends only on freenect2 and the C++ standard library.
ADD_LIBRARY(freenect2_body body_tracker.cpp body_rig.cpp)
TARGET_LINK_LIBRARIES(freenect2_body freenect2)
TARGET_INCLUDE_DIRECTORIES(freenect2_body PUBLIC
  $<BUILD_INTERFACE:${MY_DIR}/include> $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}>)
SET_TARGET_PROPERTIES(freenect2_body PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN 1
  VERSION ${PROJECT_VER}
  SOVERSION ${PROJECT_APIVER}
)
GENERATE_EXPORT_HEADER(freenect2_body
  BASE_NAME libfreenect2_body
  EXPORT_FILE_NAME ${PROJECT_BINARY_DIR}/libfreenect2/body_export.h
)
INSTALL(TARGETS freenect2_body DESTINATION lib RUNTIME DESTINATION bin)
INCLUDE(${CMAKE_CURRENT_LIST_DIR}/pose.cmake)
