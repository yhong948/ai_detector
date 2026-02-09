cmake_minimum_required(VERSION 3.10)
project(rm_auto_aim)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ----------------------------------------------------------------------------
# Dependencies
# ----------------------------------------------------------------------------

# OpenCV
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV library status:")
message(STATUS "    version: ${OpenCV_VERSION}")
message(STATUS "    libraries: ${OpenCV_LIBS}")
message(STATUS "    include path: ${OpenCV_INCLUDE_DIRS}")

# OpenVINO
# Try to find OpenVINO (newer versions use OpenVINO, older might use InferenceEngine)
find_package(OpenVINO QUIET)
if (NOT OpenVINO_FOUND)
    find_package(InferenceEngine REQUIRED)
    set(OpenVINO_LIBS ${InferenceEngine_LIBRARIES})
    set(OpenVINO_INCLUDE_DIRS ${InferenceEngine_INCLUDE_DIRS})
else()
    set(OpenVINO_LIBS openvino::runtime)
endif()

# Eigen3
find_package(Eigen3 REQUIRED)

# ----------------------------------------------------------------------------
# Project Configuration
# ----------------------------------------------------------------------------

include_directories(
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
)

# Collect source files
file(GLOB_RECURSE SRC_FILES "src/*.cpp")
file(GLOB_RECURSE INC_FILES "include/*.hpp")

# If no source files are found (initial state), create a dummy target or interface library
if (NOT SRC_FILES)
    # Create an interface library for header-only or initial setup
    add_library(${PROJECT_NAME} INTERFACE)
    target_include_directories(${PROJECT_NAME} INTERFACE 
        ${CMAKE_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
        ${EIGEN3_INCLUDE_DIRS}
    )
    # Note: Interface libraries cannot link against shared libraries in the same way for build,
    # but this helps IDEs resolve paths.
else()
    add_library(${PROJECT_NAME} SHARED ${SRC_FILES} ${INC_FILES})

    target_link_libraries(${PROJECT_NAME}
        ${OpenCV_LIBS}
        ${OpenVINO_LIBS}
        Eigen3::Eigen
    )
endif()
