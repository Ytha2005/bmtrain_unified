cmake_minimum_required(VERSION 3.18)
project(bmtrain)
enable_language(C)
enable_language(CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED True)


set(CMAKE_BUILD_RPATH $ORIGIN)
set(CMAKE_INSTALL_RPATH $ORIGIN)
set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake/)

if(NOT DEFINED ENV{SDAA_HOME})
  execute_process(COMMAND source /opt/tecoai/setvars.sh)
endif()

set(SDAA_ROOT_DIR $ENV{SDAA_HOME})
set(SDCOPS_ROOT_DIR $ENV{SDCOPS_PATH})

# find tccl
find_path(
  TCCL_INC
  NAMES "tccl.h"
  PATHS ${SDAA_ROOT_DIR}/include
  NO_DEFAULT_PATH)

find_library(
  TCCL_LIB
  NAMES "tccl"
  PATHS ${SDAA_ROOT_DIR}/lib64
  NO_DEFAULT_PATH)

find_path(
  SDCOPS_INC
  NAMES "sdcops.h"
  PATHS ${SDCOPS_ROOT_DIR}/include
  NO_DEFAULT_PATH)

find_library(
  SDCOPS_LIB
  NAMES "sdcops"
  PATHS ${SDCOPS_ROOT_DIR}/lib
  NO_DEFAULT_PATH)

if(TCCL_INC AND TCCL_LIB)
  message(STATUS "Found TCCL_INC: ${TCCL_INC}")
  message(STATUS "Found TCCL_LIB: ${TCCL_LIB}")
elseif(NOT TCCL_INC)
  message(FATAL "Cannot find tccl.h in ${TCCL_PATH}/include")
elseif(NOT TCCL_LIB)
  message(FATAL "Cannot find libtccl in ${TCCL_PATH}/lib64")
endif()

if(SDCOPS_INC AND SDCOPS_LIB)
  message(STATUS "Found SDCOPS_INC: ${SDCOPS_INC}")
  message(STATUS "Found SDCOPS_LIB: ${SDCOPS_LIB}")
elseif(NOT SDCOPS_INC)
  message(FATAL "Cannot find sdcops.h in /workspace/sdops/include")
elseif(NOT TCCL_LIB)
  message(FATAL "Cannot find libsdcops in /workspace/sdcops/lib")
endif()

find_package(
  Python ${PYTHON_VERSION} EXACT
  COMPONENTS Interpreter Development.Module
  REQUIRED)
message(STATUS "Python_EXECUTABLE: ${Python_EXECUTABLE}")
execute_process(
  COMMAND ${Python_EXECUTABLE} "-c"
          "import pybind11; print(pybind11.get_cmake_dir())"
  OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE)
message(STATUS "PYBIND11_CMAKE_DIR: ${PYB
IND11_CMAKE_DIR}")
list(APPEND CMAKE_PREFIX_PATH ${PYBIND11_CMAKE_DIR})
find_package(pybind11 REQUIRED)

message(STATUS "CMAKE_INSTALL_RPATH: ${CMAKE_INSTALL_RPATH}")

file(GLOB_RECURSE SOURCES "csrc/*.cpp")
file(GLOB_RECURSE SDAA_SOURCES "csrc/sdaa/*.cpp")

pybind11_add_module(C ${SOURCES} ${SDAA_SOURCES})

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")

target_link_libraries(C PRIVATE 
                                ${TCCL_LIB}
                                ${SDCOPS_LIB}
                                )
target_include_directories(C PRIVATE 
${TCCL_INC}
${SDCOPS_INC}
)

target_include_directories(C PRIVATE "csrc/include")
