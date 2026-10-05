# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.25)
project(gyselaX LANGUAGES CXX)

## Use CTest for running tests
include(CTest)


###############################################################################################
#                                   List of options
###############################################################################################
option(GYSELAX_COMPILE_SOURCE "Enable compilation of the source code (this should be set to off to build documentation without the C++ dependencies)" ON)
option(GYSELAX_BUILD_DOCUMENTATION "Build the documentation." OFF)
option(GYSELAX_BUILD_SIMULATIONS "Build the simulations." ON)
option(GYSELAX_BUILD_TESTING "Build the tests." ON)
option(GYSELAX_USE_EXTERNAL_GYSELALIBXX "Use an external Gyselalib++ installation" OFF)


###############################################################################################
#                                  Build documentation
###############################################################################################

## if documentation is enabled, build it
if("${GYSELAX_BUILD_DOCUMENTATION}")
  ## Look for a pre-installed Doxygen
  find_package(Doxygen REQUIRED OPTIONAL_COMPONENTS dot)

  add_subdirectory(docs/)
endif()


###############################################################################################
#                              Build libraries and executables
###############################################################################################

if ("${GYSELAX_COMPILE_SOURCE}")

find_package(DDC REQUIRED COMPONENTS pdi)
find_package(PDI REQUIRED COMPONENTS C)
find_package(paraconf REQUIRED COMPONENTS C)
find_package(MPI REQUIRED COMPONENTS CXX)

## Link to Gyselalibxx++ library
if("${GYSELAX_USE_EXTERNAL_GYSELALIBXX}")
  find_package(gyselalibxx REQUIRED)
else()
  set(GYSELALIBXX_BUILD_TESTING OFF)
  set(GYSELALIBXX_BUILD_SIMULATIONS OFF)
  set(GYSELALIBXX_BUILD_DOCUMENTATION OFF)
  add_subdirectory(gyselalibxx EXCLUDE_FROM_ALL)
endif()

## Get the main code in `src/`
add_subdirectory(src/)

## Build the simulations (applications mains) in `simulations/`
if("${GYSELAX_BUILD_SIMULATIONS}")
    add_subdirectory(simulations/)
endif()

## if tests are enabled, build the tests in `tests/`
if("${GYSELAX_BUILD_TESTING}")
    find_package(GTest 1.12 REQUIRED)

    add_subdirectory(tests/)
endif()

endif() # GYSELAX_COMPILE_SOURCE
