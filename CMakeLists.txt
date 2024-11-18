# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.20)
project(Gysela-X C CXX)

set_property(GLOBAL PROPERTY GLOBAL_DEPENDS_NO_CYCLES ON)

## Look for a pre-installed paraconf
find_package(paraconf REQUIRED COMPONENTS C)

###############################################################################################
#                           Link to Gyselalib++ library
###############################################################################################
set(GYSELALIBXX_BUILD_TESTING OFF)
set(GYSELALIBXX_BUILD_SIMULATIONS OFF)
set(GYSELALIBXX_INCLUDE_TESTING_DEPENDENCIES ON)
add_subdirectory(gyselalibxx)


###############################################################################################
#                                  Build documentation
###############################################################################################
# Our project code
option(GYSELAX_BUILD_DOCUMENTATION "Build the documentation." OFF)
option(GYSELAX_BUILD_SIMULATIONS "Build the simulations." ON)
option(GYSELAX_BUILD_TESTING "Build the tests." OFF)

## if documentation is enabled, build it
if("${GYSELAX_BUILD_DOCUMENTATION}")
  add_subdirectory(docs/)
endif()

## Turn off documentation for subpackages
set(BUILD_DOCUMENTATION OFF)


###############################################################################################
#                              Build libraries and executables
###############################################################################################
## Change the C++ flags to the Gysela-X++ specific ones
set(CMAKE_CXX_FLAGS "${GYSELAX_DEFAULT_CXX_FLAGS} ${CMAKE_CXX_FLAGS}")

## Get the main code in `src/`
add_subdirectory(src/)

## Build the simulations (applications mains) in `simulations/`
if("${GYSELAX_BUILD_SIMULATIONS}")
    add_subdirectory(simulations/)
endif()

## if tests are enabled, build the tests in `tests/`
if("${GYSELAX_BUILD_TESTING}")
    add_subdirectory(tests/)
endif()

