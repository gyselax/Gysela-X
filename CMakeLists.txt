# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.20)
project(Gysela-X C CXX)

set_property(GLOBAL PROPERTY GLOBAL_DEPENDS_NO_CYCLES ON)


## Look for a pre-installed paraconf
find_package(paraconf REQUIRED COMPONENTS C)

## Use the kokkos-tools for profiling purpose from `vendor/`
add_compile_definitions(KP_KERNEL_TIMER_PATH="${CMAKE_CURRENT_BINARY_DIR}/kokkos-tools/profiling/simple-kernel-timer/libkp_kernel_timer.so")

set(GYSELALIBXX_BUILD_TESTING OFF)
set(GYSELALIBXX_BUILD_SIMULATIONS OFF)
add_subdirectory(gyselalibxx)

###############################################################################################
#                                  Build documentation
###############################################################################################

## if documentation is enabled, build it
if("${GYSELAX_BUILD_DOCUMENTATION}")

## Turn off documentation for subpackages
set(BUILD_DOCUMENTATION OFF)

###############################################################################################
#                              Build libraries and executables
###############################################################################################
# Our project code
option(GYSELAX_BUILD_SIMULATIONS "Build the simulations." ON)
option(GYSELAX_BUILD_TESTING "Build the tests." ON)

## Change the C++ flags to the Gysela-X++ specific ones
set(CMAKE_CXX_FLAGS "${GYSELAX_DEFAULT_CXX_FLAGS} ${CMAKE_CXX_FLAGS}")

## Get the main code in `src/`
#VG#add_subdirectory(src/)

## Build the simulations (applications mains) in `simulations/`
if("${GYSELAX_BUILD_SIMULATIONS}")
add_subdirectory(simulations/)
endif()

## if tests are enabled, build the tests in `tests/`
if("${GYSELAX_BUILD_TESTING}")
    add_subdirectory(tests/)
endif()

endif() # GYSELAX_COMPILE_SOURCE
