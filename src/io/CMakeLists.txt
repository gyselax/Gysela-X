# SPDX-License-Identifier: MIT

add_library(gyselax_io_helpers io_helpers.cpp io_run_info.cpp)

target_include_directories(gyselax_io_helpers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(gyselax_io_helpers
    PUBLIC
        DDC::core
        DDC::pdi
        gslx::mpi_parallelisation
        gslx::utils
        gyselax::geometry_tokamaxi

        PDI::PDI_C
)

# Get the current working branch
execute_process(
  COMMAND git rev-parse --abbrev-ref HEAD
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  OUTPUT_VARIABLE GYSELAX_BRANCH
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE FAILURE
  )
if (FAILURE)
    set(GYSELAX_BRANCH "Unknown")
endif()

# Get the latest abbreviated commit hash of the working branch
execute_process(
  COMMAND git log -1 --format=%h
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  OUTPUT_VARIABLE GYSELAX_COMMIT
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE FAILURE
  )
if (FAILURE)
    set(GYSELAX_COMMIT "Unknown")
endif()

execute_process(
  COMMAND git diff-index --quiet HEAD --
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  RESULT_VARIABLE GYSELAX_CHANGES
 )

if (GYSELAX_CHANGES)
  set(GYSELAX_COMMIT "${GYSELAX_COMMIT}-dev")
endif()

# Get the latest abbreviated commit hash of the gyselalibxx submodule
execute_process(
    COMMAND git log -1 --format=%h ${PROJECT_SOURCE_DIR}/gyselalibxx
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  OUTPUT_VARIABLE GYSELALIBXX_COMMIT
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE FAILURE
  )
if (FAILURE)
    set(GYSELALIBXX_COMMIT "Unknown")
endif()



target_compile_definitions(gyselax_io_helpers PRIVATE GYSELAX_BRANCH="${GYSELAX_BRANCH}")
target_compile_definitions(gyselax_io_helpers PRIVATE GYSELAX_COMMIT="${GYSELAX_COMMIT}")
target_compile_definitions(gyselax_io_helpers PRIVATE GYSELALIBXX_COMMIT="${GYSELALIBXX_COMMIT}")
target_compile_definitions(gyselax_io_helpers PRIVATE CMAKE_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}")
target_compile_definitions(gyselax_io_helpers PRIVATE CMAKE_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}")

add_library(gyselax::io_helpers ALIAS gyselax_io_helpers)
