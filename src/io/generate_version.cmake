# This CMake file is used to find the branch and commit information. It is designed so we can rerun the CMake setup for this file at every compilation
# as execute_process is only used during the CMake setup stage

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
  COMMAND git diff-index --diff-filter=x --quiet HEAD --
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  RESULT_VARIABLE GYSELAX_CHANGES
 )

if (GYSELAX_CHANGES)
  set(GYSELAX_COMMIT "${GYSELAX_COMMIT}-dev")
endif()

# Get the latest abbreviated commit hash of the gyselalibxx submodule
execute_process(
    COMMAND git log -1 --format=%h ${GYSELAX_DIR}/gyselalibxx
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  OUTPUT_VARIABLE GYSELALIBXX_COMMIT
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE FAILURE
  )
if (FAILURE)
    set(GYSELALIBXX_COMMIT "Unknown")
endif()

# Create version.cpp containing the branch and commit information
configure_file(
    "${SOURCE_DIR}/version.cpp.in"
    "${OUTPUT_FILE}"
    @ONLY
)
