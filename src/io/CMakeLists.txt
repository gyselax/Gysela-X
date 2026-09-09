# SPDX-License-Identifier: MIT

set(VERSION_CPP "${CMAKE_BINARY_DIR}/generated/version.cpp")

# Call cmake to generate branch and commit information during compilation
add_custom_command(
    OUTPUT "${VERSION_CPP}"
    OUTPUT always_rerun_branch # Non-existent file is not created so command will always run
    COMMAND
        ${CMAKE_COMMAND}
        -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
        -DOUTPUT_FILE=${VERSION_CPP}
        -DGYSELAX_DIR=${PROJECT_SOURCE_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/generate_version.cmake
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/version.cpp.in
        ${PROJECT_SOURCE_DIR}/.git/HEAD
)

add_library(gyselax_io_helpers STATIC io_helpers.cpp io_run_info.cpp "${VERSION_CPP}")

target_include_directories(gyselax_io_helpers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(gyselax_io_helpers
    PUBLIC
    DDC::pdi
    gyselalibxx::mpi_parallelisation
    gyselalibxx::utils
    gyselax::geometry_tokamaxi
    gyselax::timers_gyselax

    PDI::PDI_C
)

target_compile_definitions(gyselax_io_helpers PRIVATE CMAKE_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}")
target_compile_definitions(gyselax_io_helpers PRIVATE CMAKE_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}")

add_library(gyselax::io_helpers ALIAS gyselax_io_helpers)
