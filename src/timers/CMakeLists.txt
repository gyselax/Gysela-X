# SPDX-License-Identifier: MIT

add_library("timers_gyselax" STATIC
    timers.cpp
)

target_include_directories("timers_gyselax"
    INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("timers_gyselax"
    PUBLIC
    DDC::core
    MPI::MPI_CXX
)

add_library("gyselax::timers_gyselax" ALIAS "timers_gyselax")
